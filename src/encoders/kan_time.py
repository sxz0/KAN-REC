import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from efficient_kan import KANLinear


class KANTimeEncoder(nn.Module):
    """
    KAN-based continuous time encoder: ψ: ℝ₊ → ℝᵈ

    Replaces TiSASRec's bucketed Δt embedding lookup with a single learnable
    B-spline over log-normalized time intervals.  After training the curve
    ψ(Δt) is directly plottable as the model's learned temporal decay function.

    Expected input: log-normalized Δt values in [grid_range[0], grid_range[1]].
    Use `log1p_hours(raw_seconds)` to produce values in roughly [0, 9] before
    passing to this encoder.
    """

    def __init__(
        self,
        embed_dim: int,
        grid_size: int = 5,
        spline_order: int = 3,
        scale_noise: float = 0.1,
        grid_eps: float = 0.02,
        grid_range: tuple = (0.0, 10.0),
        use_bias: bool = False,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.grid_range = grid_range
        self.use_bias = use_bias
        self.spline = KANLinear(
            1,
            embed_dim,
            grid_size=grid_size,
            spline_order=spline_order,
            scale_noise=scale_noise,
            grid_eps=grid_eps,
            grid_range=list(grid_range),
        )
        # Optional ALiBi-style direct scalar temporal bias b(Δt) ∈ ℝ
        # (only grid_size + spline_order + 2 = 10 extra params at defaults)
        if use_bias:
            self.bias_spline = KANLinear(
                1,
                1,
                grid_size=grid_size,
                spline_order=spline_order,
                scale_noise=scale_noise * 0.1,
                grid_eps=grid_eps,
                grid_range=list(grid_range),
            )
        else:
            self.bias_spline = None

    def forward(self, delta_t: torch.Tensor) -> torch.Tensor:
        """
        delta_t: any shape (...) of log-normalized Δt values
        returns:  (..., embed_dim)
        """
        shape = delta_t.shape
        out = self.spline(delta_t.reshape(-1, 1))
        return out.view(*shape, self.embed_dim)

    def forward_bias(self, delta_t: torch.Tensor) -> torch.Tensor | None:
        """
        Optional direct scalar attention bias b(Δt).
        delta_t: any shape (...)
        returns: (...) or None if use_bias=False
        """
        if self.bias_spline is None:
            return None
        shape = delta_t.shape
        return self.bias_spline(delta_t.reshape(-1, 1)).view(*shape)

    def update_grid(self, delta_t: torch.Tensor, grid_eps: float | None = None) -> None:
        """
        Adapt spline grid to observed Δt distribution.

        efficient_kan blends adaptive (quantile) and uniform knots via `grid_eps`:
          - grid_eps=0.0  → pure quantile/adaptive knots (clamped to >=0.02 if ties exist)
          - grid_eps=0.02 → default (98% quantile, 2% uniform)
          - grid_eps=1.0  → pure uniform knots

        Guard: when a dataset has many tied Δt values (e.g. bursty tags/clicks at Δt=0),
        pure quantile knots collapse to identical positions and cause 0/0 NaNs inside
        Cox–de Boor B-spline recursion. If duplicate knots are detected, automatically
        blend with uniform spacing (eps >= 0.05).
        """
        flat = delta_t.reshape(-1, 1)
        target_eps = self.spline.grid_eps if grid_eps is None else grid_eps
        if target_eps < 0.05 and flat.numel() > 1:
            sorted_x = torch.sort(flat, dim=0)[0]
            q_idx = torch.linspace(
                0, flat.numel() - 1, self.spline.grid_size + 1,
                dtype=torch.int64, device=flat.device,
            )
            q_knots = sorted_x[q_idx].squeeze(1)
            if (q_knots[1:] - q_knots[:-1]).min().item() < 1e-4:
                target_eps = 0.05

        prev_eps = self.spline.grid_eps
        self.spline.grid_eps = target_eps
        try:
            self.spline.update_grid(flat)
            if self.bias_spline is not None:
                prev_b_eps = self.bias_spline.grid_eps
                self.bias_spline.grid_eps = target_eps
                try:
                    self.bias_spline.update_grid(flat)
                finally:
                    self.bias_spline.grid_eps = prev_b_eps
        finally:
            self.spline.grid_eps = prev_eps

    def _active_grid_points(self, n_points: int) -> torch.Tensor:
        device = next(self.spline.parameters()).device
        order = self.spline.spline_order
        t_min = float(self.spline.grid[0, order].item())
        t_max = float(self.spline.grid[0, -(order + 1)].item())
        if t_max <= t_min:
            t_min, t_max = self.grid_range
        return torch.linspace(t_min, t_max, n_points, device=device)

    def smoothness_loss(self, n_points: int = 64) -> torch.Tensor:
        """
        Second-difference curvature penalty over the active B-spline knot support:
            mean((ψ(t_{i+2}) - 2ψ(t_{i+1}) + ψ(t_i))²)

        Unlike a decreasing-only monotonicity penalty, this preserves BOTH recency
        (decreasing) and long-range retention (increasing) dimensions while
        suppressing spline wiggle and boundary overfitting.
        """
        t_vals = self._active_grid_points(n_points).unsqueeze(1)
        y_vals = self.spline(t_vals)  # (n_points, embed_dim)
        d2 = y_vals[2:] - 2.0 * y_vals[1:-1] + y_vals[:-2]
        loss = (d2 * d2).mean()
        if self.bias_spline is not None:
            yb = self.bias_spline(t_vals)
            d2b = yb[2:] - 2.0 * yb[1:-1] + yb[:-2]
            loss = loss + (d2b * d2b).mean()
        return loss

    def monotonicity_loss(self, n_points: int = 64) -> torch.Tensor:
        """
        Soft penalty encouraging ψ(Δt) to be monotonically non-increasing:
            mean(ReLU(ψ(t_{i+1}) - ψ(t_i)))

        Evaluated strictly over the active B-spline knot support (interior knots)
        so out-of-support regions (e.g. Δt < log(2) ≈ 0.693 for eps=1.0) are not
        artificially distorted.
        """
        t_vals = self._active_grid_points(n_points).unsqueeze(1)
        y_vals = self.spline(t_vals)  # (n_points, embed_dim)
        diffs = y_vals[1:] - y_vals[:-1]
        return F.relu(diffs).mean()

    @torch.no_grad()
    def get_bias_curve(
        self,
        n_points: int = 200,
        t_min: float | None = None,
        t_max: float | None = None,
    ) -> tuple | None:
        """Returns (t_vals, b_vals) for the optional scalar bias spline, or None."""
        if self.bias_spline is None:
            return None
        device = next(self.bias_spline.parameters()).device
        if t_min is None or t_max is None:
            order = self.bias_spline.spline_order
            t_min = float(self.bias_spline.grid[0, order].item()) if t_min is None else t_min
            t_max = float(self.bias_spline.grid[0, -(order + 1)].item()) if t_max is None else t_max
        t_vals = torch.linspace(t_min, t_max, n_points, device=device)
        b_vals = self.bias_spline(t_vals.unsqueeze(1)).squeeze(-1)
        return t_vals.cpu().numpy(), b_vals.detach().cpu().numpy()

    @torch.no_grad()
    def get_decay_curve(
        self,
        n_points: int = 200,
        t_min: float = 0.0,
        t_max: float = 10.0,
    ) -> tuple:
        """
        Returns (t_vals, y_vals) for visualization.
        t_vals: (n_points,) numpy array
        y_vals: (n_points, embed_dim) numpy array
        """
        device = next(self.spline.parameters()).device
        t_vals = torch.linspace(t_min, t_max, n_points, device=device)
        y_vals = self.spline(t_vals.unsqueeze(1))
        return t_vals.cpu().numpy(), y_vals.detach().cpu().numpy()

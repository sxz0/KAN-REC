import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from efficient_kan import KANLinear
from src.baselines.time_bias import _format_bias_output


class KANTimeEncoder(nn.Module):
    """
    KAN-based continuous time encoder: ψ: ℝ₊ → ℝᵈ (with optional scalar bias b: ℝ₊ → ℝ^{L×H})

    Replaces TiSASRec's bucketed Δt embedding lookup with a single learnable
    B-spline over log-normalized time intervals. After training, ψ(Δt) and
    the layer-wise effective temporal bias are directly plottable.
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
        n_layers: int = 1,
        n_heads: int = 1,
        per_layer_bias: bool = False,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.grid_range = grid_range
        self.use_bias = use_bias
        self.n_layers = int(n_layers) if per_layer_bias else 1
        self.n_heads = int(n_heads)
        self.per_layer_bias = bool(per_layer_bias) and bool(use_bias)
        self.bias_out_dim = self.n_layers * self.n_heads

        self.spline = KANLinear(
            1,
            embed_dim,
            grid_size=grid_size,
            spline_order=spline_order,
            scale_noise=scale_noise,
            grid_eps=grid_eps,
            grid_range=list(grid_range),
        )
        if use_bias:
            self.bias_spline = KANLinear(
                1,
                self.bias_out_dim,
                grid_size=grid_size,
                spline_order=spline_order,
                scale_noise=scale_noise * 0.1,
                grid_eps=grid_eps,
                grid_range=list(grid_range),
            )
        else:
            self.bias_spline = None

    def forward(self, delta_t: torch.Tensor) -> torch.Tensor:
        shape = delta_t.shape
        out = self.spline(delta_t.reshape(-1, 1))
        return out.view(*shape, self.embed_dim)

    def forward_bias(self, delta_t: torch.Tensor) -> torch.Tensor | None:
        if self.bias_spline is None:
            return None
        raw_out = self.bias_spline(delta_t.reshape(-1, 1))
        return _format_bias_output(
            raw_out, delta_t.shape, self.n_layers, self.n_heads, self.per_layer_bias
        )

    def update_grid(self, delta_t: torch.Tensor, grid_eps: float | None = None) -> None:
        flat = delta_t.detach().reshape(-1, 1).cpu()
        orig_device = next(self.spline.parameters()).device
        target_eps = self.spline.grid_eps if grid_eps is None else grid_eps
        if target_eps < 0.05 and flat.numel() > 1:
            sorted_x = torch.sort(flat, dim=0)[0]
            q_idx = torch.linspace(
                0, flat.numel() - 1, self.spline.grid_size + 1,
                dtype=torch.int64,
            )
            q_knots = sorted_x[q_idx].squeeze(1)
            if (q_knots[1:] - q_knots[:-1]).min().item() < 1e-4:
                target_eps = 0.05

        # Execute one-shot least-squares knot projection on CPU so PyTorch uses
        # LAPACK's rank-revealing SVD driver (`gelsd`) instead of CUDA's full-rank QR
        # driver (`gels`), preventing silent NaNs at high grid resolutions (G >= 10).
        prev_eps = self.spline.grid_eps
        self.spline.grid_eps = target_eps
        self.spline.cpu()
        try:
            self.spline.update_grid(flat)
            if self.bias_spline is not None:
                prev_b_eps = self.bias_spline.grid_eps
                self.bias_spline.grid_eps = target_eps
                self.bias_spline.cpu()
                try:
                    self.bias_spline.update_grid(flat)
                finally:
                    self.bias_spline.grid_eps = prev_b_eps
                    self.bias_spline.to(orig_device)
        finally:
            self.spline.grid_eps = prev_eps
            self.spline.to(orig_device)

    def _active_grid_points(self, n_points: int) -> torch.Tensor:
        device = next(self.spline.parameters()).device
        order = self.spline.spline_order
        t_min = max(math.log(2.0), float(self.spline.grid[0, order].item()))
        t_max = float(self.spline.grid[0, -(order + 1)].item())
        if t_max <= t_min:
            t_min, t_max = math.log(2.0), self.grid_range[1]
        return torch.linspace(t_min, t_max, n_points, device=device)

    def smoothness_loss(self, n_points: int = 64) -> torch.Tensor:
        t_vals = self._active_grid_points(n_points).unsqueeze(1)
        y_vals = self.spline(t_vals)
        d2 = y_vals[2:] - 2.0 * y_vals[1:-1] + y_vals[:-2]
        loss = (d2 * d2).mean()
        if self.bias_spline is not None:
            yb = self.bias_spline(t_vals)
            d2b = yb[2:] - 2.0 * yb[1:-1] + yb[:-2]
            loss = loss + (d2b * d2b).mean()
        return loss

    def monotonicity_loss(self, n_points: int = 64) -> torch.Tensor:
        t_vals = self._active_grid_points(n_points).unsqueeze(1)
        y_vals = self.spline(t_vals)
        diffs = y_vals[1:] - y_vals[:-1]
        return F.relu(diffs).mean()

    @torch.no_grad()
    def get_bias_curve(
        self,
        n_points: int = 200,
        t_min: float | None = None,
        t_max: float | None = None,
    ) -> tuple | None:
        if self.bias_spline is None:
            return None
        device = next(self.bias_spline.parameters()).device
        if t_min is None or t_max is None:
            order = self.bias_spline.spline_order
            t_min = float(self.bias_spline.grid[0, order].item()) if t_min is None else t_min
            t_max = float(self.bias_spline.grid[0, -(order + 1)].item()) if t_max is None else t_max
        t_vals = torch.linspace(t_min, t_max, n_points, device=device)
        b_raw = self.bias_spline(t_vals.unsqueeze(1))
        if self.bias_out_dim == 1 and not self.per_layer_bias:
            b_vals = b_raw.squeeze(-1)
        else:
            b_vals = b_raw.view(n_points, self.n_layers, self.n_heads)
        return t_vals.cpu().numpy(), b_vals.detach().cpu().numpy()

    @torch.no_grad()
    def get_decay_curve(
        self,
        n_points: int = 200,
        t_min: float = 0.0,
        t_max: float = 10.0,
    ) -> tuple:
        device = next(self.spline.parameters()).device
        t_vals = torch.linspace(t_min, t_max, n_points, device=device)
        y_vals = self.spline(t_vals.unsqueeze(1))
        return t_vals.cpu().numpy(), y_vals.detach().cpu().numpy()

"""
Ultra-lean scalar temporal attention bias encoders (no (B, L, L, d) tensor).

Both encoders return `None` from `forward(delta_t)` so TiSASRec skips the
pairwise content–time einsums completely, and expose `forward_bias(delta_t)`
returning a (...,) scalar attention logit bias added before causal masking.

- ALiBiTimeEncoder:    fixed negative linear slope b(Δt) = -m * Δt   (0 params)
- KANBiasOnlyEncoder:  learnable 1D B-spline b(Δt)                    (10 params at defaults)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from efficient_kan import KANLinear


class ALiBiTimeEncoder(nn.Module):
    """Fixed negative linear temporal bias (ALiBi-style, 0 learnable params)."""

    def __init__(self, embed_dim: int, slope: float = 0.25):
        super().__init__()
        self.embed_dim = embed_dim
        self.slope = float(slope)

    def forward(self, delta_t: torch.Tensor) -> None:
        return None

    def forward_bias(self, delta_t: torch.Tensor) -> torch.Tensor:
        return -self.slope * delta_t


class KANBiasOnlyEncoder(nn.Module):
    """
    Learnable 1D KAN B-spline scalar temporal bias b(Δt) ∈ ℝ (10 params at G=5, k=3).

    Separates the value of a continuous learnable temporal bias from the heavy
    64-dim pairwise embedding ψ(Δt) — near-zero latency overhead over SASRec.
    """

    def __init__(
        self,
        embed_dim: int,
        grid_size: int = 5,
        spline_order: int = 3,
        scale_noise: float = 0.01,
        grid_eps: float = 0.05,
        grid_range: tuple = (0.0, 10.0),
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.grid_range = grid_range
        self.use_bias = True
        self.bias_spline = KANLinear(
            1,
            1,
            grid_size=grid_size,
            spline_order=spline_order,
            scale_noise=scale_noise,
            grid_eps=grid_eps,
            grid_range=list(grid_range),
        )

    def forward(self, delta_t: torch.Tensor) -> None:
        return None

    def forward_bias(self, delta_t: torch.Tensor) -> torch.Tensor:
        shape = delta_t.shape
        return self.bias_spline(delta_t.reshape(-1, 1)).view(*shape)

    def update_grid(self, delta_t: torch.Tensor, grid_eps: float | None = None) -> None:
        flat = delta_t.reshape(-1, 1)
        target_eps = self.bias_spline.grid_eps if grid_eps is None else grid_eps
        if target_eps < 0.05 and flat.numel() > 1:
            sorted_x = torch.sort(flat, dim=0)[0]
            q_idx = torch.linspace(
                0, flat.numel() - 1, self.bias_spline.grid_size + 1,
                dtype=torch.int64, device=flat.device,
            )
            q_knots = sorted_x[q_idx].squeeze(1)
            if (q_knots[1:] - q_knots[:-1]).min().item() < 1e-4:
                target_eps = 0.05

        prev_eps = self.bias_spline.grid_eps
        self.bias_spline.grid_eps = target_eps
        try:
            self.bias_spline.update_grid(flat)
        finally:
            self.bias_spline.grid_eps = prev_eps

    def _active_grid_points(self, n_points: int) -> torch.Tensor:
        device = next(self.bias_spline.parameters()).device
        order = self.bias_spline.spline_order
        t_min = float(self.bias_spline.grid[0, order].item())
        t_max = float(self.bias_spline.grid[0, -(order + 1)].item())
        if t_max <= t_min:
            t_min, t_max = self.grid_range
        return torch.linspace(t_min, t_max, n_points, device=device)

    def smoothness_loss(self, n_points: int = 64) -> torch.Tensor:
        t_vals = self._active_grid_points(n_points).unsqueeze(1)
        y_vals = self.bias_spline(t_vals)
        d2 = y_vals[2:] - 2.0 * y_vals[1:-1] + y_vals[:-2]
        return (d2 * d2).mean()

    def monotonicity_loss(self, n_points: int = 64) -> torch.Tensor:
        t_vals = self._active_grid_points(n_points).unsqueeze(1)
        y_vals = self.bias_spline(t_vals)
        diffs = y_vals[1:] - y_vals[:-1]
        return F.relu(diffs).mean()

    @torch.no_grad()
    def get_bias_curve(
        self,
        n_points: int = 200,
        t_min: float | None = None,
        t_max: float | None = None,
    ) -> tuple:
        device = next(self.bias_spline.parameters()).device
        if t_min is None or t_max is None:
            order = self.bias_spline.spline_order
            t_min = float(self.bias_spline.grid[0, order].item()) if t_min is None else t_min
            t_max = float(self.bias_spline.grid[0, -(order + 1)].item()) if t_max is None else t_max
        t_vals = torch.linspace(t_min, t_max, n_points, device=device)
        b_vals = self.bias_spline(t_vals.unsqueeze(1)).squeeze(-1)
        return t_vals.cpu().numpy(), b_vals.detach().cpu().numpy()

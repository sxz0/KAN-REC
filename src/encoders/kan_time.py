import math

import numpy as np
import torch
import torch.nn as nn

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
        grid_range: tuple = (0.0, 10.0),
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.grid_range = grid_range
        self.spline = KANLinear(
            1,
            embed_dim,
            grid_size=grid_size,
            spline_order=spline_order,
            scale_noise=scale_noise,
            grid_range=list(grid_range),
        )

    def forward(self, delta_t: torch.Tensor) -> torch.Tensor:
        """
        delta_t: any shape (...) of log-normalized Δt values
        returns:  (..., embed_dim)
        """
        shape = delta_t.shape
        out = self.spline(delta_t.reshape(-1, 1))
        return out.view(*shape, self.embed_dim)

    def update_grid(self, delta_t: torch.Tensor) -> None:
        """Adapt spline grid to observed Δt distribution.  Call once before training."""
        self.spline.update_grid(delta_t.reshape(-1, 1))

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

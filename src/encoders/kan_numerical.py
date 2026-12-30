import torch
import torch.nn as nn
import numpy as np
from efficient_kan import KANLinear


class KANNumericalEncoder(nn.Module):
    """
    Continuous numerical encoder: per-field EfficientKAN spline φⱼ: ℝ → ℝᵈ.

    Each numerical field gets its own KANLinear(1, embed_dim) — a stack of embed_dim
    independent B-splines sharing the same scalar input xⱼ. No discretization, no
    meta-embeddings, no H hyperparameter.

    This is the paper's primary encoding contribution (vs AutoDis).
    """

    def __init__(
        self,
        n_numerical_fields: int,
        embed_dim: int,
        grid_size: int = 5,
        spline_order: int = 3,
        scale_noise: float = 0.1,
        grid_range: tuple = (-3.0, 3.0),
    ):
        super().__init__()
        self.n_fields = n_numerical_fields
        self.embed_dim = embed_dim
        self.encoders = nn.ModuleList([
            KANLinear(
                in_features=1,
                out_features=embed_dim,
                grid_size=grid_size,
                spline_order=spline_order,
                scale_noise=scale_noise,
                grid_range=list(grid_range),
            )
            for _ in range(n_numerical_fields)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, n_numerical_fields)  — normalized scalar values
        returns: (batch, n_numerical_fields, embed_dim)
        """
        parts = [enc(x[:, j:j + 1]) for j, enc in enumerate(self.encoders)]
        return torch.stack(parts, dim=1)

    def update_grid(self, x: torch.Tensor):
        """Adapt spline grids to the input data range. Call once on a warm-up batch."""
        for j, enc in enumerate(self.encoders):
            enc.update_grid(x[:, j:j + 1])

    @torch.no_grad()
    def get_spline_curve(
        self,
        field_idx: int,
        n_points: int = 200,
        x_min: float = -3.0,
        x_max: float = 3.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Evaluate field j's learned spline over a range of inputs.
        Returns (x_vals, y_vals) where y_vals has shape (n_points, embed_dim).
        Useful for plotting the encoder's learned function.
        """
        device = next(self.encoders[field_idx].parameters()).device
        x_range = torch.linspace(x_min, x_max, n_points, device=device).unsqueeze(1)
        y = self.encoders[field_idx](x_range)
        return x_range.squeeze(1).cpu().numpy(), y.detach().cpu().numpy()

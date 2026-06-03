import torch
import torch.nn as nn


class RawNormEncoder(nn.Module):
    """
    Linear projection baseline: per-field Linear(1 → embed_dim).

    Each numerical field gets an independent linear map (weight + bias), equivalent
    to a scaled/shifted scalar embedding. This is the simplest numerical encoder —
    no nonlinearity, no discretization. Used as a lower-bound baseline.
    """

    def __init__(self, n_numerical_fields: int, embed_dim: int):
        super().__init__()
        self.n_fields = n_numerical_fields
        self.embed_dim = embed_dim
        self.projections = nn.ModuleList([
            nn.Linear(1, embed_dim) for _ in range(n_numerical_fields)
        ])
        for proj in self.projections:
            nn.init.normal_(proj.weight, std=1e-4)
            nn.init.zeros_(proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, n_numerical_fields)
        returns: (batch, n_numerical_fields, embed_dim)
        """
        parts = [proj(x[:, j:j + 1]) for j, proj in enumerate(self.projections)]
        return torch.stack(parts, dim=1)

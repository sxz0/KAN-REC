import torch
import torch.nn as nn
import torch.nn.functional as F


class AutoDisEncoder(nn.Module):
    """
    AutoDis (Guo et al., KDD 2021): Automatic Discretization for numerical features.

    Per-field mechanism:
      1. Project scalar xⱼ → H logits via learnable (w_j, b_j) ∈ ℝ^H
      2. Soft bucket weights: weights = softmax(logits / τⱼ)
      3. Output: Σ_h weights_h * M_jh   where M_j ∈ ℝ^{H×d} are meta-embeddings

    This is the primary accuracy baseline for the KAN numerical encoder.
    """

    def __init__(
        self,
        n_numerical_fields: int,
        embed_dim: int,
        n_buckets: int = 16,
        tau_init: float = 1.0,
    ):
        super().__init__()
        self.n_fields = n_numerical_fields
        self.embed_dim = embed_dim
        self.n_buckets = n_buckets

        # Per-field projection: scalar → H logits
        self.proj_w = nn.Parameter(torch.randn(n_numerical_fields, n_buckets) * 0.01)
        self.proj_b = nn.Parameter(torch.zeros(n_numerical_fields, n_buckets))

        # Per-field H meta-embeddings in ℝᵈ
        self.meta_emb = nn.Parameter(
            torch.randn(n_numerical_fields, n_buckets, embed_dim) * 0.01
        )

        # Per-field learnable temperature, stored as log(τ) so τ is always > 0
        self.log_tau = nn.Parameter(
            torch.full((n_numerical_fields,), tau_init).log()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, n_numerical_fields)
        returns: (batch, n_numerical_fields, embed_dim)
        """
        # (batch, n_fields, 1) * (n_fields, H) + (n_fields, H) → (batch, n_fields, H)
        logits = x.unsqueeze(-1) * self.proj_w + self.proj_b

        tau = self.log_tau.exp().view(1, -1, 1)          # (1, n_fields, 1)
        weights = F.softmax(logits / tau, dim=-1)         # (batch, n_fields, H)

        # weighted sum over H meta-embeddings
        return torch.einsum("bfh,fhd->bfd", weights, self.meta_emb)

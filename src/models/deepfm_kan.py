from __future__ import annotations

from typing import List

import torch
import torch.nn as nn


class DeepFM(nn.Module):
    """
    DeepFM (Guo et al., IJCAI 2017) with a swappable numerical encoder.

    Architecture:
        Categorical  →  Embedding lookup          ┐
        Numerical    →  numerical_encoder(x)       ├→ all_emb (batch, n_fields, d)
                                                   ┘
        FM first-order:  Σⱼ wⱼᶜᵃᵗ[cⱼ] + Σⱼ wⱼ·xⱼ + b   → scalar
        FM second-order: 0.5*(‖Σe‖² − Σ‖e‖²)             → scalar
        Deep (MLP):      flatten(all_emb) → hidden layers  → scalar
        Output:          σ(first + second + deep)
    """

    def __init__(
        self,
        cat_vocab_sizes: List[int],
        n_numerical_fields: int,
        embed_dim: int,
        hidden_dims: List[int],
        dropout: float,
        numerical_encoder: nn.Module,
    ):
        super().__init__()
        n_cat = len(cat_vocab_sizes)
        n_fields = n_cat + n_numerical_fields

        self.n_cat = n_cat
        self.n_num = n_numerical_fields
        self.embed_dim = embed_dim
        self.numerical_encoder = numerical_encoder

        # --- Categorical embeddings (second-order FM + deep) ---
        # vocab size + 1: index 0 reserved for OOV / padding
        self.cat_embeddings = nn.ModuleList([
            nn.Embedding(vs + 1, embed_dim, padding_idx=0)
            for vs in cat_vocab_sizes
        ])

        # --- FM first-order terms ---
        # Categorical: per-category scalar bias (1-dim embedding)
        self.cat_linear = nn.ModuleList([
            nn.Embedding(vs + 1, 1, padding_idx=0)
            for vs in cat_vocab_sizes
        ])
        # Numerical: per-field weight on raw scalar value + per-field bias
        self.num_linear_w = nn.Parameter(torch.zeros(n_numerical_fields))
        self.num_linear_b = nn.Parameter(torch.zeros(n_numerical_fields))
        self.global_bias = nn.Parameter(torch.zeros(1))

        # --- Deep MLP ---
        mlp_layers: list[nn.Module] = []
        in_dim = n_fields * embed_dim
        for h in hidden_dims:
            mlp_layers += [nn.Linear(in_dim, h), nn.ReLU()]
            if dropout > 0.0:
                mlp_layers.append(nn.Dropout(dropout))
            in_dim = h
        mlp_layers.append(nn.Linear(in_dim, 1, bias=False))
        self.mlp = nn.Sequential(*mlp_layers)

        self._init_weights()

    def _init_weights(self) -> None:
        # Small embedding init prevents FM second-order term from saturating sigmoid.
        # Default N(0,1) with 39 fields → logits ±15; N(0,1e-4) → logits ≈ 0 at init.
        for emb in self.cat_embeddings:
            nn.init.normal_(emb.weight, std=1e-4)
            emb.weight.data[0].zero_()  # keep padding_idx = 0
        for emb in self.cat_linear:
            nn.init.zeros_(emb.weight)

    def forward(self, cat_x: torch.Tensor, num_x: torch.Tensor) -> torch.Tensor:
        """
        cat_x: (batch, n_cat)  — integer category indices
        num_x: (batch, n_num)  — float normalized values
        returns: (batch,)      — CTR probability ∈ (0, 1)
        """
        # ── Embeddings ──────────────────────────────────────────────────────
        cat_emb = torch.stack(
            [emb(cat_x[:, j]) for j, emb in enumerate(self.cat_embeddings)], dim=1
        )  # (batch, n_cat, d)

        num_emb = self.numerical_encoder(num_x)  # (batch, n_num, d)

        all_emb = torch.cat([cat_emb, num_emb], dim=1)  # (batch, n_fields, d)

        # ── FM first-order ───────────────────────────────────────────────────
        cat_lo = torch.stack(
            [emb(cat_x[:, j]).squeeze(-1) for j, emb in enumerate(self.cat_linear)], dim=1
        ).sum(dim=1)  # (batch,)

        num_lo = (num_x * self.num_linear_w + self.num_linear_b).sum(dim=1)  # (batch,)

        first_order = cat_lo + num_lo + self.global_bias  # (batch,)

        # ── FM second-order (pairwise) ────────────────────────────────────────
        sum_emb = all_emb.sum(dim=1)               # (batch, d)
        sum_sq = (sum_emb ** 2).sum(dim=-1)        # (batch,)
        sq_sum = (all_emb ** 2).sum(dim=(1, 2))    # (batch,)
        second_order = 0.5 * (sum_sq - sq_sum)     # (batch,)

        # ── Deep ─────────────────────────────────────────────────────────────
        flat = all_emb.view(all_emb.size(0), -1)   # (batch, n_fields*d)
        deep_out = self.mlp(flat).squeeze(-1)       # (batch,)

        return torch.sigmoid(first_order + second_order + deep_out)

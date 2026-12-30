from __future__ import annotations

from typing import List

import torch
import torch.nn as nn


class DeepFM(nn.Module):
    """
    DeepFM (Guo et al., IJCAI 2017) with swappable numerical encoder and deep component.

    Architecture:
        Categorical  →  Embedding lookup          ┐
        Numerical    →  numerical_encoder(x)       ├→ all_emb (batch, n_fields, d)
                                                   ┘
        FM first-order:  Σⱼ wⱼᶜᵃᵗ[cⱼ] + Σⱼ wⱼ·xⱼ + b   → scalar
        FM second-order: 0.5*(‖Σe‖² − Σ‖e‖²)             → scalar
        Deep:            flatten(all_emb) → hidden layers  → scalar
                         deep_type="mlp" → Linear+ReLU stack
                         deep_type="kan" → KANLinear stack (spline-as-activation)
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
        deep_type: str = "mlp",
        kan_grid_size: int = 5,
        kan_spline_order: int = 3,
    ):
        super().__init__()
        n_cat = len(cat_vocab_sizes)
        n_fields = n_cat + n_numerical_fields

        self.n_cat = n_cat
        self.n_num = n_numerical_fields
        self.embed_dim = embed_dim
        self.deep_type = deep_type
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

        # --- Deep component (MLP or KAN) ---
        in_dim = n_fields * embed_dim
        if deep_type == "mlp":
            layers: list[nn.Module] = []
            for h in hidden_dims:
                layers += [nn.Linear(in_dim, h), nn.ReLU()]
                if dropout > 0.0:
                    layers.append(nn.Dropout(dropout))
                in_dim = h
            layers.append(nn.Linear(in_dim, 1, bias=False))
            self.deep = nn.Sequential(*layers)
        elif deep_type == "kan":
            from efficient_kan import KANLinear
            # LayerNorm before first KAN layer: concatenated embeddings have
            # variance ∝ n_fields*d at init, causing logit explosion without normalisation.
            kan_layers: list[nn.Module] = [nn.LayerNorm(in_dim)]
            for h in hidden_dims:
                kan_layers.append(KANLinear(
                    in_dim, h,
                    grid_size=kan_grid_size,
                    spline_order=kan_spline_order,
                    scale_noise=0.01,
                ))
                in_dim = h
            kan_layers.append(KANLinear(in_dim, 1, grid_size=kan_grid_size,
                                        spline_order=kan_spline_order,
                                        scale_noise=0.01))
            self.deep = nn.Sequential(*kan_layers)
        else:
            raise ValueError(f"deep_type must be 'mlp' or 'kan', got '{deep_type}'")

        self._init_weights()

    def _init_weights(self) -> None:
        # Small embedding init prevents FM second-order term from saturating sigmoid.
        # Default N(0,1) with 39 fields → logits ±15; N(0,1e-4) → logits ≈ 0 at init.
        for emb in self.cat_embeddings:
            nn.init.normal_(emb.weight, std=1e-4)
            emb.weight.data[0].zero_()  # keep padding_idx = 0
        for emb in self.cat_linear:
            nn.init.zeros_(emb.weight)

    def forward(
        self,
        cat_x: torch.Tensor,
        num_x: torch.Tensor,
        return_logits: bool = False,
    ) -> torch.Tensor:
        """
        cat_x: (batch, n_cat)  — integer category indices
        num_x: (batch, n_num)  — float normalized values
        return_logits: if True, return raw logits before sigmoid
        returns: (batch,)      — CTR probability ∈ (0, 1) (or raw logits)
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
        flat = all_emb.view(all_emb.size(0), -1)    # (batch, n_fields*d)
        deep_out = self.deep(flat).squeeze(-1)       # (batch,)

        logits = first_order + second_order + deep_out
        return logits if return_logits else torch.sigmoid(logits)

    def update_deep_grid(self, cat_x: torch.Tensor, num_x: torch.Tensor) -> None:
        """Adapt KAN deep-layer grids to the data distribution. Call once before training."""
        if self.deep_type != "kan":
            return
        with torch.no_grad():
            cat_emb = torch.stack(
                [emb(cat_x[:, j]) for j, emb in enumerate(self.cat_embeddings)], dim=1
            )
            num_emb = self.numerical_encoder(num_x)
            flat = torch.cat([cat_emb, num_emb], dim=1).view(cat_x.size(0), -1)
            x = flat
            for layer in self.deep:
                if hasattr(layer, "update_grid"):
                    layer.update_grid(x)
                x = layer(x)

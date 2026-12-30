"""
TiSASRec with a swappable time encoder.

Architecture follows Li et al. (WSDM 2020):
    item embeddings + position embeddings
    → L × TimeAwareSelfAttention + FFN
    → prediction (inner product with item embeddings)

The time-aware attention modifies standard dot-product attention with
pairwise time embeddings T[b,i,j] = time_encoder(Δt[b,i,j]):

    a_{i,j} = (Q_i·K_j + Q_i·TK_{i,j} + TQ_{i,j}·K_j) / sqrt(d)

where TK and TQ are linear projections of T.

The time_encoder argument can be any module with the interface:
    forward(delta_t: Tensor[...]) -> Tensor[..., embed_dim]
"""
from __future__ import annotations

import math
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class TimeAwareSelfAttention(nn.Module):
    def __init__(self, embed_dim: int, attn_dropout: float):
        super().__init__()
        self.embed_dim = embed_dim
        self.scale = math.sqrt(embed_dim)
        self.W_Q = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_K = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_V = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_O = nn.Linear(embed_dim, embed_dim, bias=False)
        # Project time embeddings into query/key spaces
        self.W_TQ = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_TK = nn.Linear(embed_dim, embed_dim, bias=False)
        self.attn_drop = nn.Dropout(attn_dropout)

        for w in [self.W_Q, self.W_K, self.W_V, self.W_O, self.W_TQ, self.W_TK]:
            nn.init.xavier_uniform_(w.weight)

    def forward(
        self,
        x: torch.Tensor,            # (B, L, d)
        time_emb: torch.Tensor,     # (B, L, L, d)  T[b,i,j] = ψ(Δt[b,i,j])
        causal_mask: torch.Tensor,  # (1, L, L) or (B, L, L) bool, True = masked
        time_bias: Optional[torch.Tensor] = None,  # (B, L, L) optional scalar bias
    ) -> torch.Tensor:
        B, L, d = x.shape

        Q = self.W_Q(x)              # (B, L, d)
        K = self.W_K(x)              # (B, L, d)
        V = self.W_V(x)              # (B, L, d)

        # Content–content: (B, L, L)
        attn = torch.bmm(Q, K.transpose(1, 2))

        if time_emb is not None:
            # Exact algebraic rewrite (20× smaller matmuls, no TQ/TK (B,L,L,d) tensors):
            #   Q_i · (W_TK T_{ij}) = (Q_i @ W_TK) · T_{ij}
            #   (W_TQ T_{ij}) · K_j = T_{ij} · (K_j @ W_TQ)
            Q_t = F.linear(Q, self.W_TK.weight.t())  # (B, L, d)
            K_t = F.linear(K, self.W_TQ.weight.t())  # (B, L, d)
            attn = attn + torch.einsum("bid,bijd->bij", Q_t, time_emb)
            attn = attn + torch.einsum("bjd,bijd->bij", K_t, time_emb)
        attn = attn / self.scale
        if time_bias is not None:
            attn = attn + time_bias

        # Causal masking — mask future positions
        attn = attn.masked_fill(causal_mask, float("-inf"))
        attn = F.softmax(attn, dim=-1)
        # NaN can occur if an entire row is masked (first position with no context)
        attn = torch.nan_to_num(attn, nan=0.0)
        attn = self.attn_drop(attn)

        out = torch.einsum("bij,bjd->bid", attn, V)  # (B, L, d)
        return self.W_O(out)


class TransformerBlock(nn.Module):
    def __init__(self, embed_dim: int, ffn_dim: int, attn_dropout: float, ffn_dropout: float):
        super().__init__()
        self.attn = TimeAwareSelfAttention(embed_dim, attn_dropout)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(ffn_dropout),
            nn.Linear(ffn_dim, embed_dim),
        )
        self.ln1 = nn.LayerNorm(embed_dim)
        self.ln2 = nn.LayerNorm(embed_dim)
        self.drop = nn.Dropout(ffn_dropout)

    def forward(self, x, time_emb, causal_mask, time_bias=None):
        # Pre-norm residual
        x = x + self.drop(self.attn(self.ln1(x), time_emb, causal_mask, time_bias=time_bias))
        x = x + self.drop(self.ffn(self.ln2(x)))
        return x


class TiSASRec(nn.Module):
    """
    Time-Interval-Aware Self-Attention for Sequential Recommendation.

    Args:
        n_items:      vocabulary size (0 = padding, 1..n_items = valid items)
        max_seq_len:  maximum sequence length L
        embed_dim:    embedding dimensionality d
        n_layers:     number of transformer blocks
        ffn_dim:      feed-forward inner dimension
        attn_dropout: dropout on attention weights
        ffn_dropout:  dropout on residual connections
        time_encoder: module with forward(delta_t: Tensor[...]) -> Tensor[..., embed_dim]
    """

    def __init__(
        self,
        n_items: int,
        max_seq_len: int,
        embed_dim: int,
        n_layers: int = 2,
        ffn_dim: int = 256,
        attn_dropout: float = 0.2,
        ffn_dropout: float = 0.2,
        time_encoder: nn.Module = None,
    ):
        super().__init__()
        self.n_items = n_items
        self.max_seq_len = max_seq_len
        self.embed_dim = embed_dim
        self.time_encoder = time_encoder

        # Index 0 = padding
        self.item_emb = nn.Embedding(n_items + 1, embed_dim, padding_idx=0)
        self.pos_emb = nn.Embedding(max_seq_len, embed_dim)
        self.emb_dropout = nn.Dropout(ffn_dropout)
        self.ln = nn.LayerNorm(embed_dim)

        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, ffn_dim, attn_dropout, ffn_dropout)
            for _ in range(n_layers)
        ])

        nn.init.normal_(self.item_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)

    def _causal_mask(self, L: int, device) -> torch.Tensor:
        """Upper-triangular mask: position i cannot attend to j > i."""
        mask = torch.triu(torch.ones(L, L, dtype=torch.bool, device=device), diagonal=1)
        return mask.unsqueeze(0)  # (1, L, L)

    def forward(
        self,
        item_seq: torch.Tensor,    # (B, L)
        delta_t: torch.Tensor,     # (B, L, L)  log-normalized pairwise Δt
        pad_mask: Optional[torch.Tensor] = None,  # (B, L) True = padding
    ) -> torch.Tensor:
        """
        Returns sequence representations (B, L, d).
        The representation at position L-1 is used for next-item prediction.
        """
        B, L = item_seq.shape
        device = item_seq.device

        pos_ids = torch.arange(L, device=device).unsqueeze(0).expand(B, -1)  # (B, L)
        x = self.emb_dropout(self.item_emb(item_seq) + self.pos_emb(pos_ids))  # (B, L, d)

        # Compute pairwise time embeddings: (B, L, L, d)
        time_emb = self.time_encoder(delta_t)  # (B, L, L, d)
        time_bias = (
            self.time_encoder.forward_bias(delta_t)
            if hasattr(self.time_encoder, "forward_bias")
            else None
        )

        causal = self._causal_mask(L, device)   # (1, L, L)
        if pad_mask is not None:
            # Also mask padding positions
            pad_col = pad_mask.unsqueeze(1).expand(-1, L, -1)  # (B, L, L)
            causal = causal | pad_col

        for block in self.blocks:
            x = block(x, time_emb, causal, time_bias=time_bias)

        return self.ln(x)  # (B, L, d)

    def predict(
        self,
        item_seq: torch.Tensor,    # (B, L)
        delta_t: torch.Tensor,     # (B, L, L)
        candidate_items: torch.Tensor,  # (B, n_candidates) or (n_items,)
        pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Returns scores for candidate_items.  Higher = more likely next item.
        Uses the last non-padding position as the query.
        """
        h = self.forward(item_seq, delta_t, pad_mask)  # (B, L, d)
        h_last = h[:, -1, :]                            # (B, d)  — last position

        cand_emb = self.item_emb(candidate_items)       # (B, n_cand, d) or (n_items, d)
        if cand_emb.dim() == 2:
            # Shared candidate list across batch
            scores = torch.einsum("bd,nd->bn", h_last, cand_emb)
        else:
            scores = torch.einsum("bd,bnd->bn", h_last, cand_emb)
        return scores

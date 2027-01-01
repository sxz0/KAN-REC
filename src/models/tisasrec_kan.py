"""
TiSASRec with a swappable time encoder, supporting:
  - Single-head and multi-head causal time-aware self-attention (`n_heads >= 1`)
  - Exact associative content–time projection rewrite O(BLd² + BL²d)
  - Causal lower-triangular time-encoder evaluation (skips masked j > i entries, ~47.5% less spline compute)
  - Shared, per-head, or per-layer-and-head scalar temporal attention biases b^{(l,h)}(Δt)
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class TimeAwareSelfAttention(nn.Module):
    def __init__(self, embed_dim: int, attn_dropout: float, n_heads: int = 1):
        super().__init__()
        if embed_dim % n_heads != 0:
            raise ValueError(f"embed_dim ({embed_dim}) must be divisible by n_heads ({n_heads})")
        self.embed_dim = embed_dim
        self.n_heads = n_heads
        self.head_dim = embed_dim // n_heads
        self.scale = math.sqrt(self.head_dim)

        self.W_Q = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_K = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_V = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_O = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_TQ = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_TK = nn.Linear(embed_dim, embed_dim, bias=False)
        self.attn_drop = nn.Dropout(attn_dropout)

        for w in [self.W_Q, self.W_K, self.W_V, self.W_O, self.W_TQ, self.W_TK]:
            nn.init.xavier_uniform_(w.weight)

    def forward(
        self,
        x: torch.Tensor,                            # (B, L, d)
        time_emb: Optional[torch.Tensor],           # (B, L, L, d) or None
        causal_mask: torch.Tensor,                  # (1, L, L) or (B, L, L) bool, True = masked
        time_bias: Optional[torch.Tensor] = None,   # (B, L, L) or (B, H, L, L)
    ) -> torch.Tensor:
        B, L, d = x.shape

        Q = self.W_Q(x)
        K = self.W_K(x)
        V = self.W_V(x)

        if self.n_heads == 1:
            attn = torch.bmm(Q, K.transpose(1, 2))
            if time_emb is not None:
                Q_t = F.linear(Q, self.W_TK.weight.t())
                K_t = F.linear(K, self.W_TQ.weight.t())
                attn = attn + torch.einsum("bid,bijd->bij", Q_t, time_emb)
                attn = attn + torch.einsum("bjd,bijd->bij", K_t, time_emb)
            attn = attn / self.scale
            if time_bias is not None:
                if time_bias.dim() == 4:
                    time_bias = time_bias.squeeze(1)
                attn = attn + time_bias

            attn = attn.masked_fill(causal_mask, float("-inf"))
            attn = F.softmax(attn, dim=-1)
            attn = torch.nan_to_num(attn, nan=0.0)
            attn = self.attn_drop(attn)

            out = torch.bmm(attn, V)
            return self.W_O(out)

        # Multi-head path (H > 1)
        H, dh = self.n_heads, self.head_dim
        Qh = Q.view(B, L, H, dh).transpose(1, 2)  # (B, H, L, dh)
        Kh = K.view(B, L, H, dh).transpose(1, 2)  # (B, H, L, dh)
        Vh = V.view(B, L, H, dh).transpose(1, 2)  # (B, H, L, dh)

        attn = torch.matmul(Qh, Kh.transpose(-2, -1))  # (B, H, L, L)
        if time_emb is not None:
            Th = time_emb.view(B, L, L, H, dh)
            Q_t = F.linear(Q, self.W_TK.weight.t()).view(B, L, H, dh)
            K_t = F.linear(K, self.W_TQ.weight.t()).view(B, L, H, dh)
            attn = attn + torch.einsum("bihd,bijhd->bhij", Q_t, Th)
            attn = attn + torch.einsum("bjhd,bijhd->bhij", K_t, Th)
        attn = attn / self.scale
        if time_bias is not None:
            if time_bias.dim() == 3:
                attn = attn + time_bias.unsqueeze(1)
            else:
                attn = attn + time_bias

        attn = attn.masked_fill(causal_mask.unsqueeze(1), float("-inf"))
        attn = F.softmax(attn, dim=-1)
        attn = torch.nan_to_num(attn, nan=0.0)
        attn = self.attn_drop(attn)

        out = torch.matmul(attn, Vh)  # (B, H, L, dh)
        out = out.transpose(1, 2).contiguous().view(B, L, d)
        return self.W_O(out)


class TransformerBlock(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        ffn_dim: int,
        attn_dropout: float,
        ffn_dropout: float,
        n_heads: int = 1,
    ):
        super().__init__()
        self.attn = TimeAwareSelfAttention(embed_dim, attn_dropout, n_heads=n_heads)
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
        x = x + self.drop(self.attn(self.ln1(x), time_emb, causal_mask, time_bias=time_bias))
        x = x + self.drop(self.ffn(self.ln2(x)))
        return x


class TiSASRec(nn.Module):
    """
    Time-Interval-Aware Self-Attention for Sequential Recommendation.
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
        n_heads: int = 1,
    ):
        super().__init__()
        self.n_items = n_items
        self.max_seq_len = max_seq_len
        self.embed_dim = embed_dim
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.time_encoder = time_encoder

        self.item_emb = nn.Embedding(n_items + 1, embed_dim, padding_idx=0)
        self.pos_emb = nn.Embedding(max_seq_len, embed_dim)
        self.emb_dropout = nn.Dropout(ffn_dropout)
        self.ln = nn.LayerNorm(embed_dim)

        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, ffn_dim, attn_dropout, ffn_dropout, n_heads=n_heads)
            for _ in range(n_layers)
        ])

        # Precompute lower-triangular causal indices for max_seq_len to avoid per-step allocation
        rows, cols = torch.tril_indices(max_seq_len, max_seq_len)
        self.register_buffer("_tril_rows", rows, persistent=False)
        self.register_buffer("_tril_cols", cols, persistent=False)
        causal = torch.triu(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool), diagonal=1)
        self.register_buffer("_causal_base", causal.unsqueeze(0), persistent=False)

        nn.init.normal_(self.item_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)

    def _causal_mask(self, L: int, device) -> torch.Tensor:
        if L == self.max_seq_len and self._causal_base.device == device:
            return self._causal_base
        mask = torch.triu(torch.ones(L, L, dtype=torch.bool, device=device), diagonal=1)
        return mask.unsqueeze(0)

    def _tril_coords(self, L: int, device) -> tuple[torch.Tensor, torch.Tensor]:
        if L == self.max_seq_len and self._tril_rows.device == device:
            return self._tril_rows, self._tril_cols
        rows, cols = torch.tril_indices(L, L, device=device)
        return rows, cols

    def forward(
        self,
        item_seq: torch.Tensor,                   # (B, L)
        delta_t: torch.Tensor,                    # (B, L, L)
        pad_mask: Optional[torch.Tensor] = None,  # (B, L) True = padding
    ) -> torch.Tensor:
        B, L = item_seq.shape
        device = item_seq.device

        pos_ids = torch.arange(L, device=device).unsqueeze(0).expand(B, -1)
        x = self.emb_dropout(self.item_emb(item_seq) + self.pos_emb(pos_ids))

        # Evaluate time encoder strictly on causal lower-triangular pairs (j <= i),
        # saving 47.5% of B-spline / embedding evaluations (at L=20: 210 vs 400 pairs)
        # with bit-identical pre-mask causal attention logits.
        rows, cols = self._tril_coords(L, device)
        dt_tril = delta_t[:, rows, cols]  # (B, M)

        t_tril = self.time_encoder(dt_tril)
        if t_tril is None:
            time_emb = None
        else:
            time_emb = t_tril.new_zeros(B, L, L, self.embed_dim)
            time_emb[:, rows, cols] = t_tril

        if hasattr(self.time_encoder, "forward_bias"):
            b_tril = self.time_encoder.forward_bias(dt_tril)
            if b_tril is None:
                time_bias = None
            else:
                prefix = b_tril.shape[:-1]
                time_bias = b_tril.new_zeros(*prefix, L, L)
                time_bias[..., rows, cols] = b_tril
        else:
            time_bias = None

        causal = self._causal_mask(L, device)
        if pad_mask is not None:
            pad_col = pad_mask.unsqueeze(1).expand(-1, L, -1)
            causal = causal | pad_col

        for layer_idx, block in enumerate(self.blocks):
            if time_bias is None:
                layer_bias = None
            elif time_bias.dim() == 5:
                # (B, n_layers, H, L, L)
                layer_bias = time_bias[:, layer_idx]
                if self.n_heads == 1:
                    layer_bias = layer_bias.squeeze(1)
            elif time_bias.dim() == 4 and getattr(self.time_encoder, "per_layer_bias", False):
                # (B, n_layers, L, L)
                layer_bias = time_bias[:, layer_idx]
            else:
                # (B, L, L) or (B, H, L, L) shared across layers
                layer_bias = time_bias
            x = block(x, time_emb, causal, time_bias=layer_bias)

        return self.ln(x)

    def predict(
        self,
        item_seq: torch.Tensor,
        delta_t: torch.Tensor,
        candidate_items: torch.Tensor,
        pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = self.forward(item_seq, delta_t, pad_mask)
        h_last = h[:, -1, :]

        cand_emb = self.item_emb(candidate_items)
        if cand_emb.dim() == 2:
            scores = torch.matmul(h_last, cand_emb.t())
        else:
            scores = torch.einsum("bd,bnd->bn", h_last, cand_emb)
        return scores

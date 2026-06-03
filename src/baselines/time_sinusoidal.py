import math

import torch
import torch.nn as nn


class SinusoidalTimeEncoder(nn.Module):
    """
    Fixed sinusoidal time encoding — no learned parameters.

    Encodes a continuous time interval Δt using sin/cos at logarithmically
    spaced frequencies, matching the Transformer position encoding formula
    (Vaswani et al., 2017) applied over time rather than position.

    T_k(Δt) = sin(Δt / 10000^(2k/d))   k even
            = cos(Δt / 10000^(2k/d))   k odd
    """

    def __init__(self, embed_dim: int, max_period: float = 1e4):
        super().__init__()
        self.embed_dim = embed_dim
        half = embed_dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(half, dtype=torch.float32) / half
        )
        self.register_buffer("freqs", freqs)  # (half,)

    def forward(self, delta_t: torch.Tensor) -> torch.Tensor:
        """
        delta_t: any shape (...)
        returns:  (..., embed_dim)
        """
        args = delta_t.unsqueeze(-1) * self.freqs          # (..., half)
        enc = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)  # (..., 2*half)
        if self.embed_dim % 2 == 1:
            pad = torch.zeros(*delta_t.shape, 1, device=delta_t.device)
            enc = torch.cat([enc, pad], dim=-1)
        return enc

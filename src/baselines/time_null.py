import torch
import torch.nn as nn


class NullTimeEncoder(nn.Module):
    """
    Zero time encoder — disables all temporal bias in attention.
    Makes TiSASRec degrade to plain SASRec (positional-only self-attention).
    """

    def __init__(self, embed_dim: int):
        super().__init__()
        self.embed_dim = embed_dim

    def forward(self, delta_t: torch.Tensor) -> torch.Tensor:
        return torch.zeros(*delta_t.shape, self.embed_dim, device=delta_t.device)

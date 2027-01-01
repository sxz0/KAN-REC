import torch
import torch.nn as nn


class NullTimeEncoder(nn.Module):
    """
    Null time encoder — disables all temporal terms in attention by returning None.
    Makes TiSASRec reduce cleanly to plain SASRec (positional-only self-attention)
    without allocating zero tensors or executing redundant pairwise contractions.
    """

    def __init__(self, embed_dim: int):
        super().__init__()
        self.embed_dim = embed_dim

    def forward(self, delta_t: torch.Tensor) -> None:
        return None

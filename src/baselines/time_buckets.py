import torch
import torch.nn as nn


class BucketTimeEncoder(nn.Module):
    """
    TiSASRec-style discretized time encoding (Li et al., WSDM 2020).

    Quantizes a continuous Δt value into one of K uniformly spaced buckets
    over [0, max_time], then performs a learned embedding lookup.
    This is the direct discretization baseline for the KAN time encoder.
    """

    def __init__(
        self,
        embed_dim: int,
        n_buckets: int = 256,
        max_time: float = 10.0,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.n_buckets = n_buckets
        self.max_time = max_time
        self.embedding = nn.Embedding(n_buckets, embed_dim)
        nn.init.normal_(self.embedding.weight, std=0.01)

    def _quantize(self, delta_t: torch.Tensor) -> torch.Tensor:
        bucket_ids = (delta_t / self.max_time * self.n_buckets).long()
        return bucket_ids.clamp(0, self.n_buckets - 1)

    def forward(self, delta_t: torch.Tensor) -> torch.Tensor:
        """
        delta_t: any shape (...)
        returns:  (..., embed_dim)
        """
        return self.embedding(self._quantize(delta_t))

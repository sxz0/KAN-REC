import torch.nn as nn

from .kan_numerical import KANNumericalEncoder
from .raw_norm import RawNormEncoder


def build_encoder(
    name: str,
    n_numerical_fields: int,
    embed_dim: int,
    **kwargs,
) -> nn.Module:
    """Factory for numerical encoders. name ∈ {'kan', 'autodis', 'raw'}."""
    if name == "kan":
        return KANNumericalEncoder(n_numerical_fields, embed_dim, **kwargs)
    elif name == "autodis":
        from ..baselines.autodis import AutoDisEncoder
        return AutoDisEncoder(n_numerical_fields, embed_dim, **kwargs)
    elif name == "raw":
        return RawNormEncoder(n_numerical_fields, embed_dim)
    else:
        raise ValueError(f"Unknown encoder '{name}'. Choose from: kan, autodis, raw")

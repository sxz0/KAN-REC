"""
Ultra-lean scalar temporal attention bias encoders (no (B, L, L, d) tensor).

All encoders return `None` from `forward(delta_t)` so TiSASRec skips pairwise
content–time projections completely, and expose `forward_bias(delta_t)` returning
pre-mask attention logit biases:
  - shared scalar:        (*delta_t.shape)
  - multi-head shared:    (B, H, *delta_t.shape[1:])
  - per-layer (& head):   (B, n_layers, H, *delta_t.shape[1:])

Included encoders:
  - ALiBiTimeEncoder:           fixed negative linear slope(s) (0 params; geometric slopes for H>1)
  - LearnableLinearBiasEncoder: trainable slope(s) w_{l,h} * (Δt - log 2) (1 param per layer/head)
  - KANBiasOnlyEncoder:         identifiable 1D KAN B-spline(s) b_{l,h}(Δt) (10 params per layer/head)
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from efficient_kan import KANLinear


def _format_bias_output(
    raw_out: torch.Tensor,
    spatial_shape: torch.Size,
    n_layers: int,
    n_heads: int,
    per_layer: bool,
) -> torch.Tensor:
    """
    Reshape flat (..., out_dim) bias output to:
      - (*spatial_shape)                       when not per_layer and n_heads == 1
      - (B, n_heads, *spatial_shape[1:])       when not per_layer and n_heads > 1
      - (B, n_layers, n_heads, *spatial_shape[1:]) when per_layer is True
    """
    if not per_layer and n_heads == 1:
        return raw_out.view(*spatial_shape)

    if len(spatial_shape) == 1:
        # 1D grid evaluation helper
        if per_layer:
            return raw_out.view(spatial_shape[0], n_layers, n_heads)
        return raw_out.view(spatial_shape[0], n_heads)

    B = spatial_shape[0]
    rest = spatial_shape[1:]
    n_rest = len(rest)
    if per_layer:
        viewed = raw_out.view(B, *rest, n_layers, n_heads)
        perm = [0, n_rest + 1, n_rest + 2] + list(range(1, n_rest + 1))
        return viewed.permute(*perm).contiguous()
    else:
        viewed = raw_out.view(B, *rest, n_heads)
        perm = [0, n_rest + 1] + list(range(1, n_rest + 1))
        return viewed.permute(*perm).contiguous()


class ALiBiTimeEncoder(nn.Module):
    """
    Fixed negative linear temporal bias (ALiBi-style, 0 learnable params).
    For n_heads == 1, uses fixed `-slope * Δt`.
    For n_heads > 1, uses Press et al. (ICLR 2022) geometric slopes m_h = 2^{-8h/H}.
    """

    def __init__(self, embed_dim: int, slope: float = 0.25, n_heads: int = 1):
        super().__init__()
        self.embed_dim = embed_dim
        self.slope = float(slope)
        self.n_heads = int(n_heads)
        self.per_layer_bias = False
        if self.n_heads > 1:
            exponents = torch.arange(1, self.n_heads + 1, dtype=torch.float32) * (8.0 / self.n_heads)
            slopes = torch.pow(2.0, -exponents)  # (H,)
            self.register_buffer("head_slopes", slopes)
        else:
            self.head_slopes = None

    def forward(self, delta_t: torch.Tensor) -> None:
        return None

    def forward_bias(self, delta_t: torch.Tensor) -> torch.Tensor:
        if self.n_heads == 1:
            return -self.slope * delta_t
        # delta_t: (B, *rest) -> (B, H, *rest)
        view_shape = [1, self.n_heads] + [1] * (delta_t.dim() - 1)
        return -self.head_slopes.view(*view_shape) * delta_t.unsqueeze(1)


class LearnableLinearBiasEncoder(nn.Module):
    """
    Trainable continuous-time linear log-gap attention bias:
        b^{(l,h)}(Δt) = w_{l,h} * (Δt - log 2)

    Tests whether non-linear B-spline curvature adds value over a learned scalar
    power-law decay/retention slope (1 parameter per layer/head).
    """

    def __init__(
        self,
        embed_dim: int,
        n_layers: int = 1,
        n_heads: int = 1,
        per_layer: bool = True,
        init_slope: float = 0.0,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.n_layers = int(n_layers) if per_layer else 1
        self.n_heads = int(n_heads)
        self.per_layer_bias = bool(per_layer)
        self.t_ref = math.log(2.0)
        out_dim = self.n_layers * self.n_heads
        self.slopes = nn.Parameter(torch.full((out_dim,), float(init_slope)))

    def forward(self, delta_t: torch.Tensor) -> None:
        return None

    def forward_bias(self, delta_t: torch.Tensor) -> torch.Tensor:
        centered = (delta_t - self.t_ref).reshape(-1, 1)  # (N, 1)
        raw_out = centered * self.slopes.unsqueeze(0)     # (N, out_dim)
        return _format_bias_output(
            raw_out, delta_t.shape, self.n_layers, self.n_heads, self.per_layer_bias
        )

    @torch.no_grad()
    def get_bias_curve(
        self,
        n_points: int = 200,
        t_min: float = math.log(2.0),
        t_max: float = 10.0,
    ) -> tuple:
        device = self.slopes.device
        t_vals = torch.linspace(t_min, t_max, n_points, device=device)
        raw = (t_vals - self.t_ref).unsqueeze(1) * self.slopes.unsqueeze(0)
        if raw.size(1) == 1:
            b_vals = raw.squeeze(1)
        else:
            b_vals = raw.view(n_points, self.n_layers, self.n_heads)
        return t_vals.cpu().numpy(), b_vals.detach().cpu().numpy()


class KANBiasOnlyEncoder(nn.Module):
    """
    Identifiable 1D KAN B-spline scalar temporal bias b^{(l,h)}(Δt).

    - Default (per_layer=False, n_heads=1): single shared curve (10 params at G=5, k=3).
    - Per-layer / multi-head (per_layer=True): independent curve per (layer, head)
      via a single vectorised KANLinear(1, n_layers * n_heads) sharing one B-spline
      basis evaluation (20 params for 2 layers × 1 head; 80 params for 2 layers × 4 heads).
    Because ψ(Δt) ≡ 0, every zero-anchored curve b^{(l,h)}(Δt) - b^{(l,h)}(t_min)
    is 100% uniquely identifiable in the pre-softmax attention logit.
    """

    def __init__(
        self,
        embed_dim: int,
        grid_size: int = 5,
        spline_order: int = 3,
        scale_noise: float = 0.01,
        grid_eps: float = 0.05,
        grid_range: tuple = (0.0, 10.0),
        n_layers: int = 1,
        n_heads: int = 1,
        per_layer: bool = False,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.grid_range = grid_range
        self.use_bias = True
        self.n_layers = int(n_layers) if per_layer else 1
        self.n_heads = int(n_heads)
        self.per_layer_bias = bool(per_layer)
        self.out_dim = self.n_layers * self.n_heads
        self.bias_spline = KANLinear(
            1,
            self.out_dim,
            grid_size=grid_size,
            spline_order=spline_order,
            scale_noise=scale_noise,
            grid_eps=grid_eps,
            grid_range=list(grid_range),
        )

    def forward(self, delta_t: torch.Tensor) -> None:
        return None

    def forward_bias(self, delta_t: torch.Tensor) -> torch.Tensor:
        raw_out = self.bias_spline(delta_t.reshape(-1, 1))  # (N, out_dim)
        return _format_bias_output(
            raw_out, delta_t.shape, self.n_layers, self.n_heads, self.per_layer_bias
        )

    def update_grid(self, delta_t: torch.Tensor, grid_eps: float | None = None) -> None:
        flat = delta_t.detach().reshape(-1, 1).cpu()
        orig_device = next(self.bias_spline.parameters()).device
        target_eps = self.bias_spline.grid_eps if grid_eps is None else grid_eps
        if target_eps < 0.05 and flat.numel() > 1:
            sorted_x = torch.sort(flat, dim=0)[0]
            q_idx = torch.linspace(
                0, flat.numel() - 1, self.bias_spline.grid_size + 1,
                dtype=torch.int64,
            )
            q_knots = sorted_x[q_idx].squeeze(1)
            if (q_knots[1:] - q_knots[:-1]).min().item() < 1e-4:
                target_eps = 0.05

        # Execute one-shot least-squares knot projection on CPU so PyTorch uses
        # LAPACK's SVD driver (`gelsd`) rather than CUDA cuSOLVER's QR driver (`gels`),
        # which silently emits NaNs when high-G grids have rank-deficient basis columns.
        prev_eps = self.bias_spline.grid_eps
        self.bias_spline.grid_eps = target_eps
        self.bias_spline.cpu()
        try:
            self.bias_spline.update_grid(flat)
        finally:
            self.bias_spline.grid_eps = prev_eps
            self.bias_spline.to(orig_device)

    def _active_grid_points(self, n_points: int) -> torch.Tensor:
        device = next(self.bias_spline.parameters()).device
        order = self.bias_spline.spline_order
        t_min = max(math.log(2.0), float(self.bias_spline.grid[0, order].item()))
        t_max = float(self.bias_spline.grid[0, -(order + 1)].item())
        if t_max <= t_min:
            t_min, t_max = math.log(2.0), self.grid_range[1]
        return torch.linspace(t_min, t_max, n_points, device=device)

    def smoothness_loss(self, n_points: int = 64) -> torch.Tensor:
        t_vals = self._active_grid_points(n_points).unsqueeze(1)
        y_vals = self.bias_spline(t_vals)  # (n_points, out_dim)
        d2 = y_vals[2:] - 2.0 * y_vals[1:-1] + y_vals[:-2]
        return (d2 * d2).mean()

    def monotonicity_loss(self, n_points: int = 64) -> torch.Tensor:
        t_vals = self._active_grid_points(n_points).unsqueeze(1)
        y_vals = self.bias_spline(t_vals)
        diffs = y_vals[1:] - y_vals[:-1]
        return F.relu(diffs).mean()

    @torch.no_grad()
    def get_bias_curve(
        self,
        n_points: int = 200,
        t_min: float | None = None,
        t_max: float | None = None,
    ) -> tuple:
        device = next(self.bias_spline.parameters()).device
        if t_min is None or t_max is None:
            order = self.bias_spline.spline_order
            t_min = float(self.bias_spline.grid[0, order].item()) if t_min is None else t_min
            t_max = float(self.bias_spline.grid[0, -(order + 1)].item()) if t_max is None else t_max
        t_vals = torch.linspace(t_min, t_max, n_points, device=device)
        b_raw = self.bias_spline(t_vals.unsqueeze(1))  # (n_points, out_dim)
        if self.out_dim == 1 and not self.per_layer_bias:
            b_vals = b_raw.squeeze(-1)
        else:
            b_vals = b_raw.view(n_points, self.n_layers, self.n_heads)
        return t_vals.cpu().numpy(), b_vals.detach().cpu().numpy()

"""
Smoke tests for KAN-REC Phase 2 & Track B:
  time encoders + identifiable per-layer/multi-head biases + TiSASRec + data pipelines.

Run with:
    .venv/bin/python -m pytest tests/test_smoke_phase2.py -v
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.baselines.time_bias import (
    ALiBiTimeEncoder,
    KANBiasOnlyEncoder,
    LearnableLinearBiasEncoder,
)
from src.baselines.time_buckets import BucketTimeEncoder
from src.baselines.time_null import NullTimeEncoder
from src.baselines.time_sinusoidal import SinusoidalTimeEncoder
from src.data.brightkite import get_brightkite_loaders
from src.data.ml1m import get_ml1m_loaders
from src.encoders.kan_time import KANTimeEncoder
from src.models.tisasrec_kan import TiSASRec

BATCH = 32
L = 15       # sequence length
EMBED = 32
N_ITEMS = 100


# ── Time encoder unit tests ───────────────────────────────────────────────────

class TestKANTimeEncoder:
    def test_scalar_input(self):
        enc = KANTimeEncoder(EMBED)
        x = torch.rand(BATCH)
        out = enc(x)
        assert out.shape == (BATCH, EMBED)

    def test_2d_input(self):
        enc = KANTimeEncoder(EMBED)
        x = torch.rand(BATCH, L)
        out = enc(x)
        assert out.shape == (BATCH, L, EMBED)

    def test_pairwise_3d_input(self):
        enc = KANTimeEncoder(EMBED)
        x = torch.rand(BATCH, L, L)
        out = enc(x)
        assert out.shape == (BATCH, L, L, EMBED)

    def test_gradients_flow(self):
        enc = KANTimeEncoder(EMBED)
        x = torch.rand(BATCH, L, L, requires_grad=False)
        out = enc(x).sum()
        out.backward()
        grads = [p.grad for p in enc.parameters() if p.grad is not None]
        assert len(grads) > 0

    def test_update_grid_duplicate_knot_guard(self):
        enc = KANTimeEncoder(EMBED, grid_eps=0.0, use_bias=True)
        # Tied timestamps (e.g. bursty Δt=0 -> log(2)) must not trigger 0/0 NaNs
        x = torch.full((BATCH, L, L), 0.693147)
        x[:, -1, 0] = 5.0
        enc.update_grid(x)
        out = enc(x)
        bias = enc.forward_bias(x)
        assert not torch.isnan(out).any()
        assert not torch.isnan(bias).any()

    def test_decay_curve_shape(self):
        enc = KANTimeEncoder(EMBED)
        t_vals, y_vals = enc.get_decay_curve(n_points=50)
        assert t_vals.shape == (50,)
        assert y_vals.shape == (50, EMBED)


class TestNullAndBiasEncoders:
    def test_null_returns_none(self):
        enc = NullTimeEncoder(EMBED)
        x = torch.rand(BATCH, L, L)
        assert enc(x) is None

    def test_alibi_single_and_multihead(self):
        enc1 = ALiBiTimeEncoder(EMBED, slope=0.25, n_heads=1)
        x = torch.rand(BATCH, L, L)
        assert enc1(x) is None
        assert enc1.forward_bias(x).shape == (BATCH, L, L)

        enc4 = ALiBiTimeEncoder(EMBED, n_heads=4)
        b4 = enc4.forward_bias(x)
        assert b4.shape == (BATCH, 4, L, L)

    def test_learnable_linear_bias_per_layer_multihead(self):
        enc = LearnableLinearBiasEncoder(EMBED, n_layers=2, n_heads=4, per_layer=True)
        assert sum(p.numel() for p in enc.parameters()) == 8
        x = torch.rand(BATCH, L, L) + 0.7
        b = enc.forward_bias(x)
        assert b.shape == (BATCH, 2, 4, L, L)
        b.sum().backward()
        assert enc.slopes.grad is not None

    def test_kan_bias_only_per_layer_multihead(self):
        enc = KANBiasOnlyEncoder(EMBED, grid_size=5, spline_order=3, n_layers=2, n_heads=4, per_layer=True)
        assert sum(p.numel() for p in enc.parameters()) == 80
        x = torch.rand(BATCH, L, L) * 8.0 + 0.7
        enc.update_grid(x, grid_eps=0.0)
        b = enc.forward_bias(x)
        assert b.shape == (BATCH, 2, 4, L, L)
        loss = b.sum() + enc.smoothness_loss()
        loss.backward()
        grads = [p.grad for p in enc.parameters() if p.grad is not None]
        assert len(grads) > 0
        t_vals, curves = enc.get_bias_curve(n_points=40)
        assert t_vals.shape == (40,)
        assert curves.shape == (40, 2, 4)


class TestSinusoidalTimeEncoder:
    def test_scalar_input(self):
        enc = SinusoidalTimeEncoder(EMBED)
        x = torch.rand(BATCH)
        out = enc(x)
        assert out.shape == (BATCH, EMBED)

    def test_pairwise_3d_input(self):
        enc = SinusoidalTimeEncoder(EMBED)
        x = torch.rand(BATCH, L, L)
        out = enc(x)
        assert out.shape == (BATCH, L, L, EMBED)

    def test_no_parameters(self):
        enc = SinusoidalTimeEncoder(EMBED)
        assert sum(p.numel() for p in enc.parameters()) == 0

    def test_odd_embed_dim(self):
        enc = SinusoidalTimeEncoder(embed_dim=33)
        x = torch.rand(4)
        assert enc(x).shape == (4, 33)


class TestBucketTimeEncoder:
    def test_pairwise_3d_input(self):
        enc = BucketTimeEncoder(EMBED, n_buckets=64)
        x = torch.rand(BATCH, L, L) * 10
        out = enc(x)
        assert out.shape == (BATCH, L, L, EMBED)

    def test_iso_param_h10(self):
        enc = BucketTimeEncoder(64, n_buckets=10)
        assert sum(p.numel() for p in enc.parameters()) == 640

    def test_clamps_out_of_range(self):
        enc = BucketTimeEncoder(EMBED, n_buckets=8, max_time=5.0)
        x = torch.tensor([0.0, 5.0, 100.0])
        out = enc(x)
        assert out.shape == (3, EMBED)


# ── TiSASRec model tests ──────────────────────────────────────────────────────

@pytest.fixture(params=["kan", "kan_bias_layer", "linear_bias_mh4", "alibi_mh4", "none", "sinusoidal", "bucket"])
def model_variant(request):
    name = request.param
    n_heads = 4 if name.endswith("mh4") else 1
    if name == "kan":
        enc = KANTimeEncoder(EMBED, use_bias=True, n_layers=2, per_layer_bias=True)
    elif name == "kan_bias_layer":
        enc = KANBiasOnlyEncoder(EMBED, n_layers=2, n_heads=1, per_layer=True)
    elif name == "linear_bias_mh4":
        enc = LearnableLinearBiasEncoder(EMBED, n_layers=2, n_heads=4, per_layer=True)
    elif name == "alibi_mh4":
        enc = ALiBiTimeEncoder(EMBED, n_heads=4)
    elif name == "none":
        enc = NullTimeEncoder(EMBED)
    elif name == "sinusoidal":
        enc = SinusoidalTimeEncoder(EMBED)
    else:
        enc = BucketTimeEncoder(EMBED)

    return TiSASRec(
        n_items=N_ITEMS,
        max_seq_len=L,
        embed_dim=EMBED,
        n_layers=2,
        ffn_dim=64,
        attn_dropout=0.0,
        ffn_dropout=0.0,
        time_encoder=enc,
        n_heads=n_heads,
    )


class TestTiSASRec:
    def test_forward_shape(self, model_variant):
        item_seq = torch.randint(0, N_ITEMS + 1, (BATCH, L))
        delta_t = torch.rand(BATCH, L, L) * 10
        out = model_variant(item_seq, delta_t, pad_mask=(item_seq == 0))
        assert out.shape == (BATCH, L, EMBED)

    def test_predict_shape(self, model_variant):
        item_seq = torch.randint(0, N_ITEMS + 1, (BATCH, L))
        delta_t = torch.rand(BATCH, L, L) * 10
        candidates = torch.arange(1, N_ITEMS + 1)
        scores = model_variant.predict(item_seq, delta_t, candidates, pad_mask=(item_seq == 0))
        assert scores.shape == (BATCH, N_ITEMS)

    def test_backward(self, model_variant):
        item_seq = torch.randint(1, N_ITEMS + 1, (BATCH, L))
        delta_t = torch.rand(BATCH, L, L) * 10
        labels = torch.randint(0, N_ITEMS, (BATCH,))
        candidates = torch.arange(1, N_ITEMS + 1)

        scores = model_variant.predict(item_seq, delta_t, candidates)
        loss = torch.nn.CrossEntropyLoss()(scores, labels)
        loss.backward()

        grads = [p.grad for p in model_variant.parameters() if p.grad is not None]
        assert len(grads) > 0

    def test_causal_upper_triangle_invariance(self):
        """Modifying masked j > i entries in delta_t must have zero effect on outputs."""
        torch.manual_seed(0)
        enc = KANTimeEncoder(EMBED, use_bias=True, n_layers=2, per_layer_bias=True)
        model = TiSASRec(
            n_items=N_ITEMS, max_seq_len=L, embed_dim=EMBED, n_layers=2, ffn_dim=64,
            attn_dropout=0.0, ffn_dropout=0.0, time_encoder=enc,
        )
        model.eval()
        item_seq = torch.randint(1, N_ITEMS + 1, (8, L))
        dt1 = torch.rand(8, L, L) * 8.0 + 0.7
        dt2 = dt1.clone()
        triu = torch.triu(torch.ones(L, L, dtype=torch.bool), diagonal=1)
        dt2[:, triu] = 999.0
        out1 = model(item_seq, dt1)
        out2 = model(item_seq, dt2)
        assert torch.allclose(out1, out2, atol=1e-6)


# ── Data pipeline tests ───────────────────────────────────────────────────────

class TestDataPipelines:
    def test_ml1m_synthetic_loader_shapes(self):
        train, val, test, n_items = get_ml1m_loaders(
            synthetic=True,
            synthetic_n_users=500,
            synthetic_n_items=200,
            synthetic_seq_len=25,
            max_seq_len=20,
            batch_size=64,
        )
        assert n_items == 200
        item_seq, delta_t, labels = next(iter(train))
        assert item_seq.shape == (64, 20)
        assert delta_t.shape == (64, 20, 20)
        assert labels.dtype == torch.long

    def test_brightkite_synthetic_loader_shapes(self):
        train, val, test, n_items = get_brightkite_loaders(
            synthetic=True,
            synthetic_n_users=300,
            synthetic_n_items=150,
            max_seq_len=20,
            batch_size=32,
            pairwise_on_cpu=False,
        )
        assert n_items == 150
        item_seq, ts_seq, labels = next(iter(train))
        assert item_seq.shape == (32, 20)
        assert ts_seq.shape == (32, 20)
        assert labels.dtype == torch.long

    def test_missing_path_raises(self):
        with pytest.raises(FileNotFoundError):
            get_ml1m_loaders(data_dir="/nonexistent", synthetic=False)

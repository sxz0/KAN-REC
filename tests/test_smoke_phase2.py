"""
Smoke tests for KAN-REC Phase 2: time encoders + TiSASRec + ML-1M pipeline.

Run with:
    .venv/bin/python -m pytest tests/test_smoke_phase2.py -v
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.baselines.time_buckets import BucketTimeEncoder
from src.baselines.time_sinusoidal import SinusoidalTimeEncoder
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

    def test_update_grid_no_crash(self):
        enc = KANTimeEncoder(EMBED)
        x = torch.rand(BATCH, L, L) * 10
        enc.update_grid(x)  # should not raise

    def test_decay_curve_shape(self):
        enc = KANTimeEncoder(EMBED)
        t_vals, y_vals = enc.get_decay_curve(n_points=50)
        assert t_vals.shape == (50,)
        assert y_vals.shape == (50, EMBED)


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

    def test_clamps_out_of_range(self):
        enc = BucketTimeEncoder(EMBED, n_buckets=8, max_time=5.0)
        x = torch.tensor([0.0, 5.0, 100.0])
        out = enc(x)
        assert out.shape == (3, EMBED)


# ── TiSASRec model tests ──────────────────────────────────────────────────────

@pytest.fixture(params=["kan", "sinusoidal", "bucket"])
def time_encoder(request):
    if request.param == "kan":
        return KANTimeEncoder(EMBED)
    elif request.param == "sinusoidal":
        return SinusoidalTimeEncoder(EMBED)
    else:
        return BucketTimeEncoder(EMBED)


@pytest.fixture
def tisasrec(time_encoder):
    return TiSASRec(
        n_items=N_ITEMS,
        max_seq_len=L,
        embed_dim=EMBED,
        n_layers=1,
        ffn_dim=64,
        attn_dropout=0.0,
        ffn_dropout=0.0,
        time_encoder=time_encoder,
    )


class TestTiSASRec:
    def test_forward_shape(self, tisasrec):
        item_seq = torch.randint(0, N_ITEMS + 1, (BATCH, L))
        delta_t  = torch.rand(BATCH, L, L) * 10
        out = tisasrec(item_seq, delta_t)
        assert out.shape == (BATCH, L, EMBED)

    def test_predict_shape(self, tisasrec):
        item_seq = torch.randint(0, N_ITEMS + 1, (BATCH, L))
        delta_t  = torch.rand(BATCH, L, L) * 10
        candidates = torch.arange(1, N_ITEMS + 1)
        scores = tisasrec.predict(item_seq, delta_t, candidates)
        assert scores.shape == (BATCH, N_ITEMS)

    def test_backward(self, tisasrec):
        item_seq = torch.randint(1, N_ITEMS + 1, (BATCH, L))
        delta_t  = torch.rand(BATCH, L, L) * 10
        labels   = torch.randint(0, N_ITEMS, (BATCH,))
        candidates = torch.arange(1, N_ITEMS + 1)

        scores = tisasrec.predict(item_seq, delta_t, candidates)
        loss = torch.nn.CrossEntropyLoss()(scores, labels)
        loss.backward()

        grads = [p.grad for p in tisasrec.parameters() if p.grad is not None]
        assert len(grads) > 0

    def test_output_finite(self, tisasrec):
        item_seq = torch.randint(0, N_ITEMS + 1, (BATCH, L))
        delta_t  = torch.rand(BATCH, L, L) * 10
        out = tisasrec(item_seq, delta_t)
        assert not torch.isnan(out).any()
        assert not torch.isinf(out).any()


# ── ML-1M data pipeline tests ─────────────────────────────────────────────────

class TestML1MData:
    def test_synthetic_loader_shapes(self):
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

    def test_delta_t_non_negative(self):
        train, _, _, _ = get_ml1m_loaders(
            synthetic=True, synthetic_n_users=300, batch_size=32
        )
        _, delta_t, _ = next(iter(train))
        assert (delta_t >= 0).all()

    def test_item_ids_in_range(self):
        _, _, test, n_items = get_ml1m_loaders(
            synthetic=True, synthetic_n_users=300, batch_size=32
        )
        item_seq, _, labels = next(iter(test))
        assert (item_seq >= 0).all() and (item_seq <= n_items).all()
        assert (labels >= 1).all() and (labels <= n_items).all()

    def test_missing_path_raises(self):
        with pytest.raises(FileNotFoundError):
            get_ml1m_loaders(data_dir="/nonexistent", synthetic=False)


# ── End-to-end mini training ──────────────────────────────────────────────────

def test_e2e_train_step():
    train, _, _, n_items = get_ml1m_loaders(
        synthetic=True,
        synthetic_n_users=500,
        synthetic_n_items=100,
        max_seq_len=15,
        batch_size=32,
    )

    enc = KANTimeEncoder(embed_dim=32, grid_size=5, spline_order=3)
    model = TiSASRec(
        n_items=n_items,
        max_seq_len=15,
        embed_dim=32,
        n_layers=2,
        ffn_dim=64,
        attn_dropout=0.0,
        ffn_dropout=0.0,
        time_encoder=enc,
    )

    item_seq, delta_t, labels = next(iter(train))
    enc.update_grid(delta_t)

    all_items = torch.arange(1, n_items + 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    model.train()
    optimizer.zero_grad()
    scores = model.predict(item_seq, delta_t, all_items)
    loss = torch.nn.CrossEntropyLoss()(scores, labels - 1)
    loss.backward()
    optimizer.step()

    assert not torch.isnan(loss)
    assert not torch.isinf(loss)

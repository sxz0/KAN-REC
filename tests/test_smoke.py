"""
Smoke tests for the full KAN-REC Phase 1 pipeline.

Run with:
    .venv/bin/python -m pytest tests/test_smoke.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.baselines.autodis import AutoDisEncoder
from src.data.criteo import (
    N_CATEGORICAL,
    N_NUMERICAL,
    get_criteo_loaders,
    make_synthetic_criteo,
)
from src.encoders import build_encoder
from src.encoders.kan_numerical import KANNumericalEncoder
from src.encoders.raw_norm import RawNormEncoder
from src.models.deepfm_kan import DeepFM

BATCH = 32
EMBED = 8
N_NUM = N_NUMERICAL   # 13
N_CAT = N_CATEGORICAL  # 26
CAT_VOCAB = 50


# ── Encoder unit tests ────────────────────────────────────────────────────────

class TestKANNumericalEncoder:
    def test_output_shape(self):
        enc = KANNumericalEncoder(N_NUM, EMBED)
        x = torch.randn(BATCH, N_NUM)
        out = enc(x)
        assert out.shape == (BATCH, N_NUM, EMBED)

    def test_update_grid_no_crash(self):
        enc = KANNumericalEncoder(N_NUM, EMBED)
        x = torch.randn(BATCH, N_NUM)
        enc.update_grid(x)  # should not raise

    def test_spline_curve_shape(self):
        enc = KANNumericalEncoder(N_NUM, EMBED)
        x_vals, y_vals = enc.get_spline_curve(0, n_points=50)
        assert x_vals.shape == (50,)
        assert y_vals.shape == (50, EMBED)

    def test_gradients_flow(self):
        enc = KANNumericalEncoder(N_NUM, EMBED)
        x = torch.randn(BATCH, N_NUM)
        out = enc(x).sum()
        out.backward()
        grads = [p.grad for p in enc.parameters() if p.grad is not None]
        assert len(grads) > 0


class TestAutoDisEncoder:
    def test_output_shape(self):
        enc = AutoDisEncoder(N_NUM, EMBED, n_buckets=8)
        x = torch.randn(BATCH, N_NUM)
        out = enc(x)
        assert out.shape == (BATCH, N_NUM, EMBED)

    def test_gradients_flow(self):
        enc = AutoDisEncoder(N_NUM, EMBED)
        x = torch.randn(BATCH, N_NUM)
        enc(x).sum().backward()
        grads = [p.grad for p in enc.parameters() if p.grad is not None]
        assert len(grads) > 0


class TestRawNormEncoder:
    def test_output_shape(self):
        enc = RawNormEncoder(N_NUM, EMBED)
        x = torch.randn(BATCH, N_NUM)
        assert enc(x).shape == (BATCH, N_NUM, EMBED)


class TestBuildEncoder:
    @pytest.mark.parametrize("name", ["kan", "autodis", "raw"])
    def test_factory(self, name):
        enc = build_encoder(name, N_NUM, EMBED)
        x = torch.randn(BATCH, N_NUM)
        out = enc(x)
        assert out.shape == (BATCH, N_NUM, EMBED)

    def test_unknown_name_raises(self):
        with pytest.raises(ValueError):
            build_encoder("unknown", N_NUM, EMBED)


# ── DeepFM unit tests ─────────────────────────────────────────────────────────

@pytest.fixture
def vocab_sizes():
    return [CAT_VOCAB] * N_CAT


@pytest.fixture
def num_x():
    return torch.randn(BATCH, N_NUM)


@pytest.fixture
def cat_x():
    return torch.randint(0, CAT_VOCAB, (BATCH, N_CAT))


class TestDeepFM:
    @pytest.mark.parametrize("encoder_name", ["kan", "autodis", "raw"])
    def test_output_shape(self, vocab_sizes, num_x, cat_x, encoder_name):
        enc = build_encoder(encoder_name, N_NUM, EMBED)
        model = DeepFM(vocab_sizes, N_NUM, EMBED, [64, 64], 0.0, enc)
        out = model(cat_x, num_x)
        assert out.shape == (BATCH,)
        assert (out >= 0).all() and (out <= 1).all()

    def test_backward(self, vocab_sizes, num_x, cat_x):
        enc = build_encoder("kan", N_NUM, EMBED)
        model = DeepFM(vocab_sizes, N_NUM, EMBED, [64], 0.0, enc)
        loss = torch.nn.BCELoss()(
            model(cat_x, num_x), torch.zeros(BATCH)
        )
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert len(grads) > 0

    @pytest.mark.parametrize("encoder_name", ["kan", "raw"])
    def test_kan_deep_output_shape(self, vocab_sizes, num_x, cat_x, encoder_name):
        enc = build_encoder(encoder_name, N_NUM, EMBED)
        model = DeepFM(vocab_sizes, N_NUM, EMBED, [32], 0.0, enc, deep_type="kan")
        out = model(cat_x, num_x)
        assert out.shape == (BATCH,)
        assert (out >= 0).all() and (out <= 1).all()

    def test_kan_deep_backward(self, vocab_sizes, num_x, cat_x):
        enc = build_encoder("kan", N_NUM, EMBED)
        model = DeepFM(vocab_sizes, N_NUM, EMBED, [32], 0.0, enc, deep_type="kan")
        loss = torch.nn.BCELoss()(model(cat_x, num_x), torch.zeros(BATCH))
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert len(grads) > 0

    def test_kan_deep_update_grid_no_crash(self, vocab_sizes, num_x, cat_x):
        enc = build_encoder("raw", N_NUM, EMBED)
        model = DeepFM(vocab_sizes, N_NUM, EMBED, [32], 0.0, enc, deep_type="kan")
        model.update_deep_grid(cat_x, num_x)  # should not raise

    def test_invalid_deep_type_raises(self, vocab_sizes, num_x, cat_x):
        enc = build_encoder("raw", N_NUM, EMBED)
        with pytest.raises(ValueError):
            DeepFM(vocab_sizes, N_NUM, EMBED, [32], 0.0, enc, deep_type="unknown")


# ── Data pipeline tests ───────────────────────────────────────────────────────

class TestCriteoData:
    def test_synthetic_dataset_shape(self):
        ds, vocab_sizes = make_synthetic_criteo(n_samples=200, cat_vocab_size=50)
        assert len(ds) == 200
        num, cat, label = ds[0]
        assert num.shape == (N_NUM,)
        assert cat.shape == (N_CAT,)
        assert label.shape == ()

    def test_loaders_return_correct_types(self):
        train, val, test, vocab_sizes = get_criteo_loaders(
            synthetic=True, synthetic_n=500, batch_size=64
        )
        assert len(vocab_sizes) == N_CAT
        num_x, cat_x, labels = next(iter(train))
        assert num_x.dtype == torch.float32
        assert cat_x.dtype == torch.int64
        assert labels.dtype == torch.float32

    def test_missing_path_raises(self):
        with pytest.raises(FileNotFoundError):
            get_criteo_loaders(path="/nonexistent/path.txt", synthetic=False)


# ── End-to-end mini training test ────────────────────────────────────────────

def test_e2e_train_step():
    """One forward + backward pass of the full pipeline on synthetic data."""
    train, _, _, vocab_sizes = get_criteo_loaders(
        synthetic=True, synthetic_n=300, batch_size=64
    )
    enc = build_encoder("kan", N_NUM, EMBED, grid_size=3, spline_order=2)
    model = DeepFM(vocab_sizes, N_NUM, EMBED, [32], 0.0, enc)

    num_x, cat_x, labels = next(iter(train))
    enc.update_grid(num_x)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = torch.nn.BCELoss()

    model.train()
    optimizer.zero_grad()
    preds = model(cat_x, num_x)
    loss = criterion(preds, labels)
    loss.backward()
    optimizer.step()

    assert not torch.isnan(loss)
    assert not torch.isinf(loss)

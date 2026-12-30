"""
MovieLens-1M data pipeline for sequential recommendation.

Download (≈6 MB):
    mkdir -p data/ml1m
    wget -P data/ml1m https://files.grouplens.org/datasets/movielens/ml-1m.zip
    unzip data/ml1m/ml-1m.zip -d data/ml1m/

Schema (ratings.dat): UserID::MovieID::Rating::Timestamp
- We keep interactions where Rating >= 4 as implicit positive feedback.
- Each user's interactions are sorted by Timestamp to form a sequence.
- Split: last item → test; second-to-last → validation; rest → train.
- Δt preprocessing: log1p(gap_seconds / 3600) → values in [0, ~9] for ML-1M.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


# ── Δt normalisation ──────────────────────────────────────────────────────────

def normalise_delta_t(gap_seconds: np.ndarray, eps: float = 1.0) -> np.ndarray:
    """log1p(gap_hours + eps): maps [0s, 1yr] → [0.69, ~9.08] with default eps=1.0."""
    return np.log1p(gap_seconds / 3600.0 + eps)


def pairwise_delta_t_from_ts(ts: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    """Compute (B, L, L) log-normalised pairwise Δt from (B, L) timestamps (runs fast on CUDA)."""
    gap_seconds = torch.abs(ts.unsqueeze(2) - ts.unsqueeze(1))
    return torch.log1p(gap_seconds / 3600.0 + eps).float()


# ── Dataset ───────────────────────────────────────────────────────────────────

class SequenceDataset(Dataset):
    """
    Pre-pads all sequences once at init.

    When pairwise_on_cpu=True (default, backwards compatible):
        returns (item_seq (L,), delta_t_pairwise (L, L), label ())
    When pairwise_on_cpu=False (fast GPU path):
        returns (item_seq (L,), ts_seq (L,), label ())
        — caller converts ts_seq batch to (B, L, L) on GPU via pairwise_delta_t_from_ts().
    """

    def __init__(
        self,
        sequences: list[list[int]],
        timestamps: list[list[float]],
        labels: list[int],
        max_seq_len: int,
        pairwise_on_cpu: bool = True,
    ):
        self.max_seq_len = max_seq_len
        self.pairwise_on_cpu = pairwise_on_cpu

        n = len(labels)
        L = max_seq_len
        item_arr = np.zeros((n, L), dtype=np.int64)
        ts_arr = np.zeros((n, L), dtype=np.float64)

        for idx in range(n):
            seq = sequences[idx]
            if len(seq) >= L:
                item_arr[idx] = seq[-L:]
            elif seq:
                item_arr[idx, L - len(seq):] = seq

            ts = timestamps[idx]
            if len(ts) >= L:
                ts_arr[idx] = ts[-L:]
            elif ts:
                pad_val = ts[0]
                ts_arr[idx, :L - len(ts)] = pad_val
                ts_arr[idx, L - len(ts):] = ts

        self.item_seqs = torch.from_numpy(item_arr)
        self.ts_seqs = torch.from_numpy(ts_arr)
        self.labels_t = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return self.labels_t.size(0)

    def __getitem__(self, idx: int):
        if not self.pairwise_on_cpu:
            return self.item_seqs[idx], self.ts_seqs[idx], self.labels_t[idx]

        ts = self.ts_seqs[idx]
        gap_seconds = torch.abs(ts.unsqueeze(1) - ts.unsqueeze(0))
        delta_t = torch.log1p(gap_seconds / 3600.0 + 1.0).float()
        return self.item_seqs[idx], delta_t, self.labels_t[idx]


# ── Preprocessor ─────────────────────────────────────────────────────────────

def load_ml1m(
    data_dir: str,
    min_rating: float = 4.0,
    min_interactions: int = 5,
) -> tuple[dict, int]:
    """
    Returns (user_data, n_items) where
        user_data[uid] = {'items': [...], 'timestamps': [...]}
    Item ids are re-indexed from 1 (0 = padding).
    """
    ratings_path = Path(data_dir) / "ml-1m" / "ratings.dat"
    if not ratings_path.exists():
        raise FileNotFoundError(
            f"ML-1M not found at {ratings_path}.\n"
            "Download with:\n"
            "  mkdir -p data/ml1m\n"
            "  wget -P data/ml1m https://files.grouplens.org/datasets/movielens/ml-1m.zip\n"
            "  unzip data/ml1m/ml-1m.zip -d data/ml1m/"
        )

    raw: dict[int, list] = {}
    item_set: set[int] = set()

    with open(ratings_path, encoding="latin-1") as f:
        for line in f:
            uid, mid, rating, ts = line.strip().split("::")
            if float(rating) < min_rating:
                continue
            uid, mid, ts = int(uid), int(mid), int(ts)
            raw.setdefault(uid, []).append((ts, mid))
            item_set.add(mid)

    # Re-index items 1..n_items (0 = padding)
    item_map = {orig: new for new, orig in enumerate(sorted(item_set), start=1)}
    n_items = len(item_map)

    user_data: dict[int, dict] = {}
    for uid, interactions in raw.items():
        interactions.sort()
        items = [item_map[mid] for _, mid in interactions]
        timestamps = [float(ts) for ts, _ in interactions]
        if len(items) >= min_interactions:
            user_data[uid] = {"items": items, "timestamps": timestamps}

    return user_data, n_items


def make_splits(
    user_data: dict,
    max_seq_len: int,
    max_train_per_user: int = 0,
    pairwise_on_cpu: bool = True,
) -> tuple[SequenceDataset, SequenceDataset, SequenceDataset]:
    """
    Temporal leave-one-out split.

    Correct LOO:
        test:  history = items[:-1],  label = items[-1]
        val:   history = items[:-2],  label = items[-2]
        train: sliding windows over items[:-2]  (or last max_train_per_user windows)

    max_train_per_user:  0 = use all sliding windows (standard full training);
                         N > 0 = keep only the N most recent windows per user,
                         which reduces train set size by ~seq_len× and is faster.
    """
    train_seqs, train_ts, train_labels = [], [], []
    val_seqs,   val_ts,   val_labels   = [], [], []
    test_seqs,  test_ts,  test_labels  = [], [], []

    for uid, data in user_data.items():
        items = data["items"]
        ts    = data["timestamps"]
        n     = len(items)
        if n < 3:
            continue

        # Test: history = items[:-1], label = items[-1]
        test_seqs.append(items[:-1])
        test_ts.append(ts[:-1])
        test_labels.append(items[-1])

        # Val: history = items[:-2], label = items[-2]
        val_seqs.append(items[:-2])
        val_ts.append(ts[:-2])
        val_labels.append(items[-2])

        # Train: sliding windows over items[:-2]
        ends = list(range(1, n - 2))
        if max_train_per_user > 0:
            ends = ends[-max_train_per_user:]
        for end in ends:
            train_seqs.append(items[:end])
            train_ts.append(ts[:end])
            train_labels.append(items[end])

    return (
        SequenceDataset(train_seqs, train_ts, train_labels, max_seq_len, pairwise_on_cpu=pairwise_on_cpu),
        SequenceDataset(val_seqs,   val_ts,   val_labels,   max_seq_len, pairwise_on_cpu=pairwise_on_cpu),
        SequenceDataset(test_seqs,  test_ts,  test_labels,  max_seq_len, pairwise_on_cpu=pairwise_on_cpu),
    )


def get_ml1m_loaders(
    data_dir: str = "data/ml1m",
    max_seq_len: int = 50,
    batch_size: int = 256,
    num_workers: int = 0,
    min_rating: float = 4.0,
    min_interactions: int = 5,
    max_train_per_user: int = 0,
    synthetic: bool = False,
    synthetic_n_users: int = 500,
    synthetic_n_items: int = 200,
    synthetic_seq_len: int = 20,
    pairwise_on_cpu: bool = True,
) -> tuple[DataLoader, DataLoader, DataLoader, int]:
    """
    Returns (train_loader, val_loader, test_loader, n_items).

    Pass synthetic=True to skip data loading and use random sequences,
    which is useful for unit tests and CI.
    """
    if synthetic:
        user_data, n_items = _make_synthetic(
            synthetic_n_users, synthetic_n_items, synthetic_seq_len
        )
    else:
        user_data, n_items = load_ml1m(data_dir, min_rating, min_interactions)

    train_ds, val_ds, test_ds = make_splits(
        user_data, max_seq_len, max_train_per_user, pairwise_on_cpu=pairwise_on_cpu
    )
    pin = torch.cuda.is_available()

    def make_loader(ds, shuffle):
        return DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin,
        )

    return (
        make_loader(train_ds, shuffle=True),
        make_loader(val_ds,   shuffle=False),
        make_loader(test_ds,  shuffle=False),
        n_items,
    )


# ── Synthetic data helper ─────────────────────────────────────────────────────

def _make_synthetic(
    n_users: int,
    n_items: int,
    seq_len: int,
    seed: int = 0,
) -> tuple[dict, int]:
    rng = np.random.default_rng(seed)
    user_data = {}
    for uid in range(n_users):
        length = rng.integers(seq_len // 2, seq_len + 1)
        items = rng.integers(1, n_items + 1, size=length).tolist()
        # Timestamps: random start + increasing gaps
        t0 = float(rng.integers(1_000_000_000, 1_100_000_000))
        gaps = rng.exponential(scale=3600.0 * 24, size=length)
        timestamps = (t0 + np.cumsum(gaps)).tolist()
        user_data[uid] = {"items": items, "timestamps": timestamps}
    return user_data, n_items

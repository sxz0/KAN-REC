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


# ── Dataset ───────────────────────────────────────────────────────────────────

class SequenceDataset(Dataset):
    """
    Each item is a (item_seq, delta_t_pairwise, label) triple:
        item_seq:          (max_seq_len,)   int64  — padded on the LEFT with 0
        delta_t_pairwise:  (max_seq_len, max_seq_len) float32  — log-normalised Δt
        label:             ()              int64  — target item id
    """

    def __init__(
        self,
        sequences: list[list[int]],
        timestamps: list[list[float]],
        labels: list[int],
        max_seq_len: int,
    ):
        self.sequences = sequences
        self.timestamps = timestamps
        self.labels = labels
        self.max_seq_len = max_seq_len

    def __len__(self) -> int:
        return len(self.labels)

    def _pad_seq(self, seq: list[int]) -> np.ndarray:
        L = self.max_seq_len
        padded = np.zeros(L, dtype=np.int64)
        if len(seq) >= L:
            padded[:] = seq[-L:]
        else:
            padded[L - len(seq):] = seq
        return padded

    def _pairwise_delta_t(self, ts: list[float]) -> np.ndarray:
        """Build (L, L) matrix of log-normalised time gaps between all pairs."""
        L = self.max_seq_len
        # Pad timestamps with the first timestamp (left-padding with 0-gap)
        if len(ts) >= L:
            ts_arr = np.array(ts[-L:], dtype=np.float64)
        else:
            pad_val = ts[0] if ts else 0.0
            ts_arr = np.full(L, pad_val, dtype=np.float64)
            ts_arr[L - len(ts):] = ts

        # Δt[i,j] = |ts[j] - ts[i]| in seconds (use abs so it's always ≥ 0)
        diff = ts_arr[:, None] - ts_arr[None, :]  # (L, L)
        gap_seconds = np.abs(diff)
        return normalise_delta_t(gap_seconds).astype(np.float32)

    def __getitem__(self, idx: int):
        item_seq = self._pad_seq(self.sequences[idx])
        delta_t = self._pairwise_delta_t(self.timestamps[idx])
        label = self.labels[idx]
        return (
            torch.from_numpy(item_seq),
            torch.from_numpy(delta_t),
            torch.tensor(label, dtype=torch.long),
        )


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
        SequenceDataset(train_seqs, train_ts, train_labels, max_seq_len),
        SequenceDataset(val_seqs,   val_ts,   val_labels,   max_seq_len),
        SequenceDataset(test_seqs,  test_ts,  test_labels,  max_seq_len),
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

    train_ds, val_ds, test_ds = make_splits(user_data, max_seq_len, max_train_per_user)

    def make_loader(ds, shuffle):
        return DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=False,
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

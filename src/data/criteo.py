"""
Criteo CTR dataset loader.

Raw format: tab-separated, no header.
  col 0      : label (0/1)
  cols 1-13  : numerical features I1-I13 (integers, may be missing)
  cols 14-39 : categorical features C1-C26 (hex strings, may be missing)

Standard preprocessing:
  Numerical : fill NaN → 0, clip to [0, ∞), log1p, z-score normalize
  Categorical: frequency-rank encoding; top-K vocab per field; OOV → 0
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, random_split

N_NUMERICAL = 13
N_CATEGORICAL = 26
NUMERICAL_COLS = [f"I{i}" for i in range(1, N_NUMERICAL + 1)]
CATEGORICAL_COLS = [f"C{i}" for i in range(1, N_CATEGORICAL + 1)]
_ALL_COLS = ["label"] + NUMERICAL_COLS + CATEGORICAL_COLS


# ── Preprocessor ──────────────────────────────────────────────────────────────

class CriteoPreprocessor:
    """Fit on training rows, then transform full dataset."""

    def __init__(self, cat_vocab_size: int = 10_000):
        self.cat_vocab_size = cat_vocab_size
        self.num_means: Optional[np.ndarray] = None
        self.num_stds: Optional[np.ndarray] = None
        self.cat_maps: Optional[list[dict]] = None  # value → 1-indexed rank (0 = OOV)
        self.cat_vocab_sizes: Optional[list[int]] = None

    def fit(self, df: pd.DataFrame) -> "CriteoPreprocessor":
        num_df = df[NUMERICAL_COLS].fillna(0).clip(lower=0).apply(np.log1p)
        self.num_means = num_df.mean().to_numpy(dtype=np.float32)
        self.num_stds = num_df.std().to_numpy(dtype=np.float32)
        self.num_stds[self.num_stds < 1e-6] = 1.0

        self.cat_maps = []
        self.cat_vocab_sizes = []
        for col in CATEGORICAL_COLS:
            counts = df[col].fillna("__NA__").value_counts()
            top = counts.head(self.cat_vocab_size).index
            cat_map = {v: i + 1 for i, v in enumerate(top)}  # 1-indexed; 0 = OOV
            self.cat_maps.append(cat_map)
            self.cat_vocab_sizes.append(len(cat_map))
        return self

    def transform(
        self, df: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        num_df = df[NUMERICAL_COLS].fillna(0).clip(lower=0).apply(np.log1p)
        num = (num_df.to_numpy(dtype=np.float32) - self.num_means) / self.num_stds

        cat = np.zeros((len(df), N_CATEGORICAL), dtype=np.int64)
        for j, (col, cmap) in enumerate(zip(CATEGORICAL_COLS, self.cat_maps)):
            cat[:, j] = (
                df[col].fillna("__NA__").map(lambda v, m=cmap: m.get(v, 0)).to_numpy()
            )

        labels = df["label"].to_numpy(dtype=np.float32)
        return num, cat, labels


# ── Dataset ───────────────────────────────────────────────────────────────────

class CriteoDataset(Dataset):
    def __init__(self, num: np.ndarray, cat: np.ndarray, labels: np.ndarray):
        self.num = torch.from_numpy(num)
        self.cat = torch.from_numpy(cat)
        self.labels = torch.from_numpy(labels)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return self.num[idx], self.cat[idx], self.labels[idx]


# ── Loaders ───────────────────────────────────────────────────────────────────

def load_criteo_raw(path: str, sample_size: Optional[int]) -> pd.DataFrame:
    chunks: list[pd.DataFrame] = []
    n_read = 0
    chunksize = 500_000

    with open(path) as f:
        reader = pd.read_csv(
            f,
            sep="\t",
            header=None,
            names=_ALL_COLS,
            chunksize=chunksize,
            low_memory=False,
        )
        for chunk in reader:
            chunks.append(chunk)
            n_read += len(chunk)
            if sample_size and n_read >= sample_size:
                break

    df = pd.concat(chunks, ignore_index=True)
    return df.head(sample_size) if sample_size else df


def make_synthetic_criteo(
    n_samples: int = 100_000,
    cat_vocab_size: int = 100,
) -> tuple[CriteoDataset, list[int]]:
    """Synthetic Criteo-schema data for smoke-testing without downloading the dataset."""
    rng = np.random.default_rng(0)
    num = rng.standard_normal((n_samples, N_NUMERICAL)).astype(np.float32)
    cat = rng.integers(0, cat_vocab_size, size=(n_samples, N_CATEGORICAL), dtype=np.int64)
    labels = rng.integers(0, 2, size=n_samples).astype(np.float32)
    vocab_sizes = [cat_vocab_size] * N_CATEGORICAL
    return CriteoDataset(num, cat, labels), vocab_sizes


def get_criteo_loaders(
    path: Optional[str] = None,
    sample_size: Optional[int] = None,
    cat_vocab_size: int = 10_000,
    val_frac: float = 0.1,
    test_frac: float = 0.1,
    batch_size: int = 4096,
    num_workers: int = 0,
    synthetic: bool = False,
    synthetic_n: int = 100_000,
) -> tuple[DataLoader, DataLoader, DataLoader, list[int]]:
    """
    Returns (train_loader, val_loader, test_loader, cat_vocab_sizes).

    Set synthetic=True to generate random data for pipeline testing
    without needing the actual Criteo file.
    """
    if synthetic:
        dataset, cat_vocab_sizes = make_synthetic_criteo(synthetic_n, cat_vocab_size=100)
        n = len(dataset)
        n_test = int(n * test_frac)
        n_val = int(n * val_frac)
        n_train = n - n_val - n_test
        train_ds, val_ds, test_ds = random_split(
            dataset,
            [n_train, n_val, n_test],
            generator=torch.Generator().manual_seed(42),
        )
    else:
        if not path or not Path(path).exists():
            raise FileNotFoundError(
                f"Criteo file not found at '{path}'. "
                "Download from https://ailab.criteo.com/download-criteo-1tb-click-logs-dataset/ "
                "or pass --synthetic for a quick smoke test."
            )
        df = load_criteo_raw(path, sample_size)
        n = len(df)
        n_test = int(n * test_frac)
        n_val = int(n * val_frac)
        n_train = n - n_val - n_test

        # Split indices before fitting preprocessor to avoid train/val/test leakage
        rng = np.random.default_rng(42)
        perm = rng.permutation(n)
        train_idx = perm[:n_train]
        val_idx = perm[n_train:n_train + n_val]
        test_idx = perm[n_train + n_val:]

        prep = CriteoPreprocessor(cat_vocab_size).fit(df.iloc[train_idx])
        cat_vocab_sizes = prep.cat_vocab_sizes

        train_ds = CriteoDataset(*prep.transform(df.iloc[train_idx]))
        val_ds = CriteoDataset(*prep.transform(df.iloc[val_idx]))
        test_ds = CriteoDataset(*prep.transform(df.iloc[test_idx]))

    pin = torch.cuda.is_available()
    kw = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=pin)
    return (
        DataLoader(train_ds, shuffle=True, **kw),
        DataLoader(val_ds, shuffle=False, **kw),
        DataLoader(test_ds, shuffle=False, **kw),
        cat_vocab_sizes,
    )

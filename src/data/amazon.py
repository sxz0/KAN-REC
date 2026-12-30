"""
Amazon product review data pipeline for sequential recommendation.

Supported subsets: Beauty, Sports_and_Outdoors, Toys_and_Games, Clothing
(the standard small subsets used in sequential rec papers)

Download (5-star review JSON, gzip):
    mkdir -p data/amazon
    # Example for Beauty:
    wget -P data/amazon https://datarepo.eng.ucsd.edu/mcauley_group/data/amazon_2023/raw/review_categories/All_Beauty.jsonl.gz
    # Or older 5-core version:
    wget -P data/amazon "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Beauty_5.json.gz"

Schema (JSON-lines): {"reviewerID": ..., "asin": ..., "overall": ..., "unixReviewTime": ...}
- Keep interactions with overall >= 4.0 as implicit positive.
- Temporal leave-one-out split (identical to ml1m.py).
- Δt: log1p(gap_seconds / 3600) — same normalisation as ML-1M.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Optional

import numpy as np
from torch.utils.data import DataLoader

from src.data.ml1m import SequenceDataset, make_splits, normalise_delta_t


SUPPORTED = ["Beauty", "Sports_and_Outdoors", "Toys_and_Games", "Clothing_Shoes_and_Jewelry"]


def _find_file(data_dir: str, subset: str) -> Path:
    root = Path(data_dir)
    candidates = [
        root / f"reviews_{subset}_5.json.gz",
        root / f"reviews_{subset}.json.gz",
        root / f"{subset}.json.gz",
        root / f"All_{subset}.jsonl.gz",
        root / f"reviews_{subset}_5.json",
        root / f"{subset}.jsonl",
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        f"Amazon {subset} data not found in {data_dir}.\n"
        "Download with (5-core, ~few MB each):\n"
        f"  wget -P {data_dir} https://snap.stanford.edu/data/amazon/productGraph/"
        f"categoryFiles/reviews_{subset}_5.json.gz"
    )


def load_amazon(
    data_dir: str,
    subset: str = "Beauty",
    min_rating: float = 4.0,
    min_interactions: int = 5,
) -> tuple[dict, int]:
    """
    Returns (user_data, n_items) with the same schema as load_ml1m():
        user_data[uid] = {'items': [...], 'timestamps': [...]}
    Items re-indexed 1..n_items (0 = padding).
    """
    path = _find_file(data_dir, subset)

    raw: dict[str, list] = {}
    item_set: set[str] = set()

    open_fn = gzip.open if str(path).endswith(".gz") else open
    with open_fn(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            rating = float(rec.get("overall", rec.get("rating", 0)))
            if rating < min_rating:
                continue
            uid  = str(rec.get("reviewerID", rec.get("user_id", "")))
            asin = str(rec.get("asin", rec.get("parent_asin", "")))
            ts   = int(rec.get("unixReviewTime", rec.get("timestamp", 0)))
            if not uid or not asin:
                continue
            raw.setdefault(uid, []).append((ts, asin))
            item_set.add(asin)

    item_map = {orig: new for new, orig in enumerate(sorted(item_set), start=1)}
    n_items  = len(item_map)

    user_data: dict[str, dict] = {}
    for uid, interactions in raw.items():
        interactions.sort()
        items      = [item_map[a] for _, a in interactions]
        timestamps = [float(ts)   for ts, _ in interactions]
        if len(items) >= min_interactions:
            user_data[uid] = {"items": items, "timestamps": timestamps}

    return user_data, n_items


def get_amazon_loaders(
    data_dir: str = "data/amazon",
    subset: str = "Beauty",
    max_seq_len: int = 20,
    batch_size: int = 256,
    num_workers: int = 0,
    min_rating: float = 4.0,
    min_interactions: int = 5,
    max_train_per_user: int = 10,
    pairwise_on_cpu: bool = True,
) -> tuple[DataLoader, DataLoader, DataLoader, int]:
    """Returns (train_loader, val_loader, test_loader, n_items)."""
    import torch
    user_data, n_items = load_amazon(data_dir, subset, min_rating, min_interactions)
    train_ds, val_ds, test_ds = make_splits(
        user_data, max_seq_len, max_train_per_user, pairwise_on_cpu=pairwise_on_cpu
    )
    pin = torch.cuda.is_available()

    def make_loader(ds, shuffle):
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                          num_workers=num_workers, pin_memory=pin)

    return (
        make_loader(train_ds, shuffle=True),
        make_loader(val_ds,   shuffle=False),
        make_loader(test_ds,  shuffle=False),
        n_items,
    )


def dataset_stats(data_dir: str, subset: str = "Beauty") -> None:
    """Print dataset statistics."""
    user_data, n_items = load_amazon(data_dir, subset)
    seq_lens = [len(d["items"]) for d in user_data.values()]
    print(f"Amazon {subset}")
    print(f"  Users  : {len(user_data):,}")
    print(f"  Items  : {n_items:,}")
    print(f"  Seq len: mean={np.mean(seq_lens):.1f}  median={np.median(seq_lens):.0f}  max={max(seq_lens)}")
    train_ds, val_ds, test_ds = make_splits(user_data, max_seq_len=20, max_train_per_user=10)
    print(f"  Train  : {len(train_ds):,}  Val: {len(val_ds):,}  Test: {len(test_ds):,}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/amazon")
    p.add_argument("--subset",   default="Beauty")
    p.add_argument("--convert-recbole", action="store_true",
                   help="Also write a RecBole .inter file")
    p.add_argument("--recbole-out", default="data/recbole")
    args = p.parse_args()

    dataset_stats(args.data_dir, args.subset)

    if args.convert_recbole:
        user_data, _ = load_amazon(args.data_dir, args.subset)
        out_dir = Path(args.recbole_out) / f"amazon-{args.subset.lower()}"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"amazon-{args.subset.lower()}.inter"
        with open(out_path, "w") as f:
            f.write("user_id:token\titem_id:token\ttimestamp:float\n")
            for uid, data in user_data.items():
                for item, ts in zip(data["items"], data["timestamps"]):
                    f.write(f"{uid}\t{item}\t{ts}\n")
        print(f"RecBole inter file: {out_path}")

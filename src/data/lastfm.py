"""
Last.fm-1K (and generic timestamped TSV) data pipeline for sequential recommendation.

Why Last.fm-1K:
  Unlike MovieLens-1M ratings (often logged in batches), music listening has strong
  real-world temporal structure: intra-session track flow, daily cycles, and long-range
  artist revisits.

Download Last.fm-1K (~650 MB tar.gz):
    mkdir -p data/lastfm
    wget -P data/lastfm http://mtg.upf.edu/static/datasets/last.fm/lastfm-dataset-1K.tar.gz
    tar -xzf data/lastfm/lastfm-dataset-1K.tar.gz -C data/lastfm

Supported input formats in `data_dir`:
  1. Last.fm-1K TSV: `userid-timestamp-artid-artname-traid-traname.tsv`
     (uses artist ID by default — manageable catalogue size & strong temporal revisits)
  2. Generic 3-column TSV (`user_id<TAB>item_id<TAB>timestamp`), e.g. Foursquare check-ins.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from torch.utils.data import DataLoader

from src.data.ml1m import make_splits


def _parse_ts(val: str) -> float:
    try:
        return float(val)
    except ValueError:
        # ISO-8601 format used by Last.fm-1K: 2009-05-04T23:08:57Z
        return datetime.fromisoformat(val.replace("Z", "+00:00")).timestamp()


def _find_tsv(data_dir: str) -> Path:
    root = Path(data_dir)
    candidates = [
        root / "lastfm-dataset-1K" / "userid-timestamp-artid-artname-traid-traname.tsv",
        root / "userid-timestamp-artid-artname-traid-traname.tsv",
        root / "interactions.tsv",
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        f"No Last.fm / timestamped TSV found in {data_dir}.\n"
        "Download Last.fm-1K with:\n"
        "  mkdir -p data/lastfm\n"
        "  wget -P data/lastfm http://mtg.upf.edu/static/datasets/last.fm/lastfm-dataset-1K.tar.gz\n"
        "  tar -xzf data/lastfm/lastfm-dataset-1K.tar.gz -C data/lastfm\n"
        "Or place a 3-column TSV at data/lastfm/interactions.tsv (user_id\\titem_id\\ttimestamp)."
    )


def load_lastfm(
    data_dir: str,
    min_interactions: int = 5,
    max_events_per_user: int = 0,
    min_item_freq: int = 5,
) -> tuple[dict, int]:
    """
    Returns (user_data, n_items) matching load_ml1m() / load_amazon() schema:
        user_data[uid] = {'items': [...], 'timestamps': [...]}
    Items re-indexed 1..n_items (0 = padding).
    """
    path = _find_tsv(data_dir)
    raw: dict[str, list[tuple[float, str]]] = {}
    item_counts: dict[str, int] = {}

    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) == 3:
                uid, item, ts_str = parts
            elif len(parts) >= 4:
                uid, ts_str, item = parts[0], parts[1], parts[2] or parts[3]
            else:
                continue
            if not uid or not item or not ts_str:
                continue
            try:
                ts = _parse_ts(ts_str)
            except ValueError:
                continue
            raw.setdefault(uid, []).append((ts, item))
            item_counts[item] = item_counts.get(item, 0) + 1

    valid_items = {it for it, c in item_counts.items() if c >= min_item_freq}
    item_map = {orig: new for new, orig in enumerate(sorted(valid_items), start=1)}
    n_items = len(item_map)

    user_data: dict[str, dict] = {}
    for uid, events in raw.items():
        filtered = [(ts, item_map[it]) for ts, it in events if it in item_map]
        if len(filtered) < min_interactions:
            continue
        filtered.sort()
        if max_events_per_user > 0:
            filtered = filtered[-max_events_per_user:]
        user_data[uid] = {
            "items": [it for _, it in filtered],
            "timestamps": [ts for ts, _ in filtered],
        }

    return user_data, n_items


def get_lastfm_loaders(
    data_dir: str = "data/lastfm",
    max_seq_len: int = 20,
    batch_size: int = 256,
    num_workers: int = 0,
    min_interactions: int = 5,
    max_events_per_user: int = 200,
    min_item_freq: int = 5,
    max_train_per_user: int = 50,
    pairwise_on_cpu: bool = True,
) -> tuple[DataLoader, DataLoader, DataLoader, int]:
    """Returns (train_loader, val_loader, test_loader, n_items)."""
    import torch

    user_data, n_items = load_lastfm(
        data_dir,
        min_interactions=min_interactions,
        max_events_per_user=max_events_per_user,
        min_item_freq=min_item_freq,
    )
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
        make_loader(val_ds, shuffle=False),
        make_loader(test_ds, shuffle=False),
        n_items,
    )

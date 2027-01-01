"""
Brightkite LBSN check-in data pipeline for sequential recommendation (Cho et al., KDD 2011).

Why Brightkite:
  Unlike Amazon 2014 reviews (quantized to UTC midnight, Δt multiples of 86,400s) or
  HetRec2011 Last.fm-2k (folksonomy artist tagging), Brightkite records physical
  point-of-interest (POI) check-ins with exact 1-second ISO-8601 timestamps
  (YYYY-MM-DDTHH:MM:SSZ), spanning sub-hour intra-outing hops, daily routines (~24h),
  and weekly/monthly revisits.

Next-venue transition protocol:
  Raw LBSN logs contain many consecutive stationary check-ins at the exact same venue
  (e.g. checking in at home/office repeatedly: ~68.5% immediate self-repeats), which
  would otherwise degenerate into trivial last-token copying. Following standard POI
  transition evaluation, consecutive check-ins at the identical venue are collapsed
  (i_t != i_{t-1}) while preserving non-consecutive revisits (e.g. Home -> Office -> Home).

Download (~57 MB .txt.gz from Stanford SNAP):
    mkdir -p data/brightkite
    wget -P data/brightkite https://snap.stanford.edu/data/loc-brightkite_totalCheckins.txt.gz

Schema (5 tab-separated columns, no header):
    user_id <TAB> ISO-8601_UTC_timestamp <TAB> latitude <TAB> longitude <TAB> location_id
"""
from __future__ import annotations

import gzip
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.data.ml1m import _make_synthetic, make_splits


def _find_brightkite_file(data_dir: str) -> Path:
    root = Path(data_dir)
    candidates = [
        root / "loc-brightkite_totalCheckins.txt.gz",
        root / "loc-brightkite_totalCheckins.txt",
        root / "brightkite_totalCheckins.txt.gz",
        root / "brightkite_totalCheckins.txt",
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        f"Brightkite check-ins file not found in {data_dir}.\n"
        "Download with:\n"
        "  mkdir -p data/brightkite\n"
        "  wget -P data/brightkite https://snap.stanford.edu/data/loc-brightkite_totalCheckins.txt.gz"
    )


def load_brightkite(
    data_dir: str = "data/brightkite",
    min_interactions: int = 5,
    min_item_freq: int = 50,
    max_events_per_user: int = 200,
    collapse_consecutive: bool = True,
    use_cache: bool = True,
) -> tuple[dict, int]:
    """
    Parse and filter Brightkite check-in transitions.

    Filtering steps:
      1. Drop malformed rows, empty location_ids, and SNAP's dummy all-zero
         location_id ('00000000000000000000000000000000').
      2. Sort chronologically per user and collapse consecutive stationary
         check-ins at the identical venue (keeping the transition arrival timestamp).
      3. Keep venues with >= min_item_freq transition visits across users.
      4. Filter user histories to valid venues (re-collapsing any newly adjacent
         identical venues), retain users with >= min_interactions transitions,
         and cap at the most recent `max_events_per_user` transitions.

    Returns (user_data, n_items) with items indexed 1..n_items (0 = padding).
    """
    path = _find_brightkite_file(data_dir)
    mode_tag = "consec" if collapse_consecutive else "raw"
    cache_path = (
        Path(data_dir)
        / f"cache_brightkite_{mode_tag}_ifreq{min_item_freq}_minu{min_interactions}"
          f"_maxev{max_events_per_user}.pt"
    )
    if use_cache and cache_path.exists():
        cached = torch.load(cache_path, weights_only=False)
        return cached["user_data"], int(cached["n_items"])

    raw: dict[str, list[tuple[str, str]]] = {}
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 5:
                continue
            uid, ts_str, loc = parts[0].strip(), parts[1].strip(), parts[4].strip()
            if not uid or not ts_str or not loc:
                continue
            if set(loc) == {"0"}:
                continue
            raw.setdefault(uid, []).append((ts_str, loc))

    collapsed_users: dict[str, list[tuple[str, str]]] = {}
    item_counts: dict[str, int] = {}
    for uid, evs in raw.items():
        evs.sort(key=lambda x: x[0])
        seq: list[tuple[str, str]] = []
        for ts_str, loc in evs:
            if collapse_consecutive and seq and seq[-1][1] == loc:
                continue
            if not collapse_consecutive and seq and seq[-1] == (ts_str, loc):
                continue
            seq.append((ts_str, loc))
            item_counts[loc] = item_counts.get(loc, 0) + 1
        if len(seq) >= min_interactions:
            collapsed_users[uid] = seq

    valid_items = {loc for loc, c in item_counts.items() if c >= min_item_freq}
    item_map = {orig: new for new, orig in enumerate(sorted(valid_items), start=1)}
    n_items = len(item_map)

    user_data: dict[str, dict] = {}
    for uid, seq in collapsed_users.items():
        items_u: list[int] = []
        ts_u: list[float] = []
        for ts_str, loc in seq:
            if loc not in item_map:
                continue
            item_id = item_map[loc]
            if collapse_consecutive and items_u and items_u[-1] == item_id:
                continue
            try:
                ts = datetime.fromisoformat(ts_str.replace("Z", "+00:00")).timestamp()
            except ValueError:
                continue
            items_u.append(item_id)
            ts_u.append(float(ts))

        if len(items_u) < min_interactions:
            continue
        if max_events_per_user > 0:
            items_u = items_u[-max_events_per_user:]
            ts_u = ts_u[-max_events_per_user:]

        user_data[uid] = {
            "items": items_u,
            "timestamps": ts_u,
        }

    if use_cache:
        torch.save({"user_data": user_data, "n_items": n_items}, cache_path)

    return user_data, n_items


def get_brightkite_loaders(
    data_dir: str = "data/brightkite",
    max_seq_len: int = 20,
    batch_size: int = 256,
    num_workers: int = 0,
    min_interactions: int = 5,
    min_item_freq: int = 50,
    max_events_per_user: int = 200,
    max_train_per_user: int = 50,
    synthetic: bool = False,
    synthetic_n_users: int = 500,
    synthetic_n_items: int = 200,
    pairwise_on_cpu: bool = True,
) -> tuple[DataLoader, DataLoader, DataLoader, int]:
    """Returns (train_loader, val_loader, test_loader, n_items)."""
    if synthetic:
        user_data, n_items = _make_synthetic(synthetic_n_users, synthetic_n_items, max_seq_len)
    else:
        user_data, n_items = load_brightkite(
            data_dir=data_dir,
            min_interactions=min_interactions,
            min_item_freq=min_item_freq,
            max_events_per_user=max_events_per_user,
        )

    train_ds, val_ds, test_ds = make_splits(
        user_data, max_seq_len, max_train_per_user, pairwise_on_cpu=pairwise_on_cpu
    )
    pin = torch.cuda.is_available()

    def make_loader(ds, shuffle: bool) -> DataLoader:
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

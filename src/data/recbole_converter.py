"""
Convert ML-1M ratings.dat to RecBole's atomic .inter format.

Output: data/recbole/ml-1m/ml-1m.inter
Header: user_id:token  item_id:token  timestamp:float

Usage:
    python src/data/recbole_converter.py --data-dir data/ml1m --out-dir data/recbole/ml-1m
"""
from __future__ import annotations

import argparse
from pathlib import Path


def convert(data_dir: str, out_dir: str, min_rating: float = 4.0, min_interactions: int = 5) -> None:
    ratings_path = Path(data_dir) / "ml-1m" / "ratings.dat"
    out_path = Path(out_dir) / "ml-1m.inter"
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    # Parse and filter
    raw: dict[str, list[tuple[float, str]]] = {}
    with open(ratings_path, encoding="latin-1") as f:
        for line in f:
            uid, mid, rating, ts = line.strip().split("::")
            if float(rating) < min_rating:
                continue
            raw.setdefault(uid, []).append((float(ts), mid))

    # Sort by timestamp, filter short sequences
    kept = {uid: sorted(rows) for uid, rows in raw.items() if len(rows) >= min_interactions}

    # Write inter file
    with open(out_path, "w") as f:
        f.write("user_id:token\titem_id:token\ttimestamp:float\n")
        for uid, rows in kept.items():
            for ts, mid in rows:
                f.write(f"{uid}\t{mid}\t{ts}\n")

    n_users = len(kept)
    n_interactions = sum(len(v) for v in kept.values())
    print(f"Written {out_path}")
    print(f"  Users: {n_users}  |  Interactions: {n_interactions:,}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/ml1m")
    p.add_argument("--out-dir", default="data/recbole/ml-1m")
    p.add_argument("--min-rating", type=float, default=4.0)
    args = p.parse_args()
    convert(args.data_dir, args.out_dir, args.min_rating)

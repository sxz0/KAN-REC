"""
Aggregate multi-seed results into mean ± std table.

Usage:
    python experiments/aggregate_results.py --save-dir saved
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


METRICS = ["HR@5", "HR@10", "HR@20", "NDCG@5", "NDCG@10", "NDCG@20"]
ENCODERS = ["none", "sinusoidal", "bucket", "kan"]
ENCODER_LABELS = {"none": "SASRec (no time)", "sinusoidal": "Sinusoidal", "bucket": "Bucket (TiSASRec)", "kan": "KAN (ours)"}


def load_results(save_dir: Path) -> dict[str, list[dict]]:
    results: dict[str, list[dict]] = defaultdict(list)
    for enc_dir in save_dir.iterdir():
        if not enc_dir.is_dir():
            continue
        for json_file in sorted(enc_dir.glob("results_seed*.json")):
            data = json.loads(json_file.read_text())
            results[data["encoder"]].append(data)
    return results


def summarise(runs: list[dict], metric: str) -> str:
    vals = [r[metric] for r in runs if metric in r]
    if not vals:
        return "—"
    if len(vals) == 1:
        return f"{vals[0]:.4f}"
    return f"{np.mean(vals):.4f} ±{np.std(vals):.4f}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--save-dir", default="saved",
                   help="Root results directory. For ML-1M pass 'saved' (reads saved/{enc}/); "
                        "for Amazon pass 'saved/amazon_beauty'.")
    p.add_argument("--dataset-label", default=None,
                   help="Label printed in the table header (e.g. 'ML-1M', 'Amazon Beauty')")
    args = p.parse_args()

    root = Path(args.save_dir)
    # Support both flat layout (saved/{enc}/) and nested (saved/ml1m/{enc}/)
    results = load_results(root)

    dataset_label = args.dataset_label or root.name.replace("_", " ").title()
    print(f"\nDataset: {dataset_label}")

    # Header
    col_w = 22
    header = f"{'Encoder':<22}" + "".join(f"{m:>18}" for m in METRICS) + f"{'Seeds':>8}"
    print("\n" + "=" * len(header))
    print(header)
    print("=" * len(header))

    for enc in ENCODERS:
        runs = results.get(enc, [])
        if not runs:
            continue
        label = ENCODER_LABELS.get(enc, enc)
        row = f"{label:<22}" + "".join(f"{summarise(runs, m):>18}" for m in METRICS) + f"{len(runs):>8}"
        print(row)

    print("=" * len(header))

    # Per-encoder latency and params
    print("\nLatency & parameters (median over seeds):")
    for enc in ENCODERS:
        runs = results.get(enc, [])
        if not runs:
            continue
        lat = np.median([r["latency_ms"] for r in runs])
        params = runs[0]["n_params"]
        print(f"  {ENCODER_LABELS.get(enc, enc):<22}  {lat:.2f} ms/batch   {params:,} params")
    print()


if __name__ == "__main__":
    main()

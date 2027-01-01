"""
Aggregate multi-seed results into unbiased mean ± sample std (`ddof=1`) tables
with paired two-sided t-test p-values.

Usage:
    python experiments/aggregate_results.py --save-dir saved/lastfm_trackb/lastfm
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import ttest_rel


METRICS = ["HR@5", "HR@10", "HR@20", "NDCG@10"]


def load_results(save_dir: Path) -> dict[str, list[dict]]:
    results: dict[str, list[dict]] = defaultdict(list)
    for enc_dir in sorted(save_dir.iterdir()):
        if not enc_dir.is_dir():
            continue
        for json_file in sorted(enc_dir.glob("results_seed*.json")):
            data = json.loads(json_file.read_text())
            key = data.get("run_tag") or enc_dir.name
            results[key].append(data)
    for k in results:
        results[k].sort(key=lambda r: r["seed"])
    return results


def summarise(runs: list[dict], metric: str) -> str:
    vals = [r[metric] for r in runs if metric in r]
    if not vals:
        return "—"
    if len(vals) == 1:
        return f"{vals[0]:.4f}"
    return f"{np.mean(vals):.4f}±{np.std(vals, ddof=1):.4f}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--save-dir", default="saved")
    p.add_argument("--ref", default="none", help="Reference run_tag for paired t-test on HR@10 & NDCG@10")
    p.add_argument("--dataset-label", default=None)
    args = p.parse_args()

    root = Path(args.save_dir)
    results = load_results(root)
    dataset_label = args.dataset_label or root.name
    print(f"\nDataset: {dataset_label}  (unbiased sample std, ddof=1)")

    header = (
        f"{'Run Tag':<22}"
        + "".join(f"{m:>17}" for m in METRICS)
        + f"{'EncParams':>11}{'Fwd(ms)':>10}{'Seeds':>7}{'p(HR10)':>10}"
    )
    print("=" * len(header))
    print(header)
    print("=" * len(header))

    ref_runs = {r["seed"]: r for r in results.get(args.ref, [])}

    for tag, runs in results.items():
        if not runs:
            continue
        enc_params = runs[0].get("n_enc_params", "—")
        lat = float(np.median([r["latency_ms"] for r in runs]))
        p_str = "—"
        if tag != args.ref and ref_runs:
            common = [s for s in (r["seed"] for r in runs) if s in ref_runs]
            if len(common) >= 2:
                a = np.array([next(r["HR@10"] for r in runs if r["seed"] == s) for s in common])
                b = np.array([ref_runs[s]["HR@10"] for s in common])
                if not np.allclose(a, b):
                    _, pval = ttest_rel(a, b)
                    p_str = f"{pval:.3f}"
        row = (
            f"{tag:<22}"
            + "".join(f"{summarise(runs, m):>17}" for m in METRICS)
            + f"{str(enc_params):>11}{lat:>10.2f}{len(runs):>7}{p_str:>10}"
        )
        print(row)
    print("=" * len(header))


if __name__ == "__main__":
    main()

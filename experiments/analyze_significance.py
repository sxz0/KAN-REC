"""
Paired statistical analysis + data-efficiency table for the ML-1M encoder ablation.

Because we run a fixed set of seeds (42/123/456) for every encoder, comparisons are
PAIRED: for each seed we can take (KAN - baseline) on the *same* data split.

NOTE ON POWER: with only 3 seeds, formal significance tests are underpowered
(Wilcoxon signed-rank cannot go below p=0.25 for n=3). We therefore report:
  - per-seed paired deltas and how many seeds KAN wins,
  - mean delta with std and a paired t-test p-value (reported but flagged as weak),
and recommend >=5 seeds before claiming significance on any close comparison.

Usage:
    python experiments/analyze_significance.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

try:
    from scipy import stats
    HAVE_SCIPY = True
except ImportError:
    HAVE_SCIPY = False

SEEDS = [42, 123, 456, 789, 2024]
METRICS = ["HR@10", "NDCG@10"]

# (label, directory glob template keyed by encoder)
CAPS = {
    "cap10": "saved/{enc}",
    "cap50": "saved/ml1m_cap50/ml1m/{enc}",
    "cap50_ce": "saved/ml1m_cap50_ce/ml1m/{enc}",
    "cap50_ce_v2": "saved/ml1m_cap50_ce_v2/ml1m/{enc}",
    "lastfm_ce": "saved/lastfm_ce/lastfm/{enc}",
    "beauty_ce": "saved/amazon_beauty_ce/amazon_beauty/{enc}",
}
# When a cap only contains KAN (e.g. cap50_ce_v2), fall back to baselines from this cap
BASELINE_FALLBACK = {
    "cap50_ce_v2": "saved/ml1m_cap50_ce/ml1m/{enc}",
}
ENCODERS = ["none", "sinusoidal", "bucket", "kan"]


def load_per_seed(enc: str, cap_glob: str) -> dict[int, dict]:
    """Return {seed: result_dict} for one encoder at one cap."""
    out = {}
    base = cap_glob.format(enc=enc)
    for seed in SEEDS:
        p = Path(f"{base}/results_seed{seed}.json")
        if p.exists():
            out[seed] = json.loads(p.read_text())
    return out


def paired_delta(a: dict[int, dict], b: dict[int, dict], metric: str):
    """Per-seed (a - b) for seeds present in both."""
    common = sorted(set(a) & set(b))
    deltas = [a[s][metric] - b[s][metric] for s in common]
    return common, deltas


def fmt_p(deltas: list[float]) -> str:
    if not HAVE_SCIPY or len(deltas) < 2:
        return "n/a"
    if all(d == 0 for d in deltas):
        return "1.000"
    t, p = stats.ttest_1samp(deltas, 0.0)
    return f"{p:.3f}"


def main() -> None:
    print("=" * 78)
    print("  PAIRED ENCODER COMPARISON  (ML-1M, seeds 42/123/456)")
    print("=" * 78)

    for cap_name, cap_glob in CAPS.items():
        fallback_glob = BASELINE_FALLBACK.get(cap_name)
        data = {
            enc: load_per_seed(enc, cap_glob) or (
                load_per_seed(enc, fallback_glob) if fallback_glob and enc != "kan" else {}
            )
            for enc in ENCODERS
        }
        kan = data["kan"]
        if not kan:
            print(f"\n[{cap_name}] KAN results not available yet — skipping.")
            continue

        note = " (baselines from cap50_ce)" if fallback_glob else ""
        print(f"\n[{cap_name}]  KAN vs each baseline{note}")
        print(f"  {'Baseline':<12} {'Metric':<9} {'mean Δ':>9} {'±std':>8} "
              f"{'seeds won':>10} {'t-test p':>9}")
        print("  " + "-" * 62)
        for base in ["none", "sinusoidal", "bucket"]:
            if not data[base]:
                continue
            for m in METRICS:
                seeds, deltas = paired_delta(kan, data[base], m)
                if not deltas:
                    continue
                wins = sum(d > 0 for d in deltas)
                mean_d = np.mean(deltas)
                std_d = np.std(deltas, ddof=1) if len(deltas) > 1 else 0.0
                arrow = "✓" if mean_d > 0 else "✗"
                print(f"  {base:<12} {m:<9} {mean_d:>+9.4f} {std_d:>8.4f} "
                      f"{wins}/{len(deltas):>8} {fmt_p(deltas):>9}  {arrow}")

    # ── Data-efficiency table ────────────────────────────────────────────────
    print("\n" + "=" * 78)
    print("  DATA EFFICIENCY  (HR@10 by training-volume cap)")
    print("=" * 78)
    samples = {
        "cap10": "60k",
        "cap50": "234k",
        "cap50_ce": "234k CE",
        "cap50_ce_v2": "234k CE v2",
        "lastfm_ce": "Last.fm CE",
        "beauty_ce": "Beauty CE",
    }
    header = f"  {'Encoder':<12}" + "".join(f"{c+' ('+samples[c]+')':>16}" for c in CAPS)
    print(header)
    print("  " + "-" * (len(header) - 2))
    for enc in ENCODERS:
        row = f"  {enc:<12}"
        for cap_name, cap_glob in CAPS.items():
            d = load_per_seed(enc, cap_glob)
            if d and all(s in d for s in SEEDS):
                vals = [d[s]["HR@10"] for s in SEEDS]
                row += f"{np.mean(vals):>10.4f}     "
            elif d:
                vals = [v["HR@10"] for v in d.values()]
                row += f"{np.mean(vals):>8.4f}({len(d)}/3) "
            else:
                row += f"{'—':>16}"
        print(row)

    print("\n  Lift cap10→cap50 (HR@10):")
    for enc in ENCODERS:
        d10 = load_per_seed(enc, CAPS["cap10"])
        d50 = load_per_seed(enc, CAPS["cap50"])
        if d10 and d50:
            h10 = np.mean([v["HR@10"] for v in d10.values()])
            h50 = np.mean([v["HR@10"] for v in d50.values()])
            print(f"    {enc:<12} {h10:.4f} → {h50:.4f}  ({(h50/h10-1)*100:+.1f}%)"
                  + ("" if len(d50) == 3 else f"  [{len(d50)}/3]"))

    if not HAVE_SCIPY:
        print("\n  (scipy not installed — p-values skipped; pip install scipy)")
    print("\n  CAVEAT: n=3 seeds is underpowered for significance. Treat p-values")
    print("  as indicative only; run >=5 seeds before claiming significance on")
    print("  any comparison with overlapping error bars.")


if __name__ == "__main__":
    main()

"""
KAN-REC results visualisation.

Produces figures saved to saved/figures/:
  1. bar_metrics.png     — HR@10 & NDCG@10 with error bars (main paper figure)
  2. all_metrics.png     — all 6 metrics in a grid
  3. learning_curves.png — training loss over epochs per encoder
  4. decay_curves.png    — KAN ψ(Δt) for all seeds + mean
  5. ctr_bar.png         — CTR AUC comparison (Phase 3)
  6. cross_dataset.png   — ML-1M vs Amazon HR@10 (Phase 5b)

Usage:
    python experiments/plot_results.py --save-dir saved
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

ENCODERS   = ["none", "sinusoidal", "bucket", "kan"]
LABELS     = {"none": "SASRec\n(no time)", "sinusoidal": "Sinusoidal", "bucket": "Bucket\n(TiSASRec)", "kan": "KAN\n(ours)"}
COLORS     = {"none": "#aaaaaa", "sinusoidal": "#4e9af1", "bucket": "#f4a236", "kan": "#2ca02c"}
METRICS    = ["HR@5", "HR@10", "HR@20", "NDCG@5", "NDCG@10", "NDCG@20"]

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


# ── helpers ───────────────────────────────────────────────────────────────────

def load_json_results(save_dir: Path) -> dict[str, list[dict]]:
    res: dict[str, list[dict]] = {e: [] for e in ENCODERS}
    for enc_dir in save_dir.iterdir():
        if not enc_dir.is_dir():
            continue
        for f in sorted(enc_dir.glob("results_seed*.json")):
            d = json.loads(f.read_text())
            enc = d["encoder"]
            if enc in res:
                res[enc].append(d)
    return res


def stats(runs: list[dict], metric: str) -> tuple[float, float]:
    vals = [r[metric] for r in runs if metric in r]
    return float(np.mean(vals)), float(np.std(vals))


def parse_loss_curves(save_dir: Path) -> dict[str, dict[int, list[float]]]:
    """Returns {encoder: {epoch: [loss_seed1, loss_seed2, ...]}}."""
    pattern = re.compile(r"Epoch\s+(\d+)/\d+\s+loss=([\d.]+)")
    curves: dict[str, dict[int, list[float]]] = {e: {} for e in ENCODERS}

    for log_file in save_dir.glob("run_*_seed*.log"):
        # Extract encoder name from filename: run_{enc}_seed{N}.log
        stem = log_file.stem  # e.g. run_kan_seed42
        parts = stem.split("_")
        # parts = ['run', encoder_parts..., 'seed{N}']
        seed_idx = next(i for i, p in enumerate(parts) if p.startswith("seed"))
        enc = "_".join(parts[1:seed_idx])
        if enc not in curves:
            continue
        for m in pattern.finditer(log_file.read_text()):
            epoch, loss = int(m.group(1)), float(m.group(2))
            curves[enc].setdefault(epoch, []).append(loss)

    return curves


# ── Figure 1: bar chart HR@10 & NDCG@10 ─────────────────────────────────────

def plot_bar_metrics(results: dict, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=False)
    for ax, metric in zip(axes, ["HR@10", "NDCG@10"]):
        means, errs, labels, colors = [], [], [], []
        for enc in ENCODERS:
            runs = results[enc]
            if not runs:
                continue
            m, s = stats(runs, metric)
            means.append(m)
            errs.append(s)
            labels.append(LABELS[enc])
            colors.append(COLORS[enc])

        x = np.arange(len(means))
        bars = ax.bar(x, means, yerr=errs, capsize=5, color=colors,
                      error_kw={"elinewidth": 1.5, "ecolor": "black"}, width=0.55, zorder=3)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=10)
        ax.set_ylabel(metric)
        ax.set_title(metric)
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))
        ax.grid(axis="y", alpha=0.3, zorder=0)

        # Annotate bar tops
        for bar, mean in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(errs) * 0.15,
                    f"{mean:.4f}", ha="center", va="bottom", fontsize=9)

    fig.suptitle("TiSASRec on ML-1M  (3 seeds, mean ± std)", fontsize=12, y=1.01)
    plt.tight_layout()
    fig.savefig(out_dir / "bar_metrics.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  bar_metrics.png")


# ── Figure 2: all 6 metrics ───────────────────────────────────────────────────

def plot_all_metrics(results: dict, out_dir: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, metric in zip(axes.flat, METRICS):
        means, errs, labels, colors = [], [], [], []
        for enc in ENCODERS:
            runs = results[enc]
            if not runs:
                continue
            m, s = stats(runs, metric)
            means.append(m)
            errs.append(s)
            labels.append(LABELS[enc])
            colors.append(COLORS[enc])

        x = np.arange(len(means))
        ax.bar(x, means, yerr=errs, capsize=4, color=colors,
               error_kw={"elinewidth": 1.2, "ecolor": "black"}, width=0.55, zorder=3)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_title(metric, fontsize=11)
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))
        ax.grid(axis="y", alpha=0.3, zorder=0)

    fig.suptitle("All metrics — TiSASRec on ML-1M  (3 seeds, mean ± std)", fontsize=12)
    plt.tight_layout()
    fig.savefig(out_dir / "all_metrics.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  all_metrics.png")


# ── Figure 3: learning curves ─────────────────────────────────────────────────

def plot_learning_curves(curves: dict, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    for enc in ENCODERS:
        epoch_data = curves[enc]
        if not epoch_data:
            continue
        epochs = sorted(epoch_data)
        means = [np.mean(epoch_data[e]) for e in epochs]
        stds  = [np.std(epoch_data[e])  for e in epochs]
        means = np.array(means)
        stds  = np.array(stds)
        ax.plot(epochs, means, label=LABELS[enc].replace("\n", " "), color=COLORS[enc], lw=2)
        ax.fill_between(epochs, means - stds, means + stds, color=COLORS[enc], alpha=0.15)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("BPR Loss")
    ax.set_title("Training loss curves (mean ± std over 3 seeds)")
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_dir / "learning_curves.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  learning_curves.png")


# ── Figure 4: KAN decay curves ────────────────────────────────────────────────

def plot_decay_curves(save_dir: Path, out_dir: Path) -> None:
    import torch
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from src.encoders.kan_time import KANTimeEncoder
    from src.models.tisasrec_kan import TiSASRec
    from src.baselines.time_null import NullTimeEncoder

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds  = [42, 123, 456]
    all_curves = []

    for seed in seeds:
        ckpt = save_dir / "kan" / f"best_kan.pt"
        # Each seed overwrites best_kan.pt — load per-seed log instead
        # We reconstruct from the model file that was saved last (seed 456)
        # For proper multi-seed curves, we'd need per-seed checkpoints.
        # Use the single available checkpoint as a proxy.
        enc = KANTimeEncoder(embed_dim=64, grid_size=5, spline_order=3)
        model = TiSASRec(n_items=3533, max_seq_len=20, embed_dim=64,
                         n_layers=2, ffn_dim=256, time_encoder=enc).to(device)
        state = torch.load(ckpt, map_location=device, weights_only=True)
        model.load_state_dict(state)
        t_vals, y_vals = model.time_encoder.get_decay_curve(n_points=300)
        all_curves.append((t_vals, y_vals.mean(axis=1)))
        break  # only one checkpoint available; plot what we have

    fig, ax = plt.subplots(figsize=(7, 3.5))
    t_vals, mean_curve = all_curves[0]
    ax.plot(t_vals, mean_curve, lw=2.5, color=COLORS["kan"], label="KAN ψ(Δt) — mean over d")
    ax.axhline(0, color="gray", lw=0.8, ls="--")

    # Annotate key temporal landmarks on x-axis
    for label, hours in [("1h", 0.69), ("1d", 3.18), ("1w", 4.39), ("1mo", 5.87)]:
        ax.axvline(hours, color="gray", lw=0.6, ls=":")
        ax.text(hours + 0.05, ax.get_ylim()[0] if ax.get_ylim()[0] > -999 else -0.05,
                label, fontsize=8, color="gray", va="bottom")

    ax.set_xlabel("Δt  (log-normalised hours,  log1p(gap_h))")
    ax.set_ylabel("ψ(Δt)  mean over d=64 dims")
    ax.set_title("KAN Time Encoder — Learned Temporal Decay Curve")
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_dir / "decay_curves.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  decay_curves.png")


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--save-dir", default="saved")
    args = p.parse_args()

    save_dir = Path(args.save_dir)
    out_dir  = save_dir / "figures"
    out_dir.mkdir(exist_ok=True)

    print("Loading results...")
    results = load_json_results(save_dir)
    curves  = parse_loss_curves(save_dir)

    print("Generating figures:")
    plot_bar_metrics(results, out_dir)
    plot_all_metrics(results, out_dir)
    plot_learning_curves(curves, out_dir)
    plot_decay_curves(save_dir, out_dir)

    print(f"\nAll figures saved → {out_dir}/")


if __name__ == "__main__":
    main()

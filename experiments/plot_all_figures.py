"""
Generate all paper figures from saved results.

Outputs to saved/figures/:
  fig1_seq_ml1m.png       Sequential rec on ML-1M (bar + error bars)
  fig2_seq_amazon.png     Sequential rec on Amazon Beauty
  fig3_ctr.png            CTR on Criteo 200k
  fig4_ablation.png       Grid × order heatmap
  fig5_cross_dataset.png  ML-1M vs Amazon HR@10 grouped comparison
  fig6_learning_curves.png Training loss curves (ML-1M)
  fig7_decay_curve.png    KAN ψ(Δt) learned temporal curve

Usage:
    python experiments/plot_all_figures.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

OUT_DIR = Path("saved/figures")
OUT_DIR.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
})

# ── palette ───────────────────────────────────────────────────────────────────
ENC_ORDER  = ["none", "sinusoidal", "bucket", "kan"]
ENC_LABEL  = {
    "none":       "SASRec\n(no time)",
    "sinusoidal": "Sinusoidal",
    "bucket":     "Bucket\n(TiSASRec)",
    "kan":        "KAN\n(ours)",
}
ENC_COLOR  = {
    "none":       "#aaaaaa",
    "sinusoidal": "#4e9af1",
    "bucket":     "#f4a236",
    "kan":        "#2ca02c",
}

CTR_ORDER  = ["raw_deepmlp", "raw_deepkan", "kan_deepkan", "kan_deepmlp"]
CTR_LABEL  = {
    "raw_deepmlp": "Raw + MLP",
    "raw_deepkan": "Raw + KAN\n(ours)",
    "kan_deepkan": "KAN enc\n+ KAN deep",
    "kan_deepmlp": "KAN enc\n+ MLP",
}
CTR_COLOR  = {
    "raw_deepmlp": "#aaaaaa",
    "raw_deepkan": "#2ca02c",
    "kan_deepkan": "#4e9af1",
    "kan_deepmlp": "#f4a236",
}


# ── helpers ───────────────────────────────────────────────────────────────────

def load_enc_results(base: Path) -> dict[str, list[dict]]:
    res = {}
    for enc in ENC_ORDER:
        files = sorted(base.glob(f"{enc}/results_seed*.json"))
        res[enc] = [json.loads(f.read_text()) for f in files]
    return res


def mean_std(runs: list[dict], key: str) -> tuple[float, float]:
    vals = [r[key] for r in runs if key in r]
    if not vals:
        return 0.0, 0.0
    return float(np.mean(vals)), float(np.std(vals))


def bar_pair(ax1, ax2, results, enc_order, enc_label, enc_color,
             m1="HR@10", m2="NDCG@10", title=""):
    for ax, metric in ((ax1, m1), (ax2, m2)):
        means, errs, labels, colors = [], [], [], []
        for enc in enc_order:
            runs = results.get(enc, [])
            if not runs:
                continue
            m, s = mean_std(runs, metric)
            means.append(m); errs.append(s)
            labels.append(enc_label[enc]); colors.append(enc_color[enc])

        x = np.arange(len(means))
        bars = ax.bar(x, means, yerr=errs, capsize=5, color=colors,
                      error_kw={"elinewidth": 1.5, "ecolor": "#333333"},
                      width=0.55, zorder=3)
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
        ax.set_title(metric, fontsize=11)
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))
        ax.grid(axis="y", alpha=0.25, zorder=0)
        for bar, mv in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + max(errs) * 0.18 + 5e-5,
                    f"{mv:.4f}", ha="center", va="bottom", fontsize=8)
    if title:
        ax1.figure.suptitle(title, fontsize=12, y=1.01)


# ── Figure 1 — ML-1M sequential rec ──────────────────────────────────────────

def fig1_seq_ml1m():
    results = load_enc_results(Path("saved"))
    # also load RecBole references
    sasrec_files = sorted(Path("saved/sasrec").glob("results_seed*.json"))
    bert4rec_files = sorted(Path("saved/ml1m/bert4rec").glob("results_seed*.json"))
    sasrec_hr10  = np.mean([json.loads(f.read_text())["HR@10"]   for f in sasrec_files])  if sasrec_files  else None
    bert4rec_hr10= np.mean([json.loads(f.read_text())["HR@10"]   for f in bert4rec_files]) if bert4rec_files else None
    sasrec_nd10  = np.mean([json.loads(f.read_text())["NDCG@10"] for f in sasrec_files])  if sasrec_files  else None
    bert4rec_nd10= np.mean([json.loads(f.read_text())["NDCG@10"] for f in bert4rec_files]) if bert4rec_files else None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    bar_pair(ax1, ax2, results, ENC_ORDER, ENC_LABEL, ENC_COLOR,
             title="Sequential Recommendation — MovieLens-1M  (3 seeds, mean ± std)")

    for ax, ref_sasrec, ref_bert in [(ax1, sasrec_hr10, bert4rec_hr10),
                                      (ax2, sasrec_nd10, bert4rec_nd10)]:
        if ref_sasrec:
            ax.axhline(ref_sasrec, color="#888", lw=1.2, ls="--",
                       label=f"SASRec RecBole ({ref_sasrec:.4f})")
        if ref_bert:
            ax.axhline(ref_bert, color="#555", lw=1.2, ls=":",
                       label=f"BERT4Rec RecBole ({ref_bert:.4f})")
        ax.legend(fontsize=7.5, loc="upper left")

    plt.tight_layout()
    out = OUT_DIR / "fig1_seq_ml1m.png"
    fig.savefig(out, bbox_inches="tight"); plt.close()
    print(f"  {out.name}")


# ── Figure 2 — Amazon Beauty sequential rec ───────────────────────────────────

def fig2_seq_amazon():
    results = load_enc_results(Path("saved/amazon_beauty"))
    sasrec_files = sorted(Path("saved/amazon_beauty/sasrec").glob("results_seed*.json"))
    sasrec_hr10 = np.mean([json.loads(f.read_text())["HR@10"]   for f in sasrec_files]) if sasrec_files else None
    sasrec_nd10 = np.mean([json.loads(f.read_text())["NDCG@10"] for f in sasrec_files]) if sasrec_files else None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    bar_pair(ax1, ax2, results, ENC_ORDER, ENC_LABEL, ENC_COLOR,
             title="Sequential Recommendation — Amazon Beauty  (3 seeds, mean ± std)")

    for ax, ref in [(ax1, sasrec_hr10), (ax2, sasrec_nd10)]:
        if ref:
            ax.axhline(ref, color="#888", lw=1.2, ls="--",
                       label=f"SASRec RecBole ({ref:.4f})")
            ax.legend(fontsize=7.5, loc="upper left")

    plt.tight_layout()
    out = OUT_DIR / "fig2_seq_amazon.png"
    fig.savefig(out, bbox_inches="tight"); plt.close()
    print(f"  {out.name}")


# ── Figure 3 — CTR on Criteo ─────────────────────────────────────────────────

def fig3_ctr():
    ctr_results = {}
    for combo in CTR_ORDER:
        files = sorted(Path("saved").glob(f"{combo}/results_seed*.json"))
        ctr_results[combo] = [json.loads(f.read_text()) for f in files]

    fig, ax = plt.subplots(figsize=(7, 4))
    means, errs, labels, colors = [], [], [], []
    for combo in CTR_ORDER:
        runs = ctr_results[combo]
        if not runs:
            continue
        m, s = mean_std(runs, "AUC")
        means.append(m); errs.append(s)
        labels.append(CTR_LABEL[combo]); colors.append(CTR_COLOR[combo])

    x = np.arange(len(means))
    bars = ax.bar(x, means, yerr=errs, capsize=5, color=colors,
                  error_kw={"elinewidth": 1.5, "ecolor": "#333333"},
                  width=0.5, zorder=3)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Test AUC")
    ax.set_ylim(0.45, 0.76)
    ax.set_title("CTR Prediction — Criteo 200k  (3 seeds, mean ± std)", fontsize=12)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))
    ax.grid(axis="y", alpha=0.25, zorder=0)
    for bar, mv, ev in zip(bars, means, errs):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + ev + 0.003,
                f"{mv:.4f}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    out = OUT_DIR / "fig3_ctr.png"
    fig.savefig(out, bbox_inches="tight"); plt.close()
    print(f"  {out.name}")


# ── Figure 4 — Ablation heatmap ───────────────────────────────────────────────

def fig4_ablation():
    files = sorted(Path("saved/ablation_kan").glob("*.json"))
    if not files:
        print("  fig4_ablation.png SKIPPED (no data)"); return

    data = [json.loads(f.read_text()) for f in files]
    grids  = sorted(set(d["grid_size"]    for d in data))
    orders = sorted(set(d["spline_order"] for d in data))
    matrix = np.zeros((len(grids), len(orders)))
    for d in data:
        i = grids.index(d["grid_size"])
        j = orders.index(d["spline_order"])
        matrix[i, j] = d["NDCG@10"]

    fig, ax = plt.subplots(figsize=(6, 4.5))
    im = ax.imshow(matrix, cmap="YlGn", aspect="auto",
                   vmin=matrix.min() * 0.98, vmax=matrix.max() * 1.01)
    plt.colorbar(im, ax=ax, label="NDCG@10")
    ax.set_xticks(range(len(orders))); ax.set_xticklabels([f"order={o}" for o in orders])
    ax.set_yticks(range(len(grids)));  ax.set_yticklabels([f"grid={g}" for g in grids])
    ax.set_title("KAN Time Encoder — Hyperparameter Sensitivity\n(NDCG@10, 1 seed, 30 epochs)", fontsize=11)

    best_val = matrix.max()
    for i in range(len(grids)):
        for j in range(len(orders)):
            v = matrix[i, j]
            weight = "bold" if v == best_val else "normal"
            ax.text(j, i, f"{v:.4f}", ha="center", va="center",
                    fontsize=10, fontweight=weight,
                    color="white" if v > (matrix.min() + best_val) / 2 else "black")

    plt.tight_layout()
    out = OUT_DIR / "fig4_ablation.png"
    fig.savefig(out, bbox_inches="tight"); plt.close()
    print(f"  {out.name}")


# ── Figure 5 — Cross-dataset comparison ──────────────────────────────────────

def fig5_cross_dataset():
    ml1m_res  = load_enc_results(Path("saved"))
    amzn_res  = load_enc_results(Path("saved/amazon_beauty"))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=False)
    titles = ["ML-1M", "Amazon Beauty"]
    all_res = [ml1m_res, amzn_res]

    for ax, res, title in zip(axes, all_res, titles):
        means, errs, labels, colors = [], [], [], []
        for enc in ENC_ORDER:
            runs = res.get(enc, [])
            if not runs:
                continue
            m, s = mean_std(runs, "HR@10")
            means.append(m); errs.append(s)
            labels.append(ENC_LABEL[enc]); colors.append(ENC_COLOR[enc])

        x = np.arange(len(means))
        bars = ax.bar(x, means, yerr=errs, capsize=5, color=colors,
                      error_kw={"elinewidth": 1.5, "ecolor": "#333333"},
                      width=0.55, zorder=3)
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylabel("HR@10"); ax.set_title(title, fontsize=12)
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))
        ax.grid(axis="y", alpha=0.25, zorder=0)
        for bar, mv in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + max(errs) * 0.18 + 1e-4,
                    f"{mv:.4f}", ha="center", va="bottom", fontsize=8)

    fig.suptitle("HR@10 Across Datasets  (3 seeds, mean ± std)", fontsize=12, y=1.01)
    plt.tight_layout()
    out = OUT_DIR / "fig5_cross_dataset.png"
    fig.savefig(out, bbox_inches="tight"); plt.close()
    print(f"  {out.name}")


# ── Figure 6 — ML-1M learning curves ─────────────────────────────────────────

def fig6_learning_curves():
    pattern = re.compile(r"Epoch\s+(\d+)/\d+\s+loss=([\d.]+)")
    curves: dict[str, dict[int, list[float]]] = {e: {} for e in ENC_ORDER}

    for log_file in Path("saved").glob("run_*_seed*.log"):
        stem = log_file.stem
        parts = stem.split("_")
        seed_idx = next((i for i, p in enumerate(parts) if p.startswith("seed")), None)
        if seed_idx is None:
            continue
        enc = "_".join(parts[1:seed_idx])
        if enc not in curves:
            continue
        for m in pattern.finditer(log_file.read_text(errors="ignore")):
            epoch, loss = int(m.group(1)), float(m.group(2))
            curves[enc].setdefault(epoch, []).append(loss)

    has_data = any(curves[e] for e in ENC_ORDER)
    if not has_data:
        print("  fig6_learning_curves.png SKIPPED (no log files)"); return

    fig, ax = plt.subplots(figsize=(8, 4))
    for enc in ENC_ORDER:
        epoch_data = curves[enc]
        if not epoch_data:
            continue
        epochs = sorted(epoch_data)
        means = np.array([np.mean(epoch_data[e]) for e in epochs])
        stds  = np.array([np.std(epoch_data[e])  for e in epochs])
        ax.plot(epochs, means, label=ENC_LABEL[enc].replace("\n", " "),
                color=ENC_COLOR[enc], lw=2)
        ax.fill_between(epochs, means - stds, means + stds,
                         color=ENC_COLOR[enc], alpha=0.15)

    ax.set_xlabel("Epoch"); ax.set_ylabel("BPR Loss")
    ax.set_title("Training Loss — ML-1M  (mean ± std over 3 seeds)", fontsize=12)
    ax.legend(fontsize=10); ax.grid(alpha=0.25)
    plt.tight_layout()
    out = OUT_DIR / "fig6_learning_curves.png"
    fig.savefig(out, bbox_inches="tight"); plt.close()
    print(f"  {out.name}")


# ── Figure 7 — KAN time decay curve ──────────────────────────────────────────

def fig7_decay_curve():
    import torch
    from src.encoders.kan_time import KANTimeEncoder
    from src.models.tisasrec_kan import TiSASRec

    ckpt = Path("saved/kan/best_kan.pt")
    if not ckpt.exists():
        print("  fig7_decay_curve.png SKIPPED (no checkpoint)"); return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    enc = KANTimeEncoder(embed_dim=64, grid_size=5, spline_order=3)
    model = TiSASRec(n_items=3533, max_seq_len=20, embed_dim=64,
                     n_layers=2, ffn_dim=256, time_encoder=enc).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    model.eval()

    t_vals, y_vals = model.time_encoder.get_decay_curve(n_points=400)
    mean_curve = y_vals.mean(axis=1)
    # per-dim monotone classification
    diffs = np.diff(y_vals, axis=0)
    frac_dec = (diffs < 0).mean(axis=0)
    dec_mask = frac_dec > 0.85
    inc_mask = frac_dec < 0.15

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # Left: mean curve with landmarks
    ax1.plot(t_vals, mean_curve, lw=2.5, color=ENC_COLOR["kan"])
    ax1.axhline(0, color="#aaa", lw=0.8, ls="--")
    for label, h in [("1h", 0.693), ("1d", 3.178), ("1w", 4.394), ("1mo", 5.867)]:
        ax1.axvline(h, color="#bbb", lw=0.7, ls=":")
        ax1.text(h + 0.05, ax1.get_ylim()[1] * 0.92 if ax1.get_ylim()[1] > 0 else 0.05,
                 label, fontsize=8, color="#888")
    ax1.set_xlabel("Δt  [log1p(gap_hours)]")
    ax1.set_ylabel("ψ(Δt) — mean over 64 dims")
    ax1.set_title("Learned Temporal Decay Curve", fontsize=11)
    ax1.grid(alpha=0.25)

    # Right: per-dim heatmap (subset of dims)
    n_show = min(32, y_vals.shape[1])
    im = ax2.imshow(y_vals[:, :n_show].T, aspect="auto", cmap="RdBu_r",
                    extent=[t_vals[0], t_vals[-1], 0, n_show])
    plt.colorbar(im, ax=ax2, shrink=0.8, label="activation")
    ax2.set_xlabel("Δt  [log1p(gap_hours)]")
    ax2.set_ylabel("Embedding dimension")
    ax2.set_title(f"Per-dimension responses\n"
                  f"({dec_mask.sum()} decr · {inc_mask.sum()} incr · "
                  f"{(~dec_mask & ~inc_mask).sum()} mixed)", fontsize=10)

    fig.suptitle("KAN Time Encoder ψ(Δt) — ML-1M", fontsize=12, y=1.01)
    plt.tight_layout()
    out = OUT_DIR / "fig7_decay_curve.png"
    fig.savefig(out, bbox_inches="tight"); plt.close()
    print(f"  {out.name}")


# ── main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Generating figures → saved/figures/\n")
    fig1_seq_ml1m()
    fig2_seq_amazon()
    fig3_ctr()
    fig4_ablation()
    fig5_cross_dataset()
    fig6_learning_curves()
    fig7_decay_curve()
    print("\nDone.")

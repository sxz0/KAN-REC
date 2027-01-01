"""
Generate publication-ready Track B figures for the arXiv paper (`paper/figures/`).

Figures produced:
  1. fig_depth_laws.png       : 3-panel multi-seed identifiable KAN temporal laws
                                (a) ML-1M 2-layer, (b) Brightkite 2-layer circadian/weekly peaks,
                                (c) Last.fm-2k 4-head bipolar head specialisation
  2. fig_ce_sensitivity.png   : Full-softmax CE G × κ sensitivity heatmaps (NDCG@10 & HR@10)
  3. fig_pareto_tradeoff.png  : Parameter & latency efficiency + iso-parameter Bucket(H=10) comparison
  4. fig_net_effective.png    : Verification of net effective bias a_eff^(l)(Δt) in KAN (ψ+b)
                                across ML-1M, Brightkite, and Last.fm-2k (multi-seed mean ± SD)
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments.symbolic_extraction import (
    _get_val_loader,
    _load_model_from_ckpt,
    compute_net_effective_layer_bias,
)
from src.data.ml1m import normalise_delta_t

ROOT = Path(__file__).resolve().parent.parent
OUT_SAVED = ROOT / "saved" / "figures"
OUT_PAPER = ROOT / "paper" / "figures"
OUT_SAVED.mkdir(parents=True, exist_ok=True)
OUT_PAPER.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.size": 10.5,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 200,
    }
)


def _save_both(fig: plt.Figure, filename: str) -> None:
    for d in (OUT_SAVED, OUT_PAPER):
        fig.savefig(d / filename, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {filename} -> saved/figures/ and paper/figures/")


def _landmarks(ax, t_min: float, t_max: float, y_pos: float, va: str = "bottom") -> None:
    for lbl, secs in [("1h", 3600.0), ("1d", 86400.0), ("1w", 7 * 86400.0), ("1mo", 30 * 86400.0)]:
        h = float(normalise_delta_t(np.array(secs)))
        if t_min <= h <= t_max:
            ax.axvline(h, color="#cccccc", lw=0.9, ls=":")
            ax.text(h + 0.06, y_pos, lbl, fontsize=8, color="#666666", va=va)


def _extract_identifiable_curves(ckpt_glob: str, n_heads: int = 1, n_points: int = 400):
    paths = sorted(glob.glob(str(ROOT / ckpt_glob)))
    if not paths:
        raise FileNotFoundError(f"No checkpoints for {ckpt_glob}")
    models = [_load_model_from_ckpt(Path(p), torch.device("cpu"), n_heads=n_heads)[0] for p in paths]
    kmins, kmaxs = [], []
    for m in models:
        ref = m.time_encoder.bias_spline
        order = ref.spline_order
        kmins.append(float(ref.grid[0, order].item()))
        kmaxs.append(float(ref.grid[0, -(order + 1)].item()))
    t_min = max(float(normalise_delta_t(np.array(0.0))), max(kmins)) + 1e-3
    t_max = min(kmaxs) - 1e-3
    t_vals = np.linspace(t_min, t_max, n_points)

    curves = []
    for m in models:
        _, b = m.time_encoder.get_bias_curve(n_points=n_points, t_min=t_min, t_max=t_max)
        if b.ndim == 1:
            b = (b - b[0])[:, None, None]
        else:
            b = b - b[0:1]
            if b.shape[2] > 1:
                bs = np.zeros_like(b)
                for li in range(b.shape[1]):
                    order = np.argsort(b[-1, li, :])
                    bs[:, li, :] = b[:, li, order]
                b = bs
        curves.append(b)
    arr = np.stack(curves, axis=0)  # (S, P, L, H)
    return t_vals, arr.mean(axis=0), arr.std(axis=0, ddof=1) if arr.shape[0] > 1 else np.zeros_like(arr[0]), arr.shape[0]


def plot_hero_depth_laws() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.35))

    # (a) MovieLens-1M 2-layer identifiable KAN (b_l)
    ax = axes[0]
    t, m, s, n = _extract_identifiable_curves(
        "saved/trackb_ml1m_cap50/ml1m/kan_bias_layer/best_kan_bias_layer_seed*.pt", n_heads=1
    )
    for li, (col, name) in enumerate([("#1f77b4", "Layer 1 (session decay)"), ("#d62728", "Layer 2 (long-range)")]):
        ym, ys = m[:, li, 0], s[:, li, 0]
        ax.plot(t, ym, lw=2.3, color=col, label=f"{name}: Δ={ym[-1]:+.2f}±{ys[-1]:.2f}")
        ax.fill_between(t, ym - ys, ym + ys, color=col, alpha=0.18)
    ax.axhline(0, color="gray", lw=0.8, ls="--")
    _landmarks(ax, t[0], t[-1], float((m - s).min()) + 0.06, va="bottom")
    ax.set_title(f"(a) MovieLens-1M — KAN ($b_l$, 20p, n={n})")
    ax.set_xlabel(r"Normalised gap $\widetilde{\Delta t} = \log(1 + \Delta t_{\mathrm{h}} + 1)$")
    ax.set_ylabel(r"Zero-anchored logit bias $\tilde{b}(\widetilde{\Delta t})$")
    ax.legend(fontsize=8.2, frameon=False, loc="center right")
    ax.grid(alpha=0.25)

    # (b) Brightkite 2-layer identifiable KAN (b_l)
    ax = axes[1]
    t, m, s, n = _extract_identifiable_curves(
        "saved/trackb_brightkite/brightkite/kan_bias_layer/best_kan_bias_layer_seed*.pt", n_heads=1
    )
    for li, (col, name) in enumerate([("#1f77b4", "Layer 1 (outing recency)"), ("#d62728", "Layer 2 (1d & 1w routine)")]):
        ym, ys = m[:, li, 0], s[:, li, 0]
        ax.plot(t, ym, lw=2.3, color=col, label=f"{name}: {'peak' if li==1 else 'Δ'}={ym.max() if li==1 else ym[-1]:+.2f}")
        ax.fill_between(t, ym - ys, ym + ys, color=col, alpha=0.18)
    ax.axhline(0, color="gray", lw=0.8, ls="--")
    _landmarks(ax, t[0], t[-1], float((m - s).min()) + 0.06, va="bottom")
    ax.set_title(f"(b) Brightkite Check-ins — KAN ($b_l$, 20p, n={n})")
    ax.set_xlabel(r"Normalised gap $\widetilde{\Delta t} = \log(1 + \Delta t_{\mathrm{h}} + 1)$")
    ax.legend(fontsize=8.2, frameon=False, loc="center right")
    ax.grid(alpha=0.25)

    # (c) Last.fm-2k 4-head identifiable KAN (b_{l,h}) — Layer 1 heads sorted by drift
    ax = axes[2]
    t, m, s, n = _extract_identifiable_curves(
        "saved/trackb_lastfm/lastfm/kan_bias_layer_mh4/best_kan_bias_layer_mh4_seed*.pt", n_heads=4
    )
    head_styles = [
        (0, "#1f77b4", r"$h_{(1)}$ (recency)"),
        (1, "#17becf", r"$h_{(2)}$ (neutral)"),
        (2, "#ff7f0e", r"$h_{(3)}$ (retention)"),
        (3, "#d62728", r"$h_{(4)}$ (strong retention)"),
    ]
    for hi, col, lbl in head_styles:
        ym, ys = m[:, 0, hi], s[:, 0, hi]
        ax.plot(t, ym, lw=2.1, color=col, label=f"{lbl}: Δ={ym[-1]:+.2f}")
        ax.fill_between(t, ym - ys, ym + ys, color=col, alpha=0.14)
    ax.axhline(0, color="gray", lw=0.8, ls="--")
    top_y = float((m[:, 0, :] + s[:, 0, :]).max())
    _landmarks(ax, t[0], t[-1], top_y - 0.15, va="top")
    ax.set_title(f"(c) Last.fm-2k — 4-Head KAN ($b_{{1,h}}$, 80p, n={n})")
    ax.set_xlabel(r"Normalised gap $\widetilde{\Delta t} = \log(1 + \Delta t_{\mathrm{h}} + 1)$")
    ax.legend(fontsize=8.0, frameon=False, loc="lower left")
    ax.grid(alpha=0.25)

    plt.tight_layout()
    _save_both(fig, "fig_depth_laws.png")


def plot_ce_sensitivity() -> None:
    ab_dir = ROOT / "saved" / "ablation_kan_ce_lastfm"
    files = sorted(ab_dir.glob("g*_o*.json"))
    if len(files) < 12:
        print("Skipping fig_ce_sensitivity.png (incomplete)")
        return
    data = [json.loads(f.read_text()) for f in files]
    grids = sorted({d["grid_size"] for d in data})
    orders = sorted({d["spline_order"] for d in data})

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
    for ax, metric, cmap in [(axes[0], "NDCG@10", "YlGn"), (axes[1], "HR@10", "YlGnBu")]:
        mat = np.zeros((len(grids), len(orders)))
        for d in data:
            mat[grids.index(d["grid_size"]), orders.index(d["spline_order"])] = d[metric]
        im = ax.imshow(mat, cmap=cmap, aspect="auto", vmin=mat.min() * 0.985, vmax=mat.max() * 1.005)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=metric)
        ax.set_xticks(range(len(orders)))
        ax.set_xticklabels([rf"$\kappa={o}$" for o in orders])
        ax.set_yticks(range(len(grids)))
        ax.set_yticklabels([f"$G={g}$" for g in grids])
        ax.set_title(f"Full-Softmax CE Sensitivity ({metric})")
        best = mat.max()
        mid = 0.5 * (mat.min() + best)
        for i in range(len(grids)):
            for j in range(len(orders)):
                v = mat[i, j]
                ax.text(
                    j,
                    i,
                    f"{v:.4f}",
                    ha="center",
                    va="center",
                    fontsize=9.5,
                    fontweight="bold" if v == best else "normal",
                    color="white" if v > mid else "black",
                )
    plt.tight_layout()
    _save_both(fig, "fig_ce_sensitivity.png")


def plot_iso_param_and_latency() -> None:
    datasets = [
        ("MovieLens-1M\n(uncapped 557k)", ROOT / "saved/trackb_ml1m_full/ml1m"),
        ("Brightkite\n(1s POI)", ROOT / "saved/trackb_brightkite/brightkite"),
        ("Last.fm-2k\n(n=5)", ROOT / "saved/trackb_lastfm/lastfm"),
        ("Amazon Beauty\n(day-quant.)", ROOT / "saved/trackb_amazon/amazon_beauty"),
    ]
    labels = {
        "none": "None (SASRec, 0p)",
        "bucket_h10": "Bucket H=10 (640p, iso-param)",
        "kan_bias_layer": r"KAN ($b_l$, 20p, ours)",
        "kan": r"KAN ($\psi{+}b$, 650p, ours)",
    }
    colors = {
        "none": "#999999",
        "bucket_h10": "#e15759",
        "kan_bias_layer": "#4e79a7",
        "kan": "#59a14f",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.45), gridspec_kw={"width_ratios": [1.5, 1.08]})

    # Left: Relative HR@10 delta vs Bucket(H=256) in percentage points
    x = np.arange(len(datasets))
    width = 0.17
    compare_tags = ["none", "bucket_h10", "kan_bias_layer", "kan"]
    for idx, t in enumerate(compare_tags):
        deltas = []
        errs = []
        for _, dpath in datasets:
            ref_runs = [json.loads(p.read_text())["HR@10"] for p in sorted((dpath / "bucket").glob("results_seed*.json"))]
            cur_runs = [json.loads(p.read_text())["HR@10"] for p in sorted((dpath / t).glob("results_seed*.json"))]
            deltas.append(100.0 * (np.mean(cur_runs) - np.mean(ref_runs)))
            errs.append(100.0 * np.std(cur_runs, ddof=1) / np.sqrt(len(cur_runs)))
        offset = (idx - 1.5) * width
        ax1.bar(x + offset, deltas, width=width, yerr=errs, capsize=3, color=colors[t], label=labels[t], alpha=0.92)

    ax1.axhline(0.0, color="#f28e2b", lw=1.5, ls="--", label="Bucket H=256 baseline (16,384p)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([d[0] for d in datasets], fontsize=9.5)
    ax1.set_ylim(-1.62, 0.56)
    ax1.set_ylabel(r"$\Delta$ HR@10 vs. Bucket $H=256$ (percentage pts)")
    ax1.set_title("(a) Iso-Parameter Bucketing Drop vs. Continuous KAN Splines")
    ax1.legend(fontsize=8.2, frameon=False, ncol=2, loc="lower left")
    ax1.grid(axis="y", alpha=0.25)

    # Right: Latency vs Accuracy on Brightkite (bs=256) with explicit non-overlapping label offsets
    bk = ROOT / "saved/trackb_brightkite/brightkite"
    scatter_tags = [
        ("none", "SASRec (0p)", "#777777", (-0.05, 0.00038), "left"),
        ("alibi", "ALiBi (0p)", "#9c755f", (0.16, 0.00005), "left"),
        ("linear_bias_layer", r"Linear ($b_l$, 2p)", "#bab0ac", (0.16, -0.00005), "left"),
        ("kan_bias", "KAN ($b$, 10p)", "#76b7b2", (0.16, -0.00012), "left"),
        ("kan_bias_layer", r"KAN ($b_l$, 20p)", "#4e79a7", (-0.15, -0.00034), "center"),
        ("kan_bias_layer_mh4", r"4-Head KAN ($b_{l,h}$, 80p)", "#af7aa1", (0.16, 0.00008), "left"),
        ("bucket_h10", "Bucket H=10 (640p)", "#e15759", (0.16, 0.00008), "left"),
        ("kan", r"KAN ($\psi{+}b$, 650p)", "#59a14f", (-0.16, 0.00034), "right"),
        ("bucket", "Bucket H=256 (16,384p)", "#f28e2b", (0.16, -0.00008), "left"),
    ]
    for tag, lbl, col, (dx, dy), ha in scatter_tags:
        runs = [json.loads(p.read_text()) for p in sorted((bk / tag).glob("results_seed*.json"))]
        if not runs:
            continue
        lat = float(np.median([r["latency_ms"] for r in runs]))
        hr5 = float(np.mean([r["HR@5"] for r in runs]))
        ax2.scatter(lat, hr5, s=95, color=col, edgecolors="black", linewidths=0.7, zorder=4)
        ax2.text(lat + dx, hr5 + dy, lbl, fontsize=8.2, va="center", ha=ha)

    ax2.set_xlabel("GPU Forward Latency (ms / batch, bs=256)")
    ax2.set_ylabel("Brightkite Test HR@5")
    ax2.set_xlim(1.9, 9.6)
    ax2.set_ylim(0.6071, 0.6137)
    ax2.set_title("(b) Accuracy–Latency Pareto Frontier (Brightkite)")
    ax2.grid(alpha=0.25)

    plt.tight_layout()
    _save_both(fig, "fig_pareto_tradeoff.png")


def plot_net_effective_biases() -> None:
    specs = [
        ("MovieLens-1M", "ml1m", "saved/trackb_ml1m_cap50/ml1m/kan/best_kan_seed*.pt", "upper right", "bottom"),
        ("Brightkite Check-ins", "brightkite", "saved/trackb_brightkite/brightkite/kan/best_kan_seed*.pt", "center right", "bottom"),
        ("Last.fm-2k", "lastfm", "saved/trackb_lastfm/lastfm/kan/best_kan_seed*.pt", "lower left", "top"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.1))
    device = torch.device("cpu")

    for ax, (title, ds_name, pat, leg_loc, lm_va) in zip(axes, specs):
        paths = sorted(glob.glob(str(ROOT / pat)))
        models = [_load_model_from_ckpt(Path(p), device)[0] for p in paths]
        val_loader = _get_val_loader(ds_name)
        kmins = [float(m.time_encoder.spline.grid[0, m.time_encoder.spline.spline_order].item()) for m in models]
        kmaxs = [float(m.time_encoder.spline.grid[0, -(m.time_encoder.spline.spline_order + 1)].item()) for m in models]
        t_min = max(float(normalise_delta_t(np.array(0.0))), max(kmins)) + 1e-3
        t_max = min(kmaxs) - 1e-3
        t_vals = np.linspace(t_min, t_max, 250)

        effs = np.stack([compute_net_effective_layer_bias(m, val_loader, t_vals, device) for m in models], axis=0)
        em = effs.mean(axis=0)
        es = effs.std(axis=0, ddof=1) if effs.shape[0] > 1 else np.zeros_like(em)

        for li, (col, lname) in enumerate([("#1f77b4", "Layer 1 net $a_{\\mathrm{eff}}^{(1)}$"), ("#d62728", "Layer 2 net $a_{\\mathrm{eff}}^{(2)}$")]):
            ax.plot(t_vals, em[:, li], lw=2.2, color=col, label=f"{lname} (Δ={em[-1, li]:+.2f})")
            ax.fill_between(t_vals, em[:, li] - es[:, li], em[:, li] + es[:, li], color=col, alpha=0.17)
        ax.axhline(0, color="gray", lw=0.8, ls="--")
        lm_y = float((em + es).max()) - 0.1 if lm_va == "top" else float((em - es).min()) + 0.08
        _landmarks(ax, t_min, t_max, lm_y, va=lm_va)
        ax.set_title(f"{title} — KAN ($\\psi+b$, n={len(models)})")
        ax.set_xlabel(r"Normalised gap $\widetilde{\Delta t}$")
        if ax is axes[0]:
            ax.set_ylabel(r"Net effective logit bias $a_{\mathrm{eff}}^{(l)}(\widetilde{\Delta t})$")
        ax.legend(fontsize=8.3, frameon=False, loc=leg_loc)
        ax.grid(alpha=0.25)

    plt.tight_layout()
    _save_both(fig, "fig_net_effective.png")


if __name__ == "__main__":
    plot_hero_depth_laws()
    plot_ce_sensitivity()
    plot_iso_param_and_latency()
    plot_net_effective_biases()
    print("All Track B publication figures generated successfully!")

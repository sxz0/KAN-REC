"""
Phase 4: Symbolic extraction of the KAN time encoder ψ(Δt).

Fits candidate symbolic functions to the learned decay curve and reports
which formula best describes the model's temporal reasoning.

Usage:
    python experiments/symbolic_extraction.py --save-dir saved
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import pearsonr

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.data.ml1m import normalise_delta_t
from src.encoders.kan_time import KANTimeEncoder
from src.models.tisasrec_kan import TiSASRec

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


# ── Candidate symbolic forms ──────────────────────────────────────────────────

CANDIDATES = {
    "Exponential decay":    (lambda t, a, b, c: a * np.exp(-b * t) + c,           [1.0,  0.5,  0.0], ([-1e3, -10.0, -1e3], [1e3, 10.0, 1e3])),
    "Power law":            (lambda t, a, b, c: a * np.power(t + 1, -b) + c,      [1.0,  0.5,  0.0], ([-1e3, -10.0, -1e3], [1e3, 10.0, 1e3])),
    "Logarithmic":          (lambda t, a, b:    a * np.log(t + 1) + b,             [1.0,  0.0],       ([-1e3, -1e3], [1e3, 1e3])),
    "Linear":               (lambda t, a, b:    a * t + b,                         [0.0,  0.0],       ([-1e3, -1e3], [1e3, 1e3])),
    "Exp + power":          (lambda t, a, b, c, d: a * np.exp(-b * t) + c * np.power(t + 1, -d),
                                                                                    [0.5, 0.5, 0.5, 0.5],
                                                                                    ([-1e3, -10.0, -1e3, -10.0], [1e3, 10.0, 1e3, 10.0])),
}


def r_squared(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0


def fit_candidates(t: np.ndarray, y: np.ndarray) -> list[dict]:
    results = []
    for name, (fn, p0, bounds) in CANDIDATES.items():
        try:
            popt, _ = curve_fit(fn, t, y, p0=p0, bounds=bounds, maxfev=10_000)
            y_pred = fn(t, *popt)
            r2 = r_squared(y, y_pred)
            results.append({"name": name, "params": popt, "r2": r2, "fn": fn, "y_pred": y_pred})
        except (RuntimeError, ValueError, OverflowError):
            results.append({"name": name, "params": None, "r2": -np.inf, "fn": fn, "y_pred": None})
    return sorted(results, key=lambda x: x["r2"], reverse=True)


def format_formula(name: str, params: np.ndarray | None) -> str:
    if params is None:
        return f"{name}: fit failed"
    p = params

    def _sgn_exp(b: float) -> str:
        return f"exp(−{b:.3f}·Δt)" if b >= 0 else f"exp(+{-b:.3f}·Δt)"

    def _sgn_pow(b: float) -> str:
        return f"(Δt+1)^(−{b:.3f})" if b >= 0 else f"(Δt+1)^(+{-b:.3f})"

    if name == "Exponential decay":
        return f"{p[0]:.3f}·{_sgn_exp(p[1])} + {p[2]:.3f}"
    if name == "Power law":
        return f"{p[0]:.3f}·{_sgn_pow(p[1])} + {p[2]:.3f}"
    if name == "Logarithmic":
        return f"{p[0]:.3f}·log(Δt+1) + {p[1]:.3f}"
    if name == "Linear":
        return f"{p[0]:.3f}·Δt + {p[1]:.3f}"
    if name == "Exp + power":
        return f"{p[0]:.3f}·{_sgn_exp(p[1])} + {p[2]:.3f}·{_sgn_pow(p[3])}"
    return str(params)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--save-dir", default="saved")
    p.add_argument("--ckpt", default=None, help="Optional explicit checkpoint path")
    p.add_argument("--grid-size", type=int, default=5)
    p.add_argument("--spline-order", type=int, default=3)
    p.add_argument("--n-layers", type=int, default=2)
    p.add_argument("--ffn-dim", type=int, default=256)
    p.add_argument("--n-points", type=int, default=500)
    p.add_argument("--tag", default="", help="Optional filename suffix (e.g. ml1m, lastfm)")
    p.add_argument("--t-min", type=float, default=None,
                   help="Lower bound for curve eval (default: max(log1p(1), active knot min))")
    p.add_argument("--t-max", type=float, default=None,
                   help="Upper bound for curve eval (default: active knot max)")
    args = p.parse_args()

    save_dir = Path(args.save_dir)
    ckpt     = Path(args.ckpt) if args.ckpt else save_dir / "kan" / "best_kan.pt"
    out_dir  = save_dir / "figures"
    out_dir.mkdir(exist_ok=True)

    # ── Load model and extract decay curve ────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(ckpt, map_location=device, weights_only=True)
    n_items = state["item_emb.weight"].shape[0] - 1
    embed_dim = state["item_emb.weight"].shape[1]
    max_seq_len = state["pos_emb.weight"].shape[0]
    has_spline = any(k.startswith("time_encoder.spline.") for k in state)
    has_bias = any(k.startswith("time_encoder.bias_spline.") for k in state)
    if has_bias and not has_spline:
        from src.baselines.time_bias import KANBiasOnlyEncoder
        enc = KANBiasOnlyEncoder(
            embed_dim=embed_dim,
            grid_size=args.grid_size,
            spline_order=args.spline_order,
        )
    else:
        enc = KANTimeEncoder(
            embed_dim=embed_dim,
            grid_size=args.grid_size,
            spline_order=args.spline_order,
            use_bias=has_bias,
        )
    model = TiSASRec(n_items=n_items, max_seq_len=max_seq_len, embed_dim=embed_dim,
                     n_layers=args.n_layers, ffn_dim=args.ffn_dim, time_encoder=enc).to(device)
    model.load_state_dict(state)
    model.eval()

    # Evaluate strictly inside the valid observed B-spline support
    # (+1e-3 avoids the single-point left-edge artifact where b_splines transitions at knot_min)
    ref_spline = model.time_encoder.spline if has_spline else model.time_encoder.bias_spline
    order = ref_spline.spline_order
    knot_min = float(ref_spline.grid[0, order].item())
    knot_max = float(ref_spline.grid[0, -(order + 1)].item())
    min_valid = float(normalise_delta_t(np.array(0.0)))
    t_min = args.t_min if args.t_min is not None else max(min_valid, knot_min) + 1e-3
    t_max = args.t_max if args.t_max is not None else knot_max - 1e-3
    print(f"Evaluating on valid support [{t_min:.3f}, {t_max:.3f}] "
          f"(active knots: [{knot_min:.3f}, {knot_max:.3f}])")

    if not has_spline:
        bias_curve = model.time_encoder.get_bias_curve(
            n_points=args.n_points, t_min=t_min, t_max=t_max
        )
        bt, by = bias_curve
        bfits = fit_candidates(bt, by)
        print("\nScalar Temporal Attention Bias b(Δt) [bias-only, 10 params]:")
        print(f"  range: [{by.min():.4f}, {by.max():.4f}]")
        for i, f in enumerate(bfits[:3]):
            marker = " ◀ best" if i == 0 else ""
            print(f"  {i+1:<5} {f['r2']:>7.4f}   {format_formula(f['name'], f['params'])}{marker}")
        fig_b, ax_b = plt.subplots(figsize=(6.8, 4.0))
        ax_b.plot(bt, by, lw=2.4, color="#1f77b4", label="Learned KAN b(Δt) [bias-only]")
        lin_fit = next((f for f in bfits if f["name"] == "Linear" and f["y_pred"] is not None), None)
        if lin_fit is not None:
            ax_b.plot(
                bt, lin_fit["y_pred"], lw=1.8, ls="--", color="#d62728",
                label=f"Linear: {format_formula(lin_fit['name'], lin_fit['params'])} (R²={lin_fit['r2']:.3f})",
            )
        ax_b.axhline(0, color="gray", lw=0.7, ls="--")
        ymin = float(by.min())
        for lbl, secs in [("1h", 3600.0), ("1d", 86400.0), ("1w", 7 * 86400.0), ("1mo", 30 * 86400.0)]:
            h = float(normalise_delta_t(np.array(secs)))
            if bt[0] <= h <= bt[-1]:
                ax_b.axvline(h, color="lightgray", lw=0.9, ls=":")
                ax_b.text(h + 0.06, ymin, lbl, fontsize=8, color="gray", va="bottom")
        ax_b.set_xlabel("Δt  (log1p hours + 1)")
        ax_b.set_ylabel("Attention logit bias b(Δt)")
        ax_b.set_title("KAN Scalar Temporal Attention Bias (10 params, bias-only)")
        ax_b.legend(fontsize=9, frameon=False)
        ax_b.grid(alpha=0.3)
        suffix = f"_{args.tag}" if args.tag else ""
        bias_out = out_dir / f"bias_curve{suffix}.png"
        fig_b.savefig(bias_out, dpi=150, bbox_inches="tight")
        plt.close(fig_b)
        print(f"Bias curve figure saved → {bias_out}")
        return

    t_vals, y_mat = model.time_encoder.get_decay_curve(
        n_points=args.n_points, t_min=t_min, t_max=t_max
    )
    y_mean = y_mat.mean(axis=1)   # (n_points,) — mean over embed dims

    # ── Fit candidates ────────────────────────────────────────────────────────
    fits = fit_candidates(t_vals, y_mean)

    print("\n" + "=" * 65)
    print("  KAN ψ(Δt) — Symbolic Extraction Results")
    print("=" * 65)
    print(f"  {'Rank':<5} {'R²':>7}   Formula")
    print("-" * 65)
    for i, f in enumerate(fits):
        formula = format_formula(f["name"], f["params"])
        marker = " ◀ best" if i == 0 else ""
        print(f"  {i+1:<5} {f['r2']:>7.4f}   {formula}{marker}")
    print("=" * 65)

    # Optional scalar temporal attention bias b(Δt)
    bias_curve = model.time_encoder.get_bias_curve(
        n_points=args.n_points, t_min=t_min, t_max=t_max
    )
    if bias_curve is not None:
        bt, by = bias_curve
        bfits = fit_candidates(bt, by)
        print("\nScalar Temporal Attention Bias b(Δt):")
        print(f"  range: [{by.min():.4f}, {by.max():.4f}]")
        for i, f in enumerate(bfits[:3]):
            marker = " ◀ best" if i == 0 else ""
            print(f"  {i+1:<5} {f['r2']:>7.4f}   {format_formula(f['name'], f['params'])}{marker}")

        # Dedicated publication-ready figure for b(Δt)
        fig_b, ax_b = plt.subplots(figsize=(6.8, 4.0))
        ax_b.plot(bt, by, lw=2.4, color="#1f77b4", label="Learned KAN b(Δt)")
        lin_fit = next((f for f in bfits if f["name"] == "Linear" and f["y_pred"] is not None), None)
        if lin_fit is not None:
            ax_b.plot(
                bt, lin_fit["y_pred"], lw=1.8, ls="--", color="#d62728",
                label=f"Linear: {format_formula(lin_fit['name'], lin_fit['params'])} (R²={lin_fit['r2']:.3f})",
            )
        ax_b.axhline(0, color="gray", lw=0.7, ls="--")
        ymin = float(by.min())
        for lbl, secs in [("1h", 3600.0), ("1d", 86400.0), ("1w", 7 * 86400.0), ("1mo", 30 * 86400.0)]:
            h = float(normalise_delta_t(np.array(secs)))
            if bt[0] <= h <= bt[-1]:
                ax_b.axvline(h, color="lightgray", lw=0.9, ls=":")
                ax_b.text(h + 0.06, ymin, lbl, fontsize=8, color="gray", va="bottom")
        ax_b.set_xlabel("Δt  (log1p hours + 1)")
        ax_b.set_ylabel("Attention logit bias b(Δt)")
        ax_b.set_title("KAN Scalar Temporal Attention Bias (10 params)")
        ax_b.legend(fontsize=9, frameon=False)
        ax_b.grid(alpha=0.3)
        suffix = f"_{args.tag}" if args.tag else ""
        bias_out = out_dir / f"bias_curve{suffix}.png"
        fig_b.savefig(bias_out, dpi=150, bbox_inches="tight")
        plt.close(fig_b)
        print(f"Bias curve figure saved → {bias_out}")

    best = fits[0]

    # ── Per-dimension fit with simpler candidates ─────────────────────────────
    SIMPLE = {
        "Exp decay":  (lambda t, a, b, c: a * np.exp(-b * t) + c,      [0.1, 0.3, 0.0]),
        "Power law":  (lambda t, a, b, c: a * np.power(t + 1, -b) + c, [0.1, 0.3, 0.0]),
        "Log":        (lambda t, a, b:    a * np.log(t + 1) + b,        [0.1, 0.0]),
        "Linear":     (lambda t, a, b:    a * t + b,                    [0.0, 0.0]),
    }

    n_pts, n_dims = y_mat.shape
    dim_best_r2   = np.zeros(n_dims)
    dim_best_name = [""] * n_dims
    dim_best_pred = np.zeros((n_pts, n_dims))
    dim_monotone  = np.zeros(n_dims, dtype=int)  # +1 dec, -1 inc, 0 non-mono

    for d in range(y_mat.shape[1]):
        y_d = y_mat[:, d]
        # Monotonicity classification
        diffs = np.diff(y_d)
        frac_dec = (diffs < 0).mean()
        if frac_dec > 0.85:
            dim_monotone[d] = 1   # mostly decreasing
        elif frac_dec < 0.15:
            dim_monotone[d] = -1  # mostly increasing
        # else non-monotone

        best_r2, best_name, best_pred = -np.inf, "—", y_d
        for name, (fn, p0) in SIMPLE.items():
            try:
                popt, _ = curve_fit(fn, t_vals, y_d, p0=p0, maxfev=5000)
                r2 = r_squared(y_d, fn(t_vals, *popt))
                if r2 > best_r2:
                    best_r2, best_name, best_pred = r2, name, fn(t_vals, *popt)
            except (RuntimeError, ValueError, OverflowError):
                pass
        dim_best_r2[d]       = best_r2
        dim_best_name[d]     = best_name
        dim_best_pred[:, d]  = best_pred

    n_dec  = (dim_monotone ==  1).sum()
    n_inc  = (dim_monotone == -1).sum()
    n_nonm = (dim_monotone ==  0).sum()

    from collections import Counter
    name_counts = Counter(dim_best_name)

    print(f"\nPer-dimension analysis  (d={y_mat.shape[1]}):")
    print(f"  Monotone decreasing : {n_dec:>3} dims  ({100*n_dec/y_mat.shape[1]:.0f}%)")
    print(f"  Monotone increasing : {n_inc:>3} dims  ({100*n_inc/y_mat.shape[1]:.0f}%)")
    print(f"  Non-monotone        : {n_nonm:>3} dims  ({100*n_nonm/y_mat.shape[1]:.0f}%)")
    print(f"\n  Best-fit formula distribution:")
    for name, count in name_counts.most_common():
        print(f"    {name:<14}: {count} dims")
    print(f"\n  R² statistics (per-dim best fit):")
    print(f"    mean={dim_best_r2.mean():.4f}  min={dim_best_r2.min():.4f}  max={dim_best_r2.max():.4f}")
    print(f"    R²>0.95: {(dim_best_r2>0.95).sum()} dims  |  R²>0.80: {(dim_best_r2>0.80).sum()} dims")

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(14, 10))
    gs  = fig.add_gridspec(2, 3, hspace=0.4, wspace=0.35)

    # Top-left: mean curve
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.plot(t_vals, y_mean, lw=2, color="#2ca02c")
    ax0.axhline(0, color="gray", lw=0.6, ls="--")
    for lbl, secs in [("1d", 86400.0), ("1w", 7 * 86400.0)]:
        h = float(normalise_delta_t(np.array(secs)))
        ax0.axvline(h, color="lightgray", lw=0.8, ls=":")
        ax0.text(h + 0.05, ax0.get_ylim()[0] if ax0.get_ylim()[0] != 0.0 else -0.002,
                 lbl, fontsize=8, color="gray")
    ax0.set_title("Mean ψ(Δt) over all dims", fontsize=10)
    ax0.set_xlabel("Δt  (log1p hours)"); ax0.set_ylabel("ψ"); ax0.grid(alpha=0.3)

    # Top-centre & right: sample individual dimensions (decreasing, increasing)
    dec_dims = np.where(dim_monotone ==  1)[0]
    inc_dims = np.where(dim_monotone == -1)[0]
    nonm_dims= np.where(dim_monotone ==  0)[0]

    for col_idx, (title, chosen) in enumerate([
        ("Decreasing dims (sample)", dec_dims[:min(6, len(dec_dims))]),
        ("Increasing dims (sample)", inc_dims[:min(6, len(inc_dims))]),
    ], start=1):
        ax = fig.add_subplot(gs[0, col_idx])
        cmap = plt.cm.Blues if col_idx == 1 else plt.cm.Reds
        for i, d in enumerate(chosen[:6]):
            c = cmap(0.4 + 0.1 * i)
            ax.plot(t_vals, y_mat[:, d], lw=1.2, color=c, alpha=0.85)
            ax.plot(t_vals, dim_best_pred[:, d], lw=1.2, color=c, ls="--", alpha=0.6)
        ax.axhline(0, color="gray", lw=0.6, ls="--")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Δt  (log1p hours)"); ax.set_ylabel("ψ"); ax.grid(alpha=0.3)

    # Bottom-left: per-dim R² histogram
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.hist(dim_best_r2, bins=20, color="#2ca02c", edgecolor="white", alpha=0.85)
    ax3.axvline(dim_best_r2.mean(), color="black", lw=1.5, ls="--",
                label=f"mean={dim_best_r2.mean():.3f}")
    ax3.set_xlabel("R²  (best symbolic fit)"); ax3.set_ylabel("# dims")
    ax3.set_title("Per-dim goodness of fit", fontsize=10)
    ax3.legend(fontsize=9); ax3.grid(alpha=0.3)

    # Bottom-centre: monotonicity pie
    ax4 = fig.add_subplot(gs[1, 1])
    labels_pie = [f"Decreasing\n({n_dec})", f"Increasing\n({n_inc})", f"Non-mono\n({n_nonm})"]
    sizes_pie  = [n_dec, n_inc, n_nonm]
    colors_pie = ["#4e9af1", "#f4a236", "#aaaaaa"]
    wedges, texts, autotexts = ax4.pie(
        [s for s in sizes_pie if s > 0],
        labels=[l for l, s in zip(labels_pie, sizes_pie) if s > 0],
        colors=[c for c, s in zip(colors_pie, sizes_pie) if s > 0],
        autopct="%1.0f%%", startangle=90, textprops={"fontsize": 9},
    )
    ax4.set_title("Monotonicity of ψ dims", fontsize=10)

    # Bottom-right: best-fit formula bar
    ax5 = fig.add_subplot(gs[1, 2])
    formula_names = [n for n, _ in name_counts.most_common()]
    formula_counts = [c for _, c in name_counts.most_common()]
    bars = ax5.barh(formula_names, formula_counts, color="#2ca02c", alpha=0.8)
    ax5.set_xlabel("# dims"); ax5.set_title("Best symbolic fit per dim", fontsize=10)
    ax5.grid(axis="x", alpha=0.3)
    for bar, v in zip(bars, formula_counts):
        ax5.text(v + 0.3, bar.get_y() + bar.get_height() / 2, str(v), va="center", fontsize=9)

    fig.suptitle("Phase 4 — KAN ψ(Δt) Symbolic Extraction", fontsize=13, y=1.01)
    suffix = f"_{args.tag}" if args.tag else ""
    out = out_dir / f"symbolic_extraction{suffix}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nFigure saved → {out}")


if __name__ == "__main__":
    main()

"""
Post-training symbolic extraction & identifiable temporal bias analysis.

Supports:
  - Single checkpoint (`--ckpt PATH`) or multi-seed ensemble (`--ckpts PATH1 PATH2 ...`)
    with unbiased sample standard deviation (`ddof=1`) shaded confidence bands.
  - Zero-anchored temporal attention bias curves: b̃(Δt) = b(Δt) - b(t_min), eliminating
    arbitrary row-wise softmax shift intercepts.
  - Per-layer and multi-head identifiable `KANBiasOnlyEncoder` curves b̃^{(l,h)}(Δt).
  - Layer-wise net effective temporal logit bias a_eff^{(l)}(Δt) = b̃^{(l)}(Δt) + ā_ψ^{(l)}(Δt)
    for `KAN (ψ+b)` (computed across validation batches when `--data-source` is supplied),
    eliminating collinearity between shared b(Δt) and uncentered ψ(Δt).
  - Goodness-of-fit via R² and parsimony-penalised BIC over active interior knot support.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import curve_fit

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.baselines.time_bias import KANBiasOnlyEncoder
from src.data.amazon import get_amazon_loaders
from src.data.brightkite import get_brightkite_loaders
from src.data.lastfm import get_lastfm_loaders
from src.data.ml1m import get_ml1m_loaders, normalise_delta_t
from src.encoders.kan_time import KANTimeEncoder
from src.models.tisasrec_kan import TiSASRec

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


CANDIDATES = {
    "Exponential decay": (
        lambda t, a, b, c: a * np.exp(-b * t) + c,
        [1.0, 0.5, 0.0],
        ([-1e3, -10.0, -1e3], [1e3, 10.0, 1e3]),
        3,
    ),
    "Power law": (
        lambda t, a, b, c: a * np.power(t + 1, -b) + c,
        [1.0, 0.5, 0.0],
        ([-1e3, -10.0, -1e3], [1e3, 10.0, 1e3]),
        3,
    ),
    "Logarithmic": (
        lambda t, a, b: a * np.log(t + 1) + b,
        [1.0, 0.0],
        ([-1e3, -1e3], [1e3, 1e3]),
        2,
    ),
    "Linear": (
        lambda t, a, b: a * t + b,
        [0.0, 0.0],
        ([-1e3, -1e3], [1e3, 1e3]),
        2,
    ),
    "Exp + power": (
        lambda t, a, b, c, d: a * np.exp(-b * t) + c * np.power(t + 1, -d),
        [0.5, 0.5, 0.5, 0.5],
        ([-1e3, -10.0, -1e3, -10.0], [1e3, 10.0, 1e3, 10.0]),
        4,
    ),
}


def r_squared(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return float(1.0 - ss_res / ss_tot) if ss_tot > 1e-15 else 0.0


def bic_score(y_true: np.ndarray, y_pred: np.ndarray, k_params: int) -> float:
    n = len(y_true)
    mse = max(float(np.mean((y_true - y_pred) ** 2)), 1e-18)
    return float(n * math.log(mse) + k_params * math.log(max(n, 2)))


def fit_candidates(t: np.ndarray, y: np.ndarray) -> list[dict]:
    results = []
    for name, (fn, p0, bounds, k_params) in CANDIDATES.items():
        try:
            popt, _ = curve_fit(fn, t, y, p0=p0, bounds=bounds, maxfev=10_000)
            y_pred = fn(t, *popt)
            r2 = r_squared(y, y_pred)
            bic = bic_score(y, y_pred, k_params)
            results.append(
                {
                    "name": name,
                    "params": popt,
                    "k": k_params,
                    "r2": r2,
                    "bic": bic,
                    "fn": fn,
                    "y_pred": y_pred,
                }
            )
        except (RuntimeError, ValueError, OverflowError):
            results.append(
                {
                    "name": name,
                    "params": None,
                    "k": k_params,
                    "r2": -np.inf,
                    "bic": np.inf,
                    "fn": fn,
                    "y_pred": None,
                }
            )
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


def _load_model_from_ckpt(ckpt_path: Path, device: torch.device, n_heads: int = 1) -> tuple[TiSASRec, bool, bool]:
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    n_items = state["item_emb.weight"].shape[0] - 1
    embed_dim = state["item_emb.weight"].shape[1]
    max_seq_len = state["pos_emb.weight"].shape[0]
    layer_indices = {
        int(k.split(".")[1]) for k in state if k.startswith("blocks.") and k.split(".")[1].isdigit()
    }
    n_layers = max(layer_indices) + 1 if layer_indices else 2
    ffn_dim = state["blocks.0.ffn.0.weight"].shape[0]

    has_spline = any(k.startswith("time_encoder.spline.") for k in state)
    has_bias = any(k.startswith("time_encoder.bias_spline.") for k in state)

    ref_prefix = "time_encoder.spline" if has_spline else "time_encoder.bias_spline"
    # Infer grid_size and spline_order directly from state_dict
    # grid shape: (1, grid_size + 2*spline_order + 1), spline_weight shape: (out_dim, 1, grid_size + spline_order)
    grid_len = state[f"{ref_prefix}.grid"].shape[1]
    basis_len = state[f"{ref_prefix}.spline_weight"].shape[2]
    spline_order = grid_len - basis_len - 1
    grid_size = basis_len - spline_order

    bias_out_dim = state["time_encoder.bias_spline.base_weight"].shape[0] if has_bias else 0
    per_layer_bias = bias_out_dim > n_heads

    if has_bias and not has_spline:
        enc = KANBiasOnlyEncoder(
            embed_dim=embed_dim,
            grid_size=grid_size,
            spline_order=spline_order,
            n_layers=n_layers if per_layer_bias else 1,
            n_heads=n_heads,
            per_layer=per_layer_bias,
        )
    else:
        enc = KANTimeEncoder(
            embed_dim=embed_dim,
            grid_size=grid_size,
            spline_order=spline_order,
            use_bias=has_bias,
            n_layers=n_layers if per_layer_bias else 1,
            n_heads=n_heads,
            per_layer_bias=per_layer_bias,
        )

    model = TiSASRec(
        n_items=n_items,
        max_seq_len=max_seq_len,
        embed_dim=embed_dim,
        n_layers=n_layers,
        ffn_dim=ffn_dim,
        time_encoder=enc,
        n_heads=n_heads,
    ).to(device)
    model.load_state_dict(state)
    model.eval()
    return model, has_spline, has_bias


@torch.no_grad()
def compute_net_effective_layer_bias(
    model: TiSASRec,
    val_loader,
    t_vals_np: np.ndarray,
    device: torch.device,
    max_batches: int = 10,
) -> np.ndarray:
    """
    Computes zero-anchored net effective temporal logit bias per layer:
      a_eff^{(l)}(Δt) = [b^{(l)}(Δt) - b^{(l)}(t_0)]
                        + (1/sqrt(d)) * E_{valid (i,j)}[W_TK^{(l)T} Q_i^{(l)} + W_TQ^{(l)T} K_j^{(l)}]^T [ψ(Δt) - ψ(t_0)]
    Returns array of shape (n_points, n_layers).
    """
    from experiments.sequential_rec import _to_delta_t

    n_layers = len(model.blocks)
    d = model.embed_dim
    sum_proj = torch.zeros(n_layers, d, device=device, dtype=torch.float64)
    count_tokens = torch.zeros(n_layers, 1, device=device, dtype=torch.float64)

    for bi, (item_seq, delta_t, _) in enumerate(val_loader):
        if bi >= max_batches:
            break
        item_seq = item_seq.to(device)
        delta_t = _to_delta_t(delta_t, device)
        pad_mask = item_seq == 0
        non_pad = ~pad_mask  # (B, L)

        B, L = item_seq.shape
        pos_ids = torch.arange(L, device=device).unsqueeze(0).expand(B, -1)
        x = model.emb_dropout(model.item_emb(item_seq) + model.pos_emb(pos_ids))

        rows, cols = model._tril_coords(L, device)
        dt_tril = delta_t[:, rows, cols]
        t_tril = model.time_encoder(dt_tril)
        time_emb = None
        if t_tril is not None:
            time_emb = t_tril.new_zeros(B, L, L, d)
            time_emb[:, rows, cols] = t_tril

        time_bias = None
        if hasattr(model.time_encoder, "forward_bias"):
            b_tril = model.time_encoder.forward_bias(dt_tril)
            if b_tril is not None:
                time_bias = b_tril.new_zeros(*b_tril.shape[:-1], L, L)
                time_bias[..., rows, cols] = b_tril

        causal = model._causal_mask(L, device) | pad_mask.unsqueeze(1).expand(-1, L, -1)

        for l_idx, block in enumerate(model.blocks):
            x_ln = block.ln1(x)
            Q = block.attn.W_Q(x_ln)
            K = block.attn.W_K(x_ln)
            Q_t = F.linear(Q, block.attn.W_TK.weight.t())  # (B, L, d)
            K_t = F.linear(K, block.attn.W_TQ.weight.t())  # (B, L, d)
            valid_vec = (Q_t + K_t)[non_pad]               # (N_valid, d)
            sum_proj[l_idx] += valid_vec.double().sum(dim=0)
            count_tokens[l_idx] += valid_vec.size(0)

            layer_bias = None
            if time_bias is not None:
                if time_bias.dim() == 5:
                    layer_bias = time_bias[:, l_idx]
                    if model.n_heads == 1:
                        layer_bias = layer_bias.squeeze(1)
                elif time_bias.dim() == 4 and getattr(model.time_encoder, "per_layer_bias", False):
                    layer_bias = time_bias[:, l_idx]
                else:
                    layer_bias = time_bias
            x = block(x, time_emb, causal, time_bias=layer_bias)

    mean_qkt = (sum_proj / count_tokens.clamp(min=1.0)).float()  # (n_layers, d)
    t_tensor = torch.tensor(t_vals_np, dtype=torch.float32, device=device).unsqueeze(1)
    psi = model.time_encoder.spline(t_tensor)  # (P, d)
    psi_centered = psi - psi[0:1]
    scale = math.sqrt(d // model.n_heads)
    a_psi = (psi_centered @ mean_qkt.t()) / scale  # (P, n_layers)

    if model.time_encoder.bias_spline is not None:
        b_raw = model.time_encoder.bias_spline(t_tensor)  # (P, out_dim)
        b_centered = b_raw - b_raw[0:1]
        if b_centered.size(1) == 1:
            b_layer = b_centered.expand(-1, n_layers)
        else:
            b_layer = b_centered.view(len(t_vals_np), n_layers, model.n_heads).mean(dim=-1)
        a_eff = a_psi + b_layer
    else:
        a_eff = a_psi

    return a_eff.detach().cpu().numpy()


def _get_val_loader(data_source: str | None):
    if not data_source:
        return None
    if data_source == "ml1m":
        return get_ml1m_loaders("data/ml1m", max_seq_len=20, max_train_per_user=50, pairwise_on_cpu=False)[1]
    if data_source == "lastfm":
        return get_lastfm_loaders("data/lastfm", max_seq_len=20, max_train_per_user=50, pairwise_on_cpu=False)[1]
    if data_source == "brightkite":
        return get_brightkite_loaders("data/brightkite", max_seq_len=20, max_train_per_user=50, pairwise_on_cpu=False)[1]
    if data_source == "amazon":
        return get_amazon_loaders("data/amazon", subset="Beauty", max_seq_len=20, max_train_per_user=10, pairwise_on_cpu=False)[1]
    return None


def _add_time_landmarks(ax, t_min: float, t_max: float, y_bottom: float) -> None:
    for lbl, secs in [("1h", 3600.0), ("1d", 86400.0), ("1w", 7 * 86400.0), ("1mo", 30 * 86400.0)]:
        h = float(normalise_delta_t(np.array(secs)))
        if t_min <= h <= t_max:
            ax.axvline(h, color="lightgray", lw=0.9, ls=":")
            ax.text(h + 0.05, y_bottom, lbl, fontsize=8, color="gray", va="bottom")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--save-dir", default="saved")
    p.add_argument("--ckpt", default=None, help="Single checkpoint path")
    p.add_argument("--ckpts", nargs="+", default=None, help="Multiple seed checkpoints (or glob patterns)")
    p.add_argument("--data-source", choices=["ml1m", "lastfm", "brightkite", "amazon"], default=None,
                   help="Optional dataset for computing net effective bias a_eff^{(l)}(Δt) in KAN (ψ+b)")
    p.add_argument("--n-heads", type=int, default=1)
    p.add_argument("--n-points", type=int, default=500)
    p.add_argument("--tag", default="")
    p.add_argument("--t-min", type=float, default=None)
    p.add_argument("--t-max", type=float, default=None)
    args = p.parse_args()

    save_dir = Path(args.save_dir)
    out_dir = save_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_paths: list[Path] = []
    if args.ckpts:
        for pat in args.ckpts:
            expanded = sorted(glob.glob(pat))
            if expanded:
                ckpt_paths.extend(Path(x) for x in expanded)
            elif Path(pat).exists():
                ckpt_paths.append(Path(pat))
    elif args.ckpt:
        ckpt_paths = [Path(args.ckpt)]
    else:
        ckpt_paths = [save_dir / "kan" / "best_kan.pt"]

    if not ckpt_paths:
        raise FileNotFoundError("No checkpoints matched.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models_info = [_load_model_from_ckpt(cp, device, n_heads=args.n_heads) for cp in ckpt_paths]
    first_model, has_spline, has_bias = models_info[0]

    # Common interior knot support across all loaded seed checkpoints
    knot_mins, knot_maxs = [], []
    for m, hs, _ in models_info:
        ref = m.time_encoder.spline if hs else m.time_encoder.bias_spline
        order = ref.spline_order
        knot_mins.append(float(ref.grid[0, order].item()))
        knot_maxs.append(float(ref.grid[0, -(order + 1)].item()))

    min_valid = float(normalise_delta_t(np.array(0.0)))
    t_min = args.t_min if args.t_min is not None else max(min_valid, max(knot_mins)) + 1e-3
    t_max = args.t_max if args.t_max is not None else min(knot_maxs) - 1e-3
    t_vals = np.linspace(t_min, t_max, args.n_points)
    print(
        f"Loaded {len(models_info)} checkpoint(s) | common valid support [{t_min:.3f}, {t_max:.3f}] "
        f"(knots: [{max(knot_mins):.3f}, {min(knot_maxs):.3f}])"
    )

    suffix = f"_{args.tag}" if args.tag else ""
    summary_json: dict = {
        "n_seeds": len(models_info),
        "t_min": t_min,
        "t_max": t_max,
        "tag": args.tag,
    }

    # ── Case 1: Identifiable KANBiasOnlyEncoder (shared, per-layer, or multi-head) ──
    if not has_spline:
        seed_curves = []
        for m, _, _ in models_info:
            _, b_vals = m.time_encoder.get_bias_curve(n_points=args.n_points, t_min=t_min, t_max=t_max)
            # Zero-anchor at t_min (Δt = 0s)
            if b_vals.ndim == 1:
                b_anc = (b_vals - b_vals[0])[:, None, None]  # (P, 1, 1)
            else:
                b_anc = b_vals - b_vals[0:1]                 # (P, L, H)
                # Resolve multi-head permutation symmetry by sorting heads within each layer
                # from strongest recency decay (h_(1)) to strongest long-term retention (h_(H))
                if b_anc.shape[2] > 1:
                    b_sorted = np.zeros_like(b_anc)
                    for l_idx in range(b_anc.shape[1]):
                        order = np.argsort(b_anc[-1, l_idx, :])
                        b_sorted[:, l_idx, :] = b_anc[:, l_idx, order]
                    b_anc = b_sorted
            seed_curves.append(b_anc)

        arr = np.stack(seed_curves, axis=0)  # (S, P, L, H)
        S, P, n_l, n_h = arr.shape
        mean_c = arr.mean(axis=0)
        std_c = arr.std(axis=0, ddof=1) if S > 1 else np.zeros_like(mean_c)

        fig, ax = plt.subplots(figsize=(7.2, 4.3))
        palette = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b", "#e377c2", "#17becf"]
        layer_summaries = {}

        c_idx = 0
        for l_i in range(n_l):
            for h_i in range(n_h):
                ym = mean_c[:, l_i, h_i]
                ys = std_c[:, l_i, h_i]
                fits = fit_candidates(t_vals, ym)
                lin_fit = next((f for f in fits if f["name"] == "Linear"), fits[0])
                lbl_prefix = (
                    f"Layer {l_i+1}, Head h_({h_i+1})"
                    if (n_l > 1 and n_h > 1)
                    else (f"Layer {l_i+1}" if n_l > 1 else (f"Head h_({h_i+1})" if n_h > 1 else "Shared b̃(Δt)"))
                )
                col = palette[c_idx % len(palette)]
                c_idx += 1
                slope = float(lin_fit["params"][0]) if lin_fit["params"] is not None else 0.0
                ax.plot(
                    t_vals,
                    ym,
                    lw=2.3,
                    color=col,
                    label=f"{lbl_prefix} (Δ={ym[-1]:.2f}, slope={slope:+.3f}, lin R²={lin_fit['r2']:.3f})",
                )
                if S > 1:
                    ax.fill_between(t_vals, ym - ys, ym + ys, color=col, alpha=0.18)

                print(f"\n[{lbl_prefix}] Zero-anchored b̃(Δt) (n={S} seeds):")
                print(f"  end-to-start Δlogit: {ym[-1]:+.4f} ± {ys[-1]:.4f}")
                for rank_i, f in enumerate(fits[:3], start=1):
                    print(
                        f"  {rank_i}. R²={f['r2']:.4f}  BIC={f['bic']:>7.1f}  {format_formula(f['name'], f['params'])}"
                    )
                layer_summaries[lbl_prefix] = {
                    "delta_end": float(ym[-1]),
                    "delta_end_std": float(ys[-1]),
                    "best_family": fits[0]["name"],
                    "best_r2": float(fits[0]["r2"]),
                    "best_formula": format_formula(fits[0]["name"], fits[0]["params"]),
                    "linear_slope": slope,
                    "linear_r2": float(lin_fit["r2"]),
                }

        ax.axhline(0, color="gray", lw=0.8, ls="--")
        _add_time_landmarks(ax, t_min, t_max, float((mean_c - std_c).min()))
        ax.set_xlabel("Normalised elapsed time  Δ̃t = log(1 + Δt_hours + 1)")
        ax.set_ylabel("Zero-anchored attention logit bias  b̃(Δ̃t)")
        ax.set_title(f"Identifiable KAN Temporal Attention Biases (n={S} seeds, mean ± SD)")
        ax.legend(fontsize=8.5, frameon=False)
        ax.grid(alpha=0.28)
        bias_out = out_dir / f"bias_curve{suffix}.png"
        fig.savefig(bias_out, dpi=180, bbox_inches="tight")
        plt.close(fig)
        summary_json["identifiable_biases"] = layer_summaries
        (out_dir / f"symbolic_summary{suffix}.json").write_text(json.dumps(summary_json, indent=2))
        print(f"\nSaved figure → {bias_out}")
        return

    # ── Case 2: Full KANTimeEncoder ψ(Δt) (+ optional b(Δt) & net effective layer bias) ──
    val_loader = _get_val_loader(args.data_source)
    if val_loader is not None:
        eff_curves = [
            compute_net_effective_layer_bias(m, val_loader, t_vals, device)
            for m, _, _ in models_info
        ]
        eff_arr = np.stack(eff_curves, axis=0)  # (S, P, n_layers)
        eff_mean = eff_arr.mean(axis=0)
        eff_std = eff_arr.std(axis=0, ddof=1) if len(models_info) > 1 else np.zeros_like(eff_mean)

        fig_e, ax_e = plt.subplots(figsize=(7.0, 4.2))
        colors_l = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]
        net_summary = {}
        print(f"\nNet Effective Layer-Wise Temporal Logit Bias a_eff^(l)(Δt) (n={len(models_info)} seeds):")
        for l_i in range(eff_mean.shape[1]):
            ym = eff_mean[:, l_i]
            ys = eff_std[:, l_i]
            fits_l = fit_candidates(t_vals, ym)
            lin_l = next((f for f in fits_l if f["name"] == "Linear"), fits_l[0])
            slope_l = float(lin_l["params"][0]) if lin_l["params"] is not None else 0.0
            c = colors_l[l_i % len(colors_l)]
            ax_e.plot(
                t_vals,
                ym,
                lw=2.4,
                color=c,
                label=f"Layer {l_i+1} net a_eff (Δ={ym[-1]:+.2f}, slope={slope_l:+.3f}, R²={fits_l[0]['r2']:.3f})",
            )
            if len(models_info) > 1:
                ax_e.fill_between(t_vals, ym - ys, ym + ys, color=c, alpha=0.18)
            print(
                f"  Layer {l_i+1}: Δ_end={ym[-1]:+.4f} ± {ys[-1]:.4f} | "
                f"best={fits_l[0]['name']} (R²={fits_l[0]['r2']:.4f}: {format_formula(fits_l[0]['name'], fits_l[0]['params'])})"
            )
            net_summary[f"layer_{l_i+1}"] = {
                "delta_end": float(ym[-1]),
                "delta_end_std": float(ys[-1]),
                "best_family": fits_l[0]["name"],
                "best_r2": float(fits_l[0]["r2"]),
                "best_formula": format_formula(fits_l[0]["name"], fits_l[0]["params"]),
                "linear_slope": slope_l,
                "linear_r2": float(lin_l["r2"]),
            }
        ax_e.axhline(0, color="gray", lw=0.8, ls="--")
        _add_time_landmarks(ax_e, t_min, t_max, float((eff_mean - eff_std).min()))
        ax_e.set_xlabel("Normalised elapsed time  Δ̃t = log(1 + Δt_hours + 1)")
        ax_e.set_ylabel("Net effective logit bias  a_eff^(l)(Δ̃t)")
        ax_e.set_title(f"KAN (ψ+b) Net Effective Temporal Bias by Layer (n={len(models_info)} seeds)")
        ax_e.legend(fontsize=8.8, frameon=False)
        ax_e.grid(alpha=0.28)
        eff_out = out_dir / f"net_effective_bias{suffix}.png"
        fig_e.savefig(eff_out, dpi=180, bbox_inches="tight")
        plt.close(fig_e)
        summary_json["net_effective_bias"] = net_summary
        print(f"Saved net effective bias figure → {eff_out}")

    # Per-dimension ψ(Δt) symbolic analysis across all loaded checkpoints
    SIMPLE = {
        "Exp decay": (lambda t, a, b, c: a * np.exp(-b * t) + c, [0.1, 0.3, 0.0], ([-1e3, -10.0, -1e3], [1e3, 10.0, 1e3])),
        "Power law": (lambda t, a, b, c: a * np.power(t + 1, -b) + c, [0.1, 0.3, 0.0], ([-1e3, -10.0, -1e3], [1e3, 10.0, 1e3])),
        "Log": (lambda t, a, b: a * np.log(t + 1) + b, [0.1, 0.0], ([-1e3, -1e3], [1e3, 1e3])),
        "Linear": (lambda t, a, b: a * t + b, [0.0, 0.0], ([-1e3, -1e3], [1e3, 1e3])),
    }

    per_seed_mean_r2 = []
    per_seed_gt95 = []
    first_y_mat = None
    first_dim_pred = None
    first_dim_mono = None
    first_dim_r2 = None
    agg_name_counts: Counter = Counter()
    agg_dec, agg_inc, agg_nonm = [], [], []

    for s_idx, (m, _, _) in enumerate(models_info):
        _, y_mat = m.time_encoder.get_decay_curve(n_points=args.n_points, t_min=t_min, t_max=t_max)
        n_pts, n_dims = y_mat.shape
        dim_best_r2 = np.zeros(n_dims)
        dim_best_name = [""] * n_dims
        dim_best_pred = np.zeros((n_pts, n_dims))
        dim_monotone = np.zeros(n_dims, dtype=int)

        for d_i in range(n_dims):
            y_d = y_mat[:, d_i]
            diffs = np.diff(y_d)
            frac_dec = (diffs < 0).mean()
            if frac_dec > 0.85:
                dim_monotone[d_i] = 1
            elif frac_dec < 0.15:
                dim_monotone[d_i] = -1

            best_r2, best_name, best_pred = -np.inf, "—", y_d
            for name, (fn, p0, bnds) in SIMPLE.items():
                try:
                    popt, _ = curve_fit(fn, t_vals, y_d, p0=p0, bounds=bnds, maxfev=5000)
                    pred = fn(t_vals, *popt)
                    r2 = r_squared(y_d, pred)
                    if r2 > best_r2:
                        best_r2, best_name, best_pred = r2, name, pred
                except (RuntimeError, ValueError, OverflowError):
                    pass
            dim_best_r2[d_i] = best_r2
            dim_best_name[d_i] = best_name
            dim_best_pred[:, d_i] = best_pred
            agg_name_counts[best_name] += 1

        per_seed_mean_r2.append(float(dim_best_r2.mean()))
        per_seed_gt95.append(int((dim_best_r2 > 0.95).sum()))
        agg_dec.append(int((dim_monotone == 1).sum()))
        agg_inc.append(int((dim_monotone == -1).sum()))
        agg_nonm.append(int((dim_monotone == 0).sum()))

        if s_idx == 0:
            first_y_mat = y_mat
            first_dim_pred = dim_best_pred
            first_dim_mono = dim_monotone
            first_dim_r2 = dim_best_r2

    S = len(models_info)
    r2_mean_across_seeds = float(np.mean(per_seed_mean_r2))
    r2_std_across_seeds = float(np.std(per_seed_mean_r2, ddof=1)) if S > 1 else 0.0
    gt95_mean = float(np.mean(per_seed_gt95))
    gt95_std = float(np.std(per_seed_gt95, ddof=1)) if S > 1 else 0.0

    print(f"\nPer-dimension ψ(Δt) symbolic summary across n={S} seed(s) (d={first_y_mat.shape[1]}):")
    print(f"  Mean R²       : {r2_mean_across_seeds:.4f} ± {r2_std_across_seeds:.4f}")
    print(f"  Dims R²>0.95  : {gt95_mean:.1f} ± {gt95_std:.1f} / {first_y_mat.shape[1]}")
    print(
        f"  Monotonicity  : dec={np.mean(agg_dec):.1f}, inc={np.mean(agg_inc):.1f}, "
        f"non-mono={np.mean(agg_nonm):.1f}"
    )

    summary_json["psi_per_dim"] = {
        "mean_r2": r2_mean_across_seeds,
        "mean_r2_std": r2_std_across_seeds,
        "dims_gt_095_mean": gt95_mean,
        "dims_gt_095_std": gt95_std,
        "dec_dims_mean": float(np.mean(agg_dec)),
        "inc_dims_mean": float(np.mean(agg_inc)),
        "nonmono_dims_mean": float(np.mean(agg_nonm)),
        "family_counts_total": dict(agg_name_counts),
    }
    (out_dir / f"symbolic_summary{suffix}.json").write_text(json.dumps(summary_json, indent=2))

    # Plot representative 6-panel ψ(Δt) summary
    fig = plt.figure(figsize=(14, 9.2))
    gs = fig.add_gridspec(2, 3, hspace=0.38, wspace=0.34)

    ax0 = fig.add_subplot(gs[0, 0])
    y_mean_seeds = np.stack(
        [m.time_encoder.get_decay_curve(n_points=args.n_points, t_min=t_min, t_max=t_max)[1].mean(axis=1)
         for m, _, _ in models_info],
        axis=0,
    )
    ym0 = y_mean_seeds.mean(axis=0)
    ys0 = y_mean_seeds.std(axis=0, ddof=1) if S > 1 else np.zeros_like(ym0)
    ax0.plot(t_vals, ym0, lw=2.0, color="#2ca02c")
    if S > 1:
        ax0.fill_between(t_vals, ym0 - ys0, ym0 + ys0, color="#2ca02c", alpha=0.2)
    ax0.axhline(0, color="gray", lw=0.6, ls="--")
    _add_time_landmarks(ax0, t_min, t_max, float((ym0 - ys0).min()))
    ax0.set_title(f"Mean ψ(Δ̃t) over 64 dims (n={S})", fontsize=10)
    ax0.set_xlabel("Δ̃t  (log1p hours + 1)")
    ax0.set_ylabel("ψ")
    ax0.grid(alpha=0.3)

    dec_dims = np.where(first_dim_mono == 1)[0]
    inc_dims = np.where(first_dim_mono == -1)[0]
    for col_idx, (title, chosen) in enumerate(
        [
            ("Decreasing dims (seed 1 sample)", dec_dims[: min(6, len(dec_dims))]),
            ("Increasing dims (seed 1 sample)", inc_dims[: min(6, len(inc_dims))]),
        ],
        start=1,
    ):
        ax = fig.add_subplot(gs[0, col_idx])
        cmap = plt.cm.Blues if col_idx == 1 else plt.cm.Reds
        for i, d_i in enumerate(chosen[:6]):
            c = cmap(0.4 + 0.1 * i)
            ax.plot(t_vals, first_y_mat[:, d_i], lw=1.3, color=c, alpha=0.88)
            ax.plot(t_vals, first_dim_pred[:, d_i], lw=1.2, color=c, ls="--", alpha=0.6)
        ax.axhline(0, color="gray", lw=0.6, ls="--")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Δ̃t  (log1p hours + 1)")
        ax.set_ylabel("ψ")
        ax.grid(alpha=0.3)

    ax3 = fig.add_subplot(gs[1, 0])
    ax3.hist(first_dim_r2, bins=20, color="#2ca02c", edgecolor="white", alpha=0.85)
    ax3.axvline(
        r2_mean_across_seeds,
        color="black",
        lw=1.5,
        ls="--",
        label=f"mean R²={r2_mean_across_seeds:.3f}",
    )
    ax3.set_xlabel("R²  (best symbolic fit)")
    ax3.set_ylabel("# dims")
    ax3.set_title("Per-dim goodness of fit", fontsize=10)
    ax3.legend(fontsize=9)
    ax3.grid(alpha=0.3)

    ax4 = fig.add_subplot(gs[1, 1])
    sizes_pie = [float(np.mean(agg_dec)), float(np.mean(agg_inc)), float(np.mean(agg_nonm))]
    labels_pie = [
        f"Decreasing\n({sizes_pie[0]:.0f})",
        f"Increasing\n({sizes_pie[1]:.0f})",
        f"Non-mono\n({sizes_pie[2]:.0f})",
    ]
    colors_pie = ["#4e9af1", "#f4a236", "#aaaaaa"]
    ax4.pie(
        [s for s in sizes_pie if s > 0],
        labels=[l for l, s in zip(labels_pie, sizes_pie) if s > 0],
        colors=[c for c, s in zip(colors_pie, sizes_pie) if s > 0],
        autopct="%1.0f%%",
        startangle=90,
        textprops={"fontsize": 9},
    )
    ax4.set_title(f"Monotonicity of ψ dims (n={S} avg)", fontsize=10)

    ax5 = fig.add_subplot(gs[1, 2])
    formula_names = [n for n, _ in agg_name_counts.most_common()]
    formula_counts = [c / S for _, c in agg_name_counts.most_common()]
    bars = ax5.barh(formula_names, formula_counts, color="#2ca02c", alpha=0.82)
    ax5.set_xlabel("Avg # dims per seed")
    ax5.set_title("Best symbolic fit per dim", fontsize=10)
    ax5.grid(axis="x", alpha=0.3)
    for bar, v in zip(bars, formula_counts):
        ax5.text(v + 0.3, bar.get_y() + bar.get_height() / 2, f"{v:.1f}", va="center", fontsize=9)

    out = out_dir / f"symbolic_extraction{suffix}.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved symbolic figure → {out}")


if __name__ == "__main__":
    main()

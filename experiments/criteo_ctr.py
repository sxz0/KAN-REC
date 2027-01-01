"""
KAN-REC: CTR experiment on Criteo.

Trains DeepFM with a swappable numerical encoder (KAN / AutoDis / raw)
and reports AUC, log-loss, inference latency, and parameter count.

Quick smoke test (no data download needed):
    python experiments/criteo_ctr.py --synthetic --encoder kan --epochs 2

Full run (requires Criteo train.txt):
    python experiments/criteo_ctr.py --data-path data/criteo/train.txt \\
        --sample-size 1000000 --encoder kan --plot-splines
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import log_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.criteo import (
    N_CATEGORICAL,
    N_NUMERICAL,
    NUMERICAL_COLS,
    get_criteo_loaders,
)
from src.encoders import build_encoder
from src.encoders.kan_numerical import KANNumericalEncoder
from src.models.deepfm_kan import DeepFM


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="KAN-REC CTR experiment on Criteo")

    # Data
    p.add_argument("--data-path", default=None, metavar="PATH",
                   help="Path to Criteo train.txt (TSV)")
    p.add_argument("--synthetic", action="store_true",
                   help="Use synthetic Criteo-schema data (no download needed)")
    p.add_argument("--synthetic-n", type=int, default=100_000,
                   help="Rows of synthetic data")
    p.add_argument("--sample-size", type=int, default=None,
                   help="Cap dataset to this many rows")
    p.add_argument("--cat-vocab-size", type=int, default=10_000)
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--test-frac", type=float, default=0.1)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--num-workers", type=int, default=0)

    # Encoder
    p.add_argument("--encoder", choices=["kan", "autodis", "raw"], default="kan")
    p.add_argument("--grid-size", type=int, default=5,
                   help="KAN: B-spline grid size")
    p.add_argument("--spline-order", type=int, default=3,
                   help="KAN: spline polynomial order")
    p.add_argument("--n-buckets", type=int, default=16,
                   help="AutoDis: number of meta-embeddings H")

    # Model
    p.add_argument("--embed-dim", type=int, default=16)
    p.add_argument("--hidden-dims", type=int, nargs="+", default=[400, 400])
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--deep-type", choices=["mlp", "kan"], default="mlp",
                   help="Deep component type: standard MLP or KAN interaction layer")
    p.add_argument("--deep-hidden-dims", type=int, nargs="+", default=None,
                   help="Hidden dims for deep component (default: --hidden-dims value)")

    # Training
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-6)
    p.add_argument("--pos-weight-mode", choices=["none", "balanced"], default="none",
                   help="BCE loss weighting: 'none' (calibrated probabilities, standard CTR LogLoss) or 'balanced'")
    p.add_argument("--seed", type=int, default=42)

    # Output
    p.add_argument("--save-dir", default="saved")
    p.add_argument("--plot-splines", action="store_true",
                   help="Plot learned spline curves after training (KAN only)")
    p.add_argument("--latency-batches", type=int, default=50,
                   help="Number of batches used for latency measurement")

    return p.parse_args()


# ── Evaluation helpers ────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model: nn.Module, loader, device) -> tuple[float, float]:
    model.eval()
    all_preds, all_labels = [], []
    for num_x, cat_x, labels in loader:
        preds = model(cat_x.to(device), num_x.to(device)).cpu().numpy()
        all_preds.append(preds)
        all_labels.append(labels.numpy())
    preds = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)
    return roc_auc_score(labels, preds), log_loss(labels, preds)


@torch.no_grad()
def measure_latency(model: nn.Module, loader, device, n_batches: int = 50) -> float:
    """Returns median inference time per batch in milliseconds."""
    model.eval()
    times: list[float] = []
    use_cuda = device.type == "cuda"
    for i, (num_x, cat_x, _) in enumerate(loader):
        if i >= n_batches:
            break
        num_x, cat_x = num_x.to(device), cat_x.to(device)
        if use_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = model(cat_x, num_x)
        if use_cuda:
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    return float(np.median(times)) * 1000.0


# ── Spline visualization ──────────────────────────────────────────────────────

def plot_splines(encoder: KANNumericalEncoder, save_dir: str) -> None:
    n = encoder.n_fields
    ncols = 4
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 3.5, nrows * 2.8))
    axes = axes.flatten()

    for j in range(n):
        x_vals, y_vals = encoder.get_spline_curve(j)
        mean_curve = y_vals.mean(axis=1)
        ax = axes[j]
        ax.plot(x_vals, mean_curve, lw=2, color="steelblue")
        ax.axhline(0, color="gray", lw=0.5, ls="--")
        ax.set_title(NUMERICAL_COLS[j], fontsize=9)
        ax.set_xlabel("x (z-scored)", fontsize=7)
        ax.set_ylabel("φ(x) mean", fontsize=7)
        ax.grid(True, alpha=0.3)

    for k in range(n, len(axes)):
        axes[k].set_visible(False)

    fig.suptitle("KAN Numerical Encoder — Learned Spline Curves", fontsize=11)
    plt.tight_layout()
    out = Path(save_dir) / "splines.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Spline plot saved → {out}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    deep_hidden = args.deep_hidden_dims if args.deep_hidden_dims is not None else args.hidden_dims
    run_name = f"{args.encoder}_deep{args.deep_type}"
    save_dir = Path(args.save_dir) / run_name
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*55}")
    print(f"  KAN-REC CTR Experiment")
    print(f"  Encoder   : {args.encoder}  |  Deep: {args.deep_type}")
    print(f"  Device    : {device}")
    print(f"{'='*55}")

    # ── Data ──────────────────────────────────────────────────────────────────
    print("\n[1/4] Loading data...")
    train_loader, val_loader, test_loader, cat_vocab_sizes = get_criteo_loaders(
        path=args.data_path,
        sample_size=args.sample_size,
        cat_vocab_size=args.cat_vocab_size,
        val_frac=args.val_frac,
        test_frac=args.test_frac,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        synthetic=args.synthetic,
        synthetic_n=args.synthetic_n,
    )
    print(f"  Batches — train: {len(train_loader)}  val: {len(val_loader)}  test: {len(test_loader)}")

    # ── Model ─────────────────────────────────────────────────────────────────
    print("\n[2/4] Building model...")
    encoder_kwargs: dict = {}
    if args.encoder == "kan":
        encoder_kwargs = dict(grid_size=args.grid_size, spline_order=args.spline_order)
    elif args.encoder == "autodis":
        encoder_kwargs = dict(n_buckets=args.n_buckets)

    numerical_encoder = build_encoder(
        args.encoder, N_NUMERICAL, args.embed_dim, **encoder_kwargs
    )
    model = DeepFM(
        cat_vocab_sizes=cat_vocab_sizes,
        n_numerical_fields=N_NUMERICAL,
        embed_dim=args.embed_dim,
        hidden_dims=deep_hidden,
        dropout=args.dropout,
        numerical_encoder=numerical_encoder,
        deep_type=args.deep_type,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parameters: {n_params:,}")

    # Warm up KAN grids — use a small sample to avoid OOM in lstsq
    # (KANLinear(624, 64) grid update needs O(N × 624²) memory; cap at 256 rows)
    GRID_SAMPLE = 256
    first_num, first_cat, _ = next(iter(train_loader))
    first_num = first_num[:GRID_SAMPLE].to(device)
    first_cat = first_cat[:GRID_SAMPLE].to(device)
    if args.encoder == "kan":
        model.numerical_encoder.update_grid(first_num)
        print("  KAN numerical encoder grid updated")
    if args.deep_type == "kan":
        model.update_deep_grid(first_cat, first_num)
        print("  KAN deep layer grid updated")

    # ── Training ──────────────────────────────────────────────────────────────
    print("\n[3/4] Training...")

    # Compute class balance from training data
    n_pos, n_neg = 0, 0
    for _, _, y in train_loader:
        n_pos += int(y.sum().item())
        n_neg += int((1 - y).sum().item())
    pos_rate = n_pos / max(n_pos + n_neg, 1)
    pos_weight = (n_neg / max(n_pos, 1)) if args.pos_weight_mode == "balanced" else 1.0
    trivial_ll = -(pos_rate * np.log(max(pos_rate, 1e-12)) + (1 - pos_rate) * np.log(max(1 - pos_rate, 1e-12)))
    print(f"  CTR={pos_rate:.3%}  trivial_logloss={trivial_ll:.4f}  pos_weight_mode={args.pos_weight_mode} (w={pos_weight:.2f})")

    import torch.nn.functional as F

    pos_weight_t = (
        torch.tensor(pos_weight, dtype=torch.float32, device=device)
        if args.pos_weight_mode == "balanced"
        else None
    )

    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    best_val_auc = 0.0
    best_ckpt = save_dir / f"best_{run_name}_seed{args.seed}.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        t0 = time.time()

        for step, (num_x, cat_x, labels) in enumerate(train_loader):
            num_x = num_x.to(device)
            cat_x = cat_x.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = model(cat_x, num_x, return_logits=True)
            loss = F.binary_cross_entropy_with_logits(
                logits, labels, pos_weight=pos_weight_t
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            epoch_loss += loss.item()

            if (step + 1) % max(1, len(train_loader) // 5) == 0:
                print(
                    f"  epoch {epoch}  step {step+1}/{len(train_loader)}"
                    f"  loss={loss.item():.4f}"
                )

        val_auc, val_ll = evaluate(model, val_loader, device)
        elapsed = time.time() - t0
        print(
            f"Epoch {epoch}/{args.epochs}"
            f"  train_loss={epoch_loss/len(train_loader):.4f}"
            f"  val_auc={val_auc:.4f}  val_logloss={val_ll:.4f}"
            f"  ({elapsed:.1f}s)"
        )

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            torch.save(model.state_dict(), best_ckpt)

    # ── Evaluation ────────────────────────────────────────────────────────────
    print("\n[4/4] Evaluating best model...")
    model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))
    test_auc, test_ll = evaluate(model, test_loader, device)
    latency_ms = measure_latency(
        model, test_loader, device, n_batches=args.latency_batches
    )

    print(f"\n{'='*55}")
    print(f"  Encoder    : {args.encoder}  |  Deep: {args.deep_type}")
    print(f"  Test AUC   : {test_auc:.4f}")
    print(f"  Test LogLoss: {test_ll:.4f}")
    print(f"  Latency    : {latency_ms:.2f} ms/batch  (bs={args.batch_size})")
    print(f"  Params     : {n_params:,}")
    print(f"{'='*55}\n")

    result = {
        "encoder": args.encoder,
        "deep_type": args.deep_type,
        "seed": args.seed,
        "n_params": n_params,
        "latency_ms": latency_ms,
        "AUC": test_auc,
        "LogLoss": test_ll,
    }
    json_path = save_dir / f"results_seed{args.seed}.json"
    json_path.write_text(json.dumps(result, indent=2))
    print(f"Results saved → {json_path}")

    if args.plot_splines and args.encoder == "kan":
        plot_splines(model.numerical_encoder, str(save_dir))


if __name__ == "__main__":
    main()

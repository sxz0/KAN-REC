"""
KAN-REC Sequential Recommendation Benchmark (ML-1M, Last.fm-2k, Brightkite, Amazon).

Trains TiSASRec with a swappable time encoder:
  - none         : NullTimeEncoder (plain SASRec, no pairwise time contractions)
  - alibi        : Fixed continuous-time ALiBi slope(s) (0 params; geometric multi-head slopes)
  - linear_bias  : Learnable continuous-time linear slope(s) w_{l,h} * (Δt - log 2)
  - kan_bias     : Identifiable 1D KAN B-spline bias b_{l,h}(Δt) (10 params per layer×head)
  - sinusoidal   : Fixed multi-frequency sinusoidal Δt vector (0 params)
  - bucket       : TiSASRec discrete bucket lookup (H=256 default, or H=10 iso-parameter)
  - kan          : Full 64-dim KAN content–time spline ψ(Δt) (+ optional scalar bias b(Δt))
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.baselines.time_bias import (
    ALiBiTimeEncoder,
    KANBiasOnlyEncoder,
    LearnableLinearBiasEncoder,
)
from src.baselines.time_buckets import BucketTimeEncoder
from src.baselines.time_null import NullTimeEncoder
from src.baselines.time_sinusoidal import SinusoidalTimeEncoder
from src.data.amazon import get_amazon_loaders
from src.data.brightkite import get_brightkite_loaders
from src.data.lastfm import get_lastfm_loaders
from src.data.ml1m import get_ml1m_loaders, pairwise_delta_t_from_ts
from src.encoders.kan_time import KANTimeEncoder
from src.models.tisasrec_kan import TiSASRec


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="KAN-REC sequential recommendation benchmark")

    # Data
    p.add_argument(
        "--data-source",
        choices=["ml1m", "amazon", "lastfm", "brightkite"],
        default="ml1m",
        help="Dataset: ml1m, amazon, lastfm, or brightkite",
    )
    p.add_argument(
        "--amazon-subset",
        default="Beauty",
        choices=["Beauty", "Sports_and_Outdoors", "Toys_and_Games", "Clothing_Shoes_and_Jewelry"],
    )
    p.add_argument("--data-dir", default=None)
    p.add_argument("--max-seq-len", type=int, default=20)
    p.add_argument(
        "--max-train-per-user",
        type=int,
        default=10,
        help="Sliding windows per user for training (0=all uncapped, N=most recent N)",
    )
    p.add_argument("--brightkite-min-item-freq", type=int, default=50)
    p.add_argument("--brightkite-min-interactions", type=int, default=5)
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--synthetic-n-users", type=int, default=1000)
    p.add_argument("--synthetic-n-items", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--num-workers", type=int, default=0)

    # Time encoder
    p.add_argument(
        "--encoder",
        choices=["kan", "kan_bias", "linear_bias", "alibi", "sinusoidal", "bucket", "none"],
        default="kan",
    )
    p.add_argument("--alibi-slope", type=float, default=0.25)
    p.add_argument("--grid-size", type=int, default=5)
    p.add_argument("--spline-order", type=int, default=3)
    p.add_argument("--grid-eps", type=float, default=0.02)
    p.add_argument("--grid-warmup-batches", type=int, default=4)
    p.add_argument("--grid-update-every", type=int, default=0)
    p.add_argument("--mono-reg", type=float, default=0.0)
    p.add_argument("--smooth-reg", type=float, default=0.0)
    p.add_argument(
        "--time-bias",
        action="store_true",
        help="Add learnable scalar KAN temporal attention bias b(Δt) to --encoder kan",
    )
    p.add_argument(
        "--per-layer-bias",
        action="store_true",
        help="Learn distinct temporal bias curves per Transformer layer (and per head when --n-heads > 1)",
    )
    p.add_argument("--n-buckets", type=int, default=256)

    # Model
    p.add_argument("--embed-dim", type=int, default=64)
    p.add_argument("--n-layers", type=int, default=2)
    p.add_argument("--n-heads", type=int, default=1)
    p.add_argument("--ffn-dim", type=int, default=256)
    p.add_argument("--attn-dropout", type=float, default=0.2)
    p.add_argument("--ffn-dropout", type=float, default=0.2)

    # Training
    p.add_argument("--loss", choices=["bpr", "ce"], default="bpr")
    p.add_argument("--filter-neg", action="store_true")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-6)
    p.add_argument("--seed", type=int, default=42)

    # Eval
    p.add_argument("--k", type=int, nargs="+", default=[5, 10, 20])
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--latency-batches", type=int, default=50)

    # Output
    p.add_argument("--save-dir", default="saved")
    p.add_argument("--run-tag", default=None, help="Optional custom encoder subfolder name")
    p.add_argument("--plot-decay", action="store_true")

    return p.parse_args()


def _resolve_run_tag(args: argparse.Namespace) -> str:
    if args.run_tag:
        return args.run_tag
    tag = args.encoder
    if args.encoder == "bucket" and args.n_buckets != 256:
        tag = f"bucket_h{args.n_buckets}"
    if args.per_layer_bias and args.encoder in ("kan_bias", "linear_bias", "kan"):
        tag = f"{tag}_layer"
    if args.n_heads > 1:
        tag = f"{tag}_mh{args.n_heads}"
    return tag


def hit_at_k(scores: torch.Tensor, labels: torch.Tensor, k: int) -> float:
    topk = scores.topk(k, dim=-1).indices
    correct = (topk == labels.unsqueeze(1)).any(dim=1)
    return correct.float().mean().item()


def ndcg_at_k(scores: torch.Tensor, labels: torch.Tensor, k: int) -> float:
    topk = scores.topk(k, dim=-1).indices
    hits = topk == labels.unsqueeze(1)
    ranks = hits.float().argmax(dim=1) + 1
    found = hits.any(dim=1)
    dcg = torch.where(
        found,
        1.0 / torch.log2(ranks.float() + 1),
        torch.zeros_like(ranks, dtype=torch.float),
    )
    return dcg.mean().item()


def _to_delta_t(ts_or_dt: torch.Tensor, device) -> torch.Tensor:
    t = ts_or_dt.to(device, non_blocking=True)
    return pairwise_delta_t_from_ts(t) if t.ndim == 2 else t


@torch.no_grad()
def evaluate(
    model: TiSASRec,
    loader,
    device,
    n_items: int,
    ks: list[int],
) -> dict[str, float]:
    model.eval()
    hit_sums = {k: 0.0 for k in ks}
    ndcg_sums = {k: 0.0 for k in ks}
    n_examples = 0

    all_items = torch.arange(1, n_items + 1, device=device)

    for item_seq, delta_t, labels in loader:
        item_seq = item_seq.to(device, non_blocking=True)
        delta_t = _to_delta_t(delta_t, device)
        labels = labels.to(device, non_blocking=True)
        pad_mask = item_seq == 0
        batch_n = labels.size(0)

        scores = model.predict(item_seq, delta_t, all_items, pad_mask=pad_mask)
        for k in ks:
            hit_sums[k] += hit_at_k(scores, labels - 1, k) * batch_n
            ndcg_sums[k] += ndcg_at_k(scores, labels - 1, k) * batch_n
        n_examples += batch_n

    return {
        **{f"HR@{k}": hit_sums[k] / n_examples for k in ks},
        **{f"NDCG@{k}": ndcg_sums[k] / n_examples for k in ks},
    }


@torch.no_grad()
def measure_latency(model, loader, device, n_batches: int = 50, n_items: int | None = None) -> tuple[float, float]:
    """
    Returns (backbone_latency_ms, full_predict_latency_ms) across full-sized batches,
    properly passing `pad_mask = (item_seq == 0)` and warming up CUDA kernels first.
    """
    model.eval()
    fwd_times: list[float] = []
    pred_times: list[float] = []
    use_cuda = device.type == "cuda"
    all_items = torch.arange(1, (n_items or model.n_items) + 1, device=device)

    # 2 warmup steps so cuBLAS / allocator overhead does not skew batch 0
    for wi, (w_seq, w_dt, _) in enumerate(loader):
        if wi >= 2:
            break
        w_seq = w_seq.to(device, non_blocking=True)
        w_dt = _to_delta_t(w_dt, device)
        _ = model.predict(w_seq, w_dt, all_items, pad_mask=(w_seq == 0))
    if use_cuda:
        torch.cuda.synchronize()

    full_times: list[tuple[int, float, float]] = []
    for i, (item_seq, delta_t, _) in enumerate(loader):
        if i >= n_batches:
            break
        bs = item_seq.size(0)
        item_seq = item_seq.to(device, non_blocking=True)
        delta_t = _to_delta_t(delta_t, device)
        pad_mask = item_seq == 0

        if use_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = model(item_seq, delta_t, pad_mask=pad_mask)
        if use_cuda:
            torch.cuda.synchronize()
        dt_fwd = time.perf_counter() - t0

        if use_cuda:
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        _ = model.predict(item_seq, delta_t, all_items, pad_mask=pad_mask)
        if use_cuda:
            torch.cuda.synchronize()
        dt_pred = time.perf_counter() - t1

        full_times.append((bs, dt_fwd, dt_pred))

    if not full_times:
        return 0.0, 0.0
    max_bs = max(t[0] for t in full_times)
    fwd_times = [t[1] for t in full_times if t[0] == max_bs] or [t[1] for t in full_times]
    pred_times = [t[2] for t in full_times if t[0] == max_bs] or [t[2] for t in full_times]
    return float(np.median(fwd_times)) * 1000.0, float(np.median(pred_times)) * 1000.0


def plot_decay_curve(encoder: KANTimeEncoder, save_dir: str) -> None:
    t_vals, y_vals = encoder.get_decay_curve()
    mean_curve = y_vals.mean(axis=1)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(t_vals, mean_curve, lw=2, color="steelblue")
    ax.axhline(0, color="gray", lw=0.5, ls="--")
    ax.set_xlabel("Δt  (log-normalised hours)")
    ax.set_ylabel("ψ(Δt) mean over d")
    ax.set_title("KAN Time Encoder — Learned Temporal Decay Curve")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out = Path(save_dir) / "decay_curve.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Decay curve saved → {out}")


def _valid_causal_delta_t(item_seq: torch.Tensor, delta_t: torch.Tensor) -> torch.Tensor:
    L = item_seq.size(1)
    non_pad = item_seq != 0
    causal_ok = torch.tril(torch.ones(L, L, dtype=torch.bool, device=item_seq.device))
    valid = (non_pad.unsqueeze(2) & non_pad.unsqueeze(1)) & causal_ok.unsqueeze(0)
    return delta_t[valid] if valid.any() else delta_t.reshape(-1)


def _sample_negatives(labels: torch.Tensor, n_items: int, filter_neg: bool) -> torch.Tensor:
    neg_ids = torch.randint(1, n_items + 1, labels.shape, device=labels.device)
    if filter_neg and n_items > 1:
        clash = neg_ids == labels
        while clash.any():
            neg_ids[clash] = torch.randint(
                1, n_items + 1, (int(clash.sum().item()),), device=labels.device
            )
            clash = neg_ids == labels
    return neg_ids


def build_time_encoder(args, embed_dim: int) -> nn.Module:
    if args.encoder == "kan":
        return KANTimeEncoder(
            embed_dim=embed_dim,
            grid_size=args.grid_size,
            spline_order=args.spline_order,
            grid_eps=args.grid_eps,
            use_bias=args.time_bias,
            n_layers=args.n_layers,
            n_heads=args.n_heads,
            per_layer_bias=args.per_layer_bias,
        )
    elif args.encoder == "kan_bias":
        return KANBiasOnlyEncoder(
            embed_dim=embed_dim,
            grid_size=args.grid_size,
            spline_order=args.spline_order,
            grid_eps=args.grid_eps,
            n_layers=args.n_layers,
            n_heads=args.n_heads,
            per_layer=args.per_layer_bias,
        )
    elif args.encoder == "linear_bias":
        return LearnableLinearBiasEncoder(
            embed_dim=embed_dim,
            n_layers=args.n_layers,
            n_heads=args.n_heads,
            per_layer=args.per_layer_bias,
        )
    elif args.encoder == "alibi":
        return ALiBiTimeEncoder(
            embed_dim=embed_dim,
            slope=args.alibi_slope,
            n_heads=args.n_heads,
        )
    elif args.encoder == "sinusoidal":
        return SinusoidalTimeEncoder(embed_dim=embed_dim)
    elif args.encoder == "bucket":
        return BucketTimeEncoder(embed_dim=embed_dim, n_buckets=args.n_buckets)
    elif args.encoder == "none":
        return NullTimeEncoder(embed_dim=embed_dim)
    else:
        raise ValueError(f"Unknown encoder: {args.encoder}")


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.data_source == "amazon":
        dataset_tag = f"amazon_{args.amazon_subset.lower().split('_')[0]}"
    elif args.data_source == "lastfm":
        dataset_tag = "lastfm"
    elif args.data_source == "brightkite":
        dataset_tag = "brightkite"
    else:
        dataset_tag = "ml1m"

    run_tag = _resolve_run_tag(args)
    save_dir = Path(args.save_dir) / dataset_tag / run_tag
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(
        f"  KAN-REC Sequential Rec  |  Dataset: {dataset_tag}  |  Run: {run_tag} "
        f"(heads={args.n_heads})"
    )
    print(f"  Device: {device}")
    print(f"{'='*60}")

    # ── Data ──────────────────────────────────────────────────────────────
    print("\n[1/4] Loading data...")
    if args.data_source == "amazon":
        data_dir = args.data_dir or "data/amazon"
        train_loader, val_loader, test_loader, n_items = get_amazon_loaders(
            data_dir=data_dir,
            subset=args.amazon_subset,
            max_seq_len=args.max_seq_len,
            max_train_per_user=args.max_train_per_user,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            pairwise_on_cpu=False,
        )
    elif args.data_source == "lastfm":
        data_dir = args.data_dir or "data/lastfm"
        train_loader, val_loader, test_loader, n_items = get_lastfm_loaders(
            data_dir=data_dir,
            max_seq_len=args.max_seq_len,
            max_train_per_user=args.max_train_per_user,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            pairwise_on_cpu=False,
        )
    elif args.data_source == "brightkite":
        data_dir = args.data_dir or "data/brightkite"
        train_loader, val_loader, test_loader, n_items = get_brightkite_loaders(
            data_dir=data_dir,
            max_seq_len=args.max_seq_len,
            max_train_per_user=args.max_train_per_user,
            min_item_freq=args.brightkite_min_item_freq,
            min_interactions=args.brightkite_min_interactions,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            synthetic=args.synthetic,
            synthetic_n_users=args.synthetic_n_users,
            synthetic_n_items=args.synthetic_n_items,
            pairwise_on_cpu=False,
        )
    else:
        data_dir = args.data_dir or "data/ml1m"
        train_loader, val_loader, test_loader, n_items = get_ml1m_loaders(
            data_dir=data_dir,
            max_seq_len=args.max_seq_len,
            max_train_per_user=args.max_train_per_user,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            synthetic=args.synthetic,
            synthetic_n_users=args.synthetic_n_users,
            synthetic_n_items=args.synthetic_n_items,
            pairwise_on_cpu=False,
        )
    print(f"  Items: {n_items}  |  Train windows: {len(train_loader.dataset):,}  |  Train batches: {len(train_loader)}")

    # ── Model ─────────────────────────────────────────────────────────────
    print("\n[2/4] Building model...")
    time_encoder = build_time_encoder(args, args.embed_dim)
    model = TiSASRec(
        n_items=n_items,
        max_seq_len=args.max_seq_len,
        embed_dim=args.embed_dim,
        n_layers=args.n_layers,
        ffn_dim=args.ffn_dim,
        attn_dropout=args.attn_dropout,
        ffn_dropout=args.ffn_dropout,
        time_encoder=time_encoder,
        n_heads=args.n_heads,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_enc_params = sum(p.numel() for p in model.time_encoder.parameters() if p.requires_grad)
    print(f"  Total Parameters: {n_params:,}  |  Encoder Parameters: {n_enc_params:,}")

    # Warm up KAN grid on valid causal non-padded delta_t pairs (multi-batch)
    if args.encoder in ("kan", "kan_bias"):
        dt_chunks = []
        for bi, (w_seq, w_dt, _) in enumerate(train_loader):
            if bi >= max(1, args.grid_warmup_batches):
                break
            dt_chunks.append(_valid_causal_delta_t(w_seq.to(device), _to_delta_t(w_dt, device)))
        dt_for_grid = torch.cat(dt_chunks, dim=0)
        model.time_encoder.update_grid(dt_for_grid)
        print(
            f"  KAN time grid updated on {dt_for_grid.numel():,} valid causal Δt pairs "
            f"({len(dt_chunks)} batches, grid_eps={args.grid_eps})"
        )

    # ── Training ──────────────────────────────────────────────────────────
    print(f"\n[3/4] Training (loss={args.loss})...")
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    best_ndcg10 = -1.0
    seed_ckpt = save_dir / f"best_{run_tag}_seed{args.seed}.pt"
    latest_ckpt = save_dir / f"best_{args.encoder}.pt"

    # Fast GPU-resident tensor batching when dataset fits easily in VRAM (<250 MB)
    train_ds = train_loader.dataset
    use_gpu_resident = (
        device.type == "cuda"
        and hasattr(train_ds, "item_seqs")
        and hasattr(train_ds, "ts_seqs")
        and not train_ds.pairwise_on_cpu
        and len(train_ds) <= 1_000_000
    )
    if use_gpu_resident:
        seqs_gpu = train_ds.item_seqs.to(device)
        ts_gpu = train_ds.ts_seqs.to(device)
        lbls_gpu = train_ds.labels_t.to(device)
        n_train = len(train_ds)
        n_steps = (n_train + args.batch_size - 1) // args.batch_size

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        t0 = time.time()

        if (
            args.encoder in ("kan", "kan_bias")
            and args.grid_update_every > 0
            and epoch > 1
            and (epoch - 1) % args.grid_update_every == 0
        ):
            g_seq, g_dt, _ = next(iter(train_loader))
            dt_for_grid = _valid_causal_delta_t(g_seq.to(device), _to_delta_t(g_dt, device))
            model.time_encoder.update_grid(dt_for_grid)
            print(f"    KAN grid refreshed at epoch {epoch} ({dt_for_grid.numel():,} valid Δt pairs)")

        if use_gpu_resident:
            perm = torch.randperm(n_train, device=device)
            for start in range(0, n_train, args.batch_size):
                idx = perm[start : start + args.batch_size]
                item_seq = seqs_gpu[idx]
                delta_t = pairwise_delta_t_from_ts(ts_gpu[idx])
                labels = lbls_gpu[idx]
                pad_mask = item_seq == 0

                optimizer.zero_grad(set_to_none=True)
                h = model(item_seq, delta_t, pad_mask=pad_mask)[:, -1, :]

                if args.loss == "ce":
                    logits = h @ model.item_emb.weight[1:].T
                    loss = nn.functional.cross_entropy(logits, labels - 1)
                else:
                    neg_ids = _sample_negatives(labels, n_items, args.filter_neg)
                    pos_scores = (h * model.item_emb(labels)).sum(-1)
                    neg_scores = (h * model.item_emb(neg_ids)).sum(-1)
                    loss = -nn.functional.logsigmoid(pos_scores - neg_scores).mean()

                if args.encoder in ("kan", "kan_bias") and args.mono_reg > 0.0:
                    loss = loss + args.mono_reg * model.time_encoder.monotonicity_loss()
                if args.encoder in ("kan", "kan_bias") and args.smooth_reg > 0.0:
                    loss = loss + args.smooth_reg * model.time_encoder.smoothness_loss()

                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                epoch_loss += loss.item()
            avg_loss = epoch_loss / n_steps
        else:
            for item_seq, delta_t, labels in train_loader:
                item_seq = item_seq.to(device, non_blocking=True)
                delta_t = _to_delta_t(delta_t, device)
                labels = labels.to(device, non_blocking=True)
                pad_mask = item_seq == 0

                optimizer.zero_grad(set_to_none=True)
                h = model(item_seq, delta_t, pad_mask=pad_mask)[:, -1, :]

                if args.loss == "ce":
                    logits = h @ model.item_emb.weight[1:].T
                    loss = nn.functional.cross_entropy(logits, labels - 1)
                else:
                    neg_ids = _sample_negatives(labels, n_items, args.filter_neg)
                    pos_scores = (h * model.item_emb(labels)).sum(-1)
                    neg_scores = (h * model.item_emb(neg_ids)).sum(-1)
                    loss = -nn.functional.logsigmoid(pos_scores - neg_scores).mean()

                if args.encoder in ("kan", "kan_bias") and args.mono_reg > 0.0:
                    loss = loss + args.mono_reg * model.time_encoder.monotonicity_loss()
                if args.encoder in ("kan", "kan_bias") and args.smooth_reg > 0.0:
                    loss = loss + args.smooth_reg * model.time_encoder.smoothness_loss()

                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                epoch_loss += loss.item()
            avg_loss = epoch_loss / len(train_loader)

        elapsed = time.time() - t0
        print(f"  Epoch {epoch}/{args.epochs}  loss={avg_loss:.4f}  ({elapsed:.1f}s)")

        if epoch % args.eval_every == 0 or epoch == args.epochs:
            metrics = evaluate(model, val_loader, device, n_items, args.k)
            metrics_str = "  ".join(f"{k}={v:.4f}" for k, v in metrics.items())
            print(f"    val  {metrics_str}")

            ndcg10 = metrics.get("NDCG@10", 0.0)
            if ndcg10 > best_ndcg10:
                best_ndcg10 = ndcg10
                torch.save(model.state_dict(), seed_ckpt)
                shutil.copyfile(seed_ckpt, latest_ckpt)

    if use_gpu_resident:
        del seqs_gpu, ts_gpu, lbls_gpu

    # ── Evaluation ────────────────────────────────────────────────────────
    print("\n[4/4] Evaluating best model...")
    model.load_state_dict(torch.load(seed_ckpt, map_location=device, weights_only=True))
    test_metrics = evaluate(model, test_loader, device, n_items, args.k)
    latency_ms, predict_latency_ms = measure_latency(
        model, test_loader, device, args.latency_batches, n_items=n_items
    )

    print(f"\n{'='*60}")
    print(f"  Run       : {run_tag}  (encoder={args.encoder}, heads={args.n_heads})")
    for k, v in test_metrics.items():
        print(f"  {k:<12}: {v:.4f}")
    print(f"  Latency   : {latency_ms:.2f} ms/batch (fwd) | {predict_latency_ms:.2f} ms/batch (predict)  (bs={args.batch_size})")
    print(f"  Params    : {n_params:,}  (encoder: {n_enc_params:,})")
    print(f"{'='*60}\n")

    result = {
        "encoder": args.encoder,
        "run_tag": run_tag,
        "loss": args.loss,
        "filter_neg": args.filter_neg,
        "n_heads": args.n_heads,
        "n_layers": args.n_layers,
        "n_buckets": args.n_buckets if args.encoder == "bucket" else None,
        "per_layer_bias": args.per_layer_bias,
        "grid_eps": args.grid_eps,
        "grid_warmup_batches": args.grid_warmup_batches,
        "grid_update_every": args.grid_update_every,
        "mono_reg": args.mono_reg,
        "smooth_reg": args.smooth_reg,
        "time_bias": args.time_bias or (args.encoder in ("kan_bias", "linear_bias", "alibi")),
        "alibi_slope": args.alibi_slope if args.encoder == "alibi" else None,
        "batch_size": args.batch_size,
        "max_train_per_user": args.max_train_per_user,
        "epochs": args.epochs,
        "seed": args.seed,
        "n_params": n_params,
        "n_enc_params": n_enc_params,
        "latency_ms": latency_ms,
        "predict_latency_ms": predict_latency_ms,
        **test_metrics,
    }
    json_path = save_dir / f"results_seed{args.seed}.json"
    json_path.write_text(json.dumps(result, indent=2))
    print(f"Results saved → {json_path}")

    if args.plot_decay and args.encoder == "kan":
        plot_decay_curve(model.time_encoder, str(save_dir))


if __name__ == "__main__":
    main()

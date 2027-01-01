"""
KAN time encoder hyperparameter sensitivity — grid size G × spline order κ.

Supports both BPR and full-softmax CE across ml1m, lastfm, and brightkite,
with proper pad_mask handling and causal multi-batch knot warm-up.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent.parent))

from experiments.sequential_rec import (
    _sample_negatives,
    _to_delta_t,
    _valid_causal_delta_t,
    evaluate,
    measure_latency,
)
from src.baselines.time_bias import KANBiasOnlyEncoder
from src.data.brightkite import get_brightkite_loaders
from src.data.lastfm import get_lastfm_loaders
from src.data.ml1m import get_ml1m_loaders, pairwise_delta_t_from_ts
from src.encoders.kan_time import KANTimeEncoder
from src.models.tisasrec_kan import TiSASRec


def _load_data(args: argparse.Namespace):
    if args.data_source == "lastfm":
        data_dir = args.data_dir or "data/lastfm"
        return get_lastfm_loaders(
            data_dir=data_dir,
            max_seq_len=args.max_seq_len,
            max_train_per_user=args.max_train_per_user,
            batch_size=args.batch_size,
            pairwise_on_cpu=False,
        )
    if args.data_source == "brightkite":
        data_dir = args.data_dir or "data/brightkite"
        return get_brightkite_loaders(
            data_dir=data_dir,
            max_seq_len=args.max_seq_len,
            max_train_per_user=args.max_train_per_user,
            batch_size=args.batch_size,
            synthetic=args.synthetic,
            synthetic_n_users=args.synthetic_n_users,
            synthetic_n_items=args.synthetic_n_items,
            pairwise_on_cpu=False,
        )
    data_dir = args.data_dir or "data/ml1m"
    return get_ml1m_loaders(
        data_dir=data_dir,
        max_seq_len=args.max_seq_len,
        max_train_per_user=args.max_train_per_user,
        batch_size=args.batch_size,
        synthetic=args.synthetic,
        synthetic_n_users=args.synthetic_n_users,
        synthetic_n_items=args.synthetic_n_items,
        pairwise_on_cpu=False,
    )


def train_and_eval(
    grid_size: int,
    spline_order: int,
    loaders: tuple,
    args: argparse.Namespace,
    device: torch.device,
) -> dict:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_loader, val_loader, test_loader, n_items = loaders

    if args.encoder == "kan_bias":
        enc = KANBiasOnlyEncoder(
            embed_dim=args.embed_dim,
            grid_size=grid_size,
            spline_order=spline_order,
            grid_eps=args.grid_eps,
            n_layers=args.n_layers,
            n_heads=args.n_heads,
            per_layer=args.per_layer_bias,
        )
    else:
        enc = KANTimeEncoder(
            embed_dim=args.embed_dim,
            grid_size=grid_size,
            spline_order=spline_order,
            grid_eps=args.grid_eps,
            use_bias=args.time_bias,
            n_layers=args.n_layers,
            n_heads=args.n_heads,
            per_layer_bias=args.per_layer_bias,
        )
    model = TiSASRec(
        n_items=n_items,
        max_seq_len=args.max_seq_len,
        embed_dim=args.embed_dim,
        n_layers=args.n_layers,
        ffn_dim=args.ffn_dim,
        attn_dropout=args.attn_dropout,
        ffn_dropout=args.ffn_dropout,
        time_encoder=enc,
        n_heads=args.n_heads,
    ).to(device)

    # Multi-batch causal grid warm-up
    dt_chunks = []
    for bi, (w_seq, w_dt, _) in enumerate(train_loader):
        if bi >= 4:
            break
        dt_chunks.append(_valid_causal_delta_t(w_seq.to(device), _to_delta_t(w_dt, device)))
    model.time_encoder.update_grid(torch.cat(dt_chunks, dim=0))

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_enc_params = sum(p.numel() for p in model.time_encoder.parameters() if p.requires_grad)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best_ndcg10, best_state = -1.0, None

    train_ds = train_loader.dataset
    seqs_gpu = train_ds.item_seqs.to(device)
    ts_gpu = train_ds.ts_seqs.to(device)
    lbls_gpu = train_ds.labels_t.to(device)
    n_train = len(train_ds)

    for epoch in range(1, args.epochs + 1):
        model.train()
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
                neg_ids = _sample_negatives(labels, n_items, filter_neg=True)
                loss = -nn.functional.logsigmoid(
                    (h * model.item_emb(labels)).sum(-1)
                    - (h * model.item_emb(neg_ids)).sum(-1)
                ).mean()
            if args.smooth_reg > 0.0:
                loss = loss + args.smooth_reg * model.time_encoder.smoothness_loss()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

        if epoch % args.eval_every == 0 or epoch == args.epochs:
            metrics = evaluate(model, val_loader, device, n_items, [10])
            if metrics["NDCG@10"] > best_ndcg10:
                best_ndcg10 = metrics["NDCG@10"]
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    del seqs_gpu, ts_gpu, lbls_gpu
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    test_metrics = evaluate(model, test_loader, device, n_items, [5, 10, 20])
    latency_ms, _ = measure_latency(model, test_loader, device, n_batches=30, n_items=n_items)

    return {
        "data_source": args.data_source,
        "encoder": args.encoder,
        "loss": args.loss,
        "grid_size": grid_size,
        "spline_order": spline_order,
        "n_params": n_params,
        "n_enc_params": n_enc_params,
        "latency_ms": latency_ms,
        **test_metrics,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-source", choices=["ml1m", "lastfm", "brightkite"], default="lastfm")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--encoder", choices=["kan", "kan_bias"], default="kan")
    p.add_argument("--loss", choices=["bpr", "ce"], default="ce")
    p.add_argument("--time-bias", action="store_true")
    p.add_argument("--per-layer-bias", action="store_true")
    p.add_argument("--grid-eps", type=float, default=0.0)
    p.add_argument("--smooth-reg", type=float, default=0.01)
    p.add_argument("--max-seq-len", type=int, default=20)
    p.add_argument("--max-train-per-user", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--embed-dim", type=int, default=64)
    p.add_argument("--n-layers", type=int, default=2)
    p.add_argument("--n-heads", type=int, default=1)
    p.add_argument("--ffn-dim", type=int, default=256)
    p.add_argument("--attn-dropout", type=float, default=0.2)
    p.add_argument("--ffn-dropout", type=float, default=0.2)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-6)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--grid-sizes", type=int, nargs="+", default=[3, 5, 10, 20])
    p.add_argument("--spline-orders", type=int, nargs="+", default=[2, 3, 4])
    p.add_argument("--save-dir", default="saved/ablation_kan_ce")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--synthetic-n-users", type=int, default=500)
    p.add_argument("--synthetic-n-items", type=int, default=200)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    loaders = _load_data(args)
    combos = list(product(args.grid_sizes, args.spline_orders))
    print(f"\nKAN ablation ({args.data_source}, loss={args.loss}, enc={args.encoder}): {len(combos)} combos | device={device}")
    print(f"{'Grid':>6}  {'Order':>6}  {'HR@10':>8}  {'NDCG@10':>8}  {'EncParams':>9}  {'ms/batch':>9}")
    print("-" * 64)

    all_results = []
    for grid_size, spline_order in combos:
        json_path = out_dir / f"g{grid_size}_o{spline_order}.json"
        if json_path.exists():
            res = json.loads(json_path.read_text())
            print(
                f"  {grid_size:>4}    {spline_order:>5}    {res['HR@10']:.4f}    {res['NDCG@10']:.4f}"
                f"  {res.get('n_enc_params', 0):>9,}  {res['latency_ms']:>7.2f}ms  (cached)"
            )
            all_results.append(res)
            continue
        t0 = time.time()
        res = train_and_eval(grid_size, spline_order, loaders, args, device)
        elapsed = time.time() - t0
        print(
            f"  {grid_size:>4}    {spline_order:>5}    {res['HR@10']:.4f}    {res['NDCG@10']:.4f}"
            f"  {res['n_enc_params']:>9,}  {res['latency_ms']:>7.2f}ms  ({elapsed:.0f}s)"
        )
        json_path.write_text(json.dumps(res, indent=2))
        all_results.append(res)

    best = max(all_results, key=lambda r: r["NDCG@10"])
    worst = min(all_results, key=lambda r: r["NDCG@10"])
    print(f"\nBest  NDCG@10={best['NDCG@10']:.4f}  →  grid={best['grid_size']}  order={best['spline_order']}")
    print(f"Worst NDCG@10={worst['NDCG@10']:.4f}  →  grid={worst['grid_size']}  order={worst['spline_order']}")
    print(f"\nResults → {out_dir}/")


if __name__ == "__main__":
    main()

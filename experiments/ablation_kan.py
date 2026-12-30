"""
Phase 5c: KAN time encoder ablation — grid size × spline order.

Sweeps grid_size ∈ {3, 5, 10, 20} and spline_order ∈ {2, 3, 4} on ML-1M
and reports HR@10 / NDCG@10 vs latency vs params.

Usage:
    python experiments/ablation_kan.py --data-dir data/ml1m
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

from src.data.ml1m import get_ml1m_loaders
from src.encoders.kan_time import KANTimeEncoder
from src.models.tisasrec_kan import TiSASRec
from experiments.sequential_rec import _to_delta_t, evaluate, measure_latency


def train_and_eval(
    grid_size: int,
    spline_order: int,
    args: argparse.Namespace,
    device: torch.device,
) -> dict:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_loader, val_loader, test_loader, n_items = get_ml1m_loaders(
        data_dir=args.data_dir,
        max_seq_len=args.max_seq_len,
        max_train_per_user=args.max_train_per_user,
        batch_size=args.batch_size,
        synthetic=args.synthetic,
        synthetic_n_users=args.synthetic_n_users,
        synthetic_n_items=args.synthetic_n_items,
        pairwise_on_cpu=False,
    )

    enc = KANTimeEncoder(
        embed_dim=args.embed_dim,
        grid_size=grid_size,
        spline_order=spline_order,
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
    ).to(device)

    # Grid warm-up
    _, first_dt, _ = next(iter(train_loader))
    model.time_encoder.update_grid(_to_delta_t(first_dt, device))

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best_ndcg10, best_state = -1.0, None

    for epoch in range(1, args.epochs + 1):
        model.train()
        for item_seq, delta_t, labels in train_loader:
            item_seq = item_seq.to(device, non_blocking=True)
            delta_t  = _to_delta_t(delta_t, device)
            labels   = labels.to(device, non_blocking=True)
            neg_ids  = torch.randint(1, n_items + 1, labels.shape, device=device)

            optimizer.zero_grad()
            h = model(item_seq, delta_t)[:, -1, :]
            loss = -nn.functional.logsigmoid(
                (h * model.item_emb(labels)).sum(-1) -
                (h * model.item_emb(neg_ids)).sum(-1)
            ).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

        if epoch % args.eval_every == 0 or epoch == args.epochs:
            metrics = evaluate(model, val_loader, device, n_items, [10])
            if metrics["NDCG@10"] > best_ndcg10:
                best_ndcg10 = metrics["NDCG@10"]
                best_state  = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    test_metrics = evaluate(model, test_loader, device, n_items, [5, 10, 20])
    latency_ms   = measure_latency(model, test_loader, device, n_batches=30)

    return {
        "grid_size": grid_size,
        "spline_order": spline_order,
        "n_params": n_params,
        "latency_ms": latency_ms,
        **test_metrics,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir",           default="data/ml1m")
    p.add_argument("--max-seq-len",  type=int, default=20)
    p.add_argument("--max-train-per-user", type=int, default=10)
    p.add_argument("--batch-size",   type=int, default=256)
    p.add_argument("--embed-dim",    type=int, default=64)
    p.add_argument("--n-layers",     type=int, default=2)
    p.add_argument("--ffn-dim",      type=int, default=256)
    p.add_argument("--attn-dropout", type=float, default=0.2)
    p.add_argument("--ffn-dropout",  type=float, default=0.2)
    p.add_argument("--epochs",       type=int, default=30)
    p.add_argument("--eval-every",   type=int, default=10)
    p.add_argument("--lr",           type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-6)
    p.add_argument("--seed",         type=int, default=42)
    p.add_argument("--grid-sizes",   type=int, nargs="+", default=[3, 5, 10, 20])
    p.add_argument("--spline-orders",type=int, nargs="+", default=[2, 3, 4])
    p.add_argument("--save-dir",     default="saved/ablation_kan")
    p.add_argument("--synthetic",    action="store_true")
    p.add_argument("--synthetic-n-users", type=int, default=500)
    p.add_argument("--synthetic-n-items", type=int, default=200)
    args = p.parse_args()

    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    combos = list(product(args.grid_sizes, args.spline_orders))
    print(f"\nKAN ablation: {len(combos)} combos  |  device={device}")
    print(f"{'Grid':>6}  {'Order':>6}  {'HR@10':>8}  {'NDCG@10':>8}  {'Params':>9}  {'ms/batch':>9}")
    print("-" * 60)

    all_results = []
    for grid_size, spline_order in combos:
        t0 = time.time()
        res = train_and_eval(grid_size, spline_order, args, device)
        elapsed = time.time() - t0
        print(f"  {grid_size:>4}    {spline_order:>5}    {res['HR@10']:.4f}    {res['NDCG@10']:.4f}"
              f"  {res['n_params']:>9,}  {res['latency_ms']:>7.2f}ms  ({elapsed:.0f}s)")

        json_path = out_dir / f"g{grid_size}_o{spline_order}.json"
        json_path.write_text(json.dumps(res, indent=2))
        all_results.append(res)

    # Summary: best and worst
    best  = max(all_results, key=lambda r: r["NDCG@10"])
    worst = min(all_results, key=lambda r: r["NDCG@10"])
    print(f"\nBest  NDCG@10={best['NDCG@10']:.4f}  →  grid={best['grid_size']}  order={best['spline_order']}")
    print(f"Worst NDCG@10={worst['NDCG@10']:.4f}  →  grid={worst['grid_size']}  order={worst['spline_order']}")
    print(f"\nResults → {out_dir}/")


if __name__ == "__main__":
    main()

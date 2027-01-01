"""
Idempotent orchestrator for all Track B experiments.

Stages:
  --stage fast     : Calibrated Criteo 200k CTR (3 seeds, unweighted BCE) +
                     CE G×κ sensitivity sweep on Last.fm-2k (~35 min)
  --stage lastfm   : Last.fm-2k 5-seed CE benchmark (9 single-head + 4 multi-head configs)
                     + Amazon Beauty missing Track B baselines (~75 min)
  --stage bright   : Brightkite 1s physical POI transition 3-seed CE benchmark
                     (9 single-head + 4 multi-head configs)
  --stage ml1m50   : MovieLens-1M cap=50 protocol-unified 3-seed CE benchmark
                     (seed-42 pad_mask alignment, per-seed KAN checkpoints, new baselines, 4-head)
  --stage ml1mfull : MovieLens-1M UNCAPPED full-history (563,204 windows) 3-seed CE benchmark
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = str(ROOT / ".venv" / "bin" / "python")
ENV = {**os.environ, "MPLCONFIGDIR": "/tmp/mpl_kanrec"}


def _run_cmd(cmd: list[str], label: str) -> None:
    t0 = time.time()
    print(f"\n>>> [START] {label}\n    {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(ROOT), env=ENV, check=True)
    print(f"<<< [DONE in {time.time() - t0:.1f}s] {label}", flush=True)


def _seq_done(save_root: str, dataset_tag: str, run_tag: str, seed: int, need_ckpt: bool = False) -> bool:
    d = ROOT / save_root / dataset_tag / run_tag
    j = d / f"results_seed{seed}.json"
    if not j.exists():
        return False
    if need_ckpt and not (d / f"best_{run_tag}_seed{seed}.pt").exists():
        return False
    return True


def _run_seq(
    save_root: str,
    data_source: str,
    dataset_tag: str,
    run_tag: str,
    encoder: str,
    seed: int,
    max_train: int = 50,
    batch_size: int = 256,
    epochs: int = 50,
    extra: list[str] | None = None,
    need_ckpt: bool = False,
) -> None:
    if _seq_done(save_root, dataset_tag, run_tag, seed, need_ckpt=need_ckpt):
        print(f"--- [SKIP existing] {save_root}/{dataset_tag}/{run_tag} seed={seed}", flush=True)
        return
    cmd = [
        PY,
        "experiments/sequential_rec.py",
        "--data-source", data_source,
        "--encoder", encoder,
        "--run-tag", run_tag,
        "--max-train-per-user", str(max_train),
        "--batch-size", str(batch_size),
        "--loss", "ce",
        "--epochs", str(epochs),
        "--seed", str(seed),
        "--save-dir", save_root,
    ]
    if extra:
        cmd.extend(extra)
    _run_cmd(cmd, f"{dataset_tag} | {run_tag} | seed={seed}")


def _standard_13_configs() -> list[tuple[str, str, list[str], bool]]:
    """Returns list of (run_tag, encoder, extra_args, need_ckpt)."""
    return [
        ("none", "none", [], False),
        ("alibi", "alibi", [], False),
        ("linear_bias_layer", "linear_bias", ["--per-layer-bias"], True),
        ("kan_bias", "kan_bias", ["--grid-eps", "0.0", "--smooth-reg", "0.01"], True),
        ("kan_bias_layer", "kan_bias", ["--per-layer-bias", "--grid-eps", "0.0", "--smooth-reg", "0.01"], True),
        ("sinusoidal", "sinusoidal", [], False),
        ("bucket_h10", "bucket", ["--n-buckets", "10"], False),
        ("bucket", "bucket", ["--n-buckets", "256"], False),
        ("kan", "kan", ["--time-bias", "--grid-eps", "0.0", "--smooth-reg", "0.01"], True),
        ("none_mh4", "none", ["--n-heads", "4"], False),
        ("alibi_mh4", "alibi", ["--n-heads", "4"], False),
        ("linear_bias_layer_mh4", "linear_bias", ["--per-layer-bias", "--n-heads", "4"], True),
        ("kan_bias_layer_mh4", "kan_bias", ["--per-layer-bias", "--n-heads", "4", "--grid-eps", "0.0", "--smooth-reg", "0.01"], True),
    ]


def stage_fast() -> None:
    # 1. Calibrated Criteo 200k CTR (pos_weight_mode=none, 3 seeds)
    criteo_save = "saved/criteo_calibrated"
    combos = [
        ("raw", "mlp"),
        ("autodis", "mlp"),
        ("kan", "mlp"),
        ("raw", "kan"),
        ("kan", "kan"),
    ]
    for enc, deep in combos:
        for seed in (42, 123, 456):
            out_json = ROOT / criteo_save / f"{enc}_deep{deep}" / f"results_seed{seed}.json"
            if out_json.exists():
                print(f"--- [SKIP existing] {out_json}", flush=True)
                continue
            cmd = [
                PY,
                "experiments/criteo_ctr.py",
                "--data-path", "data/criteo/train.txt",
                "--sample-size", "200000",
                "--batch-size", "2048",
                "--encoder", enc,
                "--deep-type", deep,
                "--pos-weight-mode", "none",
                "--epochs", "10",
                "--seed", str(seed),
                "--save-dir", criteo_save,
            ]
            _run_cmd(cmd, f"Criteo calibrated | {enc}+{deep} | seed={seed}")

    # 2. Full-softmax CE G × κ hyperparameter sensitivity on Last.fm-2k
    ablation_dir = ROOT / "saved/ablation_kan_ce_lastfm"
    if len(list(ablation_dir.glob("g*_o*.json"))) < 12:
        cmd = [
            PY,
            "experiments/ablation_kan.py",
            "--data-source", "lastfm",
            "--encoder", "kan",
            "--loss", "ce",
            "--time-bias",
            "--grid-eps", "0.0",
            "--smooth-reg", "0.01",
            "--max-train-per-user", "50",
            "--epochs", "50",
            "--seed", "42",
            "--save-dir", str(ablation_dir),
        ]
        _run_cmd(cmd, "CE G×κ sensitivity sweep on Last.fm-2k")


def stage_lastfm_and_amazon() -> None:
    # Last.fm-2k: 5 seeds across all 13 configs
    save_lfm = "saved/trackb_lastfm"
    for run_tag, enc, extra, need_ckpt in _standard_13_configs():
        for seed in (42, 123, 456, 789, 2024):
            _run_seq(
                save_root=save_lfm,
                data_source="lastfm",
                dataset_tag="lastfm",
                run_tag=run_tag,
                encoder=enc,
                seed=seed,
                max_train=50,
                batch_size=256,
                epochs=50,
                extra=extra,
                need_ckpt=need_ckpt,
            )

    # Amazon Beauty: migrate existing valid CE runs & run new baselines + true-latency none
    save_amz = "saved/trackb_amazon"
    legacy_sources = {
        "alibi": ROOT / "saved/amazon_beauty_bias/amazon_beauty/alibi",
        "kan_bias": ROOT / "saved/amazon_beauty_bias/amazon_beauty/kan_bias",
        "sinusoidal": ROOT / "saved/amazon_beauty_ce/amazon_beauty/sinusoidal",
        "bucket": ROOT / "saved/amazon_beauty_ce/amazon_beauty/bucket",
        "kan": ROOT / "saved/amazon_beauty_ce/amazon_beauty/kan",
    }
    for tag, src_dir in legacy_sources.items():
        dst_dir = ROOT / save_amz / "amazon_beauty" / tag
        dst_dir.mkdir(parents=True, exist_ok=True)
        for seed in (42, 123, 456):
            src_j = src_dir / f"results_seed{seed}.json"
            dst_j = dst_dir / f"results_seed{seed}.json"
            if src_j.exists() and not dst_j.exists():
                data = json.loads(src_j.read_text())
                data["run_tag"] = tag
                enc_p = {"alibi": 0, "kan_bias": 10, "sinusoidal": 0, "bucket": 16384, "kan": 650}[tag]
                data["n_enc_params"] = enc_p
                dst_j.write_text(json.dumps(data, indent=2))

    amazon_runs = [
        ("none", "none", [], False),
        ("linear_bias_layer", "linear_bias", ["--per-layer-bias"], True),
        ("kan_bias_layer", "kan_bias", ["--per-layer-bias", "--grid-eps", "0.0", "--smooth-reg", "0.01"], True),
        ("bucket_h10", "bucket", ["--n-buckets", "10"], False),
    ]
    for run_tag, enc, extra, need_ckpt in amazon_runs:
        for seed in (42, 123, 456):
            _run_seq(
                save_root=save_amz,
                data_source="amazon",
                dataset_tag="amazon_beauty",
                run_tag=run_tag,
                encoder=enc,
                seed=seed,
                max_train=10,
                batch_size=256,
                epochs=50,
                extra=extra,
                need_ckpt=need_ckpt,
            )


def stage_brightkite() -> None:
    save_bk = "saved/trackb_brightkite"
    for run_tag, enc, extra, need_ckpt in _standard_13_configs():
        for seed in (42, 123, 456):
            _run_seq(
                save_root=save_bk,
                data_source="brightkite",
                dataset_tag="brightkite",
                run_tag=run_tag,
                encoder=enc,
                seed=seed,
                max_train=50,
                batch_size=256,
                epochs=50,
                extra=extra,
                need_ckpt=need_ckpt,
            )


def stage_ml1m_cap50() -> None:
    save_ml50 = "saved/trackb_ml1m_cap50"
    # Copy existing valid pad_mask runs so we only run missing/misaligned configs
    copy_map = [
        ("alibi", ROOT / "saved/ml1m_cap50_bias/ml1m/alibi", (42, 123, 456), 0, False),
        ("kan_bias", ROOT / "saved/ml1m_cap50_bias/ml1m/kan_bias", (42, 123, 456), 10, False),
        ("sinusoidal", ROOT / "saved/ml1m_cap50_ce/ml1m/sinusoidal", (123, 456), 0, False),
        ("bucket", ROOT / "saved/ml1m_cap50_ce/ml1m/bucket", (123, 456), 16384, False),
        ("kan", ROOT / "saved/ml1m_cap50_ce_v2/ml1m/kan", (456,), 650, True),
    ]
    for tag, src_dir, seeds, enc_p, copy_ckpt in copy_map:
        dst_dir = ROOT / save_ml50 / "ml1m" / tag
        dst_dir.mkdir(parents=True, exist_ok=True)
        for seed in seeds:
            src_j = src_dir / f"results_seed{seed}.json"
            dst_j = dst_dir / f"results_seed{seed}.json"
            if src_j.exists() and not dst_j.exists():
                data = json.loads(src_j.read_text())
                data["run_tag"] = tag
                data["n_enc_params"] = enc_p
                dst_j.write_text(json.dumps(data, indent=2))
            if copy_ckpt:
                src_pt = src_dir / f"best_{tag}.pt"
                dst_pt = dst_dir / f"best_{tag}_seed{seed}.pt"
                if src_pt.exists() and not dst_pt.exists():
                    shutil.copyfile(src_pt, dst_pt)

    for run_tag, enc, extra, need_ckpt in _standard_13_configs():
        # For kan_bias (shared 10p), if we already copied 3 seeds without per-seed ckpt, don't force re-run
        req_ckpt = need_ckpt and (run_tag != "kan_bias")
        for seed in (42, 123, 456):
            _run_seq(
                save_root=save_ml50,
                data_source="ml1m",
                dataset_tag="ml1m",
                run_tag=run_tag,
                encoder=enc,
                seed=seed,
                max_train=50,
                batch_size=256,
                epochs=50,
                extra=extra,
                need_ckpt=req_ckpt,
            )


def stage_ml1m_full() -> None:
    save_mlfull = "saved/trackb_ml1m_full"
    core_configs = [
        ("none", "none", [], False),
        ("alibi", "alibi", [], False),
        ("linear_bias_layer", "linear_bias", ["--per-layer-bias"], True),
        ("kan_bias_layer", "kan_bias", ["--per-layer-bias", "--grid-eps", "0.0", "--smooth-reg", "0.01"], True),
        ("bucket_h10", "bucket", ["--n-buckets", "10"], False),
        ("bucket", "bucket", ["--n-buckets", "256"], False),
        ("kan", "kan", ["--time-bias", "--grid-eps", "0.0", "--smooth-reg", "0.01"], True),
        ("none_mh4", "none", ["--n-heads", "4"], False),
        ("alibi_mh4", "alibi", ["--n-heads", "4"], False),
        ("linear_bias_layer_mh4", "linear_bias", ["--per-layer-bias", "--n-heads", "4"], True),
        ("kan_bias_layer_mh4", "kan_bias", ["--per-layer-bias", "--n-heads", "4", "--grid-eps", "0.0", "--smooth-reg", "0.01"], True),
    ]
    for run_tag, enc, extra, need_ckpt in core_configs:
        for seed in (42, 123, 456):
            _run_seq(
                save_root=save_mlfull,
                data_source="ml1m",
                dataset_tag="ml1m",
                run_tag=run_tag,
                encoder=enc,
                seed=seed,
                max_train=0,       # 100% uncapped (563,204 training windows!)
                batch_size=512,
                epochs=30,         # 33,000 updates (16.9M window-epochs > cap=50 50-epoch 11.6M)
                extra=extra,
                need_ckpt=need_ckpt,
            )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--stage",
        choices=["fast", "lastfm", "bright", "ml1m50", "ml1mfull", "all"],
        required=True,
    )
    args = p.parse_args()

    t_start = time.time()
    if args.stage in ("fast", "all"):
        stage_fast()
    if args.stage in ("lastfm", "all"):
        stage_lastfm_and_amazon()
    if args.stage in ("bright", "all"):
        stage_brightkite()
    if args.stage in ("ml1m50", "all"):
        stage_ml1m_cap50()
    if args.stage in ("ml1mfull", "all"):
        stage_ml1m_full()
    print(f"\n=== ALL REQUESTED STAGES FINISHED in {(time.time() - t_start)/60.0:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()

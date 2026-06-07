"""
Run RecBole sequential baselines on ML-1M or Amazon Beauty.

Usage:
    python src/data/recbole_converter.py          # convert data once
    python experiments/recbole_baselines.py \\
        --models sasrec bert4rec gru4rec narm caser nextitnet core fearec lightsans \\
        --seeds 42 123 456 --dataset ml1m
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

# Suppress RecBole's verbose logging
logging.getLogger("recbole").setLevel(logging.WARNING)

_BASE = "experiments/configs/_base_ml1m.yaml"

MODEL_CONFIGS = {
    "ml1m": {
        "sasrec":     ("SASRec",      "experiments/configs/sasrec_ml1m.yaml"),
        "bert4rec":   ("BERT4Rec",    "experiments/configs/bert4rec_ml1m.yaml"),
        "gru4rec":    ("GRU4Rec",     "experiments/configs/gru4rec_ml1m.yaml"),
        "narm":       ("NARM",        "experiments/configs/narm_ml1m.yaml"),
        "caser":      ("Caser",       "experiments/configs/caser_ml1m.yaml"),
        "nextitnet":  ("NextItNet",   "experiments/configs/nextitnet_ml1m.yaml"),
        "core":       ("CORE",        "experiments/configs/core_ml1m.yaml"),
        "fearec":     ("FEARec",      "experiments/configs/fearec_ml1m.yaml"),
        "lightsans":  ("LightSANs",   "experiments/configs/lightsans_ml1m.yaml"),
    },
    "amazon-beauty": {
        "sasrec":     ("SASRec",      "experiments/configs/sasrec_amazon_beauty.yaml"),
    },
}


def run_one(model_name: str, seed: int, data_path: str, save_dir: Path,
            dataset_key: str = "ml1m") -> dict:
    from recbole.config import Config
    from recbole.data import create_dataset, data_preparation
    from recbole.utils import get_model, get_trainer, init_seed

    model_class_name, config_file = MODEL_CONFIGS[dataset_key][model_name]
    recbole_dataset = "ml-1m" if dataset_key == "ml1m" else dataset_key

    # _base_ml1m.yaml sets shared dataset/eval settings; model config overrides as needed
    config_files = [_BASE, config_file] if dataset_key == "ml1m" else [config_file]

    config = Config(
        model=model_class_name,
        dataset=recbole_dataset,
        config_file_list=config_files,
        config_dict={
            "data_path": data_path,
            "seed": seed,
            "checkpoint_dir": str(save_dir / f"{model_name}_seed{seed}_ckpt"),
        },
    )

    init_seed(config["seed"], config["reproducibility"])

    dataset    = create_dataset(config)
    train_data, valid_data, test_data = data_preparation(config, dataset)

    model_cls = get_model(config["model"])
    model     = model_cls(config, train_data.dataset).to(config["device"])

    n_params  = sum(p.numel() for p in model.parameters() if p.requires_grad)

    trainer   = get_trainer(config["MODEL_TYPE"], config["model"])(config, model)
    trainer.fit(train_data, valid_data, saved=True, show_progress=False)

    test_result = trainer.evaluate(test_data, load_best_model=True, show_progress=False)

    result = {
        "encoder": model_name,
        "deep_type": "recbole",
        "seed": seed,
        "n_params": n_params,
        "latency_ms": None,
        "HR@5":    test_result.get("hit@5",   test_result.get("Hit@5",   0.0)),
        "HR@10":   test_result.get("hit@10",  test_result.get("Hit@10",  0.0)),
        "HR@20":   test_result.get("hit@20",  test_result.get("Hit@20",  0.0)),
        "NDCG@5":  test_result.get("ndcg@5",  test_result.get("NDCG@5",  0.0)),
        "NDCG@10": test_result.get("ndcg@10", test_result.get("NDCG@10", 0.0)),
        "NDCG@20": test_result.get("ndcg@20", test_result.get("NDCG@20", 0.0)),
        "recbole_result": {k: float(v) for k, v in test_result.items()},
    }
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--models",    nargs="+", default=["sasrec", "bert4rec"])
    p.add_argument("--seeds",     nargs="+", type=int, default=[42, 123, 456])
    p.add_argument("--data-path", default="data/recbole")
    p.add_argument("--save-dir",  default="saved")
    p.add_argument("--dataset",   default="ml1m",
                   choices=list(MODEL_CONFIGS.keys()),
                   help="Which dataset config to use")
    args = p.parse_args()

    for model_name in args.models:
        if model_name not in MODEL_CONFIGS[args.dataset]:
            print(f"[skip] {model_name} not configured for dataset {args.dataset}")
            continue

        dataset_tag = args.dataset.replace("-", "_")
        out_dir = Path(args.save_dir) / dataset_tag / model_name
        out_dir.mkdir(parents=True, exist_ok=True)

        for seed in args.seeds:
            print(f"\n{'='*50}")
            print(f"  {model_name.upper()}  [{args.dataset}]  seed={seed}")
            print(f"{'='*50}")

            result = run_one(model_name, seed, args.data_path, out_dir,
                             dataset_key=args.dataset)

            result["dataset"] = args.dataset
            json_path = out_dir / f"results_seed{seed}.json"
            json_path.write_text(json.dumps(result, indent=2))

            print(f"  HR@10  = {result['HR@10']:.4f}")
            print(f"  NDCG@10= {result['NDCG@10']:.4f}")
            print(f"  Params = {result['n_params']:,}")
            print(f"  Saved  → {json_path}")


if __name__ == "__main__":
    main()

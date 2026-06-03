"""
Phase 5a: Run RecBole sequential baselines (SASRec, BERT4Rec) on ML-1M.

Results are saved to saved/recbole/{model}_seed{N}.json for aggregation
with aggregate_results.py.

Usage:
    # Convert data first (once):
    python src/data/recbole_converter.py

    # Run baselines (3 seeds each):
    python experiments/recbole_baselines.py --models sasrec bert4rec --seeds 42 123 456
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

MODEL_CONFIGS = {
    "sasrec":   ("SASRec",   "experiments/configs/sasrec_ml1m.yaml"),
    "bert4rec": ("BERT4Rec", "experiments/configs/bert4rec_ml1m.yaml"),
}


def run_one(model_name: str, seed: int, data_path: str, save_dir: Path) -> dict:
    from recbole.config import Config
    from recbole.data import create_dataset, data_preparation
    from recbole.utils import get_model, get_trainer, init_seed

    model_class_name, config_file = MODEL_CONFIGS[model_name]

    config = Config(
        model=model_class_name,
        dataset="ml-1m",
        config_file_list=[config_file],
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
    args = p.parse_args()

    for model_name in args.models:
        out_dir = Path(args.save_dir) / model_name
        out_dir.mkdir(parents=True, exist_ok=True)

        for seed in args.seeds:
            print(f"\n{'='*50}")
            print(f"  {model_name.upper()}  seed={seed}")
            print(f"{'='*50}")

            result = run_one(model_name, seed, args.data_path, out_dir)

            json_path = out_dir / f"results_seed{seed}.json"
            json_path.write_text(json.dumps(result, indent=2))

            print(f"  HR@10  = {result['HR@10']:.4f}")
            print(f"  NDCG@10= {result['NDCG@10']:.4f}")
            print(f"  Params = {result['n_params']:,}")
            print(f"  Saved  → {json_path}")


if __name__ == "__main__":
    main()

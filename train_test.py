import gc
import sys
from pathlib import Path

import numpy as np
import torch

from data.dataset import build_feature_cache
from option import check_args, set_args
from solver import Solver
from utils.checkpoint import save_summary
from utils.logger import Saver
from utils.seed import set_seed


def main(config):
    device = torch.device(config.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; install a compatible PyTorch build or use --device cpu")
    fixed_split = config.dataset == "longt2ibench"
    runs = ([(f"seed_{seed}", seed) for seed in (3407, 42, 2024)] if fixed_split
            else [(f"fold_{fold}", 3407) for fold in config.folds])
    split_root = Path(config.splits_root)
    split_names = ("train", "val", "test") if fixed_split else ("train", "test")
    if config.mode == "test":
        split_names = ("test",)
    split_paths = ([split_root / f"{name}.csv" for name in split_names]
                   if fixed_split else [split_root / run_id / f"{name}.csv"
                                        for run_id, _ in runs for name in split_names])
    if config.mode == "test":
        for run_id, _ in runs:
            checkpoint = Path(config.checkpoint_dir) / f"{run_id}.pt"
            if not checkpoint.is_file():
                raise FileNotFoundError(f"Checkpoint not found: {checkpoint}; use the training --checkpoint-dir")
    cache_device = torch.device("cpu") if fixed_split else device
    cache = build_feature_cache(split_paths, config.features_root, cache_device)
    results = []
    for run_id, seed in runs:
        print(f"\n========== {run_id}, seed={seed} ==========")
        set_seed(seed)
        solver = Solver(config, run_id, cache)
        result, _, _ = solver.train() if config.mode == "train" else solver.test()
        result["seed"] = seed
        results.append(result)
        del solver
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    summary = {"config": vars(config), "runs": results, "aggregate": {}}
    for metric in ("srcc", "plcc", "krcc"):
        values = np.array([result["metrics"][metric] for result in results], dtype=np.float64)
        summary["aggregate"][metric] = {"mean": float(values.mean()), "median": float(np.median(values)),
                                         "std": float(values.std())}
        print(f"{metric.upper()}: median={np.median(values):.4f}, mean={values.mean():.4f} +/- {values.std():.4f}")
    save_summary(config.summary_file, summary)
    print(f"Summary: {config.summary_file}")
    return summary


if __name__ == "__main__":
    config = set_args()
    Path(config.log_file).parent.mkdir(parents=True, exist_ok=True)
    original_stdout = sys.stdout
    saver = Saver(config.log_file, original_stdout)
    sys.stdout = saver
    try:
        check_args(config)
        main(config)
    finally:
        sys.stdout = original_stdout
        saver.close()

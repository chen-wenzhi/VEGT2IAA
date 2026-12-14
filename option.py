import argparse
from datetime import datetime
from pathlib import Path


DATASETS = ("agiqa3k", "pkui2iqa", "aigciqa2023", "agiaa2k", "longt2ibench")


def set_args(argv=None):
    parser = argparse.ArgumentParser()
    train = parser.add_argument_group("train")
    train.add_argument("--epochs", type=int, default=50)
    train.add_argument("--lr", type=float, default=5e-4)
    train.add_argument("--batch-size", type=int, default=16)
    train.add_argument("--weight-decay", type=float, default=5e-4)
    train.add_argument("--device", default="cuda:0")
    data = parser.add_argument_group("data")
    data.add_argument("--dataset", choices=DATASETS, default="agiqa3k")
    data.add_argument("--features-root", type=Path)
    data.add_argument("--splits-root", type=Path)
    data.add_argument("--folds", type=int, nargs="+", choices=range(5), default=list(range(5)))
    evaluation = parser.add_argument_group("eval")
    evaluation.add_argument("--mode", choices=("train", "test"), default="train")
    output = parser.add_argument_group("output")
    output.add_argument("--output-dir", type=Path)
    output.add_argument("--checkpoint-dir", type=Path)
    config = _post_process_args(parser.parse_args(argv))
    if config.epochs < 1 or config.batch_size < 1 or config.lr <= 0:
        parser.error("epochs, batch-size, and lr must be positive")
    if config.weight_decay < 0:
        parser.error("weight-decay must be non-negative")
    if len(set(config.folds)) != len(config.folds):
        parser.error("folds must be unique")
    return config


def set_prepare_args(argv=None):
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("decompose", "verify"), required=True)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--image-root", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--features-root", type=Path)
    parser.add_argument("--limit", type=int)
    config = parser.parse_args(argv)
    if config.stage == "verify" and config.image_root is None:
        parser.error("--image-root is required for verification")
    if config.limit is not None and config.limit < 1:
        parser.error("limit must be positive")
    config.manifest = root / "data" / "sources" / f"{config.dataset}.csv"
    config.output_dir = (config.output_dir or root / "outputs" / "preparation" / config.dataset).resolve()
    config.features_root = (config.features_root or root / "features" / config.dataset).resolve()
    return config


def _post_process_args(config):
    root = Path(__file__).resolve().parent
    config.experiment_name = f"{config.dataset}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    config.features_root = str((config.features_root or root / "features" / config.dataset).resolve())
    config.splits_root = str((config.splits_root or root / "data" / "splits" / config.dataset).resolve())
    config.output_dir = str((config.output_dir or root / "outputs").resolve())
    config.checkpoint_dir = str((config.checkpoint_dir or Path(config.output_dir) / "checkpoints"
                                 / config.experiment_name).resolve())
    config.log_file = str(Path(config.output_dir) / "logs" / f"{config.experiment_name}.log")
    config.summary_file = str(Path(config.output_dir) / "logs" / f"{config.experiment_name}.json")
    return config


def check_args(config):
    print("------------ Options -------------")
    for name, value in vars(config).items():
        print(f"{name}: {value}")
    print("------------ End -------------")

import json
from pathlib import Path

import torch


def save_checkpoint(path, state_dict, metrics, config, epoch, run_id):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": state_dict, "metrics": metrics,
                "config": vars(config), "epoch": epoch, "run_id": run_id}, path)


def load_checkpoint(path, model):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return checkpoint


def save_summary(path, summary):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(summary, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")

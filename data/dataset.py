from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset


def read_split(path):
    frame = pd.read_csv(path, dtype={"sample_id": str, "prompt": str},
                        keep_default_na=False, float_precision="round_trip")
    if not {"sample_id", "score", "prompt"}.issubset(frame.columns):
        raise ValueError(f"Split must contain sample_id, score, and prompt: {path}")
    if frame.empty or frame["sample_id"].duplicated().any():
        raise ValueError(f"Split is empty or contains duplicate sample IDs: {path}")
    if not torch.isfinite(torch.tensor(frame["score"].to_numpy(dtype=float))).all():
        raise ValueError(f"Split contains non-finite scores: {path}")
    return frame.to_dict("records")


def load_feature(path):
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if not str(blob.get("version", "")).startswith("v2"):
        raise ValueError(f"Expected v2 verification features: {path}")
    embedding = blob["embedding_pooled"]
    decode = blob["decode_hidden_states"]
    if embedding.shape != (4096,) or decode.ndim != 2 or decode.shape[1] != 4096:
        raise ValueError(f"Invalid feature shapes: {path}")
    if decode.shape[0] == 0 or not embedding.is_floating_point() or not decode.is_floating_point():
        raise ValueError(f"Expected floating-point features and a non-empty decode sequence: {path}")
    return {"embedding": embedding, "decode": decode}


def build_feature_cache(split_paths, features_root, device):
    sample_ids = sorted({entry["sample_id"] for path in split_paths for entry in read_split(path)})
    root = Path(features_root)
    missing = [sample_id for sample_id in sample_ids if not (root / f"{sample_id}.pt").is_file()]
    if missing:
        raise FileNotFoundError(f"{root}: {len(missing)} missing features, including {missing[:3]}")
    cache = {}
    for sample_id in sample_ids:
        blob = load_feature(root / f"{sample_id}.pt")
        if device.type != "cpu":
            blob = {key: value.to(device, non_blocking=True) for key, value in blob.items()}
        cache[sample_id] = blob
    size = sum(value.numel() * value.element_size() for blob in cache.values() for value in blob.values())
    print(f"Feature cache: {len(cache)} samples, {size / 1024 ** 2:.1f} MiB, {device}")
    return cache


class FeatureDataset(Dataset):

    def __init__(self, split_file, cache):
        self.entries = read_split(split_file)
        self.cache = cache
        missing = [entry["sample_id"] for entry in self.entries if entry["sample_id"] not in cache]
        if missing:
            raise KeyError(f"Feature cache is missing {len(missing)} samples, including {missing[:3]}")

    def __getitem__(self, index):
        entry = self.entries[index]
        return {**self.cache[entry["sample_id"]], **entry}

    def __len__(self):
        return len(self.entries)

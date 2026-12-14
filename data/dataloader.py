import torch
from torch.utils.data import DataLoader

from .dataset import FeatureDataset


def collate_features(batch):
    batch_size = len(batch)
    max_tokens = max(entry["decode"].shape[0] for entry in batch)
    feature_dim = batch[0]["decode"].shape[-1]
    device = batch[0]["embedding"].device
    dtype = torch.float32 if device.type == "cpu" else batch[0]["embedding"].dtype
    embedding = torch.stack([entry["embedding"].to(dtype) for entry in batch], dim=0)
    decode = torch.zeros(batch_size, max_tokens, feature_dim, dtype=dtype, device=device)
    mask = torch.zeros(batch_size, max_tokens, dtype=torch.bool, device=device)
    for index, entry in enumerate(batch):
        length = entry["decode"].shape[0]
        decode[index, :length] = entry["decode"].to(dtype)
        mask[index, :length] = True
    return {
        "embedding": embedding,
        "decode": decode,
        "decode_mask": mask,
        "scores": torch.tensor([entry["score"] for entry in batch], dtype=torch.float32, device=device),
        "prompts": [entry["prompt"] for entry in batch],
        "sample_ids": [entry["sample_id"] for entry in batch],
    }


def get_dataloader(split_file, cache, batch_size, *, training=False):
    dataset = FeatureDataset(split_file, cache)
    cache_device = next(iter(cache.values()))["embedding"].device
    return DataLoader(dataset, batch_size=batch_size, shuffle=training,
                      num_workers=0, collate_fn=collate_features,
                      pin_memory=cache_device.type == "cpu")

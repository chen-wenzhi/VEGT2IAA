import torch
from torch import nn


class GatedAttentionMIL(nn.Module):

    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(4096)
        self.value_proj = nn.Linear(4096, 256)
        self.gate_proj = nn.Linear(4096, 256)
        self.dropout = nn.Dropout(0.1)
        self.score_proj = nn.Linear(256, 1, bias=False)

    def forward(self, features, mask):
        hidden = self.norm(features)
        gated = torch.tanh(self.value_proj(hidden)) * torch.sigmoid(self.gate_proj(hidden))
        logits = self.score_proj(self.dropout(gated)).squeeze(-1)
        logits = logits.masked_fill(~mask, torch.finfo(logits.dtype).min)
        attention = torch.softmax(logits / 1.0, dim=1)
        attention = attention * mask.to(attention.dtype)
        attention = attention / attention.sum(dim=1, keepdim=True).clamp(min=1e-6)
        return (features * attention.unsqueeze(-1)).sum(dim=1)


class PooledFeatureAggregator(nn.Module):

    def __init__(self):
        super().__init__()
        self.embedding_ln = nn.LayerNorm(4096)
        self.decode_aggregator = GatedAttentionMIL()

    def forward(self, batch):
        return torch.cat([
            self.embedding_ln(batch["embedding"]),
            self.decode_aggregator(batch["decode"], batch["decode_mask"]),
        ], dim=-1)

import torch
from torch import nn


def _build_expert():
    return nn.Sequential(
        nn.Linear(8192, 256),
        nn.GELU(),
        nn.Dropout(0.3),
        nn.Linear(256, 128),
        nn.GELU(),
        nn.Dropout(0.3),
        nn.Linear(128, 1),
    )


class MoERegressor(nn.Module):

    def __init__(self):
        super().__init__()
        self.input_norm = nn.LayerNorm(8192)
        self.gate = nn.Linear(8192, 4)
        self.experts = nn.ModuleList([_build_expert() for _ in range(4)])

    def forward(self, features):
        hidden = self.input_norm(features)
        gate_weights = torch.softmax(self.gate(hidden), dim=1)
        top_values, top_indices = torch.topk(gate_weights, k=2, dim=1)
        expert_outputs = torch.stack(
            [expert(hidden).squeeze(-1) for expert in self.experts], dim=1
        )
        selected = torch.gather(expert_outputs, dim=1, index=top_indices)
        return (selected * top_values).sum(dim=1)

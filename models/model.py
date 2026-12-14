from torch import nn

from .module import PooledFeatureAggregator
from .regressor import MoERegressor


class VEGT2IAA(nn.Module):

    def __init__(self):
        super().__init__()
        self.aggregator = PooledFeatureAggregator()
        self.regressor = MoERegressor()

    def forward(self, batch):
        return {"alignment_scores": self.regressor(self.aggregator(batch))}

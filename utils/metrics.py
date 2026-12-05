import numpy as np
from scipy import stats


def compute_metrics(pred_scores, gt_scores):
    zeros = {"srcc": 0.0, "plcc": 0.0, "krcc": 0.0}
    if len(pred_scores) == 0:
        return zeros
    pred = np.array(pred_scores, dtype=np.float64)
    target = np.array(gt_scores, dtype=np.float64)
    if np.std(pred) < 1e-8 or np.std(target) < 1e-8:
        return zeros
    values = (stats.spearmanr(pred, target)[0], stats.pearsonr(pred, target)[0],
              stats.kendalltau(pred, target)[0])
    return {key: float(value) if value is not None and not np.isnan(value) else 0.0
            for key, value in zip(zeros, values)}

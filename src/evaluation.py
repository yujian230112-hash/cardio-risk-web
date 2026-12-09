"""在固定测试集上复算阈值取舍。"""
import numpy as np
import pandas as pd


def threshold_summary(test: pd.DataFrame, threshold: float) -> dict:
    observed = test["cardio"].to_numpy() == 1
    marked = test["prob"].to_numpy() >= threshold
    tp = int(np.count_nonzero(observed & marked))
    fp = int(np.count_nonzero(~observed & marked))
    tn = int(np.count_nonzero(~observed & ~marked))
    fn = int(np.count_nonzero(observed & ~marked))

    def proportion(numerator, denominator):
        return numerator / denominator if denominator else 0.0

    return {
        "threshold": threshold, "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "recall": proportion(tp, tp + fn),
        "precision": proportion(tp, tp + fp),
        "specificity": proportion(tn, tn + fp),
        "fpr": proportion(fp, tn + fp),
        "marked": tp + fp,
        "marked_share": proportion(tp + fp, len(test)),
        "f2": proportion(5 * tp, 5 * tp + 4 * fn + fp),
    }

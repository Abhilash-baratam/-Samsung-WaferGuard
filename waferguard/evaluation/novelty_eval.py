from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from waferguard.models.dataset import CLASSES
from waferguard.models.novelty import bh_mask, combined_score, empirical_p, thresholds


def evaluate_scores(
    val: dict[str, Any],
    test: dict[str, Any],
    zero: dict[str, Any],
    index: pd.DataFrame,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    ref_mse = val["mse"]
    ref_distance = val["distance"]
    ref_combined = combined_score(ref_mse, ref_distance, ref_mse, ref_distance)
    y = np.r_[
        np.zeros(len(test["labels"]), dtype=int),
        np.ones(len(zero["labels"]), dtype=int),
    ]
    ids = np.r_[test["ids"], zero["ids"]]
    mse = np.r_[test["mse"], zero["mse"]]
    distance = np.r_[test["distance"], zero["distance"]]
    score = combined_score(mse, distance, ref_mse, ref_distance)
    p = empirical_p(score, ref_combined)
    lots = index.loc[ids, "lot_id"].to_numpy()
    flags = np.zeros(len(y), dtype=bool)
    groups = pd.Series(np.arange(len(y))).groupby(lots, sort=False).indices
    for positions in groups.values():
        flags[positions] = bh_mask(p[positions], q=0.05)
    none = np.r_[
        test["labels"] == CLASSES.index("none"),
        np.zeros(len(zero["labels"]), dtype=bool),
    ]
    if not none.any():
        raise ValueError("Need normal test wafers to measure false alarms")
    results: dict[str, Any] = {
        "auroc": float(roc_auc_score(y, score)),
        "mse_auroc": float(roc_auc_score(y, mse)),
        "mahalanobis_auroc": float(roc_auc_score(y, distance)),
        "false_alarm_none": float(flags[none].mean()),
        "false_alarm_known": float(flags[y == 0].mean()),
        "zero_day_recall": float(flags[y == 1].mean()),
        "observed_fdr": float((y[flags] == 0).mean()) if flags.any() else 0.0,
        "threshold_comparison": {},
    }
    config: dict[str, Any] = {
        "mse": thresholds(ref_mse),
        "mahalanobis": thresholds(ref_distance),
        "bh_q": 0.05,
        "ridge": 0.001,
        "calibrated_on": "known validation wafers",
        "score": "mean of validation ECDF ranks",
        "p_value": "conservative empirical upper-tail with +1 correction",
    }
    for method, raw in (("mse", mse), ("mahalanobis", distance)):
        for name, limit in config[method].items():
            detected = raw > limit
            results["threshold_comparison"][f"{method}_{name}"] = {
                "threshold": limit,
                "false_alarm_none": float(detected[none].mean()),
                "zero_day_recall": float(detected[y == 1].mean()),
            }
    arrays = {
        "truth": y,
        "score": score,
        "mse": mse,
        "distance": distance,
        "p": p,
        "flags": flags,
        "ids": ids,
    }
    return results, config, arrays

"""Exact AUROCs and category/group macro averaging."""

import logging

import numpy as np
from sklearn.metrics import roc_auc_score

METRICS = ("instance_auroc", "full_pixel_auroc", "anomaly_pixel_auroc")


def auc_or_nan(labels, scores, name):
    if len(np.unique(labels)) < 2:
        logging.getLogger(__name__).warning(
            "%s undefined: ground truth contains fewer than two classes", name
        )
        return float("nan")
    if not np.isfinite(scores).all():
        raise ValueError(f"Nonfinite scores in {name}")
    return float(roc_auc_score(labels, scores))


def evaluate(image_scores, score_maps, labels, masks):
    anomalous = np.any(masks, axis=(1, 2))
    return {
        "instance_auroc": auc_or_nan(labels, image_scores, "instance_auroc"),
        "full_pixel_auroc": auc_or_nan(
            masks.reshape(-1), score_maps.reshape(-1), "full_pixel_auroc"
        ),
        "anomaly_pixel_auroc": auc_or_nan(
            masks[anomalous].reshape(-1), score_maps[anomalous].reshape(-1), "anomaly_pixel_auroc"
        ),
    }


def group_rows(rows):
    summaries = []
    for group in ("small", "large", "crack"):
        selected = [row for row in rows if row["category"].startswith(group + "/")]
        if selected:
            summaries.append(
                {
                    "Scale": group,
                    "Categories": len(selected),
                    **{
                        alias: 100 * float(np.mean([float(r[metric]) for r in selected]))
                        for alias, metric in zip(("In_AUROC", "Fp_AUROC", "Ap_AUROC"), METRICS)
                    },
                }
            )
    return summaries

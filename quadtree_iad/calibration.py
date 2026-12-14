"""Independent normal calibration and empirical right-tail scores."""

import numpy as np
from torch.utils.data import Subset


def split_normal(dataset, fraction=0.1, seed=0):
    if len(dataset) < 2 or not 0 < fraction < 1:
        raise ValueError("Normal calibration requires at least two normal training images")
    if any(record.is_anomaly for record in dataset.records):
        raise ValueError("Only normal training images may enter memory/calibration splitting")
    indices = np.random.default_rng(seed).permutation(len(dataset))
    count = min(len(dataset) - 1, max(1, int(len(dataset) * fraction)))
    return Subset(dataset, sorted(indices[count:].tolist())), Subset(
        dataset, sorted(indices[:count].tolist())
    )


def tail_score(values, sorted_normal):
    if len(sorted_normal) == 0 or not np.isfinite(values).all():
        raise ValueError("Calibration must be nonempty and query distances finite")
    ranks = np.searchsorted(sorted_normal, values, side="right")
    probability = (len(sorted_normal) - ranks + 0.5) / (len(sorted_normal) + 1.0)
    return -np.log(np.clip(probability, 1e-8, 1.0)).astype(np.float32)

"""Independent memory banks, calibrated fusion and optional query pruning."""

import logging
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter

from .calibration import tail_score
from .index import NearestNeighborIndex, gpu_resources
from .sampling import make_sampler

LOGGER = logging.getLogger(__name__)


def upsample(values, image_size):
    return F.interpolate(
        torch.from_numpy(values[None, None]),
        size=(image_size, image_size),
        mode="bilinear",
        align_corners=False,
    ).numpy()[0, 0]


def image_score(score_map, topk=1024):
    flat = score_map.reshape(-1)
    k = min(topk, len(flat))
    return float(np.partition(flat, len(flat) - k)[-k:].mean())


def expand_children(mask):
    return np.repeat(np.repeat(mask, 2, axis=0), 2, axis=1)


class OptimizedQuadTree:
    """The archived optimized detector; pruning reduces NN queries, not CNN work."""

    def __init__(self, config, device, faiss_on_gpu="auto"):
        self.config = config
        self.device = device
        self.resources = gpu_resources(device, faiss_on_gpu)
        self.indexes = {}
        self.references = {}
        self.thresholds = {}
        self.sample_counts = {}
        self.timings = {}

    def fit(self, training, calibration):
        if np.any(training.labels) or np.any(calibration.labels):
            raise ValueError("Training and calibration must contain only normal images")
        sampling_seconds = index_seconds = calibration_seconds = 0.0
        for layer in self.config.layer_sizes:
            features = training.values[layer]
            if self.config.sampler == "identity":
                count, percentage = len(features), 1.0
            elif layer in self.config.layer_rates:
                percentage = self.config.layer_rates[layer]
                count = int(len(features) * percentage)
            else:
                count = min(self.config.coarse_target, len(features))
                percentage = min((count + 0.5) / len(features), 0.999999)
            if count < 1:
                raise ValueError(
                    f"{layer}: sampling budget selects zero features; increase the rate"
                )
            started = time.perf_counter()
            if count == len(features):
                sampled = features
            else:
                # Match the separate coreset ablation's per-layer seed.
                if self.config.sampler != "lsh":
                    np.random.seed(self.config.split_seed)
                    torch.manual_seed(self.config.split_seed)
                with torch.no_grad():
                    sampled = make_sampler(self.config, percentage, self.device).run(features)
            if len(sampled) != count:
                raise RuntimeError(
                    f"Unexpected sample count for {layer}: {len(sampled)} != {count}"
                )
            sampling_seconds += time.perf_counter() - started
            self.sample_counts[layer] = count
            LOGGER.info("%s: %d -> %d memory features", layer, len(features), count)
            started = time.perf_counter()
            self.indexes[layer] = NearestNeighborIndex(sampled, self.device, self.resources)
            index_seconds += time.perf_counter() - started
            del sampled
            started = time.perf_counter()
            normal = self.indexes[layer].query(calibration.values[layer])
            if not len(normal) or not np.isfinite(normal).all():
                raise ValueError(f"Invalid normal calibration distances for {layer}")
            self.references[layer] = np.sort(normal)
            self.thresholds[layer] = float(np.percentile(normal, self.config.pruning_percentile))
            calibration_seconds += time.perf_counter() - started
        self.timings = {
            "sampling_seconds": sampling_seconds,
            "index_seconds": index_seconds,
            "calibration_seconds": calibration_seconds,
        }
        return self

    def _score_one(self, features):
        if not self.indexes:
            raise RuntimeError("Call fit before predict")
        sizes = self.config.layer_sizes
        low_maps = {layer: np.zeros((size, size), np.float32) for layer, size in sizes.items()}
        queries = 0
        if self.config.mode == "soft":
            for layer, size in sizes.items():
                distances = self.indexes[layer].query(features[layer])
                low_maps[layer] = tail_score(distances, self.references[layer]).reshape(size, size)
                queries += len(distances)
        else:
            order = list(reversed(sizes))
            active = np.ones((sizes[order[0]], sizes[order[0]]), bool)
            for position, layer in enumerate(order):
                size = sizes[layer]
                indices = np.flatnonzero(active.reshape(-1))
                suspicious = np.zeros(size * size, bool)
                if len(indices):
                    distances = self.indexes[layer].query(features[layer][indices])
                    low_maps[layer].reshape(-1)[indices] = tail_score(
                        distances, self.references[layer]
                    )
                    suspicious[indices] = distances > self.thresholds[layer]
                    queries += len(indices)
                if position + 1 < len(order):
                    active = expand_children(suspicious.reshape(size, size))
                    if active.shape != (sizes[order[position + 1]],) * 2:
                        raise ValueError("Adjacent levels must have a 2:1 spatial-size ratio")
        fused = sum(
            self.config.weights[layer] * upsample(low_maps[layer], self.config.image_size)
            for layer in sizes
        )
        smoothed = gaussian_filter(fused, sigma=self.config.gaussian_sigma).astype(np.float32)
        return smoothed, queries

    def predict(self, store, output_maps):
        """Write continuous pixel scores, retaining AUROC evaluation for both modes."""
        image_scores = np.empty(store.count, np.float32)
        queries = 0
        started = time.perf_counter()
        for i in range(store.count):
            features = {
                layer: store.values[layer][i * size * size : (i + 1) * size * size]
                for layer, size in self.config.layer_sizes.items()
            }
            score_map, queried = self._score_one(features)
            output_maps[i] = score_map
            image_scores[i] = image_score(score_map, self.config.image_topk)
            queries += queried
        possible = store.count * sum(size * size for size in self.config.layer_sizes.values())
        stats = {
            "detection_seconds": time.perf_counter() - started,
            "queries": queries,
            "possible_queries": possible,
            "query_fraction": queries / possible,
        }
        return image_scores, stats

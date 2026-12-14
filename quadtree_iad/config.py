"""Validated model settings for the archived optimized method."""

import math
from dataclasses import asdict, dataclass, field


@dataclass
class ModelConfig:
    image_size: int = 512
    resize: int = 512
    top_size: int = 8
    patch_size: int = 3
    embedding_dim: int = 1024
    calibration_fraction: float = 0.1
    split_seed: int = 0
    sampler: str = "lsh"
    layer_rates: dict = field(default_factory=lambda: {"layer2": 0.06, "layer3": 0.10})
    coarse_target: int = 20000
    weights: dict = field(
        default_factory=lambda: {"layer2": 0.5, "layer3": 0.3, "layer4": 0.1, "layer5": 0.1}
    )
    gaussian_sigma: float = 4.0
    image_topk: int = 1024
    mode: str = "soft"
    pruning_percentile: float = 80.0
    hash_bits: int = 16
    hash_tables: int = 8
    hash_seed: int = 42
    hash_chunk_size: int = 200000

    def __post_init__(self):
        if self.image_size < 64 or self.image_size & (self.image_size - 1):
            raise ValueError(
                "image_size must be a power of two >= 64 for exact quadtree subdivision"
            )
        if self.resize < self.image_size:
            raise ValueError("resize must be >= image_size")
        if self.top_size < 1 or self.top_size & (self.top_size - 1):
            raise ValueError("top_size must be a positive power of two")
        if self.patch_size < 1 or self.patch_size % 2 == 0:
            raise ValueError("patch_size must be positive and odd")
        if not 0 < self.calibration_fraction < 1:
            raise ValueError("calibration_fraction must be in (0, 1)")
        if self.mode not in {"soft", "pruned"}:
            raise ValueError("mode must be soft or pruned")
        if self.sampler not in {
            "lsh",
            "random",
            "approx_greedy_coreset",
            "greedy_coreset",
            "identity",
        }:
            raise ValueError("Unsupported sampler")
        if self.embedding_dim < 1 or self.coarse_target < 1 or self.image_topk < 1:
            raise ValueError("embedding_dim, coarse_target and image_topk must be positive")
        if not 0 < self.pruning_percentile < 100 or self.gaussian_sigma < 0:
            raise ValueError("Invalid pruning_percentile or gaussian_sigma")
        if not 1 <= self.hash_bits <= 60 or self.hash_tables < 1 or self.hash_chunk_size < 1:
            raise ValueError("Invalid DA-LSH settings")
        if set(self.layer_rates) != {"layer2", "layer3"}:
            raise ValueError("layer_rates must specify layer2 and layer3")
        if any(not 0 < r <= 1 for r in self.layer_rates.values()):
            raise ValueError("Sampling rates must be in (0, 1]")
        if set(self.weights) != set(self.layer_sizes):
            raise ValueError(
                f"weights must specify exactly {list(self.layer_sizes)}; adjust weights when changing resolution/top_size"
            )
        if any(not math.isfinite(w) or w < 0 for w in self.weights.values()) or not math.isclose(
            sum(self.weights.values()), 1.0
        ):
            raise ValueError("Fusion weights must be finite, nonnegative and sum to one")

    @property
    def layer_sizes(self):
        sizes = {
            "layer2": self.image_size // 8,
            "layer3": self.image_size // 16,
            "layer4": self.image_size // 32,
        }
        size, number = sizes["layer4"], 5
        while size > self.top_size:
            size //= 2
            sizes[f"layer{number}"] = size
            number += 1
        return sizes

    def to_dict(self):
        return asdict(self)

"""Samplers adapted from the archived optimized PatchCore implementation.

Greedy/approximate coreset and random samplers originate from
amazon-science/patchcore-inspection (Apache-2.0; see THIRD_PARTY_NOTICES.md).
Modified for this project: density-aware LSH, bounded hashing blocks, debug-only
progress, and configurable hashing seed/block size. Default selection math is
unchanged from the frozen optimized snapshot.
"""

import abc
import logging
from typing import Union

import numpy as np
import torch
import tqdm

LOGGER = logging.getLogger(__name__)


class IdentitySampler:
    def run(self, features: Union[torch.Tensor, np.ndarray]) -> Union[torch.Tensor, np.ndarray]:
        return features


class BaseSampler(abc.ABC):
    def __init__(self, percentage: float):
        if not 0 < percentage < 1:
            raise ValueError("Percentage value not in (0, 1).")
        self.percentage = percentage

    @abc.abstractmethod
    def run(self, features: Union[torch.Tensor, np.ndarray]) -> Union[torch.Tensor, np.ndarray]:
        pass

    def _store_type(self, features: Union[torch.Tensor, np.ndarray]) -> None:
        self.features_is_numpy = isinstance(features, np.ndarray)
        if not self.features_is_numpy:
            self.features_device = features.device

    def _restore_type(self, features: torch.Tensor) -> Union[torch.Tensor, np.ndarray]:
        if self.features_is_numpy:
            return features.cpu().numpy()
        return features.to(self.features_device)


class GreedyCoresetSampler(BaseSampler):
    def __init__(
        self, percentage: float, device: torch.device, dimension_to_project_features_to=128
    ):
        """Greedy Coreset sampling base class."""
        super().__init__(percentage)
        self.device = device
        self.dimension_to_project_features_to = dimension_to_project_features_to

    def _reduce_features(self, features):
        if features.shape[1] == self.dimension_to_project_features_to:
            return features
        mapper = torch.nn.Linear(
            features.shape[1], self.dimension_to_project_features_to, bias=False
        )
        _ = mapper.to(self.device)
        features = features.to(self.device)
        return mapper(features)

    def run(self, features: Union[torch.Tensor, np.ndarray]) -> Union[torch.Tensor, np.ndarray]:
        """Subsamples features using Greedy Coreset.

        Args:
            features: [N x D]
        """
        if self.percentage == 1:
            return features
        self._store_type(features)
        if isinstance(features, np.ndarray):
            features = torch.from_numpy(features)
        reduced_features = self._reduce_features(features)
        sample_indices = self._compute_greedy_coreset_indices(reduced_features)
        features = features[sample_indices]
        return self._restore_type(features)

    @staticmethod
    def _compute_batchwise_differences(
        matrix_a: torch.Tensor, matrix_b: torch.Tensor
    ) -> torch.Tensor:
        """Computes batchwise Euclidean distances using PyTorch."""
        a_times_a = matrix_a.unsqueeze(1).bmm(matrix_a.unsqueeze(2)).reshape(-1, 1)
        b_times_b = matrix_b.unsqueeze(1).bmm(matrix_b.unsqueeze(2)).reshape(1, -1)
        a_times_b = matrix_a.mm(matrix_b.T)
        return (-2 * a_times_b + a_times_a + b_times_b).clamp(0, None).sqrt()

    def _compute_greedy_coreset_indices(self, features: torch.Tensor) -> np.ndarray:
        """Runs iterative greedy coreset selection.

        Args:
            features: [NxD] input feature bank to sample.
        """
        distance_matrix = self._compute_batchwise_differences(features, features)
        coreset_anchor_distances = torch.norm(distance_matrix, dim=1)
        coreset_indices = []
        num_coreset_samples = int(len(features) * self.percentage)
        for _ in range(num_coreset_samples):
            select_idx = torch.argmax(coreset_anchor_distances).item()
            coreset_indices.append(select_idx)
            coreset_select_distance = distance_matrix[:, select_idx : select_idx + 1]
            coreset_anchor_distances = torch.cat(
                [coreset_anchor_distances.unsqueeze(-1), coreset_select_distance], dim=1
            )
            coreset_anchor_distances = torch.min(coreset_anchor_distances, dim=1).values
        return np.array(coreset_indices)


class ApproximateGreedyCoresetSampler(GreedyCoresetSampler):
    def __init__(
        self,
        percentage: float,
        device: torch.device,
        number_of_starting_points: int = 10,
        dimension_to_project_features_to: int = 128,
    ):
        """Approximate Greedy Coreset sampling base class."""
        self.number_of_starting_points = number_of_starting_points
        super().__init__(percentage, device, dimension_to_project_features_to)

    def _compute_greedy_coreset_indices(self, features: torch.Tensor) -> np.ndarray:
        """Runs approximate iterative greedy coreset selection.

        This greedy coreset implementation does not require computation of the
        full N x N distance matrix and thus requires a lot less memory, however
        at the cost of increased sampling times.

        Args:
            features: [NxD] input feature bank to sample.
        """
        number_of_starting_points = np.clip(self.number_of_starting_points, None, len(features))
        start_points = np.random.choice(
            len(features), number_of_starting_points, replace=False
        ).tolist()
        approximate_distance_matrix = self._compute_batchwise_differences(
            features, features[start_points]
        )
        approximate_coreset_anchor_distances = torch.mean(
            approximate_distance_matrix, axis=-1
        ).reshape(-1, 1)
        coreset_indices = []
        num_coreset_samples = int(len(features) * self.percentage)
        with torch.no_grad():
            for _ in tqdm.tqdm(range(num_coreset_samples), desc="Subsampling..."):
                select_idx = torch.argmax(approximate_coreset_anchor_distances).item()
                coreset_indices.append(select_idx)
                coreset_select_distance = self._compute_batchwise_differences(
                    features, features[select_idx : select_idx + 1]
                )
                approximate_coreset_anchor_distances = torch.cat(
                    [approximate_coreset_anchor_distances, coreset_select_distance], dim=-1
                )
                approximate_coreset_anchor_distances = torch.min(
                    approximate_coreset_anchor_distances, dim=1
                ).values.reshape(-1, 1)
        return np.array(coreset_indices)


class RandomSampler(BaseSampler):
    def __init__(self, percentage: float):
        super().__init__(percentage)

    def run(self, features: Union[torch.Tensor, np.ndarray]) -> Union[torch.Tensor, np.ndarray]:
        """Randomly samples input feature collection.

        Args:
            features: [N x D]
        """
        num_random_samples = int(len(features) * self.percentage)
        subset_indices = np.random.choice(len(features), num_random_samples, replace=False)
        subset_indices = np.array(subset_indices)
        return features[subset_indices]


class LocalitySensitiveHashingSampler(BaseSampler):
    """Density-aware multi-table random-Fourier-sign hashing of normal features."""

    def __init__(
        self,
        percentage: float,
        device: torch.device,
        n_hash_bits: int = 16,
        n_tables: int = 8,
        chunk_size=200000,
        seed=42,
    ):
        super().__init__(percentage)
        self.device = device
        self.n_hash_bits = n_hash_bits
        self.n_tables = n_tables
        self.chunk_size = chunk_size
        self.seed = seed

    def run(self, features: Union[torch.Tensor, np.ndarray]) -> Union[torch.Tensor, np.ndarray]:
        num_target_samples = int(len(features) * self.percentage)
        if num_target_samples == 0:
            return features[:0]
        N = len(features)
        if isinstance(features, np.ndarray):
            features_cpu = torch.from_numpy(features).float()
        else:
            features_cpu = features.cpu().float()
        D = features_cpu.shape[1]
        LOGGER.debug("LSH: computing feature mean for %s vectors of dimension %s", N, D)
        feat_mean = features_cpu.mean(dim=0, keepdim=True)
        torch.manual_seed(self.seed)
        total_density = torch.zeros(N, device="cpu", dtype=torch.float)
        CHUNK_SIZE = self.chunk_size
        for t in range(self.n_tables):
            LOGGER.debug("LSH: hash table %s/%s", t + 1, self.n_tables)
            random_planes = torch.randn(D, self.n_hash_bits, device=self.device)
            b = torch.rand(self.n_hash_bits, device=self.device) * (2 * np.pi)
            powers = (2 ** torch.arange(self.n_hash_bits, device=self.device)).to(torch.int64)
            hash_vals_all = torch.zeros(N, dtype=torch.int64, device="cpu")
            for start_idx in tqdm.tqdm(
                range(0, N, CHUNK_SIZE),
                desc=f"LSH table {t + 1}/{self.n_tables}",
                unit="chunk",
                leave=False,
                disable=not LOGGER.isEnabledFor(logging.DEBUG),
            ):
                end_idx = min(start_idx + CHUNK_SIZE, N)
                chunk_feats = features_cpu[start_idx:end_idx].to(self.device, non_blocking=True)
                chunk_feats = chunk_feats - feat_mean.to(self.device)
                projections = torch.cos(torch.matmul(chunk_feats, random_planes) + b)
                bits = (projections > 0).to(torch.int64)
                chunk_hash_vals = torch.zeros(
                    end_idx - start_idx, dtype=torch.int64, device=self.device
                )
                max_bits = min(self.n_hash_bits, 60)
                for i in range(max_bits):
                    chunk_hash_vals += bits[:, i] * powers[i]
                hash_vals_all[start_idx:end_idx] = chunk_hash_vals.cpu()
            LOGGER.debug("LSH: counting buckets for table %s/%s", t + 1, self.n_tables)
            _, inverse_indices, counts = torch.unique(
                hash_vals_all, return_inverse=True, return_counts=True
            )
            total_density += counts[inverse_indices].float()
        avg_density = total_density / self.n_tables
        point_weights = 1.0 / (avg_density + 1.0)
        LOGGER.debug("LSH: drawing %s samples from %s vectors", num_target_samples, N)
        sampled_indices = torch.multinomial(point_weights, num_target_samples, replacement=False)
        if isinstance(features, np.ndarray):
            return features[sampled_indices.numpy()]
        else:
            return features[sampled_indices.to(features.device)]


def make_sampler(config, percentage, device):
    """Construct the requested sampler; budgets are applied independently per layer."""
    choices = {
        "identity": lambda: IdentitySampler(),
        "random": lambda: RandomSampler(percentage),
        "greedy_coreset": lambda: GreedyCoresetSampler(percentage, device),
        "approx_greedy_coreset": lambda: ApproximateGreedyCoresetSampler(percentage, device),
        "lsh": lambda: LocalitySensitiveHashingSampler(
            percentage,
            device,
            config.hash_bits,
            config.hash_tables,
            chunk_size=config.hash_chunk_size,
            seed=config.hash_seed,
        ),
    }
    return choices[config.sampler]()

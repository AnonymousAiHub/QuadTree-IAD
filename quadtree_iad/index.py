"""Exact squared-L2 nearest neighbors, optionally using shared GPU resources."""

import faiss
import numpy as np


def gpu_resources(device, enabled="auto"):
    supported = device.type == "cuda" and hasattr(faiss, "StandardGpuResources")
    if enabled is True and not supported:
        raise RuntimeError(
            "GPU FAISS requested but unavailable; install a GPU build or pass --faiss cpu"
        )
    if enabled is False or not supported:
        return None
    resources = faiss.StandardGpuResources()
    resources.setTempMemory(64 * 1024 * 1024)
    return resources


class NearestNeighborIndex:
    def __init__(self, features, device, resources=None):
        cpu = faiss.IndexFlatL2(features.shape[1])
        cpu.add(np.ascontiguousarray(features, dtype=np.float32))
        self.index = (
            faiss.index_cpu_to_gpu(resources, device.index or 0, cpu)
            if resources is not None
            else cpu
        )

    def query(self, features, chunk_size=4096):
        if not len(features):
            return np.empty(0, dtype=np.float32)
        parts = [
            self.index.search(
                np.ascontiguousarray(features[start : start + chunk_size], dtype=np.float32), 1
            )[0][:, 0]
            for start in range(0, len(features), chunk_size)
        ]
        return np.concatenate(parts)

"""Frozen WideResNet features and bounded-RAM intermediate storage."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2


def encode(feature, patch_size=3, dimension=1024):
    patches = F.unfold(feature, kernel_size=patch_size, stride=1, padding=patch_size // 2)
    patches = patches.transpose(1, 2).reshape(-1, patches.shape[1])
    return F.adaptive_avg_pool1d(patches.unsqueeze(1), dimension).squeeze(1)


class FeatureEncoder(nn.Module):
    """Exactly layer2/3/4 of ImageNet-V1 WideResNet50-2 plus max-pooled levels."""

    def __init__(self, config, pretrained=True):
        super().__init__()
        self.config = config
        self.network = wide_resnet50_2(
            weights=Wide_ResNet50_2_Weights.IMAGENET1K_V1 if pretrained else None
        )
        self.requires_grad_(False)
        self.eval()

    def forward(self, images):
        net = self.network
        value = net.maxpool(net.relu(net.bn1(net.conv1(images))))
        value = net.layer1(value)
        maps = {}
        for number in (2, 3, 4):
            value = getattr(net, f"layer{number}")(value)
            maps[f"layer{number}"] = value
        for number in range(5, len(self.config.layer_sizes) + 2):
            value = F.max_pool2d(value, 2, 2)
            maps[f"layer{number}"] = value
        return maps


@dataclass
class FeatureStore:
    values: dict
    labels: np.ndarray
    masks: np.ndarray | None
    count: int

    def close(self):
        for array in [*self.values.values(), self.masks]:
            if isinstance(array, np.memmap):
                array.flush()
                array._mmap.close()


def extract_features(
    encoder,
    dataset,
    config,
    device,
    directory,
    *,
    collect_masks=False,
    batch_size=1,
    num_workers=0,
    cache_mode="disk",
):
    """One CNN forward per image; cache every layer without list/concatenate copies."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    def allocate(name, shape, dtype):
        if cache_mode == "ram":
            return np.empty(shape, dtype=dtype)
        return np.lib.format.open_memmap(
            directory / f"{name}.npy", mode="w+", shape=shape, dtype=dtype
        )

    n = len(dataset)
    values = {
        layer: allocate(layer, (n * size * size, config.embedding_dim), np.float32)
        for layer, size in config.layer_sizes.items()
    }
    labels = np.empty(n, dtype=bool)
    masks = (
        allocate("masks", (n, config.image_size, config.image_size), bool)
        if collect_masks
        else None
    )
    store = FeatureStore(values, labels, masks, n)
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    encoder.eval()
    position = 0
    try:
        with torch.inference_mode():
            for batch in loader:
                maps = encoder(batch["image"].to(device))
                count = len(batch["image"])
                for layer, size in config.layer_sizes.items():
                    if tuple(maps[layer].shape[-2:]) != (size, size):
                        raise ValueError(f"Unexpected spatial shape for {layer}")
                    encoded = (
                        encode(maps[layer], config.patch_size, config.embedding_dim).cpu().numpy()
                    )
                    values[layer][position * size * size : (position + count) * size * size] = (
                        encoded
                    )
                labels[position : position + count] = np.asarray(batch["is_anomaly"], dtype=bool)
                if masks is not None:
                    masks[position : position + count] = batch["mask"].numpy()[:, 0] > 0.5
                position += count
        return store
    except BaseException:
        store.close()
        raise

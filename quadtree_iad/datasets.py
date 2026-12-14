"""Portable loaders preserving the archived dataset preprocessing protocols."""

import random
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

MVTEC_CATEGORIES = (
    "bottle",
    "cable",
    "capsule",
    "carpet",
    "grid",
    "hazelnut",
    "leather",
    "metal_nut",
    "pill",
    "screw",
    "tile",
    "toothbrush",
    "transistor",
    "wood",
    "zipper",
)
VISA_CATEGORIES = (
    "pcb1",
    "pcb2",
    "pcb3",
    "pcb4",
    "pipe_fryum",
    "candle",
    "capsules",
    "cashew",
    "chewinggum",
    "fryum",
    "macaroni1",
    "macaroni2",
)
GROUPS = ("large", "small", "crack")
EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class Record:
    image: Path
    mask: Path | None
    is_anomaly: bool


def image_files(folder):
    if not folder.is_dir():
        raise FileNotFoundError(f"Missing image directory: {folder}")
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)


def discover_categories(dataset, root, groups=None):
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root does not exist: {root}")
    if dataset != "manual":
        return list(MVTEC_CATEGORIES if dataset == "mvtec" else VISA_CATEGORIES)
    categories = []
    for group in groups or GROUPS:
        if group not in GROUPS:
            raise ValueError(f"Unknown MANUAL group: {group}")
        folder = root / group
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing MANUAL group: {folder}")
        categories.extend(f"{group}/{p.name}" for p in sorted(folder.iterdir()) if p.is_dir())
    if not categories:
        raise ValueError("No MANUAL object categories found")
    return categories


class AnomalyDataset(Dataset):
    """MVTec/MANUAL folder layouts and the archived VisA 80/20 protocol."""

    def __init__(self, root, category, dataset, split, resize=512, image_size=512):
        if dataset not in {"mvtec", "visa", "manual"} or split not in {"train", "test"}:
            raise ValueError("Unsupported dataset or split")
        parts = category.split("/")
        if any(p in {"", ".", ".."} or ":" in p or "\\" in p for p in parts):
            raise ValueError("category must be a dataset-relative category name")
        if dataset == "manual" and (len(parts) != 2 or parts[0] not in GROUPS):
            raise ValueError("MANUAL categories use group/object, e.g. small/screw")
        if dataset != "manual" and len(parts) != 1:
            raise ValueError("Expected a single object category")
        self.root = Path(root) / category
        self.image_size = image_size
        self.dataset = dataset
        self.records = (
            self._visa_records(split) if dataset == "visa" else self._folder_records(split)
        )
        if not self.records:
            raise ValueError(f"No {split} images found in {self.root}")
        size = (resize, resize) if dataset == "visa" else resize
        self.image_transform = T.Compose(
            [
                T.Resize(size),
                T.CenterCrop(image_size),
                T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )
        interpolation = (
            T.InterpolationMode.NEAREST if dataset == "manual" else T.InterpolationMode.BILINEAR
        )
        self.mask_transform = T.Compose(
            [T.Resize(size, interpolation=interpolation), T.CenterCrop(image_size), T.ToTensor()]
        )

    def _folder_records(self, split):
        folder = self.root / split
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing split directory: {folder}")
        records = []
        for defect in sorted(p for p in folder.iterdir() if p.is_dir()):
            abnormal = defect.name != "good"
            if split == "train" and abnormal:
                raise ValueError(f"Training must contain only normal images: {defect}")
            for image in image_files(defect):
                mask = None
                if abnormal:
                    target = self.root / "ground_truth" / defect.name
                    candidates = (target / f"{image.stem}_mask.png", target / f"{image.stem}.png")
                    mask = next((p for p in candidates if p.is_file()), None)
                    if mask is None:
                        raise FileNotFoundError(f"Missing anomaly mask for {image}")
                records.append(Record(image, mask, abnormal))
        return records

    def _visa_records(self, split):
        normal = [
            p for p in image_files(self.root / "Data/Images/Normal") if p.suffix.lower() == ".jpg"
        ]
        random.Random(42).shuffle(normal)
        boundary = int(len(normal) * 0.8)
        selected = normal[:boundary] if split == "train" else normal[boundary:]
        records = [Record(p, None, False) for p in selected]
        if split == "test":
            for image in image_files(self.root / "Data/Images/Anomaly"):
                if image.suffix.lower() != ".jpg":
                    continue
                mask = self.root / "Data/Masks/Anomaly" / f"{image.stem}.png"
                if not mask.is_file():
                    raise FileNotFoundError(f"Missing VisA anomaly mask: {mask}")
                records.append(Record(image, mask, True))
        return records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with Image.open(record.image) as source:
            image = self.image_transform(source.convert("RGB"))
        if record.mask is None:
            mask = torch.zeros((1, self.image_size, self.image_size), dtype=torch.float32)
        else:
            with Image.open(record.mask) as source:
                mask = self.mask_transform(source.convert("L"))
            # Preserve the archived VisA mask convention after interpolation.
            if self.dataset == "visa":
                mask = (mask > 0).float()
        return {"image": image, "mask": mask, "is_anomaly": record.is_anomaly}

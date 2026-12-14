"""Unified portable evaluation entry point."""

import argparse
import csv
import gc
import hashlib
import json
import logging
import tempfile
import time
from pathlib import Path

import faiss
import numpy as np
import torch

from .calibration import split_normal
from .config import ModelConfig
from .datasets import AnomalyDataset, discover_categories
from .features import FeatureEncoder, extract_features
from .metrics import METRICS, evaluate, group_rows
from .model import OptimizedQuadTree

LOGGER = logging.getLogger(__name__)


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_reports(output, rows, dataset):
    write_csv(output / "category_results.csv", rows)
    report = [{"Row Names": row["category"], **{k: float(row[k]) for k in METRICS}} for row in rows]
    report.append(
        {"Row Names": "Mean", **{k: float(np.mean([float(r[k]) for r in rows])) for k in METRICS}}
    )
    write_csv(output / "results_with_mean.csv", report)
    if dataset == "manual":
        write_csv(output / "group_results.csv", group_rows(rows))


def run_category(root, category, dataset_name, config, runtime, device, output):
    normal = AnomalyDataset(root, category, dataset_name, "train", config.resize, config.image_size)
    training, calibration = split_normal(normal, config.calibration_fraction, config.split_seed)
    test = AnomalyDataset(root, category, dataset_name, "test", config.resize, config.image_size)
    LOGGER.info(
        "%s: memory=%d, calibration=%d, test=%d",
        category,
        len(training),
        len(calibration),
        len(test),
    )
    stores = []
    score_maps = None
    model = encoder = None
    with tempfile.TemporaryDirectory(prefix=".work_", dir=output) as temporary:
        try:
            encoder = FeatureEncoder(config).to(device).eval()
            started = time.perf_counter()
            for name, data, need_masks in (
                ("memory", training, False),
                ("calibration", calibration, False),
                ("test", test, True),
            ):
                LOGGER.info("Extracting %s features for %s", name, category)
                stores.append(
                    extract_features(
                        encoder,
                        data,
                        config,
                        device,
                        Path(temporary) / name,
                        collect_masks=need_masks,
                        batch_size=runtime.get("batch_size", 1),
                        num_workers=runtime.get("num_workers", 0),
                        cache_mode=runtime.get("cache_mode", "disk"),
                    )
                )
            extraction_seconds = time.perf_counter() - started
            del encoder
            encoder = None
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            model = OptimizedQuadTree(config, device, runtime.get("faiss_on_gpu", "auto"))
            model.fit(stores[0], stores[1])
            score_maps = np.lib.format.open_memmap(
                Path(temporary) / "score_maps.npy",
                mode="w+",
                dtype=np.float32,
                shape=(len(test), config.image_size, config.image_size),
            )
            image_scores, detection_stats = model.predict(stores[2], score_maps)
            LOGGER.info("Computing evaluation metrics for %s", category)
            result = {
                "category": category,
                **evaluate(image_scores, score_maps, stores[2].labels, stores[2].masks),
            }
            timing = {
                "category": category,
                "mode": config.mode,
                "train_images": len(training),
                "calibration_images": len(calibration),
                "test_images": len(test),
                "extraction_seconds": extraction_seconds,
                **model.timings,
                **detection_stats,
                **{f"{layer}_samples": n for layer, n in model.sample_counts.items()},
            }
            LOGGER.info("%s", result)
            return result, timing
        finally:
            if score_maps is not None:
                score_maps.flush()
                score_maps._mmap.close()
            for store in stores:
                store.close()
            del model, encoder
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Optimized calibrated multi-scale anomaly detection"
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--data-root", type=Path, help="Dataset root; required unless --check-config is used"
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--category",
        action="append",
        help="Object or MANUAL group/object; repeat to select several",
    )
    parser.add_argument("--group", action="append", choices=("small", "large", "crack"))
    parser.add_argument("--device", help="auto, cpu, cuda:0, cuda:1, ...")
    parser.add_argument("--faiss", choices=("auto", "cpu", "gpu"))
    parser.add_argument(
        "--sampler",
        choices=("lsh", "random", "approx_greedy_coreset", "greedy_coreset", "identity"),
    )
    parser.add_argument("--mode", choices=("soft", "pruned"))
    parser.add_argument("--pruning-percentile", type=float)
    parser.add_argument("--cache-mode", choices=("disk", "ram"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="Validate settings without reading data or loading weights",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate dataset layouts and print counts without loading weights",
    )
    args = parser.parse_args(argv)
    settings = json.loads(args.config.read_text(encoding="utf-8"))
    if set(settings) - {"dataset", "groups", "model", "runtime"}:
        parser.error("Config contains unknown top-level keys")
    dataset = settings.get("dataset")
    if dataset not in {"mvtec", "visa", "manual"}:
        parser.error("Config dataset must be mvtec, visa or manual")
    model_settings = dict(settings.get("model", {}))
    for key, value in (
        ("sampler", args.sampler),
        ("mode", args.mode),
        ("pruning_percentile", args.pruning_percentile),
    ):
        if value is not None:
            model_settings[key] = value
    config = ModelConfig(**model_settings)
    runtime = {
        "device": "auto",
        "faiss_on_gpu": "auto",
        "batch_size": 1,
        "num_workers": 0,
        "threads": 4,
        "cache_mode": "disk",
        **settings.get("runtime", {}),
    }
    if args.device:
        runtime["device"] = args.device
    if args.faiss:
        runtime["faiss_on_gpu"] = {"auto": "auto", "cpu": False, "gpu": True}[args.faiss]
    if args.cache_mode:
        runtime["cache_mode"] = args.cache_mode
    if (
        runtime["cache_mode"] not in {"disk", "ram"}
        or runtime["batch_size"] < 1
        or runtime["num_workers"] < 0
        or runtime["threads"] < 1
    ):
        parser.error("Invalid runtime settings")
    if runtime["faiss_on_gpu"] not in (True, False, "auto"):
        parser.error("runtime.faiss_on_gpu must be true, false or auto")
    if args.check_config:
        print(
            json.dumps(
                {
                    "dataset": dataset,
                    "layers": config.layer_sizes,
                    "model": config.to_dict(),
                    "runtime": runtime,
                },
                indent=2,
            )
        )
        return
    if args.data_root is None:
        parser.error("--data-root is required")
    if args.group and dataset != "manual":
        parser.error("--group is only supported for MANUAL")
    root = args.data_root.resolve()
    groups = args.group or settings.get("groups")
    available = discover_categories(dataset, root, groups)
    categories = args.category or available
    if not set(categories) <= set(available):
        parser.error(f"Unknown categories; available: {available}")
    if args.dry_run:
        for category in categories:
            normal = AnomalyDataset(
                root, category, dataset, "train", config.resize, config.image_size
            )
            memory, calibration = split_normal(
                normal, config.calibration_fraction, config.split_seed
            )
            test = AnomalyDataset(root, category, dataset, "test", config.resize, config.image_size)
            print(
                f"{category}: memory={len(memory)}, calibration={len(calibration)}, test={len(test)}, normal_test={sum(not r.is_anomaly for r in test.records)}"
            )
        return
    output = args.output or Path("outputs") / dataset
    output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(output / "run.log", encoding="utf-8"),
        ],
    )
    device_name = runtime["device"]
    device = (
        torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if device_name == "auto"
        else torch.device(device_name)
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; choose --device cpu explicitly")
    np.random.seed(config.split_seed)
    torch.manual_seed(config.split_seed)
    torch.set_num_threads(runtime["threads"])
    faiss.omp_set_num_threads(runtime["threads"])
    LOGGER.info("Device=%s; FAISS GPU support=%s", device, hasattr(faiss, "StandardGpuResources"))
    signature = hashlib.sha256(
        json.dumps(
            {"dataset": dataset, "data_root": str(root), "model": config.to_dict()}, sort_keys=True
        ).encode()
    ).hexdigest()
    manifest_path = output / "run.json"
    result_path = output / "category_results.csv"
    timing_path = output / "timings.csv"
    if manifest_path.exists():
        if not args.resume:
            raise FileExistsError(
                "Output already contains a run; choose a new output or pass --resume"
            )
        if json.loads(manifest_path.read_text(encoding="utf-8"))["signature"] != signature:
            raise ValueError("Cannot resume with different model, dataset, or data root")
    manifest_path.write_text(
        json.dumps(
            {
                "signature": signature,
                "dataset": dataset,
                "data_root": str(root),
                "model": config.to_dict(),
                "runtime": runtime,
                "categories_requested": categories,
                "torch": torch.__version__,
                "device": str(device),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    rows = (
        list(csv.DictReader(result_path.open(encoding="utf-8-sig"))) if result_path.exists() else []
    )
    timings = (
        list(csv.DictReader(timing_path.open(encoding="utf-8-sig"))) if timing_path.exists() else []
    )
    completed = {row["category"] for row in rows}
    for category in categories:
        if category in completed:
            LOGGER.info("Skipping completed %s", category)
            continue
        result, timing = run_category(root, category, dataset, config, runtime, device, output)
        rows.append(result)
        timings.append(timing)
        write_csv(timing_path, timings)
        write_reports(output, rows, dataset)
    LOGGER.info("Completed %d categories; results: %s", len(rows), output)

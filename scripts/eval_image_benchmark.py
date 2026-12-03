"""Unified image-level evaluation benchmark across all test splits (including ChessQ Test).

Writes one canonical JSON per model under benchmarks/image/<model_id>.json.

Usage:
    # Evaluate a model registered in benchmarks/models.json
    uv run python -m scripts.eval_image_benchmark --model chessq-chesscam-mnv4m-320-v3

    # Evaluate an arbitrary checkpoint
    uv run python -m scripts.eval_image_benchmark \
        --model-id my-v4-exp --label "MNV4-M v4 exp" \
        --checkpoint models/chessq-mnv4-conv-m-320-v4-fp32.safetensors

    # Evaluate only specific datasets
    uv run python -m scripts.eval_image_benchmark --model chessq-lite-v6 --datasets chessq_test,chessred
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from loguru import logger
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from camera_chess.chessqueries.core import Split
from camera_chess.chessqueries.data import DatasetIncompleteError, DatasetName, get_dataset
from camera_chess.chessqueries.data.transforms import build_transform
from camera_chess.chessqueries.metrics import aggregate
from camera_chess.chessqueries.metrics.report import print_evaluation_inventory, print_metrics
from camera_chess.chessqueries.models.base import predict_all
from camera_chess.chessqueries.models.checkpoint import (
    load_checkpoint_model,
    read_safetensors_metadata,
    sha256_file,
)
from camera_chess.chessqueries.models.chessqueries_model import ChessQueriesModel
from camera_chess.config import REPO_ROOT
from camera_chess.videos.sources import VIDEO_SOURCES

BENCHMARKS_DIR = REPO_ROOT / "benchmarks"
MODELS_REGISTRY = BENCHMARKS_DIR / "models.json"
IMAGE_OUT_DIR = BENCHMARKS_DIR / "image"

# Canonical dataset groups for reporting & macro-averaging
OOD_DATASETS: tuple[DatasetName, ...] = (
    DatasetName.CHESSQ_TEST,
    DatasetName.CHESSQ_TEST_WHOLE,
)
STATIC_DATASETS: tuple[DatasetName, ...] = (
    DatasetName.CHESSRED,
    DatasetName.CHESSCOG,
    DatasetName.CHESSCAM,
    DatasetName.SLCC,
    DatasetName.CVCHESS,
    DatasetName.SYNTHETIC,
    DatasetName.DIGITIZER,
    DatasetName.FENIT,
    DatasetName.SAMRYAN,
)
VIDEO_FRAME_DATASETS: tuple[DatasetName, ...] = tuple(DatasetName(name) for name in VIDEO_SOURCES)
ALL_TEST_DATASETS: tuple[DatasetName, ...] = OOD_DATASETS + STATIC_DATASETS + VIDEO_FRAME_DATASETS


def load_model(checkpoint: Path, device: str) -> ChessQueriesModel:
    return load_checkpoint_model(checkpoint, device=device, fp32=True)


def compute_group_summary(datasets_out: dict[str, dict[str, Any]], group: tuple[DatasetName, ...]) -> dict[str, Any]:
    """Macro-average board_accuracy, per_square_accuracy, and mean_wrong_squares across clean splits."""
    valid = [
        datasets_out[d.value]
        for d in group
        if d.value in datasets_out
        and not datasets_out[d.value].get("leaked")
        and "board_accuracy" in datasets_out[d.value]
    ]
    if not valid:
        return {"n_datasets": 0, "expected_datasets": len(group), "complete": False}
    n = len(valid)
    return {
        "n_datasets": n,
        "expected_datasets": len(group),
        "complete": n == len(group),
        "n_boards_total": sum(m["n_boards"] for m in valid),
        "macro_board_accuracy": sum(m["board_accuracy"] for m in valid) / n,
        "macro_per_square_accuracy": sum(m["per_square_accuracy"] for m in valid) / n,
        "macro_mean_wrong_squares": sum(m["mean_wrong_squares"] for m in valid) / n,
    }


def load_registry() -> dict[str, dict[str, Any]]:
    if not MODELS_REGISTRY.is_file():
        return {}
    return json.loads(MODELS_REGISTRY.read_text()).get("models", {})


class _RgbaResizeDataset(Dataset):
    """Loads BoardSamples as uint8 (size, size, 4) RGBA numpy arrays for TensorRT ChessCamModel."""

    def __init__(self, samples, size: int) -> None:
        self.samples = samples
        self.size = size

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        with Image.open(sample.image_path) as im:
            rgba = im.convert("RGBA").resize((self.size, self.size), Image.Resampling.BILINEAR)
            arr = np.array(rgba, dtype=np.uint8, copy=True)
        return arr, np.asarray(sample.board.labels, dtype=np.int64)


def _predict_all_tensorrt(trt_model, samples, workers: int, desc: str) -> tuple[list[list[int]], list[list[int]]]:
    from camera_chess.videos.chesscam_model import BATCH

    ds = _RgbaResizeDataset(samples, trt_model.size)
    loader = DataLoader(ds, batch_size=BATCH, shuffle=False, num_workers=workers)
    preds: list[list[int]] = []
    gts: list[list[int]] = []
    for imgs, labels in tqdm(loader, desc=desc, leave=False):
        probs = trt_model.probabilities(imgs.numpy())
        preds.extend(probs.argmax(axis=-1).tolist())
        gts.extend(labels.numpy().tolist())
    return preds, gts


def evaluate_model(
    *,
    model_id: str,
    label: str,
    checkpoint: Path | None,
    resolution: int,
    datasets: tuple[DatasetName, ...],
    trained_on_test_splits: set[str],
    backend: str = "tensorrt",
    video_model: str | None = None,
    device: str = "cuda",
    batch_size: int = 32,
    workers: int = 8,
    allow_partial: bool = False,
    out_dir: Path = IMAGE_OUT_DIR,
) -> dict[str, Any]:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    if backend == "tensorrt":
        from camera_chess.videos.chesscam_model import ChessCamModel, default_onnx_path

        if not video_model:
            raise ValueError("--video-model (or a registry entry with video_model) is required for --backend tensorrt")
        onnx_path = default_onnx_path(video_model)
        if not onnx_path.is_file():
            raise FileNotFoundError(f"ONNX model not found for TensorRT backend: {onnx_path}")
        trt_model = ChessCamModel(onnx_path)
        resolution = trt_model.size
        artifact_path = onnx_path
        artifact_sha = sha256_file(onnx_path)
        precision = "trt-fp16"
        pytorch_model = None
        transform = None
    else:
        assert checkpoint is not None
        trt_model = None
        pytorch_model = load_model(checkpoint, device)
        transform = build_transform(resolution, train=False)
        artifact_path = checkpoint
        artifact_sha = sha256_file(checkpoint)
        precision = "fp32"

    out_path = out_dir / f"{model_id}.json"
    existing_datasets: dict[str, dict[str, Any]] = {}
    if out_path.is_file():
        prev = json.loads(out_path.read_text())
        if prev.get("checkpoint_sha256") == artifact_sha and prev.get("backend", "pytorch") == backend:
            existing_datasets = prev.get("datasets", {})

    results: dict[str, dict[str, Any]] = dict(existing_datasets)

    for ds_name in datasets:
        key = ds_name.value
        if key in trained_on_test_splits:
            logger.info(f"[{model_id}] Skipping {key}: marked in trained_on_test_splits (will report '-')")
            results[key] = {"leaked": True}
            continue
        if key in results and "board_accuracy" in results[key]:
            logger.info(f"[{model_id}] Reusing cached result for {key}")
            continue

        try:
            ds_obj = get_dataset(ds_name)
            ds = ds_obj.torch_dataset(Split.TEST, transform=transform, allow_partial=allow_partial)
        except (FileNotFoundError, DatasetIncompleteError, ValueError) as exc:
            logger.warning(f"[{model_id}] Skipping {key}: {exc}")
            results[key] = {"error": str(exc)}
            continue

        if backend == "tensorrt":
            preds, gts = _predict_all_tensorrt(trt_model, ds.samples, workers=workers, desc=f"{model_id} | {key}[test]")
            n_pred = len(preds)
        else:
            assert pytorch_model is not None
            predicted = predict_all(
                pytorch_model,
                ds,
                device=device,
                batch_size=batch_size,
                workers=workers,
                desc=f"{model_id} | {key}[test]",
            )
            preds, gts, n_pred = predicted.preds, predicted.gts, len(predicted)

        metrics = aggregate(preds, gts)
        print_metrics(metrics, f"{label} ({backend}) on {key}/test | n={n_pred}")
        assert ds.completeness is not None
        inventory = ds.completeness.as_dict()
        print_evaluation_inventory(inventory)
        metrics["evaluation"] = inventory
        results[key] = metrics

        # Persist incrementally so long runs resume cleanly if interrupted
        payload: dict[str, Any] = {
            "model_id": model_id,
            "label": label,
            "backend": backend,
            "checkpoint": str(artifact_path.relative_to(REPO_ROOT))
            if artifact_path.is_relative_to(REPO_ROOT)
            else str(artifact_path),
            "checkpoint_sha256": artifact_sha,
            "resolution": resolution,
            "precision": precision,
            "evaluated_at": datetime.now(UTC).isoformat(),
            "trained_on_test_splits": sorted(trained_on_test_splits),
            "datasets": results,
            "summary": {
                "static": compute_group_summary(results, STATIC_DATASETS),
                "video_frames": compute_group_summary(results, VIDEO_FRAME_DATASETS),
            },
        }
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n")

    payload: dict[str, Any] = {
        "model_id": model_id,
        "label": label,
        "backend": backend,
        "checkpoint": str(artifact_path.relative_to(REPO_ROOT))
        if artifact_path.is_relative_to(REPO_ROOT)
        else str(artifact_path),
        "checkpoint_sha256": artifact_sha,
        "resolution": resolution,
        "precision": precision,
        "evaluated_at": datetime.now(UTC).isoformat(),
        "trained_on_test_splits": sorted(trained_on_test_splits),
        "datasets": results,
        "summary": {
            "static": compute_group_summary(results, STATIC_DATASETS),
            "video_frames": compute_group_summary(results, VIDEO_FRAME_DATASETS),
        },
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    logger.info(f"Wrote image benchmark results to {out_path}")
    return payload


def parse_datasets(arg: str | None) -> tuple[DatasetName, ...]:
    if not arg:
        return ALL_TEST_DATASETS
    return tuple(DatasetName(item.strip()) for item in arg.split(",") if item.strip())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", help="Model ID from benchmarks/models.json")
    p.add_argument("--model-id", help="Model ID for ad-hoc runs not in benchmarks/models.json")
    p.add_argument("--label", help="Display label for ad-hoc runs")
    p.add_argument("--checkpoint", type=Path, help="Checkpoint path (.safetensors or .ckpt)")
    p.add_argument(
        "--video-model", default=None, help="TensorRT model name (<MODELS_ROOT>/<name>.onnx) for --backend tensorrt"
    )
    p.add_argument(
        "--backend", choices=["pytorch", "tensorrt"], default="tensorrt", help="Inference backend (default: tensorrt)"
    )
    p.add_argument(
        "--resolution", type=int, default=None, help="Input resolution (default: from registry or safetensors)"
    )
    p.add_argument("--datasets", default=None, help="Comma-separated subset of DatasetName values (default: all 16)")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--allow-partial", action="store_true")
    p.add_argument("--out-dir", type=Path, default=IMAGE_OUT_DIR)
    args = p.parse_args()

    registry = load_registry()
    if args.model:
        if args.model not in registry:
            p.error(f"Unknown --model {args.model!r}; available: {sorted(registry)}")
        entry = registry[args.model]
        model_id = args.model
        label = args.label or entry["label"]
        checkpoint = args.checkpoint or (REPO_ROOT / entry["checkpoint"])
        video_model = args.video_model or entry.get("video_model")
        resolution = args.resolution or int(entry["resolution"])
        leaked = set(entry.get("trained_on_test_splits", []))
    else:
        if (
            not args.model_id
            or (args.backend == "pytorch" and not args.checkpoint)
            or (args.backend == "tensorrt" and not args.video_model)
        ):
            p.error("Pass --model <registry_id>, or --model-id with --checkpoint (pytorch) / --video-model (tensorrt)")
        model_id = args.model_id
        label = args.label or model_id
        checkpoint = args.checkpoint
        video_model = args.video_model
        leaked = set()
        if args.resolution is not None:
            resolution = args.resolution
        elif checkpoint is not None and checkpoint.suffix == ".safetensors":
            resolution = int(read_safetensors_metadata(checkpoint)["resolution"])
        elif args.backend == "tensorrt":
            resolution = 0  # read from TensorRT engine
        else:
            p.error("--resolution is required for Lightning .ckpt checkpoints")

    if args.backend == "pytorch" and (checkpoint is None or not checkpoint.is_file()):
        p.error(f"Checkpoint not found: {checkpoint}")

    evaluate_model(
        model_id=model_id,
        label=label,
        checkpoint=checkpoint,
        resolution=resolution,
        datasets=parse_datasets(args.datasets),
        trained_on_test_splits=leaked,
        backend=args.backend,
        video_model=video_model,
        device=args.device,
        batch_size=args.batch_size,
        workers=args.workers,
        allow_partial=args.allow_partial,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()

"""Builds a leak-free YOLO dataset from data/video_config.yaml (excluding benchmark videos) and trains a palette-free
YOLO26n 2D overlay detector.

Uses heavy color augmentation (full hue rotation hsv_h=0.5, saturation/value jitter, BGR channel swap) plus mosaic,
scale, and translation so the detector generalizes across unseen board palettes and layouts.

Usage:
  uv run python -m scripts.overlay_benchmark.train_yolo --prepare-only
  uv run python -m scripts.overlay_benchmark.train_yolo --epochs 25
  uv run python -m scripts.overlay_benchmark.train_yolo --holdout-source chessflow --out-weights models/overlay_yolo26n_no_chessflow.pt
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from camera_chess.config import get_config
from camera_chess.videos.config import video_path
from camera_chess.videos.find_overlay import DEFAULT_JOBS
from scripts.overlay_benchmark.run import HERE as BENCH_DIR
from scripts.overlay_benchmark.run import discover_videos, select_sample

DATASET_DIR = get_config().DATA_ROOT / "overlay_yolo_dataset"
BASE_WEIGHTS = get_config().MODELS_ROOT / "yolo26n.pt"
OUT_WEIGHTS = get_config().MODELS_ROOT / "overlay_yolo26n.pt"


def benchmark_datasets() -> set[str]:
    """Datasets in scripts/overlay_benchmark/results.json (or default sample if not run yet), always excluded."""
    results_path = BENCH_DIR / "results.json"
    if results_path.is_file():
        data = json.loads(results_path.read_text())
        return {r["dataset"] for r in data["records"]}
    return {ds for ds, _ in select_sample(discover_videos(), max_pos=10, max_neg=5)}


def _probe_video(path: Path) -> tuple[int, int, float]:
    out = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height:format=duration",
            "-of",
            "default=nw=1:nk=1",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    return int(out[0]), int(out[1]), float(out[2])


def _lower_priority() -> None:
    try:
        os.nice(10)
    except OSError:
        pass


def _extract_video(args: tuple[str, list[int] | None, str, Path, int]) -> tuple[str, int]:
    ds, gt, split, out_dir, n_frames = args
    vpath = video_path(ds)
    try:
        w, h, duration = _probe_video(vpath)
    except Exception:  # noqa: BLE001
        return ds, 0
    if w <= 0 or h <= 0 or duration <= 0:
        return ds, 0

    # Evenly spaced interior timestamps (avoiding intros/outros at 0% and 100%)
    fracs = [(i + 1) / (n_frames + 1) for i in range(n_frames)]
    safe_name = ds.replace("/", "__")
    img_dir = out_dir / "images" / split
    lbl_dir = out_dir / "labels" / split

    label_line = ""
    if gt is not None:
        x, y, bw, bh = gt
        x0, y0 = max(0.0, float(x)), max(0.0, float(y))
        x1, y1 = min(float(w), float(x + bw)), min(float(h), float(y + bh))
        if x1 <= x0 or y1 <= y0:
            return ds, 0
        cx = ((x0 + x1) / 2.0) / w
        cy = ((y0 + y1) / 2.0) / h
        nw = (x1 - x0) / w
        nh = (y1 - y0) / h
        label_line = f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n"

    written = 0
    for idx, frac in enumerate(fracs):
        t = duration * frac
        img_path = img_dir / f"{safe_name}_{idx}.jpg"
        lbl_path = lbl_dir / f"{safe_name}_{idx}.txt"
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-threads",
            "1",
            "-ss",
            f"{t:.3f}",
            "-i",
            str(vpath),
            "-frames:v",
            "1",
            "-q:v",
            "3",
            "-y",
            str(img_path),
        ]
        res = subprocess.run(cmd, check=False)
        if res.returncode == 0 and img_path.is_file() and img_path.stat().st_size > 0:
            lbl_path.write_text(label_line)
            written += 1
    return ds, written


def prepare_dataset(
    out_dir: Path,
    holdout_sources: list[str] | None,
    pos_frames: int,
    neg_frames: int,
    val_share: float,
    jobs: int,
) -> Path:
    excluded = benchmark_datasets()
    holdout = set(holdout_sources or [])
    grouped = discover_videos()

    tasks: list[tuple[str, list[int] | None, str, Path, int]] = []
    counts = {"train_pos": 0, "train_neg": 0, "val_pos": 0, "val_neg": 0}
    for src, buckets in sorted(grouped.items()):
        if src in holdout:
            continue
        for kind, items in (("pos", buckets["pos"]), ("neg", buckets["neg"])):
            n_f = pos_frames if kind == "pos" else neg_frames
            for ds, gt in items:
                if ds in excluded:
                    continue
                h = int(hashlib.sha256(ds.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
                split = "val" if h < val_share else "train"
                counts[f"{split}_{kind}"] += 1
                tasks.append((ds, gt, split, out_dir, n_f))

    if out_dir.exists():
        shutil.rmtree(out_dir)
    for split in ("train", "val"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    print(
        f"Preparing YOLO dataset in {out_dir} from {len(tasks)} videos "
        f"(excluded {len(excluded)} benchmark videos, holdout={sorted(holdout)}): {counts}"
    )
    with ProcessPoolExecutor(max_workers=max(1, jobs), initializer=_lower_priority) as ex:
        results = list(ex.map(_extract_video, tasks))
    total_imgs = sum(n for _, n in results)
    print(f"Extracted {total_imgs} images from {sum(n > 0 for _, n in results)}/{len(tasks)} videos")

    yaml_path = out_dir / "dataset.yaml"
    yaml_path.write_text(
        f"path: {out_dir.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: overlay_board\n"
    )
    return yaml_path


def train(
    yaml_path: Path,
    base_weights: Path,
    out_weights: Path,
    epochs: int,
    imgsz: int,
    batch: int,
    workers: int,
) -> Path:
    from ultralytics import YOLO

    model = YOLO(str(base_weights))
    project = get_config().DATA_ROOT / "overlay_yolo_runs"
    results = model.train(
        data=str(yaml_path),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        workers=workers,
        device=0,
        project=str(project),
        name="yolo26n_overlay",
        exist_ok=True,
        # Palette-free & position-invariant augmentations
        hsv_h=0.5,
        hsv_s=0.7,
        hsv_v=0.4,
        bgr=0.2,
        degrees=0.0,
        translate=0.2,
        scale=0.5,
        fliplr=0.5,
        mosaic=1.0,
        close_mosaic=5,
        verbose=True,
    )
    best = Path(results.save_dir) / "weights" / "best.pt"
    out_weights.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(best, out_weights)
    onnx_path = Path(YOLO(str(out_weights)).export(format="onnx", imgsz=imgsz, dynamic=True))
    print(f"Saved trained weights to {out_weights} and {onnx_path}")
    return out_weights


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--base-weights", type=Path, default=BASE_WEIGHTS)
    parser.add_argument("--out-weights", type=Path, default=OUT_WEIGHTS)
    parser.add_argument("--holdout-source", action="append", help="exclude entire source(s) for OOD testing")
    parser.add_argument("--pos-frames", type=int, default=3)
    parser.add_argument("--neg-frames", type=int, default=2)
    parser.add_argument("--val-share", type=float, default=0.1)
    parser.add_argument("--jobs", "-j", type=int, default=DEFAULT_JOBS)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--train-only", action="store_true")
    args = parser.parse_args()

    yaml_path = args.dataset_dir / "dataset.yaml"
    if not args.train_only:
        yaml_path = prepare_dataset(
            args.dataset_dir, args.holdout_source, args.pos_frames, args.neg_frames, args.val_share, args.jobs
        )
    if not args.prepare_only:
        train(yaml_path, args.base_weights, args.out_weights, args.epochs, args.imgsz, args.batch, args.workers)


if __name__ == "__main__":
    main()

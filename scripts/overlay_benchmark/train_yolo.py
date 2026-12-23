"""Builds a leak-free YOLO dataset from data/video_config.yaml (excluding benchmark videos) and trains a palette-free
YOLO26n detector of two classes: 0, the 2D overlay (`overlay_roi`), and 1, the 3D board (`roi`).

It trains only on videos where both boxes are known: those with a hand-drawn `roi` and not marked unusable, each of
which has an `overlay_roi` or truly has no overlay. Videos without a `roi` are left out, as YOLO treats an unboxed
board as background, and about half of those marked unusable still show a real board. camera_chess.videos.find_boards runs it.

Uses heavy color augmentation (full hue rotation hsv_h=0.5, saturation/value jitter, BGR channel swap) plus mosaic,
scale, and translation so the detector generalizes across unseen board palettes and layouts.

Usage:
  uv run --group yolo python -m scripts.overlay_benchmark.train_yolo --prepare-only
  uv run --group yolo python -m scripts.overlay_benchmark.train_yolo --epochs 25
  uv run --group yolo python -m scripts.overlay_benchmark.train_yolo --holdout-source chessflow --out-weights models/overlay_board_yolo26n_no_chessflow.pt
"""

import argparse
import hashlib
import json
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from camera_chess.config import get_config
from camera_chess.videos.config import load_all, video_path
from camera_chess.videos.find_boards import DEFAULT_JOBS
from scripts.overlay_benchmark.run import HERE as BENCH_DIR
from scripts.overlay_benchmark.run import discover_videos, lower_priority, select_sample

DATASET_DIR = get_config().DATA_ROOT / "overlay_board_yolo_dataset"
BASE_WEIGHTS = get_config().MODELS_ROOT / "yolo26n.pt"
OUT_WEIGHTS = get_config().MODELS_ROOT / "overlay_board_yolo26n.pt"
OVERLAY, BOARD = 0, 1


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


def _yolo_line(cls: int, box: list[int], w: int, h: int) -> str | None:
    """A YOLO label line for an [x, y, width, height] box clipped to the frame, None if nothing is left of it"""
    x, y, bw, bh = box
    x0, y0 = max(0.0, float(x)), max(0.0, float(y))
    x1, y1 = min(float(w), float(x + bw)), min(float(h), float(y + bh))
    if x1 <= x0 or y1 <= y0:
        return None
    cx = ((x0 + x1) / 2.0) / w
    cy = ((y0 + y1) / 2.0) / h
    return f"{cls} {cx:.6f} {cy:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}\n"


def _extract_video(args: tuple[str, list[tuple[int, list[int]]], str, Path, int]) -> tuple[str, int]:
    """Frames of a video and their labels, from (class, box) pairs, none for a frame with nothing to find"""
    ds, boxes, split, out_dir, n_frames = args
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

    lines = [line for cls, box in boxes if (line := _yolo_line(cls, box, w, h))]
    if len(lines) < len(boxes):
        return ds, 0
    label_line = "".join(lines)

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


def labelled_videos() -> list[tuple[str, list[tuple[int, list[int]]]]]:
    """[(dataset, [(class, box)])] of the videos with a hand-drawn `roi`, not marked unusable: their overlay if they
    have one, and the 3D board"""
    config = load_all()
    out = []
    for buckets in discover_videos().values():
        for ds, overlay in buckets["pos"] + buckets["neg"]:
            d = config.get(ds) or {}
            if d.get("roi") and not d.get("roi_auto") and not d.get("unusable"):
                out.append((ds, [*([(OVERLAY, overlay)] if overlay else []), (BOARD, list(d["roi"]))]))
    return sorted(out)


def prepare_dataset(
    out_dir: Path,
    holdout_sources: list[str] | None,
    frames: int,
    val_share: float,
    jobs: int,
) -> Path:
    excluded = benchmark_datasets()
    holdout = set(holdout_sources or [])

    tasks: list[tuple[str, list[tuple[int, list[int]]], str, Path, int]] = []
    counts = {"train": 0, "val": 0}
    for ds, boxes in labelled_videos():
        if ds in excluded or ds.split("/")[0] in holdout:
            continue
        h = int(hashlib.sha256(ds.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        split = "val" if h < val_share else "train"
        counts[split] += 1
        tasks.append((ds, boxes, split, out_dir, frames))

    if out_dir.exists():
        shutil.rmtree(out_dir)
    for split in ("train", "val"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    print(
        f"Preparing YOLO dataset in {out_dir} from {len(tasks)} videos "
        f"(excluded {len(excluded)} benchmark videos, holdout={sorted(holdout)}): {counts}"
    )
    with ProcessPoolExecutor(max_workers=max(1, jobs), initializer=lower_priority) as ex:
        results = list(ex.map(_extract_video, tasks))
    total_imgs = sum(n for _, n in results)
    print(f"Extracted {total_imgs} images from {sum(n > 0 for _, n in results)}/{len(tasks)} videos")

    yaml_path = out_dir / "dataset.yaml"
    yaml_path.write_text(
        f"path: {out_dir.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: overlay\n  1: board\n"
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
        name="yolo26n_overlay_board",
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
    parser.add_argument("--frames", type=int, default=4, help="frames taken from each video")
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
        yaml_path = prepare_dataset(args.dataset_dir, args.holdout_source, args.frames, args.val_share, args.jobs)
    if not args.prepare_only:
        train(yaml_path, args.base_weights, args.out_weights, args.epochs, args.imgsz, args.batch, args.workers)


if __name__ == "__main__":
    main()

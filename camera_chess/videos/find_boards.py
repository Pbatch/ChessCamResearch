"""Finds both chessboards in a video in one pass: the 2D board drawn over it, `overlay_roi`, and the real 3D board,
`roi`, each [x, y, width, height], so neither needs drawing by hand in camera_chess.videos.roi_labeller.

Uses the two-class YOLO26n model from scripts/overlay_benchmark/train_yolo.py (`models/overlay_board_yolo26n.onnx`) on
ONNX Runtime. Samples evenly spaced keyframes, runs them in a single batch, and takes each board's median box. A box is
rejected if too few keyframes show it or if it moves mid-video (IoU < 0.90 against the median box). A video that never
shows a 3D board gets neither box, as it can't be used, and what looks like an overlay is often a full-screen diagram.

A `roi` is saved with `roi_auto: true`, which keeps it out of the model's training data. Saving the video in
roi_labeller clears it. A hand-drawn `roi` is never replaced.

Usage: uv run --group onnx python -m camera_chess.videos.find_boards [-d yunker/<id> ...] [--source coffeechess]
           [--overwrite] [--check]
With no -d, every usable non-clip video under data/ (or --source) missing either box. --overwrite also redoes boxes
already there, except a hand-drawn roi. --check compares with the overlay_roi and hand-drawn roi, and writes nothing.
"""

import argparse
import math
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
from loguru import logger

from camera_chess.config import get_config
from camera_chess.videos.config import is_unusable, load_all, save_all, video_path

# Keyframes decoded per video
FRAMES = 12
DEFAULT_WEIGHTS = get_config().MODELS_ROOT / "overlay_board_yolo26n.onnx"
IMGSZ = 640
# The model's classes, by the video_config.yaml key each one's box is saved under
CLASSES = {"overlay_roi": 0, "roi": 1}
# Lowest confidence of a detection. At 0.5 the overlay class also takes full-screen diagrams for overlays.
CONF = {"overlay_roi": 0.8, "roi": 0.5}
# Default worker cap for parallel ffmpeg decoding so batch runs stay low-impact
DEFAULT_JOBS = min(4, max(1, (os.cpu_count() or 4) // 4))


def keyframes(path, n=FRAMES):
    """About n keyframes spread over the video, (n, H, W, 3) uint8. Other packets are dropped before decoding, and
    only keyframes at least duration / n apart are converted to RGB."""
    probe = subprocess.run(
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
    w, h, duration = int(probe[0]), int(probe[1]), float(probe[2])
    select = f"select='isnan(prev_selected_t)+gte(t-prev_selected_t,{duration / n:.3f})'"
    raw = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-threads",
            "1",
            "-discard",
            "nokey",
            "-skip_frame",
            "nokey",
            "-i",
            str(path),
            "-vf",
            select,
            "-fps_mode",
            "passthrough",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        capture_output=True,
        check=True,
    ).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def iou(a, b):
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    union = a[2] * a[3] + b[2] * b[3] - ix * iy
    return ix * iy / union if union > 0 else 0.0


def _letterbox_batch(frames: np.ndarray, imgsz: int) -> tuple[np.ndarray, float, int, int]:
    """Resizes RGB (N, H, W, 3) frames preserving aspect ratio and pads to stride 32, returning NCHW float32 [0, 1]."""
    _, h, w, _ = frames.shape
    scale = min(imgsz / h, imgsz / w)
    nw, nh = round(w * scale), round(h * scale)
    dw = (32 - nw % 32) % 32
    dh = (32 - nh % 32) % 32
    left, right = dw // 2, dw - dw // 2
    top, bottom = dh // 2, dh - dh // 2

    batch = np.empty((len(frames), nh + dh, nw + dw, 3), dtype=np.uint8)
    for i, frame in enumerate(frames):
        resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        if dw or dh:
            cv2.copyMakeBorder(
                resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114), dst=batch[i]
            )
        else:
            batch[i] = resized
    tensor = np.ascontiguousarray(batch.transpose(0, 3, 1, 2), dtype=np.float32) * (1.0 / 255.0)
    return tensor, scale, left, top


class Found(NamedTuple):
    """A board's box in a video, None if it has none to use, and why"""

    box: list[int] | None
    detail: str
    score: float


def summarise(boxes, confs, frames, max_seen=0.0) -> Found:
    """The box of a board detected as `boxes` [x, y, width, height] in some of a video's `frames` keyframes"""
    hits = len(boxes)
    if hits < max(2, math.ceil(0.25 * frames)):
        return Found(None, f"not found ({hits}/{frames} hits)", max_seen)
    box = [round(float(v)) for v in np.median(np.array(boxes), axis=0)]
    score = float(np.mean(confs))
    moved = sum(iou([round(v) for v in b], box) < 0.90 for b in boxes)
    if moved >= max(2, math.ceil(0.25 * hits)):
        return Found(None, f"moves ({moved}/{hits} off-median)", score)
    return Found(box, f"{hits}/{frames} hits", score)


class BoardDetector:
    """Two-class YOLO26n detector of the 2D overlay and the 3D board, on ONNX Runtime (CUDA if available, else CPU)."""

    def __init__(self, weights: Path = DEFAULT_WEIGHTS, conf: dict[str, float] | None = None):
        import onnxruntime as ort

        if not Path(weights).is_file():
            raise FileNotFoundError(f"{weights} not found; train it with scripts/overlay_benchmark/train_yolo.py")
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
        self.session = ort.InferenceSession(str(weights), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.conf = CONF | (conf or {})

    def detect_frames(self, frames: np.ndarray) -> dict[str, Found]:
        """Each class's board, by its video_config.yaml key, from a video's RGB keyframes (n, H, W, 3) uint8"""
        if len(frames) == 0:
            return {key: Found(None, "no frames", 0.0) for key in CLASSES}
        if len(frames) > FRAMES:
            frames = frames[np.linspace(0, len(frames) - 1, FRAMES, dtype=int)]
        _, h, w, _ = frames.shape
        tensor, scale, pad_x, pad_y = _letterbox_batch(frames, IMGSZ)
        # (N, 4 + classes, anchors): [cx, cy, bw, bh, confidence per class] in letterboxed coordinates
        preds = np.asarray(self.session.run(None, {self.input_name: tensor})[0])

        found = {}
        for key, cls in CLASSES.items():
            boxes, confs, max_seen = [], [], 0.0
            for pred in preds:
                best = int(pred[4 + cls].argmax())
                score = float(pred[4 + cls, best])
                max_seen = max(max_seen, score)
                if score < self.conf[key]:
                    continue
                cx, cy, bw, bh = (float(v) for v in pred[:4, best])
                x1, y1 = max(0.0, (cx - bw / 2 - pad_x) / scale), max(0.0, (cy - bh / 2 - pad_y) / scale)
                x2, y2 = min(w, (cx + bw / 2 - pad_x) / scale), min(h, (cy + bh / 2 - pad_y) / scale)
                boxes.append([x1, y1, x2 - x1, y2 - y1])
                confs.append(score)
            found[key] = summarise(boxes, confs, len(frames), max_seen)
        return found


def wanted(entry, overwrite=False, check=False) -> list[str]:
    """The boxes to find for a video with this config entry"""
    has = {key for key in CLASSES if entry.get(key)}
    by_hand = "roi" in has and not entry.get("roi_auto")
    if check:
        return [key for key in CLASSES if key in has and (key != "roi" or by_hand)]
    return [key for key in CLASSES if (overwrite or key not in has) and not (key == "roi" and by_hand)]


def log_check(results, config):
    """Logs how the boxes found compare with those in the config"""
    for key in CLASSES:
        ious, total = [], 0
        for dataset, found in results:
            entry = config.get(dataset) or {}
            if key not in wanted(entry, check=True):
                continue
            total += 1
            box, detail, score = found[key]
            if box is None:
                logger.warning(f"{dataset} {key}: {detail}, labelled {entry[key]}")
                continue
            ious.append(iou(box, entry[key]))
            logger.info(
                f"{dataset} {key}: IoU {ious[-1]:.3f}, found {box}, labelled {entry[key]} ({detail}, conf {score:.2f})"
            )
        if ious:
            logger.info(f"{key}: {len(ious)}/{total} boxed, median IoU {np.median(ious):.3f}, lowest {min(ious):.3f}")


def main(datasets, overwrite, check, jobs=DEFAULT_JOBS, source=None, weights=DEFAULT_WEIGHTS, conf=None):
    config = load_all()
    if not datasets:
        root = get_config().DATA_ROOT
        found = {
            p.parent.relative_to(root).as_posix()
            for p in root.glob(f"{source or '*'}/*/video.*")
            if p.suffix not in (".json", ".part", ".ytdl")
        }
        # a video of several games is cut into <id>_game_N datasets, which share its boxes
        datasets = sorted(d for d in found if "_game_" not in d and not is_unusable(d, config))
    datasets = [d for d in datasets if wanted(config.get(d) or {}, overwrite, check)]
    if not datasets:
        logger.info("No datasets to process.")
        return

    detector = BoardDetector(weights=weights, conf=conf)
    # Decode keyframes in parallel threads (ffmpeg subprocesses) while running YOLO26n in the main process
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as ex:
        decoded = ex.map(lambda ds: (ds, keyframes(video_path(ds))), datasets)
        results = [(ds, detector.detect_frames(frames)) for ds, frames in decoded]

    if check:
        log_check(results, config)
        return

    # Read again, as roi_labeller may have saved boxes since
    config = load_all()
    saved = dict.fromkeys(CLASSES, 0)
    for dataset, found in results:
        entry = config.setdefault(dataset, {})
        if found["roi"].detail.startswith("not found") and not entry.get("roi"):
            logger.warning(f"{dataset}: 3D board {found['roi'].detail}, probably unusable; no boxes saved")
            continue
        for key in wanted(entry, overwrite):
            box, detail, score = found[key]
            if box is None:
                logger.warning(f"{dataset} {key}: {detail} (conf {score:.2f}), draw it by hand")
                continue
            entry[key] = box
            if key == "roi":
                entry["roi_auto"] = True
            saved[key] += 1
            logger.info(f"{dataset} {key}: {box} (conf {score:.2f}, {detail})")
    save_all(config)
    logger.info(f"{len(datasets)} videos: saved {saved['overlay_roi']} overlay_roi and {saved['roi']} roi")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", "-d", action="append", default=[])
    parser.add_argument("--source", "-s", help="only process videos under data/<source>/ when no -d is given")
    parser.add_argument("--overwrite", action="store_true", help="redo boxes already there, except a hand-drawn roi")
    parser.add_argument("--check", action="store_true", help="compare with the boxes already there, write nothing")
    parser.add_argument("--jobs", "-j", type=int, default=DEFAULT_JOBS, help="parallel ffmpeg decode threads")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="two-class YOLO26n ONNX path")
    parser.add_argument("--overlay-conf", type=float, default=CONF["overlay_roi"], help="lowest overlay confidence")
    parser.add_argument("--board-conf", type=float, default=CONF["roi"], help="lowest 3D board confidence")
    args = parser.parse_args()
    conf = {"overlay_roi": args.overlay_conf, "roi": args.board_conf}
    main(args.dataset, args.overwrite, args.check, args.jobs, args.source, args.weights, conf)

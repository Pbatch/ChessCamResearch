"""Finds the 2D board drawn over a video, its `overlay_roi` [x, y, width, height], using a palette-free YOLO26n
ONNX model (`models/overlay_yolo26n.onnx`) on ONNX Runtime, so only `roi` (the 3D board) needs drawing by hand in
camera_chess.videos.roi_labeller.

Samples evenly spaced keyframes from each video, runs YOLO26n in a single batch, takes the median box across detected
keyframes, and rejects the video if too few keyframes contain an overlay or if the overlay moves mid-video
(IoU < 0.90 against the median box).

Usage: python -m camera_chess.videos.find_overlay [-d yunker/<id> ...] [--source chessflow] [--overwrite] [--check]
With no -d, every non-clip video under data/ (or --source) without an overlay_roi. --check compares with existing
boxes instead of writing.
"""

import argparse
import math
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from loguru import logger

from camera_chess.config import get_config
from camera_chess.videos.config import load_all, save_all, video_path

# Keyframes decoded per video for overlay detection
FRAMES = 12
# Default YOLO26n ONNX model, input size, and confidence threshold
DEFAULT_WEIGHTS = get_config().MODELS_ROOT / "overlay_yolo26n.onnx"
IMGSZ = 640
CONF = 0.50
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


class OverlayDetector:
    """Palette-free YOLO26n 2D overlay detector running on ONNX Runtime (CUDA if available, else CPU)."""

    def __init__(
        self,
        weights: Path = DEFAULT_WEIGHTS,
        conf: float = CONF,
        max_frames: int = FRAMES,
        imgsz: int = IMGSZ,
    ):
        import onnxruntime as ort

        if not Path(weights).is_file():
            raise FileNotFoundError(
                f"Overlay detector ONNX model not found at {weights}; train with scripts/overlay_benchmark/train_yolo.py"
            )
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
        self.session = ort.InferenceSession(
            str(weights),
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.conf = conf
        self.max_frames = max_frames
        self.imgsz = imgsz

    def detect_frames(self, frames: np.ndarray) -> tuple[list[int] | None, str, float]:
        """(overlay_roi or None, detail/reason, score) from pre-decoded RGB keyframes (n, H, W, 3) uint8."""
        if len(frames) == 0:
            return None, "no frames", 0.0
        if len(frames) > self.max_frames:
            idx = np.linspace(0, len(frames) - 1, self.max_frames, dtype=int)
            sample = frames[idx]
        else:
            sample = frames

        _, h, w, _ = sample.shape
        tensor, scale, pad_x, pad_y = _letterbox_batch(sample, self.imgsz)
        # Output shape: (N, 5, anchors) with [cx, cy, bw, bh, conf] in letterboxed coordinates
        preds = np.asarray(self.session.run(None, {self.input_name: tensor})[0])

        boxes: list[list[float]] = []
        confs: list[float] = []
        max_seen = 0.0
        for pred in preds:
            scores = pred[4]
            best = int(scores.argmax())
            score = float(scores[best])
            max_seen = max(max_seen, score)
            if score < self.conf:
                continue
            cx, cy, bw, bh = pred[:4, best]
            x1 = max(0.0, float((cx - bw / 2.0 - pad_x) / scale))
            y1 = max(0.0, float((cy - bh / 2.0 - pad_y) / scale))
            x2 = min(float(w), float((cx + bw / 2.0 - pad_x) / scale))
            y2 = min(float(h), float((cy + bh / 2.0 - pad_y) / scale))
            boxes.append([x1, y1, x2 - x1, y2 - y1])
            confs.append(score)

        min_hits = max(2, math.ceil(0.25 * len(sample)))
        if len(boxes) < min_hits:
            return None, f"no overlay found ({len(boxes)}/{len(sample)} hits)", max_seen

        med = np.median(np.array(boxes), axis=0)
        roi = [round(float(v)) for v in med]
        mean_conf = float(np.mean(confs))

        moved = sum(iou([round(v) for v in b], roi) < 0.90 for b in boxes)
        if moved >= max(2, math.ceil(0.25 * len(boxes))):
            return None, f"moves ({moved}/{len(boxes)} off-median)", mean_conf

        return roi, f"{len(boxes)}/{len(sample)} hits", mean_conf

    def detect(self, path: Path) -> tuple[list[int] | None, str, float]:
        return self.detect_frames(keyframes(path, n=self.max_frames))


_DEFAULT_DETECTOR: OverlayDetector | None = None


def find_frames(frames: np.ndarray) -> tuple[list[int] | None, str, float]:
    """(overlay_roi or None, detail/reason, score) using the default YOLO26n detector."""
    global _DEFAULT_DETECTOR
    if _DEFAULT_DETECTOR is None:
        _DEFAULT_DETECTOR = OverlayDetector()
    return _DEFAULT_DETECTOR.detect_frames(frames)


def find(path: Path) -> tuple[list[int] | None, str, float]:
    """(overlay_roi or None, detail/reason, score) for a video file using YOLO26n."""
    return find_frames(keyframes(path))


def main(datasets, overwrite, check, jobs=DEFAULT_JOBS, source=None, weights=DEFAULT_WEIGHTS, conf=CONF):
    config = load_all()
    if not datasets:
        root = get_config().DATA_ROOT
        pattern = f"{source}/*/video.*" if source else "*/*/video.*"
        found = sorted(
            p.parent.relative_to(root).as_posix()
            for p in root.glob(pattern)
            if p.suffix not in (".json", ".part", ".ytdl")
        )
        # a video of several games is cut into <id>_game_N datasets, which share its box
        found = [d for d in found if "_game_" not in d]
        datasets = [d for d in found if check == bool((config.get(d) or {}).get("overlay_roi")) or overwrite]

    if not datasets:
        logger.info("No datasets to process.")
        return

    detector = OverlayDetector(weights=weights, conf=conf)
    # Decode keyframes in parallel threads (ffmpeg subprocesses) while running YOLO26n in the main process
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as ex:
        decoded = ex.map(lambda ds: (ds, keyframes(video_path(ds), n=detector.max_frames)), datasets)
        results = [(ds, *detector.detect_frames(frames)) for ds, frames in decoded]

    ious = []
    for dataset, roi, detail, score in results:
        d = config.setdefault(dataset, {})
        if check:
            label = d.get("overlay_roi")
            if label and roi:
                ious.append(iou(roi, label))
                logger.info(
                    f"{dataset}: IoU {ious[-1]:.3f}, found {roi}, labelled {label} ({detail}, conf {score:.2f})"
                )
            else:
                logger.warning(f"{dataset}: {detail}, labelled {label}")
        elif roi is None:
            logger.warning(f"{dataset}: {detail} (conf {score:.2f}), draw it by hand")
        elif d.get("overlay_roi") and not overwrite:
            logger.info(f"{dataset}: keeping {d['overlay_roi']}, found {roi}")
        else:
            d["overlay_roi"] = roi
            logger.info(f"{dataset}: {roi} (conf {score:.2f}, {detail})")
    if check and ious:
        ious = np.array(ious)
        logger.info(f"{len(ious)}/{len(datasets)} boxed: median IoU {np.median(ious):.3f}, lowest {ious.min():.3f}")
    elif not check:
        save_all(load_all() | {k: config[k] for k in datasets})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", "-d", action="append", default=[])
    parser.add_argument("--source", "-s", help="only process videos under data/<source>/ when no -d is given")
    parser.add_argument("--overwrite", action="store_true", help="replace existing overlay_roi")
    parser.add_argument("--check", action="store_true", help="compare with existing overlay_roi, write nothing")
    parser.add_argument("--jobs", "-j", type=int, default=DEFAULT_JOBS, help="parallel ffmpeg decode threads")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="YOLO26n weights path")
    parser.add_argument("--conf", type=float, default=CONF, help="YOLO confidence threshold")
    args = parser.parse_args()
    main(args.dataset, args.overwrite, args.check, args.jobs, args.source, args.weights, args.conf)

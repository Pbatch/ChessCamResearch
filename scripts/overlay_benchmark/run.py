"""Benchmarks 2D overlay board detectors across all YouTube video sources on disk.

Decodes each video's keyframes once (with low-priority workers and single-threaded ffmpeg, optionally cached as JPEGs
under data/overlay_benchmark_cache/) and evaluates one or more registered detectors on the same frames. Ground truth
comes from `data/video_config.yaml`: videos with `overlay_roi` are positives; videos without `overlay_roi` are
negatives (no overlay, moving overlay, or previously unsupported theme).

Metrics per source and overall:
  - TP@90 / Pos: positives detected with IoU >= 0.90
  - TP@95 / Pos: positives detected with IoU >= 0.95
  - TN / Neg: negatives where the detector returned None
  - MedIoU / MinIoU: IoU over detected positives
  - MedErr / P90Err: median and 90th-percentile max edge error in pixels (for 8x8 grid tightness)
  - ms/vid: detector compute time (excluding ffmpeg decode / cache load)

Writes detailed per-video results to scripts/overlay_benchmark/results.json.

Usage:
  uv run python -m scripts.overlay_benchmark.run --detector yolo26n
  uv run python -m scripts.overlay_benchmark.run --detector baseline --detector yolo26n --max-pos 10 --max-neg 5
  uv run python -m scripts.overlay_benchmark.run --source chessflow --all
"""

import argparse
import json
import os
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from camera_chess.config import get_config
from camera_chess.videos.config import load_all, video_path
from camera_chess.videos.find_overlay import CONF, DEFAULT_JOBS, DEFAULT_WEIGHTS, OverlayDetector, iou, keyframes

HERE = Path(__file__).resolve().parent
CACHE_DIR = get_config().DATA_ROOT / "overlay_benchmark_cache"
IOU_THRESHOLD = 0.90
IOU_STRICT = 0.95

DetectorFn = Callable[[np.ndarray], tuple[list[int] | None, str, float]]


def max_edge_err(a: list[int], b: list[int]) -> int:
    """Maximum absolute pixel error across the 4 box edges (left, top, right, bottom)."""
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    return max(abs(ax0 - bx0), abs(ay0 - by0), abs((ax0 + aw) - (bx0 + bw)), abs((ay0 + ah) - (by0 + bh)))


def _make_yolo26n(weights: Path = DEFAULT_WEIGHTS, conf: float = CONF) -> DetectorFn:
    detector = OverlayDetector(weights=weights, conf=conf)
    # Warm up CUDA kernels so first video timing isn't skewed
    detector.detect_frames(np.zeros((1, 360, 640, 3), dtype=np.uint8))
    return detector.detect_frames


CPU_DETECTORS: dict[str, DetectorFn] = {}
GPU_DETECTORS: dict[str, Callable[[], DetectorFn]] = {
    "yolo26n": _make_yolo26n,
}
ALL_DETECTORS = sorted([*CPU_DETECTORS, *GPU_DETECTORS])


def discover_videos(sources: list[str] | None = None) -> dict[str, dict[str, list[tuple[str, list[int] | None]]]]:
    """Groups all non-clip videos on disk by source into {'pos': [(ds, gt_box)], 'neg': [(ds, None)]}."""
    data_root = get_config().DATA_ROOT
    cfg = load_all()
    grouped: dict[str, dict[str, list[tuple[str, list[int] | None]]]] = {}
    for p in sorted(data_root.glob("*/*/video.*")):
        if p.suffix in (".json", ".part", ".ytdl"):
            continue
        ds = p.parent.relative_to(data_root).as_posix()
        if "_game_" in ds:
            continue
        src = ds.split("/")[0]
        if sources and src not in sources:
            continue
        d = cfg.get(ds) or {}
        bucket = grouped.setdefault(src, {"pos": [], "neg": []})
        if roi := d.get("overlay_roi"):
            bucket["pos"].append((ds, [int(v) for v in roi]))
        else:
            bucket["neg"].append((ds, None))
    return grouped


def select_sample(
    grouped: dict[str, dict[str, list[tuple[str, list[int] | None]]]],
    max_pos: int,
    max_neg: int,
) -> list[tuple[str, list[int] | None]]:
    """Deterministic stratified sample across sources (0 means take all)."""
    sample: list[tuple[str, list[int] | None]] = []
    for src in sorted(grouped):
        pos = grouped[src]["pos"]
        neg = grouped[src]["neg"]
        if max_pos > 0 and len(pos) > max_pos:
            idx = np.linspace(0, len(pos) - 1, max_pos, dtype=int)
            pos = [pos[i] for i in idx]
        if max_neg > 0 and len(neg) > max_neg:
            idx = np.linspace(0, len(neg) - 1, max_neg, dtype=int)
            neg = [neg[i] for i in idx]
        sample.extend(pos)
        sample.extend(neg)
    return sample


def load_keyframes(ds: str, use_cache: bool = True) -> tuple[np.ndarray, float]:
    """Loads keyframes (RGB uint8) from JPEG cache if available, else decodes via ffmpeg and caches."""
    t0 = time.perf_counter()
    cdir = CACHE_DIR / ds.replace("/", "__")
    if use_cache and cdir.is_dir():
        jpgs = sorted(cdir.glob("*.jpg"))
        if jpgs:
            imgs = [cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB) for p in jpgs]
            return np.stack(imgs), (time.perf_counter() - t0) * 1000.0
    frames = keyframes(video_path(ds))
    if use_cache and len(frames) > 0:
        cdir.mkdir(parents=True, exist_ok=True)
        for i, frame in enumerate(frames):
            cv2.imwrite(
                str(cdir / f"{i:02d}.jpg"), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95]
            )
    return frames, (time.perf_counter() - t0) * 1000.0


def _lower_priority() -> None:
    try:
        os.nice(10)
    except OSError:
        pass


def _score_pred(box: list[int] | None, detail: str, score: float, dt_ms: float, gt: list[int] | None) -> dict:
    ov = float(iou(box, gt)) if (box is not None and gt is not None) else None
    err = int(max_edge_err(box, gt)) if (box is not None and gt is not None) else None
    return {
        "box": box,
        "detail": detail,
        "score": round(score, 4),
        "iou": round(ov, 4) if ov is not None else None,
        "edge_err": err,
        "ms": round(dt_ms, 1),
    }


def _eval_cpu_video(args: tuple[str, list[int] | None, list[str], bool]) -> dict:
    ds, gt, cpu_names, use_cache = args
    frames, decode_ms = load_keyframes(ds, use_cache=use_cache)
    preds = {}
    for name in cpu_names:
        fn = CPU_DETECTORS[name]
        t0 = time.perf_counter()
        box, detail, score = fn(frames)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        preds[name] = _score_pred(box, detail, score, dt_ms, gt)
    return {
        "dataset": ds,
        "source": ds.split("/")[0],
        "gt": gt,
        "frames": len(frames),
        "shape": [int(frames.shape[1]), int(frames.shape[2])],
        "decode_ms": round(decode_ms, 1),
        "preds": preds,
    }


def summarise(records: list[dict], detector: str) -> dict:
    """Computes per-source and overall metrics for one detector."""
    by_src: dict[str, list[dict]] = {}
    for r in records:
        by_src.setdefault(r["source"], []).append(r)

    def _agg(rows: list[dict]) -> dict:
        pos = [r for r in rows if r["gt"] is not None]
        neg = [r for r in rows if r["gt"] is None]
        tp90 = tp95 = missed = low_iou = tn = fp = 0
        ious: list[float] = []
        errs: list[int] = []
        times: list[float] = []
        failures: list[dict] = []
        for r in rows:
            p = r["preds"][detector]
            times.append(p["ms"])
            if r["gt"] is not None:
                if p["box"] is None:
                    missed += 1
                    failures.append(
                        {"dataset": r["dataset"], "kind": "missed", "detail": p["detail"], "score": p["score"]}
                    )
                else:
                    ious.append(p["iou"])
                    if p.get("edge_err") is not None:
                        errs.append(p["edge_err"])
                    if p["iou"] >= IOU_THRESHOLD:
                        tp90 += 1
                    else:
                        low_iou += 1
                        failures.append(
                            {
                                "dataset": r["dataset"],
                                "kind": "low_iou",
                                "iou": p["iou"],
                                "edge_err": p.get("edge_err"),
                                "pred": p["box"],
                                "gt": r["gt"],
                                "detail": p["detail"],
                            }
                        )
                    if p["iou"] >= IOU_STRICT:
                        tp95 += 1
            else:
                if p["box"] is None:
                    tn += 1
                else:
                    fp += 1
                    failures.append(
                        {
                            "dataset": r["dataset"],
                            "kind": "fp",
                            "pred": p["box"],
                            "score": p["score"],
                            "detail": p["detail"],
                        }
                    )
        return {
            "pos": len(pos),
            "neg": len(neg),
            "tp90": tp90,
            "tp95": tp95,
            "missed": missed,
            "low_iou": low_iou,
            "tn": tn,
            "fp": fp,
            "median_iou": round(float(np.median(ious)), 4) if ious else None,
            "min_iou": round(float(np.min(ious)), 4) if ious else None,
            "median_edge_err": round(float(np.median(errs)), 1) if errs else None,
            "p90_edge_err": round(float(np.percentile(errs, 90)), 1) if errs else None,
            "mean_ms": round(float(np.mean(times)), 1) if times else 0.0,
            "failures": failures,
        }

    return {
        "overall": _agg(records),
        "by_source": {src: _agg(rows) for src, rows in sorted(by_src.items())},
    }


def print_summary(summary: dict, detector: str) -> None:
    print(f"\n=== Detector: {detector} ===")
    print(
        f"{'Source':16s} | {'TP@90':7s} | {'TP@95':7s} | {'TN/Neg':6s} | "
        f"{'MedIoU':6s} | {'MinIoU':6s} | {'MedErr':6s} | {'P90Err':6s} | {'ms/vid':7s}"
    )
    print("-" * 92)
    for src, s in summary["by_source"].items():
        med = f"{s['median_iou']:.3f}" if s["median_iou"] is not None else "  -  "
        mn = f"{s['min_iou']:.3f}" if s["min_iou"] is not None else "  -  "
        me = f"{s['median_edge_err']:4.1f}px" if s["median_edge_err"] is not None else "  -   "
        pe = f"{s['p90_edge_err']:4.1f}px" if s["p90_edge_err"] is not None else "  -   "
        print(
            f"{src:16s} | {s['tp90']:3d}/{s['pos']:<3d} | {s['tp95']:3d}/{s['pos']:<3d} | "
            f"{s['tn']:2d}/{s['neg']:<3d} | {med:6s} | {mn:6s} | {me:6s} | {pe:6s} | {s['mean_ms']:7.1f}"
        )
    o = summary["overall"]
    med = f"{o['median_iou']:.3f}" if o["median_iou"] is not None else "  -  "
    mn = f"{o['min_iou']:.3f}" if o["min_iou"] is not None else "  -  "
    me = f"{o['median_edge_err']:4.1f}px" if o["median_edge_err"] is not None else "  -   "
    pe = f"{o['p90_edge_err']:4.1f}px" if o["p90_edge_err"] is not None else "  -   "
    print("-" * 92)
    print(
        f"{'OVERALL':16s} | {o['tp90']:3d}/{o['pos']:<3d} | {o['tp95']:3d}/{o['pos']:<3d} | "
        f"{o['tn']:2d}/{o['neg']:<3d} | {med:6s} | {mn:6s} | {me:6s} | {pe:6s} | {o['mean_ms']:7.1f}"
    )
    if o["failures"]:
        print(f"  Failures ({len(o['failures'])} total: {o['missed']} missed, {o['low_iou']} low_iou, {o['fp']} fp):")
        for f in o["failures"][:10]:
            print(f"    {f['kind']:7s} {f['dataset']}: {f}")


def main(
    detectors: list[str],
    sources: list[str] | None,
    max_pos: int,
    max_neg: int,
    jobs: int,
    use_cache: bool,
    out_path: Path,
) -> None:
    grouped = discover_videos(sources)
    sample = select_sample(grouped, max_pos, max_neg)
    if not sample:
        raise SystemExit("No videos matched.")
    n_pos = sum(gt is not None for _, gt in sample)
    n_neg = len(sample) - n_pos
    print(
        f"Benchmarking {detectors} on {len(sample)} videos ({n_pos} pos, {n_neg} neg) "
        f"with {jobs} worker(s), cache={'on' if use_cache else 'off'}..."
    )

    cpu_names = [d for d in detectors if d in CPU_DETECTORS]
    gpu_names = [d for d in detectors if d in GPU_DETECTORS]

    t0 = time.perf_counter()
    # Decode/cache keyframes & run CPU detectors in parallel
    work = [(ds, gt, cpu_names, use_cache) for ds, gt in sample]
    if jobs <= 1:
        records = [_eval_cpu_video(w) for w in work]
    else:
        with ProcessPoolExecutor(max_workers=jobs, initializer=_lower_priority) as ex:
            records = list(ex.map(_eval_cpu_video, work))

    # Run GPU detectors sequentially in main process (single CUDA context)
    for name in gpu_names:
        fn = GPU_DETECTORS[name]()
        for r in records:
            frames, _ = load_keyframes(r["dataset"], use_cache=use_cache)
            t1 = time.perf_counter()
            box, detail, score = fn(frames)
            dt_ms = (time.perf_counter() - t1) * 1000.0
            r["preds"][name] = _score_pred(box, detail, score, dt_ms, r["gt"])

    wall_s = time.perf_counter() - t0
    avg_decode = float(np.mean([r["decode_ms"] for r in records]))
    print(f"Finished {len(records)} videos in {wall_s:.1f}s wall (avg frame load: {avg_decode:.0f} ms/vid)")

    summaries = {name: summarise(records, name) for name in detectors}
    for name in detectors:
        print_summary(summaries[name], name)

    out_path.write_text(
        json.dumps(
            {
                "detectors": detectors,
                "videos": len(records),
                "wall_s": round(wall_s, 2),
                "avg_decode_ms": round(avg_decode, 1),
                "summaries": summaries,
                "records": records,
            },
            indent=2,
        )
    )
    print(f"\nSaved detailed results to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--detector",
        "-m",
        action="append",
        choices=ALL_DETECTORS,
        help="detector(s) to evaluate (default: all registered)",
    )
    parser.add_argument("--source", "-s", action="append", help="filter to specific source(s), e.g. chessflow")
    parser.add_argument("--max-pos", type=int, default=10, help="max positive videos per source (0 = all)")
    parser.add_argument("--max-neg", type=int, default=5, help="max negative videos per source (0 = all)")
    parser.add_argument(
        "--all", action="store_true", help="evaluate every video on disk (sets --max-pos 0 --max-neg 0)"
    )
    parser.add_argument("--jobs", "-j", type=int, default=DEFAULT_JOBS, help="worker processes (default: low-impact)")
    parser.add_argument("--no-cache", action="store_true", help="bypass JPEG keyframe cache and decode raw via ffmpeg")
    parser.add_argument("--out", type=Path, default=HERE / "results.json")
    args = parser.parse_args()
    detectors = args.detector or list(ALL_DETECTORS)
    max_pos = 0 if args.all else args.max_pos
    max_neg = 0 if args.all else args.max_neg
    main(detectors, args.source, max_pos, max_neg, args.jobs, not args.no_cache, args.out)

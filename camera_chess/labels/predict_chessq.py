"""Predict a board for every pieces image with ChessQ Lite, to orient and audit the converted labels.

uv run python -m camera_chess.labels.predict_chessq --checkpoint checkpoints/lite/cq-vit-s-644-v4-seed2-safetensors-fp16-r2.safetensors

A second opinion for make_chessqueries_dataset.py, from a model fine-tuned on ChessCam, to a file of its own (the
script only predicts images missing from --out, so reusing an old file keeps the old model's predictions). It is only
consulted on frames the dataset drops, so --only-dropped skips the frames already in it:
uv run python -m camera_chess.labels.predict_chessq --checkpoint models/chessq-ft-v11-dinov3-320-fp32.safetensors \
    --out data/labels/chessq_ft_v11_predictions.json --only-dropped
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from loguru import logger
from tqdm import tqdm

from camera_chess.chessqueries.models.checkpoint import read_safetensors_metadata
from camera_chess.chessqueries.models.predictor import PAPER_RESOLUTION, Predictor
from camera_chess.config import get_config

# Kept in step with frames.py, which needs OpenCV rather than torch
SYMBOLS = "bknpqrBKNPQR"
EXCLUDED_PREFIXES = ("chessred2k",)


def placement_to_labels(placement: str) -> list[int]:
    """64 class indices (-1 for empty) in FEN order, a8..h1"""
    labels = []
    for ch in placement.replace("/", ""):
        labels.extend([-1] * int(ch) if ch.isdigit() else [SYMBOLS.index(ch)])
    return labels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=get_config().labels_root)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=get_config().labels_root / "chessq_predictions.json")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--only-dropped",
        action="store_true",
        help="skip images the ChessCam dataset keeps without a second opinion, as only dropped ones need one",
    )
    args = parser.parse_args()

    # A safetensors checkpoint says what resolution it was trained at (e.g. 320 for the ChessCam fine-tunes)
    resolution = (
        int(read_safetensors_metadata(args.checkpoint)["resolution"])
        if args.checkpoint.suffix == ".safetensors"
        else PAPER_RESOLUTION
    )
    logger.info(f"predicting at {resolution}px")
    predictor = Predictor.from_checkpoint(args.checkpoint, resolution=resolution, device="cuda")
    auto_path = args.root / "xcorners_auto.json"
    auto = set(json.loads(auto_path.read_text())) if auto_path.exists() else set()
    predictions = json.loads(args.out.read_text()) if args.out.exists() else {}
    in_dataset = set()
    if args.only_dropped:
        # Frames the dataset keeps on --predictions alone; those an earlier second opinion kept need one again
        root = get_config().chesscam_root
        groups = json.loads((root / "groups.json").read_text())
        in_dataset = {
            Path(a["image"]).stem
            for a in json.loads((root / "annotations.json").read_text())
            if "second_opinion_agreement" not in a and "second_opinion_rotation" not in groups.get(a["group"], {})
        }
    # Every image the converter can place a grid on, by hand-labelled or model-found corners
    paths = [
        p
        for split in ("train", "val")
        for p in sorted((args.root / "pieces" / split / "images").glob("*.jpg"))
        if not p.name.startswith(EXCLUDED_PREFIXES)
        and p.stem not in predictions
        and p.stem not in in_dataset
        and ((args.root / "xcorners" / split / "labels" / f"{p.stem}.txt").exists() or f"{split}/{p.stem}" in auto)
    ]

    logger.info(f"{len(paths)} images to predict")
    for start in tqdm(range(0, len(paths), args.batch_size), unit="batch"):
        batch = paths[start : start + args.batch_size]
        for path, pred in zip(batch, predictor.predict(batch, batch_size=args.batch_size)):
            predictions[path.stem] = placement_to_labels(pred.board.placement)
    args.out.write_text(json.dumps(predictions))
    logger.info(f"{len(predictions)} predictions in {args.out}")


if __name__ == "__main__":
    main()

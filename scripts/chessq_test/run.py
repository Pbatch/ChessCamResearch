"""Scores models on ChessQ Test (joelseytre/chessq-test), on the whole photos and on the photos cropped to their boards,
as the chessq-chesscam model card reports it. Writes results.json beside this file, with each photo's wrong squares.

Each photo is cropped to its box in rois.json, [x, y, width, height] in the photo's pixels, clamped to the photo. The
boxes were drawn by hand around each board with labeller/server.py, as someone would set the board region in ChessCam:

    uv run python -m scripts.chessq_test.labeller.server <chessq-test>/data/test scripts/chessq_test/rois.json

Each model runs in FP32 on CUDA (TF32 off), batch 1, through camera_chess's Predictor at its input size. An exact
board is all 64 squares right.

Needs the checkpoints in MODELS (ChessQ Lite V5's and V6's from scripts/tracking_benchmark/export_lite_v5.py).

Usage: uv run python -m scripts.chessq_test.run
"""

import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from PIL import Image

from camera_chess.chessqueries.models.predictor import Predictor

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
DATASET = "joelseytre/chessq-test"
# The dataset's commit the card's results were made from
REVISION = "e1f55828c9ac1b045efac767f79df6a54bf3f3e4"
# The card's name for each model, its checkpoint and its input size
MODELS = {
    "ChessQ ChessCam MobileNetV4 v1": ("models/chessq-mnv4-conv-m-320-kd-v5-fp32.safetensors", 320),
    "ChessQ ChessCam DINOv3 v5": ("dist/chessq-chesscam-dinov3-320-v5-fp32.safetensors", 320),
    "ChessQ Lite V5": ("models/chessq-lite-v5-644-fp32.safetensors", 644),
    "ChessQ Lite V6": ("models/chessq-lite-v6-644-fp32.safetensors", 644),
}


def placement(fen: str) -> str:
    """The FEN's 64 squares as characters, a8..h1, with '.' for empty"""
    return "".join("." * int(c) if c.isdigit() else c for c in fen.split()[0].replace("/", ""))


def crop_all(photos: Path, rows: list[dict], rois: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for row in rows:
        image = Image.open(photos / row["file_name"]).convert("RGB")
        x, y, w, h = rois[row["id"]]["roi"]
        box = (max(0, x), max(0, y), min(image.width, x + w), min(image.height, y + h))
        image.crop(box).save(out / row["file_name"])


def score(predictor: Predictor, folder: Path, rows: list[dict]) -> dict:
    wrong = {}
    for row in rows:
        predicted = placement(predictor.predict([folder / row["file_name"]])[0].board.placement)
        wrong[row["id"]] = sum(a != b for a, b in zip(predicted, placement(row["fen"])))
    return {
        "exact_boards": sum(w == 0 for w in wrong.values()),
        "square_accuracy": 100 * (1 - sum(wrong.values()) / (64 * len(rows))),
        "wrong_squares": wrong,
    }


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    root = Path(snapshot_download(DATASET, repo_type="dataset", revision=REVISION, allow_patterns=["data/test/*"]))
    photos = root / "data" / "test"
    rows = [json.loads(line) for line in (photos / "metadata.jsonl").read_text().splitlines() if line.strip()]
    rois = json.loads((HERE / "rois.json").read_text())
    if missing := [r["id"] for r in rows if "roi" not in rois.get(r["id"], {})]:
        raise SystemExit(f"No box for {missing} in rois.json")
    crops = HERE / "crops"
    crop_all(photos, rows, rois, crops)
    results = {"dataset": DATASET, "revision": REVISION, "models": {}}
    for name, (checkpoint, resolution) in MODELS.items():
        predictor = Predictor.from_checkpoint(REPO_ROOT / checkpoint, resolution=resolution, device="cuda")
        predictor.model.float()
        whole, cropped = score(predictor, photos, rows), score(predictor, crops, rows)
        results["models"][name] = {
            "checkpoint": checkpoint,
            "resolution": resolution,
            "whole": whole,
            "cropped": cropped,
        }
        print(
            f"{name}: whole photo {whole['exact_boards']}/50 ({whole['square_accuracy']:.2f}%), "
            f"cropped {cropped['exact_boards']}/50 ({cropped['square_accuracy']:.2f}%)"
        )
    (HERE / "results.json").write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()

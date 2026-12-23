# ChessCam Research

## Setup

Dependencies are managed with [uv](https://docs.astral.sh/uv/), on Python 3.13 (Linux only).

```bash
uv sync
uv run python -m camera_chess.videos.overlay_moves -d yunker/Br8Y3kCJRCs
uv run ruff check .
uv run ty check
uv run pytest
uv run pytest -m "not slow and not data"  # fast local unit tests
uv run --project export pytest export/tests  # the LiteRT exporter, in its own environment
uv run pre-commit install  # once: ruff, ty and uv lock --check on each commit
```

CUDA and cuDNN come as pip packages, so only an NVIDIA driver is needed for the GPU.

Dependencies that only some tools need are in groups, so `uv sync` leaves them out; add `--group <name>` (or
`--all-groups`) for:
* `onnx` - ONNX and ONNX Runtime, for `scripts/export_onnx.py`, `scripts/export_tensorrt.py` and finding boards in videos (`camera_chess/videos/find_boards.py`)
* `synthetic` - Blender as a module (`bpy`), for `camera_chess/synthetic/`
* `tensorrt` - TensorRT, for `camera_chess/videos/chesscam_model.py`
* `yolo` - Ultralytics, for training the 2D overlay and 3D board detector (`scripts/overlay_benchmark/train_yolo.py`)

A plain `uv sync` removes groups that aren't asked for, so keep passing them.

Copy `.env.example` to `.env` to put data, checkpoints or outputs on another disk. Datasets live under the
gitignored `data/`; tests that need one skip when it isn't there.

## Layout
* `camera_chess/chessqueries/` - ChessQueries: datasets (including the shared `VideoCropDataset` in `data/video_crops.py`), model, metrics and Lightning training
* `camera_chess/labels/` - building and reviewing the ChessCam and SLCC labels
* `camera_chess/synthetic/` - synthetic boards rendered with Blender (`bpy`), see its README
* `camera_chess/videos/` - recorded games: shared YouTube source registry (`sources.py`), downloading (`harvest.py`), drawing board regions (`roi_labeller`), reading true moves from the 2D overlay (`overlay_moves`), running the app's model (`chesscam_model`), cutting training crops (`make_training_data`), and building Hugging Face datasets (`make_hf_dataset`); `config.py` reads `data/video_config.yaml`
* `scripts/` - downloading and packing datasets, unified image evaluation (`eval_image_benchmark.py`), HF card rendering (`render_hf_card.py`), ONNX/TensorRT export, native Android latency (`android/`), position-head training (`position/`), overlay & tracking benchmarks (`overlay_benchmark/`, `tracking_benchmark/`), and Modal training (`train_chessqueries_modal.py`)
* `benchmarks/` - model registry (`models.json`) and canonical image/video evaluation JSONs
* `hf/` - Hugging Face model and dataset cards (`chesscam-mobilenetv4/`, `yunker-chess/`, etc.)
* `export/` - the LiteRT exporter (`export_litert.py`), a separate uv project with its own pinned converter stack: `uv run --project export python export/export_litert.py CKPT OUT [--int8 CALIBRATION]`
* `docs/` - architecture and export studies (e.g. `litert_ab_study.md`, `QUANTIZATION.md`)

## Licenses
This repo is under `LICENSE` (PolyForm Noncommercial 1.0.0), the license the ChessQueries code came with
(`LICENSE.chessqueries`). The ChessQueries data is under `DATA_LICENSE.chessqueries` (CC BY-NC 4.0). ChessQ Lite
is PolyForm Noncommercial, so keep it out of anything shipped.

## Links
* Chesscog - https://github.com/georg-wolflein/chesscog
* Play online - https://github.com/karayaman/Play-online-chess-with-real-chess-board
* ChessboardDetect - https://github.com/Elucidation/ChessboardDetect
* LiveChess2FEN - https://github.com/davidmallasen/LiveChess2FEN

## Papers
* Chesscog - https://github.com/georg-wolflein/chesscog-report/raw/master/report.pdf
* Chamfer matching - https://static1.squarespace.com/static/5fb9c8b175e654100b273fd3/t/5fd4b60d0f11661d4c015070/1607775761754/2018_ChessPieceRecognition_WACV.pdf

## Useful

Tar scripts for Google Drive
```bash
tar -zcvf models.tar.gz models
tar --exclude='*.webm' --exclude='*.tar.gz' --exclude='*.MOV' --exclude='*.mov' --exclude='*.mp4' --exclude='*.avi' --exclude='*.npy' --exclude='data/chesscog' --exclude='data/chessred2k' --exclude='data/chessvision' -zcvf data.tar.gz data
```

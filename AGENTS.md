# ChessCamResearch Agent Guidelines

## Training Datasets & Splits
- **Always include all datasets in Stage 1 training:** Never train on a subset of datasets (`ALL_TRAIN_DATASETS` in `camera_chess/chessqueries/train/training_job.py` dynamically matches `scripts/pack_datasets.py` + `VIDEO_SOURCES`).
- **Splits define train/val/test boundaries:** Separation between training, validation, and held-out test data is governed strictly by each dataset's `Split.TRAIN` / `Split.VAL` / `Split.TEST` assignment — never by excluding datasets from training, and never by training on `*_test` splits in Stage 1 or Stage 2 (`FIXED_TRAIN_KEYS` in `scripts/position/train.py`).

## PyTorch Lightning / Modal Training
- **Do not use `AdamW(fused=True)` in `LitChessQueriesModel`:** PyTorch Lightning's AMP plugin rejects fused optimizers whenever `gradient_clip_val` is set (even under `bf16-mixed`).

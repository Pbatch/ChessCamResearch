"""Unit tests for find_overlay geometry, synthetic make_fens, and W&B training_logging."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import chess
import numpy as np
import pytest

from camera_chess.chessqueries.train import training_logging
from camera_chess.synthetic import make_fens
from camera_chess.videos.find_overlay import _letterbox_batch, iou


def test_find_overlay_iou_and_letterbox_batch() -> None:
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == pytest.approx(1.0)
    assert iou([0, 0, 10, 10], [20, 20, 10, 10]) == pytest.approx(0.0)
    assert iou([0, 0, 10, 10], [5, 0, 10, 10]) == pytest.approx(50.0 / 150.0)
    assert iou([0, 0, 0, 0], [0, 0, 0, 0]) == 0.0

    frames = np.full((2, 180, 320, 3), 255, dtype=np.uint8)
    tensor, scale, left, top = _letterbox_batch(frames, imgsz=160)
    assert tensor.dtype == np.float32
    assert tensor.shape[0] == 2 and tensor.shape[1] == 3
    assert tensor.shape[2] % 32 == 0 and tensor.shape[3] % 32 == 0
    assert scale == pytest.approx(0.5)
    assert left == 0
    assert top > 0
    assert 0.0 <= float(tensor.min()) and float(tensor.max()) <= 1.0


def test_make_fens_samples_deduplicates_and_skips_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pgn_path = tmp_path / "games.pgn"
    # Includes a repetition back to starting position (1. Nf3 Nf6 2. Ng1 Ng8)
    pgn_path.write_text(
        '[Event "Test"]\n\n1. Nf3 Nf6 2. Ng1 Ng8 3. e4 e5 4. Nf3 Nc6 5. Bb5 a6 *\n\n'
        '[Event "Dup"]\n\n1. e4 e5 2. Nf3 Nc6 *\n'
    )
    out_path = tmp_path / "fens.txt"
    monkeypatch.setattr(
        sys,
        "argv",
        ["make_fens.py", str(pgn_path), "--out", str(out_path), "--rate", "1.0", "--seed", "0"],
    )
    make_fens.main()

    lines = out_path.read_text().splitlines()
    assert len(lines) > 0
    board_fens = [line.split()[0] for line in lines]
    assert chess.STARTING_BOARD_FEN not in board_fens
    keys = [" ".join(line.split()[:2]) for line in lines]
    assert len(keys) == len(set(keys))


def test_training_logging_persists_run_id_and_guards_mismatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_cls = MagicMock()
    monkeypatch.setattr(training_logging, "WandbLogger", fake_cls)
    monkeypatch.setattr(training_logging, "generate_id", lambda: "abc12345")

    training_logging.create_wandb_logger(tmp_path, run_name="r1", project="proj", entity="ent")
    identity = json.loads((tmp_path / "wandb-run.json").read_text())
    assert identity == {"id": "abc12345", "project": "proj", "entity": "ent"}
    assert fake_cls.call_args.kwargs["id"] == "abc12345"

    # Second call with same project/entity reuses the persisted ID
    monkeypatch.setattr(training_logging, "generate_id", lambda: "different")
    training_logging.create_wandb_logger(tmp_path, run_name="r1", project="proj", entity="ent")
    assert fake_cls.call_args.kwargs["id"] == "abc12345"

    # Changing project or entity on resume raises ValueError
    with pytest.raises(ValueError, match="original W&B project and entity"):
        training_logging.create_wandb_logger(tmp_path, run_name="r1", project="other", entity="ent")

"""Unit tests for VideoCropDataset, ChessCog, and ChessReD dataset loaders."""

from __future__ import annotations

import json
from pathlib import Path

import chess
import pytest

from camera_chess.chessqueries.core import Board, Piece, Split, Square
from camera_chess.chessqueries.data.chesscog import ChessCog
from camera_chess.chessqueries.data.chessred import ChessReD
from camera_chess.chessqueries.data.video_crops import (
    AnnaCramling,
    CharlotteChess,
    ChessBaseIndia,
    ChessFlow,
    MaDDChessClub,
    Yunker,
)
from camera_chess.videos.sources import VIDEO_SOURCES

START_FEN = chess.STARTING_BOARD_FEN
START_BOARD = Board.from_fen(START_FEN)


def _write_dummy_file(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"img")


def test_video_crop_dataset_missing_annotations_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="annotations.json"):
        Yunker(root=tmp_path)


def test_video_crop_dataset_requires_val_or_test_when_configured(tmp_path: Path) -> None:
    require_splits_cls = next(
        cls
        for cls in (Yunker, ChessFlow, AnnaCramling, CharlotteChess, ChessBaseIndia, MaDDChessClub)
        if VIDEO_SOURCES[cls.name.value].require_splits
    )
    ann = [
        {
            "image": "images/a.jpg",
            "fen": START_FEN,
            "split": "train",
            "group": "vid1",
            "box": [0, 0, 100, 100],
        }
    ]
    (tmp_path / "annotations.json").write_text(json.dumps(ann))
    with pytest.raises(ValueError, match="no val or test crops"):
        require_splits_cls(root=tmp_path)


def test_video_crop_dataset_loads_splits_and_metadata(tmp_path: Path) -> None:
    ann = [
        {
            "image": "images/train_0.jpg",
            "fen": START_FEN,
            "split": "train",
            "group": "vid_a",
            "box": [1, 2, 3, 4],
            "model_agreement": 0.98,
        },
        {
            "image": "images/val_0.jpg",
            "fen": "8/8/8/8/8/8/8/8",
            "split": "val",
            "group": "vid_b",
            "box": [5, 6, 7, 8],
        },
        {
            "image": "images/test_0.jpg",
            "fen": "4k3/8/8/8/8/8/8/4K3",
            "split": "test",
            "group": "vid_c",
            "box": [0, 0, 10, 10],
        },
    ]
    (tmp_path / "annotations.json").write_text(json.dumps(ann))
    for a in ann:
        _write_dummy_file(tmp_path / str(a["image"]))

    ds = AnnaCramling(root=tmp_path)
    assert ds.expected_samples == {Split.TRAIN: 1, Split.VAL: 1, Split.TEST: 1}

    train_samples = ds.torch_dataset(Split.TRAIN).samples
    assert len(train_samples) == 1
    assert train_samples[0].sample_id == "train_0"
    assert train_samples[0].board == START_BOARD
    assert train_samples[0].meta == {"group": "vid_a", "box": [1, 2, 3, 4], "model_agreement": 0.98}

    test_samples = ds.torch_dataset(Split.TEST).samples
    assert len(test_samples) == 1
    assert test_samples[0].board.placement == "4k3/8/8/8/8/8/8/4K3"


def test_chesscog_prefers_jpg_and_falls_back_to_png(tmp_path: Path) -> None:
    split_dir = tmp_path / "render" / "val"
    split_dir.mkdir(parents=True)

    # Sample 0 has both .jpg and .png -> prefers .jpg
    (split_dir / "0000.json").write_text(json.dumps({"fen": START_FEN}))
    _write_dummy_file(split_dir / "0000.jpg")
    _write_dummy_file(split_dir / "0000.png")

    # Sample 1 has only .png -> falls back to .png
    (split_dir / "0001.json").write_text(json.dumps({"fen": "4k3/8/8/8/8/8/8/4K3"}))
    _write_dummy_file(split_dir / "0001.png")

    samples = ChessCog(root=tmp_path).torch_dataset(Split.VAL, allow_partial=True).samples
    assert [s.image_path.name for s in samples] == ["0000.jpg", "0001.png"]
    assert samples[0].board == START_BOARD
    assert samples[1].board.placement == "4k3/8/8/8/8/8/8/4K3"


def test_chessred_missing_annotations_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="annotations.json"):
        ChessReD(root=tmp_path)._load_samples(Split.TEST)


def test_chessred_parses_piece_annotations_per_split(tmp_path: Path) -> None:
    _write_dummy_file(tmp_path / "images" / "img1.jpg")
    _write_dummy_file(tmp_path / "images" / "img2.jpg")
    ann = {
        "categories": [
            {"id": 0, "name": "empty"},
            {"id": 1, "name": "white-king"},
            {"id": 2, "name": "black-king"},
        ],
        "images": [
            {"id": 10, "path": "images/img1.jpg"},
            {"id": 20, "path": "images/img2.jpg"},
        ],
        "splits": {
            "train": {"image_ids": [10]},
            "val": {"image_ids": []},
            "test": {"image_ids": [20]},
        },
        "annotations": {
            "pieces": [
                {"image_id": 10, "category_id": 1, "chessboard_position": "e1"},
                {"image_id": 10, "category_id": 2, "chessboard_position": "e8"},
                {"image_id": 10, "category_id": 0, "chessboard_position": "a1"},
                {"image_id": 20, "category_id": 1, "chessboard_position": "d1"},
            ]
        },
    }
    (tmp_path / "annotations.json").write_text(json.dumps(ann))

    ds = ChessReD(root=tmp_path)
    train_samples = ds.torch_dataset(Split.TRAIN, allow_partial=True).samples
    assert len(train_samples) == 1
    assert train_samples[0].sample_id == "10"
    assert train_samples[0].board.piece_at(Square.from_name("e1")) is Piece.WHITE_KING
    assert train_samples[0].board.piece_at(Square.from_name("e8")) is Piece.BLACK_KING
    assert train_samples[0].board.piece_at(Square.from_name("a1")) is Piece.EMPTY

    test_samples = ds.torch_dataset(Split.TEST, allow_partial=True).samples
    assert len(test_samples) == 1
    assert test_samples[0].board.piece_at(Square.from_name("d1")) is Piece.WHITE_KING

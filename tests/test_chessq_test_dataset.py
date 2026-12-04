"""Tests for the ChessQ Test dataset loaders (cropped and whole-photo)."""

import json

from PIL import Image

from camera_chess.chessqueries.core import Split
from camera_chess.chessqueries.data import ChessQTest, ChessQTestWhole, DatasetName
from camera_chess.chessqueries.data.base import DATASET_REGISTRY

FEN = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR"


def _make_fake_chessq_test(tmp_path):
    photos = tmp_path / "photos"
    photos.mkdir()
    Image.new("RGB", (100, 80), color=(200, 100, 50)).save(photos / "001.jpg")
    (photos / "metadata.jsonl").write_text(json.dumps({"id": "001", "file_name": "001.jpg", "fen": FEN}) + "\n")
    rois = tmp_path / "rois.json"
    rois.write_text(json.dumps({"001": {"roi": [10, 20, 40, 30]}}))
    return photos, rois


def test_registered():
    assert DATASET_REGISTRY[DatasetName.CHESSQ_TEST] is ChessQTest
    assert DATASET_REGISTRY[DatasetName.CHESSQ_TEST_WHOLE] is ChessQTestWhole


def test_cropped_and_whole_loaders(tmp_path):
    photos, rois = _make_fake_chessq_test(tmp_path)
    crops = tmp_path / "crops"

    ds_crop = ChessQTest(root=photos, rois_path=rois, crops_dir=crops)
    ds_crop.expected_samples = {Split.TEST: 1}
    samples_crop = ds_crop.torch_dataset(Split.TEST).samples
    assert len(samples_crop) == 1
    assert samples_crop[0].sample_id == "001"
    assert samples_crop[0].board.placement == FEN
    with Image.open(samples_crop[0].image_path) as im:
        assert im.size == (40, 30)

    ds_whole = ChessQTestWhole(root=photos, rois_path=rois, crops_dir=crops)
    ds_whole.expected_samples = {Split.TEST: 1}
    samples_whole = ds_whole.torch_dataset(Split.TEST).samples
    assert len(samples_whole) == 1
    with Image.open(samples_whole[0].image_path) as im:
        assert im.size == (100, 80)

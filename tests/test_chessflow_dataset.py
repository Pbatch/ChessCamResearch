"""ChessFlow crop loader (no pixels): Yunker's, with the Hugging Face dataset's splits."""

import json

import pytest

from camera_chess.chessqueries.core import Split
from camera_chess.chessqueries.data import ChessFlow, DatasetName, VideoCropDataset, get_dataset
from camera_chess.chessqueries.data.base import DATASET_REGISTRY
from camera_chess.config import get_config
from camera_chess.videos import make_hf_dataset
from camera_chess.videos.sources import VIDEO_SOURCES

FEN = "3b4/3B2k1/5pb1/p1pN3p/P1P1P2P/1P3K2/8/8"


def _crops(root, splits):
    (root / "images" / "train").mkdir(parents=True)
    annotations = []
    for i, split in enumerate(splits):
        image = f"images/train/chessflow_v{i}_001000.jpg"
        (root / image).write_bytes(b"crop")
        annotations.append(
            {"image": image, "fen": FEN, "split": split, "group": f"chessflow/v{i}", "box": [10, 20, 300, 200]}
        )
    (root / "annotations.json").write_text(json.dumps(annotations))
    return annotations


def test_registered():
    assert DATASET_REGISTRY[DatasetName.CHESSFLOW] is ChessFlow


def test_loads_each_frozen_split_whatever_the_crops_say(tmp_path, video_splits):
    _crops(tmp_path, ["train"] * 4)
    video_splits({"chessflow": {"v0": "train", "v1": "train", "v2": "val", "v3": "test"}})
    ds = ChessFlow(tmp_path)
    assert ds.splits == (Split.TRAIN, Split.VAL, Split.TEST)
    sizes = {split: len(ds.torch_dataset(split).samples) for split in ds.splits}
    assert sizes == {Split.TRAIN: 2, Split.VAL: 1, Split.TEST: 1}


def test_refuses_crops_of_a_video_with_no_frozen_split(tmp_path, video_splits):
    _crops(tmp_path, ["train", "train"])
    video_splits({"chessflow": {"v0": "train"}})
    with pytest.raises(ValueError, match="chessflow/v1 has no split"):
        ChessFlow(tmp_path)


def test_the_dataset_splits_are_written_to_the_crops_by_video(tmp_path, monkeypatch):
    monkeypatch.setattr(make_hf_dataset, "SOURCE", make_hf_dataset.SOURCES["chessflow"])
    annotations = _crops(tmp_path, ["train", "train", "train"])
    splits = {"train": [{"video_id": "v0"}], "validation": [{"video_id": "v1"}], "test": [{"video_id": "v2"}]}
    make_hf_dataset.write_crop_splits(tmp_path, annotations, splits)
    written = json.loads((tmp_path / "annotations.json").read_text())
    assert [a["split"] for a in written] == ["train", "val", "test"]


@pytest.mark.parametrize("source_name", list(VIDEO_SOURCES))
def test_all_youtube_sources_share_video_crop_base(source_name):
    ds_name = DatasetName(source_name)
    # Trigger lazy registration without needing local crops on disk
    try:
        get_dataset(ds_name)
    except FileNotFoundError:
        pass
    cls = DATASET_REGISTRY[ds_name]
    assert issubclass(cls, VideoCropDataset)
    assert cls.default_root() == get_config().DATA_ROOT / f"{source_name}_crops"

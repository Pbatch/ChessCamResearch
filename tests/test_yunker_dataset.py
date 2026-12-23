"""Yunker crop loader (no pixels), and joint training with a source that has no VAL split."""

import contextlib
import json
from types import SimpleNamespace

import pytest

from camera_chess.chessqueries.core import Split
from camera_chess.chessqueries.data import DatasetName, Yunker
from camera_chess.chessqueries.data.base import DATASET_REGISTRY
from camera_chess.chessqueries.train import lit

FEN = "3b4/3B2k1/5pb1/p1pN3p/P1P1P2P/1P3K2/8/8"


def _crops(root, names: list[str]) -> None:
    (root / "images" / "train").mkdir(parents=True)
    annotations = []
    for name in names:
        image = f"images/train/{name}.jpg"
        (root / image).write_bytes(b"crop")
        annotations.append(
            {"image": image, "fen": FEN, "split": "train", "group": "yunker/abc", "box": [10, 20, 300, 200]}
        )
    (root / "annotations.json").write_text(json.dumps(annotations))


def test_registered():
    assert DATASET_REGISTRY[DatasetName.YUNKER] is Yunker


def test_loads_train_crops_with_their_board_box(tmp_path, video_splits):
    video_splits({"yunker": {"abc": "train"}})
    _crops(tmp_path, ["yunker_abc_001000", "yunker_abc_002000"])
    ds = Yunker(tmp_path)
    assert ds.splits == (Split.TRAIN, Split.VAL, Split.TEST)
    train = ds.torch_dataset(Split.TRAIN).samples
    assert [s.sample_id for s in train] == ["yunker_abc_001000", "yunker_abc_002000"]
    assert train[0].board.placement == FEN
    assert train[0].meta["box"] == [10, 20, 300, 200]


def _fake_source(splits):
    return SimpleNamespace(splits=splits, torch_dataset=lambda split, **_: [split])


def test_joint_training_skips_val_for_a_source_without_one(monkeypatch):
    sources = {DatasetName.CHESSCAM: (Split.TRAIN, Split.VAL), DatasetName.YUNKER: (Split.TRAIN,)}
    monkeypatch.setattr(lit, "get_dataset", lambda name: _fake_source(sources[name]))
    module = lit.JointDataModule(tuple(sources), resolution=448, batch_size=2, workers=0)
    module.setup()
    assert len(module.train_ds) == 2
    assert module.val_ds is not None and len(module.val_ds) == 1


def test_joint_training_never_loads_test_split(monkeypatch):
    loaded: list[tuple[DatasetName, Split]] = []

    def fake_source(name, splits):
        def loader(split, **_):
            loaded.append((name, split))
            return [split]

        return SimpleNamespace(splits=splits, torch_dataset=loader)

    sources = {
        DatasetName.CHESSCAM: (Split.TRAIN, Split.VAL, Split.TEST),
        DatasetName.YUNKER: (Split.TRAIN, Split.VAL, Split.TEST),
    }
    monkeypatch.setattr(lit, "get_dataset", lambda name: fake_source(name, sources[name]))
    module = lit.JointDataModule(tuple(sources), resolution=448, batch_size=2, workers=0)
    module.setup()
    assert len(module.train_ds) == 2
    assert module.val_ds is not None and len(module.val_ds) == 2
    assert all(split != Split.TEST for _, split in loaded)


def test_joint_training_needs_some_val_split(monkeypatch):
    monkeypatch.setattr(lit, "get_dataset", lambda name: _fake_source((Split.TRAIN,)))
    module = lit.JointDataModule((DatasetName.YUNKER,), resolution=448, batch_size=2, workers=0)
    with pytest.raises(ValueError, match="VAL"):
        module.setup()


def _import_training_and_one_loader() -> None:
    import importlib
    import sys

    for name in [m for m in sys.modules if m.split(".")[0] in {"camera_chess", "chess"}]:
        del sys.modules[name]
    importlib.import_module("camera_chess.chessqueries.train.training_job")
    data = importlib.import_module("camera_chess.chessqueries.data")
    registry = importlib.import_module("camera_chess.chessqueries.data.base").DATASET_REGISTRY
    assert data.DatasetName.YUNKER not in registry
    with contextlib.suppress(Exception):  # its files may be absent
        data.get_dataset(data.DatasetName.YUNKER)
    assert data.DatasetName.YUNKER in registry
    loaded = {"chess", "camera_chess.chessqueries.data.samryan"} & sys.modules.keys()
    assert not loaded, loaded


def test_training_imports_only_the_loaders_it_uses():
    """The registry loads a dataset's module on first use, so unused loaders (e.g. samryan, python-chess) stay unloaded"""
    import multiprocessing

    # A forked process has torch loaded already, which a new one would spend seconds on
    process = multiprocessing.get_context("fork").Process(target=_import_training_and_one_loader)
    process.start()
    process.join()
    assert process.exitcode == 0

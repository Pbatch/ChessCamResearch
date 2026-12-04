"""Checkpoints with enum hparams survive torch>=2.6 weights_only loading."""

import torch

from camera_chess.chessqueries.data.base import DatasetName
from camera_chess.chessqueries.data.transforms import Augment, Normalization
from camera_chess.chessqueries.models.chessqueries_model import HeadType
from camera_chess.chessqueries.train import lit  # noqa: F401  (import registers the globals)
from camera_chess.chessqueries.train.lit import Schedule

HPARAM_ENUMS = {Augment, DatasetName, HeadType, Normalization, Schedule}


def test_hparam_enums_are_weights_only_safe():
    safe = set(torch.serialization.get_safe_globals())
    assert HPARAM_ENUMS <= safe


def test_enum_hparams_round_trip_weights_only(tmp_path):
    path = tmp_path / "hparams.ckpt"
    torch.save({"lr_schedule": Schedule.COSINE, "head_type": HeadType.LINEAR}, path)
    loaded = torch.load(path, weights_only=True)
    assert loaded["lr_schedule"] is Schedule.COSINE
    assert loaded["head_type"] is HeadType.LINEAR

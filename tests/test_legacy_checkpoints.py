"""Checkpoints saved with training options that have since been removed still load."""

import pytest
import torch
from safetensors.torch import save_file

from camera_chess.chessqueries.models import checkpoint
from camera_chess.chessqueries.models.chessqueries_model import ChessQueriesModel, HeadType
from camera_chess.chessqueries.train.lit import LitChessQueriesModel, Schedule

CNN = "mobilenetv4_conv_small.e2400_r224_in1k"


def _lightning_checkpoint(tmp_path, **hparams):
    torch.manual_seed(0)
    model = ChessQueriesModel(CNN, pretrained=False, freeze_encoder=False, decoder_layers=1).eval()
    state = {f"model.{k}": v for k, v in model.state_dict().items()}
    state["class_weight"] = torch.ones(13)
    path = tmp_path / "old.ckpt"
    torch.save(
        {
            "state_dict": state,
            "hyper_parameters": {
                "encoder_name": CNN,
                "decoder_layers": 1,
                "decoder_ff_mult": 4,
                "fpn_fuse": False,
                "head_type": HeadType.QUERY,
                # Settings the training model no longer takes
                "freeze_encoder": False,
                "empty_weight": 1.0,
                "lr_schedule": Schedule.COSINE,
                "aux_weight": 0.0,
                "label_smoothing": 0.0,
                "drop_path_rate": 0.0,
                "student_resolution": 320,
                **hparams,
            },
        },
        path,
    )
    return path, model


def test_an_old_lightning_checkpoint_loads_without_its_removed_settings(tmp_path):
    path, model = _lightning_checkpoint(tmp_path)
    loaded = checkpoint.load_checkpoint_model(path)
    x = torch.rand(1, 3, 64, 64)
    assert torch.equal(loaded(x), model(x))
    assert not loaded.training


def test_checkpoints_with_auxiliary_heads_are_refused(tmp_path):
    path, _ = _lightning_checkpoint(tmp_path, aux_weight=0.5)
    with pytest.raises(ValueError, match="auxiliary heads"):
        checkpoint.load_checkpoint_model(path)

    exported = tmp_path / "aux.safetensors"
    metadata = {
        "format": checkpoint.FORMAT_NAME,
        "encoder_name": CNN,
        "decoder_layers": "1",
        "nheads": "8",
        "aux_heads": "true",
        "drop_path_rate": "0.0",
        "head_type": "query",
        "freeze_encoder": "false",
        "resolution": "64",
        "normalization": "imagenet",
        "license": "MIT",
    }
    save_file({"head.weight": torch.zeros(13, 256)}, exported, metadata=metadata)
    with pytest.raises(ValueError, match="auxiliary heads"):
        checkpoint.load_safetensors_model(exported)


def test_resuming_drops_the_old_class_weight_buffer():
    lit = LitChessQueriesModel(encoder_name=CNN, decoder_layers=1)
    saved = {"state_dict": {**lit.state_dict(), "class_weight": torch.ones(13)}}
    lit.on_load_checkpoint(saved)
    lit.load_state_dict(saved["state_dict"], strict=True)

"""The encoder_name knob selects the backbone (default ViT-B, opt-in ViT-L)."""

import torch

from camera_chess.chessqueries.models.chessqueries_model import ChessQueriesModel


def test_default_is_vit_base():
    with torch.device("meta"):  # only the shapes matter, so no weights are made
        m = ChessQueriesModel(pretrained=False, freeze_encoder=True)
    assert m.encoder.embed_dim == 768  # ViT-B/14


def test_encoder_name_selects_vit_large():
    with torch.device("meta"):
        m = ChessQueriesModel("vit_large_patch14_dinov2.lvd142m", pretrained=False, freeze_encoder=True)
    assert m.encoder.embed_dim == 1024  # ViT-L/14
    assert m.head.in_features == 1024  # the decoder and head adapt to it

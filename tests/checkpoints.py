"""Small, randomly initialised checkpoints for the exporter tests, here and in export/tests."""

from pathlib import Path

import torch
from safetensors.torch import save_file

from camera_chess.chessqueries.models.checkpoint import FORMAT_NAME, REQUIRED_METADATA
from camera_chess.chessqueries.models.chessqueries_model import ChessQueriesModel

CNN = "mobilenetv4_conv_small.e2400_r224_in1k"
VIT = "vit_tiny_patch16_224"
DINOV3 = "vit_small_patch16_dinov3"


def write_checkpoint(path: Path, encoder: str, *, resolution: int = 64, fpn_fuse: bool = False) -> ChessQueriesModel:
    """Save a 2-layer model for ``encoder`` as a release checkpoint, and return it"""
    torch.manual_seed(0)
    model = ChessQueriesModel(encoder, pretrained=False, freeze_encoder=False, decoder_layers=2, fpn_fuse=fpn_fuse)
    metadata = {
        "format": FORMAT_NAME,
        "encoder_name": encoder,
        "decoder_layers": "2",
        "nheads": "8",
        "fpn_fuse": str(fpn_fuse).lower(),
        "aux_heads": "false",
        "drop_path_rate": "0.0",
        "head_type": "query",
        "freeze_encoder": "false",
        "resolution": str(resolution),
        "normalization": "imagenet",
        "license": "MIT",
    }
    assert metadata.keys() >= REQUIRED_METADATA
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, path, metadata=metadata)
    return model.eval()

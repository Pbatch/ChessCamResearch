"""Safe release weights carry enough configuration for strict model loading."""

from __future__ import annotations

from typing import cast

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

from camera_chess.chessqueries.models import checkpoint


def _metadata(**overrides: str) -> dict[str, str]:
    values = {
        "format": checkpoint.FORMAT_NAME,
        "encoder_name": "tiny-encoder",
        "decoder_layers": "2",
        "nheads": "4",
        "aux_heads": "false",
        "drop_path_rate": "0.1",
        "head_type": "query",
        "freeze_encoder": "false",
        "resolution": "64",
        "normalization": "imagenet",
        "license": checkpoint.WEIGHTS_LICENSE,
    }
    values.update(overrides)
    return values


class _TinyModel(nn.Module):
    last_kwargs = None

    def __init__(self, **kwargs) -> None:
        super().__init__()
        type(self).last_kwargs = kwargs
        self.weight = nn.Parameter(torch.zeros(2, 3))


def test_load_safetensors_reconstructs_and_strictly_loads(tmp_path, monkeypatch):
    path = tmp_path / "model.safetensors"
    expected = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    save_file({"weight": expected}, path, metadata=_metadata())
    monkeypatch.setattr(checkpoint, "ChessQueriesModel", _TinyModel)

    model = cast(_TinyModel, checkpoint.load_safetensors_model(path))

    assert torch.equal(model.weight, expected)
    assert _TinyModel.last_kwargs == {
        "encoder_name": "tiny-encoder",
        "pretrained": False,
        "freeze_encoder": False,
        "decoder_layers": 2,
        "nheads": 4,
        "decoder_ff_mult": 4,
        "fpn_fuse": False,
        "aux_heads": False,
        "drop_path_rate": 0.1,
        "head_type": "query",
    }
    assert not model.training


def test_load_safetensors_reads_fpn_and_ff_mult(tmp_path, monkeypatch):
    path = tmp_path / "model.safetensors"
    save_file({"weight": torch.zeros(2, 3)}, path, metadata=_metadata(decoder_ff_mult="2", fpn_fuse="true"))
    monkeypatch.setattr(checkpoint, "ChessQueriesModel", _TinyModel)

    checkpoint.load_safetensors_model(path)

    assert _TinyModel.last_kwargs is not None
    assert _TinyModel.last_kwargs["decoder_ff_mult"] == 2
    assert _TinyModel.last_kwargs["fpn_fuse"] is True


def test_load_safetensors_rejects_missing_configuration(tmp_path):
    path = tmp_path / "model.safetensors"
    save_file({"weight": torch.zeros(1)}, path, metadata={"format": checkpoint.FORMAT_NAME})

    try:
        checkpoint.read_safetensors_metadata(path)
    except ValueError as exc:
        assert "metadata is missing" in str(exc)
        assert "encoder_name" in str(exc)
    else:  # pragma: no cover - failure message is clearer than a bare assert
        raise AssertionError("incomplete metadata was accepted")


def test_fp16_loading(tmp_path, monkeypatch):
    path = tmp_path / "model.safetensors"
    expected = torch.arange(6, dtype=torch.float16).reshape(2, 3)
    save_file({"weight": expected}, path, metadata=_metadata(precision="fp16"))
    monkeypatch.setattr(checkpoint, "ChessQueriesModel", _TinyModel)

    model = cast(_TinyModel, checkpoint.load_safetensors_model(path))
    assert model.weight.dtype == torch.float16
    assert torch.equal(model.weight, expected)


@pytest.mark.parametrize("precision", ["fp16", "unsupported"])
def test_load_rejects_invalid_precision(tmp_path, precision):
    path = tmp_path / "model.safetensors"
    save_file({"weight": torch.zeros(2, 3)}, path, metadata=_metadata(precision=precision))
    with pytest.raises(ValueError):
        checkpoint.load_safetensors_model(path)


def test_export_strips_lightning_and_optimizer_state(tmp_path):
    source = tmp_path / "source.ckpt"
    output = tmp_path / "model.safetensors"
    expected = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    torch.save(
        {
            "hyper_parameters": {
                "encoder_name": "tiny-encoder",
                "decoder_layers": 2,
                "freeze_encoder": False,
                "aux_weight": 0.0,
            },
            "state_dict": {
                "model.weight": expected,
                "class_weight": torch.ones(13),
            },
            "optimizer_states": [{"large": torch.ones(10)}],
        },
        source,
    )

    metadata = checkpoint.export_lightning_safetensors(source, output, resolution=64)

    with safe_open(output, framework="pt", device="cpu") as handle:
        assert list(handle.keys()) == ["weight"]
        assert torch.equal(handle.get_tensor("weight"), expected)
        assert handle.metadata() == metadata
    assert metadata["source_checkpoint_sha256"] == checkpoint.sha256_file(source)


class _Block(nn.Module):
    """A UIB-like block: expand, depthwise and project convs with BatchNorms, residual when has_skip"""

    def __init__(self, channels: int, expanded: int, has_skip: bool) -> None:
        super().__init__()
        self.has_skip = has_skip
        self.pw_exp = nn.Conv2d(channels, expanded, 1, bias=False)
        self.bn_exp = nn.BatchNorm2d(expanded)
        self.dw = nn.Conv2d(expanded, expanded, 3, padding=1, groups=expanded, bias=False)
        self.bn_dw = nn.BatchNorm2d(expanded)
        self.pw_proj = nn.Conv2d(expanded, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.pw_proj(self.bn_dw(self.dw(self.bn_exp(self.pw_exp(x)).relu())).relu())
        return x + out if self.has_skip else out


class _Encoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([nn.ModuleList([_Block(4, 16, False), _Block(4, 16, True)])])


class _TinyCNN(nn.Module):
    def __init__(self, **kwargs) -> None:
        super().__init__()
        self.encoder = _Encoder()

    def stage(self) -> nn.ModuleList:
        return cast(nn.ModuleList, self.encoder.blocks[0])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.stage():
            x = block(x)
        return x


def _prune(model: _TinyCNN, keep: int) -> None:
    """Keep the first `keep` expanded channels of every block, as a channel pruner would"""
    for block in cast(list[_Block], list(model.stage())):
        with torch.no_grad():
            block.pw_exp.weight = nn.Parameter(block.pw_exp.weight[:keep].clone())
            block.dw.weight = nn.Parameter(block.dw.weight[:keep].clone())
            block.pw_proj.weight = nn.Parameter(block.pw_proj.weight[:, :keep].clone())
            for bn in (block.bn_exp, block.bn_dw):
                bn.weight, bn.bias = nn.Parameter(bn.weight[:keep].clone()), nn.Parameter(bn.bias[:keep].clone())
                bn.running_mean = cast(torch.Tensor, bn.running_mean)[:keep].clone()
                bn.running_var = cast(torch.Tensor, bn.running_var)[:keep].clone()
                bn.num_features = keep
            block.pw_exp.out_channels = block.dw.in_channels = block.dw.out_channels = keep
            block.dw.groups = block.pw_proj.in_channels = keep


def test_load_skips_dropped_residual_blocks(tmp_path, monkeypatch):
    monkeypatch.setattr(checkpoint, "ChessQueriesModel", _TinyCNN)
    source = _TinyCNN().eval()
    source.stage()[1] = nn.Identity()
    path = tmp_path / "model.safetensors"
    save_file(source.state_dict(), path, metadata=_metadata(dropped_blocks='["0.1"]'))

    model = cast(_TinyCNN, checkpoint.load_safetensors_model(path))

    assert isinstance(model.stage()[1], nn.Identity)
    x = torch.randn(1, 4, 8, 8)
    assert torch.equal(model(x), source(x))


def test_load_refuses_to_skip_a_block_without_residual(tmp_path, monkeypatch):
    monkeypatch.setattr(checkpoint, "ChessQueriesModel", _TinyCNN)
    source = _TinyCNN()
    source.stage()[0] = nn.Identity()
    path = tmp_path / "model.safetensors"
    save_file(source.state_dict(), path, metadata=_metadata(dropped_blocks='["0.0"]'))

    with pytest.raises(ValueError, match="no residual connection"):
        checkpoint.load_safetensors_model(path)


def test_load_rebuilds_pruned_channel_widths(tmp_path, monkeypatch):
    monkeypatch.setattr(checkpoint, "ChessQueriesModel", _TinyCNN)
    source = _TinyCNN()
    for bn in source.modules():
        if isinstance(bn, nn.BatchNorm2d):  # non-default statistics, so loading them is checked
            cast(torch.Tensor, bn.running_mean).uniform_(-1, 1)
            cast(torch.Tensor, bn.running_var).uniform_(0.5, 2)
    _prune(source, keep=8)
    source.eval()
    path = tmp_path / "model.safetensors"
    save_file(source.state_dict(), path, metadata=_metadata(pruned_widths='{"blocks.0.0": [16, 8]}'))

    model = cast(_TinyCNN, checkpoint.load_safetensors_model(path))

    block = cast(_Block, model.stage()[0])
    widths = (block.pw_exp.out_channels, block.dw.groups, block.bn_dw.num_features, block.pw_proj.in_channels)
    assert widths == (8, 8, 8, 8)
    x = torch.randn(1, 4, 8, 8)
    assert torch.allclose(model(x), source(x))


def test_load_without_pruned_metadata_rejects_mismatched_widths(tmp_path, monkeypatch):
    monkeypatch.setattr(checkpoint, "ChessQueriesModel", _TinyCNN)
    source = _TinyCNN()
    _prune(source, keep=8)
    path = tmp_path / "model.safetensors"
    save_file(source.state_dict(), path, metadata=_metadata())

    with pytest.raises(RuntimeError, match="size mismatch"):
        checkpoint.load_safetensors_model(path)

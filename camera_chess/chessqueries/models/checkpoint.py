"""Safe, tensor-only checkpoints for released ChessQueries models."""

from __future__ import annotations

import json
from enum import StrEnum
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn

from camera_chess.chessqueries.models.chessqueries_model import ChessQueriesModel, HeadType
from camera_chess.files import sha256_file

FORMAT_NAME = "chessqueries-safetensors-v1"
WEIGHTS_LICENSE = "MIT"
REQUIRED_METADATA = {
    "format",
    "encoder_name",
    "decoder_layers",
    "nheads",
    "aux_heads",
    "drop_path_rate",
    "head_type",
    "freeze_encoder",
    "resolution",
    "normalization",
    "license",
}


class CheckpointPrecision(StrEnum):
    FP32 = "fp32"
    FP16 = "fp16"

    @property
    def dtype(self) -> torch.dtype:
        return torch.float16 if self is self.FP16 else torch.float32


def _as_bool(value: str, field: str) -> bool:
    if value == "true":
        return True
    if value == "false":
        return False
    raise ValueError(f"invalid safetensors {field}: {value!r}")


def read_safetensors_metadata(path: Path) -> dict[str, str]:
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
    missing = sorted(REQUIRED_METADATA - metadata.keys())
    if missing:
        raise ValueError(f"ChessQueries safetensors metadata is missing: {missing}")
    if metadata["format"] != FORMAT_NAME:
        raise ValueError(f"unsupported ChessQueries safetensors format: {metadata['format']!r}")
    return metadata


def _drop_blocks(model: Any, blocks: list[str]) -> None:
    """Replace the encoder blocks a slimmed checkpoint skips ("stage.index", e.g. "3.4") with identities.
    Only residual blocks can be skipped: their input and output shapes match."""
    for name in blocks:
        stage, index = (int(part) for part in name.split("."))
        block = model.encoder.blocks[stage][index]
        if not getattr(block, "has_skip", False):
            raise ValueError(f"encoder block {name} has no residual connection, so it can't be skipped")
        model.encoder.blocks[stage][index] = nn.Identity()


def _fit_pruned_widths(model: Any, state: dict[str, torch.Tensor]) -> None:
    """Shrink the encoder's conv and BatchNorm layers to the channel counts stored in a channel-pruned
    checkpoint; the strict load then checks every other shape"""
    for name, module in model.encoder.named_modules():
        weight = state.get(f"encoder.{name}.weight")
        if weight is None or not isinstance(module, nn.Conv2d | nn.modules.batchnorm._BatchNorm):
            continue
        if weight.shape == module.weight.shape:
            continue
        out_channels = weight.shape[0]
        if isinstance(module, nn.Conv2d):
            depthwise = module.groups > 1 and module.groups == module.in_channels == module.out_channels
            module.groups = out_channels if depthwise else module.groups
            module.out_channels, module.in_channels = out_channels, weight.shape[1] * module.groups
            module.weight = nn.Parameter(torch.empty_like(weight))
            if module.bias is not None:
                module.bias = nn.Parameter(torch.empty(out_channels))
        else:
            module.num_features = out_channels
            module.weight = nn.Parameter(torch.empty(out_channels))
            module.bias = nn.Parameter(torch.empty(out_channels))
            module.running_mean = torch.zeros(out_channels)
            module.running_var = torch.ones(out_channels)


def load_safetensors_model(path: Path, *, device: str = "cpu") -> ChessQueriesModel:
    """Reconstruct a ChessQueries model from a tensor-only release artifact.

    Slimmed checkpoints load too: metadata ``dropped_blocks`` (a JSON list of "stage.index") names
    encoder blocks that are skipped, and ``pruned_widths`` marks an encoder whose conv and BatchNorm
    channels were pruned, which are rebuilt at the stored widths."""
    path = Path(path)
    metadata = read_safetensors_metadata(path)
    precision = CheckpointPrecision(metadata.get("precision", "fp32"))
    state = load_file(str(path), device="cpu")
    if any(t.is_floating_point() and t.dtype != precision.dtype for t in state.values()):
        raise ValueError("checkpoint tensors do not match the declared precision")
    # The metadata still records these, as the format requires; no model needs either any more
    if _as_bool(metadata["aux_heads"], "aux_heads"):
        raise ValueError("checkpoints with auxiliary heads are no longer supported")
    model = ChessQueriesModel(
        encoder_name=metadata["encoder_name"],
        pretrained=False,
        freeze_encoder=_as_bool(metadata["freeze_encoder"], "freeze_encoder"),
        decoder_layers=int(metadata["decoder_layers"]),
        nheads=int(metadata["nheads"]),
        decoder_ff_mult=int(metadata.get("decoder_ff_mult", 4)),
        fpn_fuse=_as_bool(metadata.get("fpn_fuse", "false"), "fpn_fuse"),
        head_type=metadata["head_type"],
    )
    _drop_blocks(model, json.loads(metadata.get("dropped_blocks", "[]")))
    if "pruned_widths" in metadata:
        _fit_pruned_widths(model, state)
    model = model.to(dtype=precision.dtype)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def _metadata_value(value: Any) -> str:
    return str(getattr(value, "value", value))


def _read_lightning_checkpoint(checkpoint: Path) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """The hyperparameters and ``model.*`` tensors (prefix dropped) of a ``LitChessQueriesModel`` checkpoint"""
    # Importing the module registers the project's trusted enum values for
    # torch's weights-only checkpoint loader.
    from camera_chess.chessqueries.train import lit as _lit  # noqa: F401

    payload = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    hparams = dict(payload.get("hyper_parameters", {}))
    lightning_state = payload.get("state_dict")
    if not isinstance(lightning_state, dict):
        raise ValueError("Lightning checkpoint has no state_dict")  # noqa: TRY004
    state = {
        key.removeprefix("model."): tensor.contiguous()
        for key, tensor in lightning_state.items()
        if key.startswith("model.") and isinstance(tensor, torch.Tensor)
    }
    if not state:
        raise ValueError("Lightning checkpoint contains no model.* tensors")
    if float(hparams.get("aux_weight", 0.0)) > 0:
        raise ValueError("checkpoints with auxiliary heads are no longer supported")
    if hparams.get("encoder_name") in {None, ""}:
        raise ValueError("Lightning checkpoint does not record encoder_name")
    return hparams, state


def export_lightning_safetensors(checkpoint: Path, output: Path, *, resolution: int) -> dict[str, str]:
    """Export only ``LitChessQueriesModel.model`` from a Lightning checkpoint."""
    checkpoint = Path(checkpoint)
    output = Path(output)
    hparams, state = _read_lightning_checkpoint(checkpoint)

    metadata = {
        "format": FORMAT_NAME,
        "encoder_name": _metadata_value(hparams.get("encoder_name")),
        "decoder_layers": str(hparams.get("decoder_layers", 4)),
        "nheads": "8",
        "decoder_ff_mult": str(hparams.get("decoder_ff_mult", 4)),
        "fpn_fuse": str(bool(hparams.get("fpn_fuse", False))).lower(),
        "aux_heads": "false",
        "drop_path_rate": str(hparams.get("drop_path_rate", 0.0)),
        "head_type": _metadata_value(hparams.get("head_type", HeadType.QUERY)),
        "freeze_encoder": str(bool(hparams.get("freeze_encoder", False))).lower(),
        "resolution": str(resolution),
        "normalization": "imagenet",
        "license": WEIGHTS_LICENSE,
        "source_checkpoint_sha256": sha256_file(checkpoint),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    save_file(dict(sorted(state.items())), str(output), metadata=metadata)
    return metadata


def load_checkpoint_model(
    checkpoint: Path | str,
    *,
    device: str = "cpu",
    fp32: bool = False,
) -> ChessQueriesModel:
    """Load a ``.safetensors`` export or a Lightning ``.ckpt`` in eval mode."""
    path = Path(checkpoint)
    if path.suffix == ".safetensors":
        model = load_safetensors_model(path, device=device)
        return model.float() if (fp32 or torch.device(device).type == "cpu") else model
    # Built from the saved hyperparameters rather than through Lightning, which would pass every one of them back
    # to LitChessQueriesModel, including settings it no longer takes
    hparams, state = _read_lightning_checkpoint(path)
    model = ChessQueriesModel(
        encoder_name=hparams["encoder_name"],
        pretrained=False,
        freeze_encoder=False,
        decoder_layers=int(hparams.get("decoder_layers", 4)),
        decoder_ff_mult=int(hparams.get("decoder_ff_mult", 4)),
        fpn_fuse=bool(hparams.get("fpn_fuse", False)),
        head_type=hparams.get("head_type", HeadType.QUERY),
    )
    model.load_state_dict(state, strict=True)
    model = model.eval()
    return (model.float() if fp32 else model).to(device)

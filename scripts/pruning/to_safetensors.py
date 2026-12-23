"""A pruned run's located checkpoint (scripts/pruning/distill.py) as a ChessQueries safetensors checkpoint.

The recognizer's tensors, with the base checkpoint's metadata plus ``dropped_blocks`` and ``pruned_widths`` from the
run's slim.json, so ``load_safetensors_model`` rebuilds the pruned encoder. That file is what ``export_tensorrt``
and ``calibrate_temperature`` take. ``--position-head`` instead makes the release file: the position head's tensors
are added as ``position_head.{0,2}.*`` and described in metadata, and the temperature is taken from a calibrated
recognizer-only file.

    # Recognizer only, for ONNX / TensorRT and temperature calibration
    uv run python -m scripts.pruning.to_safetensors models/chessq-mnv4-conv-m-320-v5-fp32.safetensors \\
        RUN_DIR/located_ep2.pt models/chessq-mnv4-conv-m-320-slim-drop10-s2w25-dinov3b-fp32.safetensors
    uv run python -m scripts.calibrate_temperature models/...-dinov3b-fp32.safetensors --video-model ... -o models/...-cal-fp32.safetensors

    # Release file, with the position head and the calibrated temperature
    uv run python -m scripts.pruning.to_safetensors models/chessq-mnv4-conv-m-320-v5-fp32.safetensors \\
        RUN_DIR/located_ep2.pt models/chesscam-mobilenetv4-320-v6-cal-fp32.safetensors \\
        --position-head --calibrated models/chessq-mnv4-conv-m-320-slim-drop10-s2w25-dinov3b-cal-fp32.safetensors
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from loguru import logger
from safetensors.torch import load_file, save_file

from camera_chess.chessqueries.models.checkpoint import load_safetensors_model, read_safetensors_metadata
from camera_chess.files import sha256_file

POSITION_HEAD = (
    "position_head.{0,2}: Linear(256, 256), GELU, Linear(256, 3) on each decoded square's normed feature; "
    "x, y = out[:2] + 0.5 (fraction of the input), sigma = exp(clamp(out[2], -7, 1))"
)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path, help="the unpruned model's safetensors checkpoint, for its metadata")
    p.add_argument("located", type=Path, help="a run's located_ep*.pt; its slim.json must be beside it")
    p.add_argument("output", type=Path)
    p.add_argument("--position-head", action="store_true", help="add the position head (release format)")
    p.add_argument("--calibrated", type=Path, help="with --position-head: the calibrated recognizer-only file")
    a = p.parse_args()

    slim = json.loads((a.located.parent / "slim.json").read_text())
    state = torch.load(a.located, map_location="cpu", weights_only=True)
    tensors = {k.removeprefix("rec."): v.float().contiguous() for k, v in state.items() if k.startswith("rec.")}
    meta = dict(read_safetensors_metadata(a.base))
    meta.pop("calibrated_temperature", None)
    meta["dropped_blocks"] = json.dumps(slim["drop"])
    if slim["pruned_widths"]:
        meta["pruned_widths"] = json.dumps(slim["pruned_widths"])
    meta["source_checkpoint_sha256"] = sha256_file(a.located)

    if a.position_head:
        if a.calibrated is None:
            p.error("--position-head needs --calibrated")
        calibrated = load_file(str(a.calibrated))
        temperature = float(read_safetensors_metadata(a.calibrated)["calibrated_temperature"])
        # The calibrated file must be this run's recognizer with only its head divided by the temperature
        for key, value in tensors.items():
            expected = value / temperature if key in ("head.weight", "head.bias") else value
            if not torch.allclose(calibrated[key], expected, atol=1e-6):
                raise ValueError(f"{a.calibrated} does not match {a.located} at {key}")
        tensors = dict(calibrated)
        for i in (0, 2):
            for name in ("weight", "bias"):
                tensors[f"position_head.{i}.{name}"] = state[f"pos.{i}.{name}"].float().contiguous()
        meta["calibrated_temperature"] = f"{temperature:.6f}"
        meta["position_head"] = POSITION_HEAD
        save_file(tensors, str(a.output), metadata=meta)
        logger.info(f"-> {a.output} ({len(tensors)} tensors, T = {temperature:.6f}, with the position head)")
        return

    save_file(tensors, str(a.output), metadata=meta)
    model = load_safetensors_model(a.output)
    n = sum(q.numel() for q in model.parameters())
    logger.info(f"-> {a.output} ({n / 1e6:.2f}M parameters, dropped {slim['drop']}, widths {slim['pruned_widths']})")


if __name__ == "__main__":
    main()

# /// script
# requires-python = "==3.12.*"
# dependencies = [
#   "litert-torch==0.9.4",
#   "jax==0.7.2",
#   "jaxlib==0.7.2",
#   "timm==1.0.27",
#   "torchao==0.17.0",
#   "safetensors",
#   "tflite==2.18.0",
#   "loguru",
# ]
# ///
"""Export a located checkpoint (recognizer + position head), pruned or not, to the app's LiteRT format, as the
released chesscam-mobilenetv4-320-v5-cal-fp16.tflite: uint8 (1, 320, 320, 4) RGBA in; out (1, 64, 13) probabilities
with a baked temperature, (1, 64, 3) square centre (x, y) and sigma from the position head, (1, 64, 2) attention
centroids; FP16 weights.

A pruned run's slim.json, beside its located_ep*.pt (scripts/pruning/distill.py), gives the dropped blocks; the
pruned widths are read from the checkpoint's shapes. Reuses scripts/export_litert.py's WebGPU-safe rewrite.

    uv run --no-project scripts/pruning/export_tflite.py models/chessq-mnv4-conv-m-320-v5-fp32.safetensors \
        RUN_DIR/located_ep2.pt OUT.tflite --temperature 1.747990

v6's released file is static INT8 instead: its encoder's residual streams were equalized, then quantized with
litert-torch's PT2E quantizer (see docs/PRUNING.md).
"""

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

REPO = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("export_litert", REPO / "scripts/export_litert.py")
ex = importlib.util.module_from_spec(spec)
sys.modules["export_litert"] = ex
spec.loader.exec_module(ex)
logger = ex.logger


class HeadAndPosition(nn.Module):
    """Replaces the recognizer's head inside the rewrite: the class logits (temperature divided)
    and the raw position head output, from the same normed square features"""

    def __init__(self, head: nn.Linear, pos: nn.Sequential, temperature: float) -> None:
        super().__init__()
        self.head, self.pos, self.temperature = head, pos, temperature

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.head(z) / self.temperature, self.pos(z)


class LocatedBrowserModel(nn.Module):
    def __init__(self, rewritten: nn.Module) -> None:
        super().__init__()
        self.model = rewritten
        self.normalize = ex.RGBANormalize()

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        (logits, p), centroids = self.model(self.normalize(image))
        xy = p[:, :2] + 0.5
        sigma = torch.exp(p[:, 2:].clamp(-7, 1))
        return (
            F.softmax(logits, dim=-1).reshape(1, 64, -1),
            torch.cat([xy, sigma], dim=-1).reshape(1, 64, 3),
            centroids.reshape(1, 64, 2),
        )


class LocatedReference(nn.Module):
    """The unrewritten model, for checking the rewrite"""

    def __init__(self, rec, pos, temperature: float, grid_xy: torch.Tensor) -> None:
        super().__init__()
        self.rec, self.pos, self.temperature = rec, pos, temperature
        self.register_buffer("grid_xy", grid_xy)
        self.normalize = ex.RGBANormalize()

    def forward(self, image):
        x = self.normalize(image)
        q = self.rec.queries(1)
        h, w = self.rec.decoder(q, self.rec.encode(x), need_weights=True)
        z = self.rec.norm(h)
        p = self.pos(z)[0]
        w = w[0]
        return (
            F.softmax(self.rec.head(z)[0] / self.temperature, -1).reshape(1, 64, -1),
            torch.cat([p[:, :2] + 0.5, torch.exp(p[:, 2:].clamp(-7, 1))], -1).reshape(1, 64, 3),
            ((w @ self.grid_xy) / w.sum(-1, keepdim=True)).reshape(1, 64, 2),
        )


def fit_widths(model: nn.Module, state: dict) -> None:
    """Resize convs and BatchNorms to a channel-pruned state dict's shapes, so the strict load then works"""
    n = 0
    for name, m in model.named_modules():
        w = state.get(f"{name}.weight")
        if w is None or not isinstance(m, nn.Conv2d | nn.modules.batchnorm._BatchNorm) or w.shape == m.weight.shape:
            continue
        c = w.shape[0]
        if isinstance(m, nn.Conv2d):
            depthwise = m.groups > 1 and m.groups == m.in_channels == m.out_channels
            m.groups = c if depthwise else m.groups
            m.out_channels, m.in_channels = c, w.shape[1] * m.groups
            m.weight = nn.Parameter(torch.empty_like(w))
            if m.bias is not None:
                m.bias = nn.Parameter(torch.empty(c))
        else:
            m.num_features = c
            m.weight, m.bias = nn.Parameter(torch.empty(c)), nn.Parameter(torch.empty(c))
            m.running_mean, m.running_var = torch.zeros(c), torch.ones(c)
        n += 1
    if n:
        logger.info(f"resized {n} pruned conv/BatchNorm layers")


def build(init: Path, located: Path, temperature: float):
    resolution = int(ex.read_safetensors_metadata(init)["resolution"])
    rec = ex.load_safetensors_model(init, device="cpu").float()
    slim = located.parent / "slim.json"
    drop = json.loads(slim.read_text())["drop"] if slim.is_file() else []
    for s in drop:
        si, bi = map(int, s.split("."))
        rec.encoder.blocks[si][bi] = nn.Identity()
    state = torch.load(located, map_location="cpu", weights_only=True)
    fit_widths(rec, {k[4:]: v for k, v in state.items() if k.startswith("rec.")})
    rec.load_state_dict({k[4:]: v for k, v in state.items() if k.startswith("rec.")}, strict=True)
    dim = rec.norm.normalized_shape[0]
    pos = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 3))
    pos.load_state_dict({k[4:]: v for k, v in state.items() if k.startswith("pos.")}, strict=True)
    rec.eval(), pos.eval()
    assert rec.fpn_fuse and not rec.is_vit
    grid = resolution // rec.encoder.feature_info.reduction()[0]
    centres = (torch.arange(grid, dtype=torch.float32) + 0.5) / grid
    ys, xs = torch.meshgrid(centres, centres, indexing="ij")
    grid_xy = torch.stack([xs.flatten(), ys.flatten()], dim=-1)
    reference = LocatedReference(rec, pos, temperature, grid_xy).eval()
    rewritten = ex.ChessQueries2D(rec, grid_xy, resolution)
    rewritten.head = HeadAndPosition(rec.head, pos, temperature)
    model = LocatedBrowserModel(rewritten).eval()
    sample = ex.random_image(resolution)
    with torch.no_grad():
        diffs = [float((r - m).abs().max()) for r, m in zip(reference(sample), model(sample))]
    logger.info(
        f"2D rewrite vs reference: max |diff| probs {diffs[0]:.2e}, position {diffs[1]:.2e}, centroids {diffs[2]:.2e}"
    )
    assert max(diffs) < 1e-4
    return model, resolution


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("init", type=Path)
    p.add_argument("located", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--temperature", type=float, required=True)
    a = p.parse_args()
    model, resolution = build(a.init, a.located, a.temperature)
    sample = (ex.random_image(resolution),)
    start = time.time()
    edge = ex.litert_torch.convert(model, sample, quant_config=ex.quant_recipes.full_fp16_recipe())
    a.output.parent.mkdir(parents=True, exist_ok=True)
    edge.export(str(a.output))
    ex.set_input_uint8(a.output)
    logger.info(f"-> {a.output} ({a.output.stat().st_size / 1e6:.1f} MB) in {time.time() - start:.0f}s")
    with torch.no_grad():
        expected = [t.numpy() for t in model(*sample)]
    it = ex.Interpreter(model_path=str(a.output))
    it.allocate_tensors()
    d = it.get_input_details()[0]
    assert d["dtype"] == np.uint8
    it.set_tensor(d["index"], sample[0].numpy().astype(np.uint8))
    it.invoke()
    actual = {tuple(o["shape"]): it.get_tensor(o["index"]) for o in it.get_output_details()}
    for name, e in zip(("probs", "position", "centroids"), expected):
        logger.info(f"tflite vs torch {name}: max |diff| {float(np.abs(e - actual[e.shape]).max()):.4f}")


if __name__ == "__main__":
    main()

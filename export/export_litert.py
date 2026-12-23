"""Export a ChessQueries safetensors checkpoint to a LiteRT (.tflite) model for LiteRT.js.

Input uint8 ``(1, R, R, 4)`` RGBA, canvas ``ImageData.data`` as is (a quarter of the
upload of float32, and no conversion in the browser); output float32 ``(1, 64, 13)``
softmax probabilities, squares in FEN order (a8..h1). Weights are stored as weight-only
INT8 (~45% smaller than FP16, lossless on ChessQ Test, same CPU latency).

litert-torch cannot convert a uint8 input, so the model is converted with an int32 input
that is cast to float first thing, and the input's type is then rewritten to uint8 in the
.tflite (see set_input_uint8). CAST from uint8 runs fully on the WebGPU delegate.

A second output, float32 ``(1, 64, 2)``, is where each square query looks: the (x, y)
centroid, in [0, 1] input coordinates, of its last-layer cross-attention over the patch
grid (averaged over heads). The centroids are pulled towards the board centre, but their
rank and file directions give the board orientation the model assumed.

The model is rewritten (numerically identical, see ChessQueries2D) so the whole graph runs
correctly on the LiteRT WebGPU delegate; the rewrite is checked against the original
model before export.

With --int8 CALIBRATION (a .npy from scripts/make_calibration_images.py), the model is
instead quantized fully to static INT8 (int8 weights per channel, int8 activations per
tensor, calibrated on those images) with litert-torch's PT2E quantizer, for XNNPACK's int8
kernels on the CPU. A CNN encoder's residual streams are channel-equalized first (see
equalize_residual_streams): exact in float, and it keeps the stage-2 stream, whose channel
ranges differ about 8x, from losing most of its precision to one per-tensor scale.

litert-torch pins its own converter stack, so this runs in its own uv project, export/
(see export/pyproject.toml), from the repo root:
    uv run --project export python export/export_litert.py \
        checkpoints/lite-ft-chesscam-v2/lite-ft-chesscam-v2-last.safetensors \
        ../CameraChessWeb/public/chessqueries_lite.tflite
"""

import argparse
import math
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

repo = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo))
import litert_torch
import tflite
from ai_edge_litert.interpreter import Interpreter
from litert_torch.backend.composite import StableHLOCompositeBuilder
from litert_torch.generative.quantize import quant_recipes
from litert_torch.quantize import pt2e_quantizer
from litert_torch.quantize.quant_config import QuantConfig
from loguru import logger
from torchao.quantization.pt2e import quantize_pt2e
from torchao.quantization.pt2e.quantizer import QuantizationAnnotation

from camera_chess.chessqueries.models.browser import RGBANormalize, bake_pos_embed
from camera_chess.chessqueries.models.checkpoint import load_safetensors_model, read_safetensors_metadata
from camera_chess.chessqueries.models.chessqueries_model import ChessQueriesModel, sine_positions
from camera_chess.chessqueries.models.decoder import QueryDecoderLayer

# The WebGPU delegate (LiteRT.js 2.5.3 and 2.6.0) fails to compile a model with more than 7
# attention composites ("STABLEHLO_COMPOSITE failed to prepare"), so only the first 7 encoder
# blocks use fused_attention
MAX_FUSED_ATTENTION = 7
# The delegate's fp16 tops out at 65504. LayerNorm inputs' sums of squares and attention scores
# are kept below this on the export sample, leaving 16x headroom for other images
FP16_LIMIT = 4096.0
# How far a weight-only INT8 export's probabilities may be from PyTorch's
MAX_PROB_DIFF = 0.1


class BrowserModel(nn.Module):
    """RGBA NHWC in (int32 here, uint8 once exported), per-square softmax out."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model
        self.normalize = RGBANormalize()

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits, centroids = self.model(self.normalize(image))
        # Batch dimension added last: the delegate mislays out 3D tensors made from linear outputs
        return F.softmax(logits, dim=-1).reshape(1, 64, -1), centroids.reshape(1, 64, 2)


class ReferenceModel(nn.Module):
    """The original model, with the centroids from its last decoder layer's attention weights."""

    grid_xy: torch.Tensor

    def __init__(self, recognizer: ChessQueriesModel, grid_xy: torch.Tensor) -> None:
        super().__init__()
        self.recognizer = recognizer
        self.register_buffer("grid_xy", grid_xy)
        self.num_prefix_tokens = recognizer.encoder.num_prefix_tokens if recognizer.is_vit else 0

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits, weights = self.recognizer.forward_with_attention(x)
        w = weights[0, :, self.num_prefix_tokens :]
        return logits[0], (w @ self.grid_xy) / w.sum(-1, keepdim=True)


def attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    heads: int,
    scale: float,
    shrink: float = 1.0,
) -> torch.Tensor:
    """Encoder multi-head attention on 2D (N, C) queries and (M, C) keys/values, all heads at
    once on 3D (heads, tokens, d) tensors, so no tensor goes above 3D (the delegate rejects
    timm's 5D split). About 20% less GPU time than one matmul per head channel slice. (The
    decoder's own attention is already in this form.)

    With shrink, the scores are computed divided by it, for scores beyond fp16's range (DINOv3's
    first block reaches millions), then grown back after subtracting each row's max. Scores far
    below the max are clamped first, to a gap whose exp is 0 in fp16 anyway: grown back to -inf
    instead, they make the delegate's fp16 softmax NaN."""
    n, c = q.shape
    m = k.shape[0]
    d = c // heads
    qh = (q * (scale / shrink)).reshape(n, heads, d).transpose(0, 1)  # (H, N, d)
    kh = k.reshape(m, heads, d).permute(1, 2, 0)  # (H, d, M)
    vh = v.reshape(m, heads, d).transpose(0, 1)  # (H, M, d)
    scores = torch.matmul(qh, kh)  # (H, N, M)
    if shrink != 1.0:
        scores = (scores - scores.amax(-1, keepdim=True)).clamp(min=-FP16_LIMIT / shrink) * shrink
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, vh).transpose(0, 1).reshape(n, c)


def fused_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, heads: int, scale: float) -> torch.Tensor:
    """Multi-head attention on 2D (N, C) queries and (M, C) keys/values, as one
    odml.scaled_dot_product_attention composite, which the WebGPU delegate runs as a single
    fused op without writing out the (heads, N, M) scores. About 30% less GPU time than
    attention() for an encoder block, about 15% less for the whole model with 7 fused blocks.
    With no mask the composite is not causal there, but litert-torch's
    scaled_dot_product_attention_with_hlfb treats no mask as causal, so it is built here
    around ordinary attention.

    q is scaled before the composite, which gets scale 1, to keep the fused kernel's fp16
    scores small (this is the form that was checked against the CPU in the browser).

    Caveat, seen with LiteRT.js 2.5.3: compiling a model with these composites for WebGPU
    after a CPU (wasm) model has run on the same page can fail to compile, or compile and
    give wrong boards. Compiled first on a fresh page, as the app does, it is correct."""
    n, c = q.shape
    m = k.shape[0]
    d = c // heads
    q = q * scale
    builder = StableHLOCompositeBuilder(name="odml.scaled_dot_product_attention", attr={"scale": 1.0})
    qh, kh, vh = builder.mark_inputs(q.reshape(1, n, heads, d), k.reshape(1, m, heads, d), v.reshape(1, m, heads, d))
    out = F.scaled_dot_product_attention(qh.transpose(1, 2), kh.transpose(1, 2), vh.transpose(1, 2), scale=1.0)
    return builder.mark_outputs(out.transpose(1, 2)).reshape(n, c)


def layer_scale(block: nn.Module, i: int, x: torch.Tensor, factor: float = 1.0) -> torch.Tensor:
    """A block's i-th LayerScale, times `factor`: a module in timm's VisionTransformer, a gamma in its Eva"""
    gamma = getattr(block, f"gamma_{i}", None)
    if gamma is not None:
        return (gamma * factor) * x
    out = getattr(block, f"ls{i}", nn.Identity())(x)
    return out if factor == 1.0 else out * factor


def power_of_two_above(ratio: float) -> float:
    """The smallest power of two at least `ratio`, or 1 for ratios up to 1"""
    return 2.0 ** max(0, math.ceil(math.log2(ratio))) if ratio > 0 else 1.0


class ChessQueries2D(nn.Module):
    """ChessQueriesModel for batch size 1 with every token tensor kept 2D, (tokens, channels).

    The LiteRT WebGPU delegate lays out a linear layer's output on 3D (1, N, C) tensors
    differently from the ops that consume it, and scrambles all but the first token.
    Numerically identical to the original (checked in build_model). The decoder's layers
    already run on 2D tensors (camera_chess.chessqueries.models.decoder), so they are called
    as they are, except the first. Also:
    - encoder attention is split into heads on 3D tensors instead of 5D reshapes, except in
      the first MAX_FUSED_ATTENTION encoder blocks, where it is a fused attention composite
      (see fused_attention);
    - the first decoder layer's self-attention is precomputed: its input is the learned
      square queries, so it is a matmul of two constants, which the delegate rejects;
    - that layer's cross-attention queries are constant too, so its scores are folded
      into one ordinary linear map of the memory;
    - its residual add has a constant (64, C) operand, which the delegate lays out wrongly
      (wrong boards); the add is done on a single (1, 64 * C) row instead."""

    grid_xy: torch.Tensor
    rope_sin: torch.Tensor
    rope_cos: torch.Tensor
    cnn_pos: torch.Tensor
    first_x: torch.Tensor
    first_scores_weight: torch.Tensor
    first_scores_bias: torch.Tensor

    def __init__(self, recognizer: ChessQueriesModel, grid_xy: torch.Tensor, resolution: int) -> None:
        super().__init__()
        self.encoder = recognizer.encoder
        self.is_vit = recognizer.is_vit
        self.fpn_fuse = recognizer.fpn_fuse
        self.num_prefix_tokens = self.encoder.num_prefix_tokens if self.is_vit else 0
        # Patch (or CNN cell) centres in [0, 1] input coordinates, (patches, 2)
        self.register_buffer("grid_xy", grid_xy)
        self.norm, self.head = recognizer.norm, recognizer.head
        self.decoder_layers = cast(Sequence[QueryDecoderLayer], recognizer.decoder.layers)
        self.rope = False
        if self.is_vit:
            for block in self.encoder.blocks:
                attn = block.attn
                assert isinstance(attn.q_norm, nn.Identity) and isinstance(attn.k_norm, nn.Identity)
                assert isinstance(getattr(attn, "norm", nn.Identity()), nn.Identity)
            self.rope = getattr(self.encoder, "rope", None) is not None
            if self.rope:
                self.register_rope_tables(grid_xy.shape[0])
        else:
            self.memory_proj = recognizer.memory_proj
            self.register_cnn_positions(recognizer, resolution)
        # Set by fit_fp16: the residual stream is divided by residual_scale, and the attention
        # scores of the blocks in score_shrink are computed shrunk (see attention)
        self.residual_scale = 1.0
        self.score_shrink: dict[int, float] = {}

        first = self.decoder_layers[0]
        cross = first.multihead_attn
        with torch.no_grad():
            queries = recognizer.queries(1)[0]  # (64, C)
            x = first.norm1(queries + first.self_attn(queries, queries)[0])
            self.register_buffer("first_x", x)
            # Each head's scores K q^T: (memory Wk^T + bk) q^T = memory (q Wk)^T + q bk
            d = x.shape[-1] // cross.num_heads
            q = F.linear(x, *cross.projection(0)) * d**-0.5
            k_weight, k_bias = cross.projection(1)
            weights, biases = [], []
            for i in range(cross.num_heads):
                s = slice(i * d, (i + 1) * d)
                weights.append(q[:, s] @ k_weight[s])
                biases.append(q[:, s] @ k_bias[s])
            self.register_buffer("first_scores_weight", torch.cat(weights))  # (heads * 64, C)
            self.register_buffer("first_scores_bias", torch.cat(biases))

    def register_rope_tables(self, patches: int) -> None:
        """DINOv3 (timm's Eva) rotates q and k by angles that depend only on the patch position,
        so for a fixed input size the sin and cos are constant (tokens, C) tables, tiled over the
        heads. Prefix tokens are not rotated: cos 1, sin 0."""
        enc = self.encoder
        assert enc.blocks[0].attn.rotate_half and not getattr(enc, "rope_mixed", False)
        grid = round(patches**0.5)
        heads = enc.blocks[0].attn.num_heads
        with torch.no_grad():
            sin, cos = enc.rope.get_embed(shape=(grid, grid)).chunk(2, -1)  # (patches, d) each
        prefix = enc.num_prefix_tokens
        self.register_buffer("rope_sin", F.pad(sin.repeat(1, heads), (0, 0, prefix, 0)))
        self.register_buffer("rope_cos", F.pad(cos.repeat(1, heads), (0, 0, prefix, 0), value=1.0))

    @torch.no_grad()
    def register_cnn_positions(self, recognizer: ChessQueriesModel, resolution: int) -> None:
        """A CNN's memory adds sine position codes (plus a level embedding when not FPN-fused),
        constant for a fixed input size, so they are one (tokens, C) table"""
        maps = self.encoder(torch.zeros(1, 3, resolution, resolution))
        projections = cast(Sequence[nn.Conv2d], self.memory_proj)
        if self.fpn_fuse:
            _, _, h, w = maps[0].shape
            d = projections[0].out_channels
            self.register_buffer("cnn_pos", sine_positions(h, w, d, maps[0].device))
            return
        tables = []
        for level, (proj, fmap) in enumerate(zip(projections, maps, strict=True)):
            _, _, h, w = fmap.shape
            d = proj.out_channels
            tables.append(sine_positions(h, w, d, fmap.device) + recognizer.level_emb.weight[level])
        self.register_buffer("cnn_pos", torch.cat(tables))

    def rotate(self, t: torch.Tensor, heads: int) -> torch.Tensor:
        """Rotate-half RoPE on (N, C) queries or keys, split into heads on a 3D view"""
        n, c = t.shape
        half = c // heads // 2
        th = t.reshape(n, heads, 2 * half)
        rotated = torch.cat([-th[..., half:], th[..., :half]], dim=-1)
        # As rows: the delegate lays out a constant (N, C) operand of a mul wrongly, and on a 3D
        # view with the table broadcast over the heads too
        out = t.reshape(1, -1) * self.rope_cos.reshape(1, -1) + rotated.reshape(1, -1) * self.rope_sin.reshape(1, -1)
        return out.reshape(n, c)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        enc = self.encoder
        if not self.rope:
            return enc.norm_pre(enc._pos_embed(enc.patch_embed(x)))[0]  # (N, C)
        # Eva: the patches come out NHWC; the CLS and register tokens go in front, unrotated
        patches = enc.patch_embed(x)
        patches = patches.reshape(-1, patches.shape[-1])
        prefix = torch.cat([enc.cls_token[0], enc.reg_token[0]])
        return enc.norm_pre(torch.cat([prefix, patches]))

    def layer_norm(self, norm: nn.LayerNorm, h: torch.Tensor) -> torch.Tensor:
        """`norm` on the shrunk residual stream, with its eps shrunk to match, so the result is unchanged"""
        if self.residual_scale == 1.0:
            return norm(h)
        return F.layer_norm(h, norm.normalized_shape, norm.weight, norm.bias, norm.eps / self.residual_scale**2)

    def qkv(self, block: Any, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        attn = block.attn
        c = h.shape[-1]
        x = self.layer_norm(block.norm1, h)
        if getattr(attn, "q_bias", None) is not None:
            qkv = F.linear(x, attn.qkv.weight, torch.cat((attn.q_bias, attn.k_bias, attn.v_bias)))
        else:
            qkv = attn.qkv(x)
        q, k, v = qkv[:, :c], qkv[:, c : 2 * c], qkv[:, 2 * c :]
        if self.rope:
            q, k = self.rotate(q, attn.num_heads), self.rotate(k, attn.num_heads)
        return q, k, v

    def encode_cnn(self, x: torch.Tensor) -> torch.Tensor:
        maps = self.encoder(x)
        if self.fpn_fuse:
            m16 = self.memory_proj[0](maps[0])
            m32 = self.memory_proj[1](maps[1])
            fused = m16 + F.interpolate(m32, size=m16.shape[-2:], mode="nearest")
            # NHWC-friendly flatten: permute(0, 2, 3, 1) cancels LiteRT's NHWC->NCHW conversion
            memory = fused.permute(0, 2, 3, 1).reshape(-1, fused.shape[1])
        else:
            tokens = []
            for proj, fmap in zip(self.memory_proj, maps, strict=True):
                m = proj(fmap)
                tokens.append(m.permute(0, 2, 3, 1).reshape(-1, m.shape[1]))  # (h*w, C)
            memory = torch.cat(tokens)
        # As one row: the delegate lays out a constant (N, C) operand of an add wrongly
        return (memory.reshape(1, -1) + self.cnn_pos.reshape(1, -1)).reshape(memory.shape)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        if not self.is_vit:
            return self.encode_cnn(x)
        enc = self.encoder
        unscaled = [i for i in range(len(enc.blocks)) if i not in self.score_shrink]
        fused = set(unscaled[:MAX_FUSED_ATTENTION])
        shrink = 1.0 / self.residual_scale
        h = self.embed(x) * shrink if self.residual_scale != 1.0 else self.embed(x)
        for i, block in enumerate(enc.blocks):
            attn = block.attn
            q, k, v = self.qkv(block, h)
            if i in fused:
                out = fused_attention(q, k, v, attn.num_heads, attn.scale)
            else:
                out = attention(q, k, v, attn.num_heads, attn.scale, shrink=self.score_shrink.get(i, 1.0))
            h = h + layer_scale(block, 1, attn.proj(out), shrink)
            h = h + layer_scale(block, 2, block.mlp(self.layer_norm(block.norm2, h)), shrink)
        return self.layer_norm(enc.norm, h)

    @torch.no_grad()
    def fit_fp16(self, x: torch.Tensor) -> None:
        """Choose residual_scale and score_shrink so that, on `x`, LayerNorm inputs' sums of squares
        and attention scores stay below FP16_LIMIT. DINOv2 needs neither; DINOv3 needs both"""
        assert self.residual_scale == 1.0 and not self.score_shrink
        if not self.is_vit:
            return  # no residual stream or self-attention scores to fit
        enc = self.encoder

        def sum_squares(h: torch.Tensor) -> float:
            return float(((h - h.mean(-1, keepdim=True)) ** 2).sum(-1).max())

        squares, shrink = [], {}
        h = self.embed(x)
        for i, block in enumerate(enc.blocks):
            attn = block.attn
            squares.append(sum_squares(h))
            q, k, v = self.qkv(block, h)
            n, c = q.shape
            heads, d = attn.num_heads, c // attn.num_heads
            scores = (q * attn.scale).reshape(n, heads, d).transpose(0, 1) @ k.reshape(n, heads, d).permute(1, 2, 0)
            ratio = float(scores.abs().max()) / FP16_LIMIT
            if ratio > 1:
                shrink[i] = power_of_two_above(ratio)
            h = h + layer_scale(block, 1, attn.proj(attention(q, k, v, heads, attn.scale)))
            squares.append(sum_squares(h))
            h = h + layer_scale(block, 2, block.mlp(block.norm2(h)))
        squares.append(sum_squares(h))
        # Sums of squares shrink with the square of the scale
        self.residual_scale = power_of_two_above((max(squares) / FP16_LIMIT) ** 0.5)
        self.score_shrink = shrink
        logger.info(
            f"fp16 ranges: max LayerNorm sum of squares {max(squares):.3g}, residual scale {self.residual_scale:g}, "
            f"score shrink by block {shrink}"
        )

    def first_cross_attention(self, memory: torch.Tensor) -> torch.Tensor:
        cross = self.decoder_layers[0].multihead_attn
        heads = cross.num_heads
        v = F.linear(memory, *cross.projection(2))
        scores_t = F.linear(memory, self.first_scores_weight, self.first_scores_bias)  # (M, heads * 64)
        m = memory.shape[0]
        d = v.shape[-1] // heads
        n = scores_t.shape[-1] // heads
        scores = scores_t.reshape(m, heads, n).permute(1, 2, 0)  # (H, 64, M)
        vh = v.reshape(m, heads, d).transpose(0, 1)  # (H, M, d)
        out = torch.matmul(torch.softmax(scores, dim=-1), vh).transpose(0, 1).reshape(n, -1)
        return cross.out_proj(out)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        memory = self.encode(x)
        last = len(self.decoder_layers) - 1
        assert last > 0
        weights = None
        for i, layer in enumerate(self.decoder_layers):
            if i == 0:
                # As one row: the delegate lays out a constant (64, C) operand of an add wrongly
                attended = self.first_cross_attention(memory)
                h = layer.norm2((attended.reshape(1, -1) + self.first_x.reshape(1, -1)).reshape(attended.shape))
                h = layer.norm3(h + layer.ff_block(h))
            else:
                h, weights = layer(h, memory, need_weights=i == last)
        assert weights is not None
        # Prefix (CLS/register) tokens have no position, so they are left out and the rest renormalised
        w = weights[:, self.num_prefix_tokens :]
        centroids = torch.matmul(w, self.grid_xy) / w.sum(-1, keepdim=True)  # (64, 2)
        return self.head(self.norm(h)), centroids  # (64, 13), (64, 2)


def random_image(resolution: int) -> torch.Tensor:
    """Pixel values that fit uint8, as int32, which litert-torch can convert."""
    return torch.randint(0, 256, (1, resolution, resolution, 4), dtype=torch.int32)


def set_input_uint8(path: Path) -> None:
    """Rewrite the converted model's int32 input as uint8, in place in the flatbuffer."""
    buf = bytearray(path.read_bytes())
    model = tflite.Model.GetRootAsModel(buf, 0)
    graph = model.Subgraphs(0)
    index = int(graph.InputsAsNumpy()[0])
    consumers = []
    for i in range(graph.OperatorsLength()):
        op = graph.Operators(i)
        if index in op.InputsAsNumpy():
            code = model.OperatorCodes(op.OpcodeIndex())
            consumers.append(max(code.BuiltinCode(), code.DeprecatedBuiltinCode()))
    assert consumers == [tflite.BuiltinOperator.CAST], f"input feeds ops {consumers}, not one CAST"
    tensor = graph.Tensors(index)
    assert tensor.Type() == tflite.TensorType.INT32
    # The type field is a single byte stored in the tensor table (present, as INT32 is not the default)
    buf[tensor._tab.Pos + tensor._tab.Offset(6)] = tflite.TensorType.UINT8
    path.write_bytes(buf)


def first_conv(block: nn.Module) -> nn.Conv2d:
    """The conv that reads a timm MobileNet block's input"""
    name = type(block).__name__
    if name == "UniversalInvertedResidual":
        return block.dw_start.conv if not isinstance(block.dw_start, nn.Identity) else block.pw_exp.conv
    attr = {"EdgeResidual": "conv_exp", "ConvBnAct": "conv"}.get(name)
    if attr is None:
        raise ValueError(f"no known input conv in {name}")
    return getattr(block, attr)


def scale_input_channels(conv: nn.Conv2d, s: torch.Tensor) -> None:
    """Multiply the weights that read input channel i by s[i]"""
    if conv.groups == conv.in_channels and conv.groups > 1:  # depthwise: channel i in is channel i out
        conv.weight.mul_(s.view(-1, 1, 1, 1))
    else:
        assert conv.groups == 1
        conv.weight.mul_(s.view(1, -1, 1, 1))


@torch.no_grad()
def equalize_residual_streams(recognizer: ChessQueriesModel, images: torch.Tensor, batch: int = 32) -> None:
    """Rescale each channel of every encoder stage's residual stream to the same range on `images`.

    In timm's MobileNetV4 each stage starts with a block without a skip, whose output starts the
    stage's residual stream; each later block adds its projection to it. Channel i of the stream is
    divided by s[i] in every block's projection BatchNorm, and multiplied back by s[i] in every conv
    that reads the stream: the next blocks, the next stage's first block, and the memory projection
    if the stage is a feature level. Exact in float; per-channel INT8 weights are barely affected,
    while the per-tensor INT8 activations stop spending their range on a few large channels."""
    enc = recognizer.encoder
    feature_stages = {
        int(n.split(".")[1]): i for i, n in enumerate(enc.feature_info.module_name()) if n.startswith("blocks.")
    }
    stages = [
        i
        for i, stage in enumerate(enc.blocks)
        if len(stage) > 1
        and i + 1 < len(enc.blocks)
        and all(type(b).__name__ == "UniversalInvertedResidual" for b in stage)
        and not stage[0].has_skip
        and all(b.has_skip for b in stage[1:])
    ]
    absmax: dict[int, torch.Tensor] = {}

    def record(stage: int):
        def hook(_module: nn.Module, _inputs: Any, out: torch.Tensor) -> None:
            m = out.abs().amax(dim=(0, 2, 3))
            absmax[stage] = torch.maximum(absmax[stage], m) if stage in absmax else m

        return hook

    handles = [b.register_forward_hook(record(i)) for i in stages for b in enc.blocks[i]]
    normalize = RGBANormalize()
    probe = normalize(images[:8])
    before = recognizer(probe)
    for start in range(0, len(images), batch):
        enc(normalize(images[start : start + batch]))
    for h in handles:
        h.remove()
    for i in stages:
        s = (absmax[i] / absmax[i].max()).clamp(min=1e-3)
        for b in enc.blocks[i]:
            b.pw_proj.bn.weight.div_(s)
            b.pw_proj.bn.bias.div_(s)
        for b in list(enc.blocks[i])[1:] + [enc.blocks[i + 1][0]]:
            scale_input_channels(first_conv(b), s)
        if i in feature_stages:
            scale_input_channels(recognizer.memory_proj[feature_stages[i]], s)
        logger.info(f"equalized stage {i}'s stream: channel ranges spread {float(1 / s.min()):.1f}x")
    diff = float((recognizer(probe) - before).abs().max())
    logger.info(f"equalization: max |logit diff| {diff:.2e}")
    assert diff < 1e-3


def build_model(ckpt: Path, calibration: torch.Tensor | None = None) -> tuple[BrowserModel, int]:
    """The browser wrapper around the checkpoint, attention rewritten for the GPU delegate.
    With calibration images, a CNN encoder's residual streams are equalized for INT8."""
    resolution = int(read_safetensors_metadata(ckpt)["resolution"])
    recognizer = load_safetensors_model(ckpt, device="cpu").float()
    if calibration is not None and not recognizer.is_vit:
        equalize_residual_streams(recognizer, calibration)
    if recognizer.is_vit:
        grids = [bake_pos_embed(recognizer.encoder, resolution)]
    elif recognizer.fpn_fuse:
        # FPN fusion merges stride-32 into stride-16, leaving a single finer grid
        grids = [resolution // recognizer.encoder.feature_info.reduction()[0]]
    else:
        # The CNN memory is the stride-16 map's cells, then the stride-32 map's (coarsest last)
        grids = [resolution // r for r in recognizer.encoder.feature_info.reduction()]
    cells = []
    for grid in grids:
        centres = (torch.arange(grid, dtype=torch.float32) + 0.5) / grid
        ys, xs = torch.meshgrid(centres, centres, indexing="ij")
        cells.append(torch.stack([xs.flatten(), ys.flatten()], dim=-1))  # row-major, as the tokens
    grid_xy = torch.cat(cells)
    rewritten = ChessQueries2D(recognizer, grid_xy, resolution)
    model = BrowserModel(rewritten).eval()
    reference = BrowserModel(ReferenceModel(recognizer, grid_xy)).eval()

    sample = random_image(resolution)
    rewritten.fit_fp16(model.normalize(sample))
    with torch.no_grad():
        diffs = [float((r - m).abs().max()) for r, m in zip(reference(sample), model(sample))]
    logger.info(f"2D rewrite: max |prob diff| {diffs[0]:.2e}, max |centroid diff| {diffs[1]:.2e}")
    assert max(diffs) < 1e-4
    return model, resolution


def load_calibration(path: Path, resolution: int, count: int) -> torch.Tensor:
    """`count` images (all if fewer) from a make_calibration_images.py .npy, as int32 RGBA"""
    images = np.load(path)
    assert images.dtype == np.uint8 and images.shape[1:] == (resolution, resolution, 4), images.shape
    picked = np.random.default_rng(0).permutation(len(images))[:count]
    return torch.from_numpy(images[np.sort(picked)].astype(np.int32))


class Int8Quantizer(pt2e_quantizer.PT2EQuantizer):
    """litert-torch's PT2E quantizer, plus the encoder's residual adds.

    Its add annotator finds adds by their source_fn_stack metadata, which torch.export (2.14+) no
    longer records, so no add is annotated, and each residual add runs in float between a
    DEQUANTIZE and a QUANTIZE. Adds of two 4D (feature map) tensors are annotated here; the
    decoder's adds feed float LayerNorms, so they are left float."""

    def annotate(self, model: torch.fx.GraphModule) -> torch.fx.GraphModule:
        model = super().annotate(model)
        act = self.global_config.input_activation
        for node in model.graph.nodes:
            if node.target != torch.ops.aten.add.Tensor or "quantization_annotation" in node.meta:
                continue
            args = node.args[:2]
            if all(isinstance(a, torch.fx.Node) and a.meta["val"].dim() == 4 for a in args):
                node.meta["quantization_annotation"] = QuantizationAnnotation(
                    input_qspec_map={a: act for a in args}, output_qspec=act, _annotated=True
                )
        return model


def convert_int8(model: BrowserModel, sample: tuple[torch.Tensor], calibration: torch.Tensor) -> Any:
    """Full static INT8 via PT2E: per-channel symmetric int8 weights, per-tensor int8 activations
    observed on the calibration images. Ops the quantizer has no int8 pattern for (LayerNorm,
    softmax, attention matmuls) stay float, with quantize/dequantize around them."""
    quantizer = Int8Quantizer().set_global(pt2e_quantizer.get_symmetric_quantization_config(is_per_channel=True))
    exported = torch.export.export(model, sample).module()
    prepared = quantize_pt2e.prepare_pt2e(exported, quantizer)
    with torch.no_grad():
        for image in calibration:
            prepared(image[None])
    converted = quantize_pt2e.convert_pt2e(prepared, fold_quantize=False)
    return litert_torch.convert(converted, sample, quant_config=QuantConfig(pt2e_quantizer=quantizer))


def main() -> None:
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--int8", type=Path, metavar="CALIBRATION", help="full static INT8, calibrated on this .npy")
    p.add_argument("--calibration-images", type=int, default=256, help="how many calibration images to use")
    args = p.parse_args()
    out: Path = args.output

    calibration = None
    if args.int8 is not None:
        resolution = int(read_safetensors_metadata(args.checkpoint)["resolution"])
        calibration = load_calibration(args.int8, resolution, args.calibration_images)
    model, resolution = build_model(args.checkpoint, calibration)
    sample = (random_image(resolution),)
    start = time.time()
    if calibration is not None:
        edge = convert_int8(model, sample, calibration)
    else:
        edge = litert_torch.convert(model, sample, quant_config=quant_recipes.full_weight_only_recipe())
    out.parent.mkdir(parents=True, exist_ok=True)
    edge.export(str(out))
    set_input_uint8(out)
    logger.info(f"-> {out} ({out.stat().st_size / 1e6:.1f} MB) in {time.time() - start:.0f}s")

    with torch.no_grad():
        expected = [t.numpy() for t in model(*sample)]
    interpreter = Interpreter(model_path=str(out))
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()[0]
    assert input_details["dtype"] == np.uint8
    interpreter.set_tensor(input_details["index"], sample[0].numpy().astype(np.uint8))
    interpreter.invoke()
    # Output order is up to the converter, so match the outputs by shape
    actual = {tuple(d["shape"]): interpreter.get_tensor(d["index"]) for d in interpreter.get_output_details()}
    probs, centroids = actual[expected[0].shape], actual[expected[1].shape]
    prob_diff = float(np.abs(expected[0] - probs).max())
    logger.info(
        f"max |prob diff| vs torch: {prob_diff}, "
        f"argmax agree: {float((expected[0].argmax(-1) == probs.argmax(-1)).mean())}, "
        f"max |centroid diff|: {float(np.abs(expected[1] - centroids).max())}"
    )
    # Only logged for full INT8, which is calibrated on board images and not on this random one
    if calibration is None and prob_diff > MAX_PROB_DIFF:
        raise RuntimeError(f"{out} does not match PyTorch: max |prob diff| {prob_diff:.3g} > {MAX_PROB_DIFF}")


if __name__ == "__main__":
    main()

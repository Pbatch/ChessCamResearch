"""export/export_litert.py, in its own environment: uv run --project export pytest export/tests"""

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from camera_chess.chessqueries.models.browser import RGBANormalize
from export import export_litert
from tests.checkpoints import CNN, DINOV3, VIT, write_checkpoint

MODELS = [(CNN, True), (CNN, False), (VIT, False), (DINOV3, False)]


def _pixels(count: int = 1) -> np.ndarray:
    return np.random.default_rng(0).integers(0, 256, (count, 64, 64, 4), np.uint8)


def _expected(model, pixels: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return model(RGBANormalize()(torch.from_numpy(pixels))).softmax(-1).numpy()


@pytest.mark.parametrize("shrink", [1.0, 8.0])
def test_attention_matches_pytorch(shrink):
    torch.manual_seed(0)
    q, k, v = torch.randn(5, 32) * 4, torch.randn(9, 32) * 4, torch.randn(9, 32)

    def split(t):
        return t.reshape(-1, 4, 8).transpose(0, 1)

    expected = F.scaled_dot_product_attention(split(q), split(k), split(v)).transpose(0, 1).reshape(5, 32)
    actual = export_litert.attention(q, k, v, heads=4, scale=8**-0.5, shrink=shrink)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize(("ratio", "power"), [(0.0, 1), (0.3, 1), (1.0, 1), (1.1, 2), (4.0, 4), (4.1, 8)])
def test_power_of_two_above(ratio, power):
    assert export_litert.power_of_two_above(ratio) == power


@pytest.mark.parametrize(("encoder", "fpn_fuse"), MODELS)
def test_the_rewritten_model_matches_the_original(tmp_path, encoder, fpn_fuse):
    checkpoint = tmp_path / "model.safetensors"
    original = write_checkpoint(checkpoint, encoder, fpn_fuse=fpn_fuse)
    model, resolution = export_litert.build_model(checkpoint)
    assert resolution == 64
    pixels = _pixels()
    with torch.no_grad():
        probs, centroids = model(torch.from_numpy(pixels.astype(np.int32)))
    np.testing.assert_allclose(probs.numpy(), _expected(original, pixels), atol=1e-4)
    assert centroids.shape == (1, 64, 2) and 0 < centroids.min() and centroids.max() < 1


def test_large_activations_are_scaled_into_fp16_range_without_changing_the_output(tmp_path, monkeypatch):
    checkpoint = tmp_path / "model.safetensors"
    original = write_checkpoint(checkpoint, DINOV3)
    # A lower limit stands in for the large activations of trained DINOv3 weights
    monkeypatch.setattr(export_litert, "FP16_LIMIT", 32.0)
    with torch.no_grad():
        original.encoder.patch_embed.proj.weight.mul_(20)
        original.encoder.blocks[0].attn.qkv.weight.mul_(20)
    monkeypatch.setattr(export_litert, "load_safetensors_model", lambda *_args, **_kwargs: original)
    model, _ = export_litert.build_model(checkpoint)  # checks the outputs against the original's
    assert model.model.residual_scale > 1
    assert 0 in model.model.score_shrink


def test_equalizing_evens_out_channel_ranges_and_keeps_the_output(tmp_path):
    model = write_checkpoint(tmp_path / "model.safetensors", CNN, fpn_fuse=True)
    images = torch.from_numpy(_pixels(8).astype(np.int32))
    normalized = RGBANormalize()(images)
    streams: dict[int, list[torch.Tensor]] = {}
    for i, stage in enumerate(model.encoder.blocks):
        if not all(getattr(block, "has_skip", False) for block in stage[1:]):
            continue  # no one stream runs through it
        for block in stage:
            block.register_forward_hook(lambda _m, _i, out, i=i: streams.setdefault(i, []).append(out))

    def spread() -> dict[int, float]:
        """Largest over smallest channel range of each stage's stream"""
        streams.clear()
        model.encoder(normalized)
        ranges = {i: torch.stack([o.abs().amax((0, 2, 3)) for o in outs]).amax(0) for i, outs in streams.items()}
        return {i: float(r.max() / r.min()) for i, r in ranges.items()}

    with torch.no_grad():
        before, expected = spread(), model(normalized)
        export_litert.equalize_residual_streams(model, images)
        after = spread()
        torch.testing.assert_close(model(normalized), expected, atol=1e-3, rtol=0)
    equalized = [i for i in after if after[i] < 1.01]
    assert equalized and all(before[i] > 1.5 for i in equalized)


def test_calibration_images_are_checked_and_sampled(tmp_path):
    path = tmp_path / "calibration.npy"
    images = _pixels(6)
    np.save(path, images)
    picked = export_litert.load_calibration(path, 64, 4)
    assert picked.shape == (4, 64, 64, 4) and picked.dtype == torch.int32
    assert len(export_litert.load_calibration(path, 64, 100)) == 6
    with pytest.raises(AssertionError):
        export_litert.load_calibration(path, 128, 4)

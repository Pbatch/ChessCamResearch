"""scripts/export_tensorrt.py: the ONNX graph TensorRT is given matches the PyTorch model."""

import numpy as np
import onnxruntime as ort
import pytest
import torch

from camera_chess.chessqueries.models.browser import RGBANormalize
from scripts.export_tensorrt import export
from tests.checkpoints import CNN, SHORT_DINOV3, VIT, write_checkpoint


@pytest.mark.slow
@pytest.mark.parametrize(("encoder", "fpn_fuse"), [(CNN, True), (CNN, False), (VIT, False), (SHORT_DINOV3, False)])
def test_the_onnx_model_matches_pytorch(tmp_path, encoder, fpn_fuse):
    checkpoint, output = tmp_path / "model.safetensors", tmp_path / "out" / "model.onnx"
    model = write_checkpoint(checkpoint, encoder, fpn_fuse=fpn_fuse)
    export(checkpoint, output, batch=2, device="cpu")

    session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    (image,), (probs,) = session.get_inputs(), session.get_outputs()
    # Every shape is fixed, which TensorRT needs to take the whole graph
    assert (image.name, image.type, image.shape) == ("image", "tensor(uint8)", [2, 64, 64, 4])
    assert (probs.name, probs.type, probs.shape) == ("probs", "tensor(float)", [2, 64, 13])

    pixels = np.random.default_rng(0).integers(0, 256, (2, 64, 64, 4), np.uint8)
    actual = np.asarray(session.run(None, {"image": pixels})[0])
    with torch.no_grad():
        expected = model(RGBANormalize()(torch.from_numpy(pixels))).softmax(-1).numpy()
    assert np.ptp(expected, axis=0).max() > 1e-3  # the two boards differ, so mixing them up would show
    np.testing.assert_allclose(actual, expected, atol=1e-4)

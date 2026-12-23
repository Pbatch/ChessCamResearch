"""Unit tests for scripts/pack_datasets.py, scripts/export_onnx.py, and scripts/eval_cross_dataset.py."""

from __future__ import annotations

import hashlib
import io
import tarfile
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from scripts.eval_cross_dataset import _band_names, _bucketize, _quantile
from scripts.export_onnx import BrowserModel, store_weights_fp16
from scripts.pack_datasets import HashingWriter, add_bytes, shrink


def test_pack_datasets_shrink_resizes_png_and_reuses_cache(tmp_path: Path) -> None:
    src = tmp_path / "src.png"
    cached = tmp_path / "cache" / "src.jpg"
    Image.new("RGB", (200, 100), color=(10, 20, 30)).save(src)

    data1 = shrink((src, cached, 50, 85))
    assert cached.is_file()
    with Image.open(io.BytesIO(data1)) as out:
        assert out.format == "JPEG"
        assert out.size == (100, 50)

    # Cache hit returns the exact cached bytes when mtime matches
    cached.write_bytes(b"cached-sentinel")
    src_mtime = src.stat().st_mtime_ns
    import os

    os.utime(cached, ns=(src_mtime, src_mtime))
    assert shrink((src, cached, 50, 85)) == b"cached-sentinel"


def test_pack_datasets_shrink_keeps_small_jpeg_bytes_verbatim(tmp_path: Path) -> None:
    src = tmp_path / "small.jpg"
    cached = tmp_path / "cache" / "small.jpg"
    Image.new("RGB", (32, 32), color=(40, 50, 60)).save(src, format="JPEG", quality=90)
    orig = src.read_bytes()

    data = shrink((src, cached, 64, 80))
    assert data == orig


def test_pack_datasets_hashing_writer_and_add_bytes(tmp_path: Path) -> None:
    tar_path = tmp_path / "out.tar"
    with tar_path.open("wb") as raw:
        writer = HashingWriter(raw)
        with tarfile.open(fileobj=writer, mode="w") as tar:  # ty: ignore[no-matching-overload]
            add_bytes(tar, "a/b.txt", b"hello", mtime=123456)
    assert writer.digest.hexdigest() == hashlib.sha256(tar_path.read_bytes()).hexdigest()
    with tarfile.open(tar_path, "r") as tar:
        member = tar.getmember("a/b.txt")
        assert member.mtime == 123456
        extracted = tar.extractfile(member)
        assert extracted is not None and extracted.read() == b"hello"


def test_export_onnx_browser_model_outputs_probabilities() -> None:
    class DummyModel(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            assert x.shape == (1, 3, 16, 16)
            return torch.zeros(1, 64, 13, dtype=x.dtype)

    wrapper = BrowserModel(DummyModel(), dtype=torch.float32).eval()
    rgba = torch.full((1, 16, 16, 4), 128.0)
    probs = wrapper(rgba)
    assert probs.shape == (1, 64, 13)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(1, 64), atol=1e-5)


def test_export_onnx_store_weights_fp16_casts_float_initializers(tmp_path: Path) -> None:
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    w = np.array([1.5, -2.25, 0.5], dtype=np.float32)
    init = numpy_helper.from_array(w, name="w")
    node = helper.make_node("Identity", ["w"], ["y"])
    graph = helper.make_graph(
        [node],
        "g",
        [],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [3])],
        initializer=[init],
    )
    model_path = tmp_path / "m.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), str(model_path))

    store_weights_fp16(model_path)
    loaded = onnx.load(str(model_path))
    assert loaded.graph.initializer[0].data_type == TensorProto.FLOAT16
    assert loaded.graph.initializer[0].name == "w_fp16"
    assert loaded.graph.node[0].op_type == "Cast"
    assert list(loaded.graph.node[0].input) == ["w_fp16"]
    assert list(loaded.graph.node[0].output) == ["w"]


def test_eval_cross_dataset_bucketing_helpers() -> None:
    assert _quantile([10.0, 20.0, 30.0, 40.0], 0.5) == 30.0
    assert _band_names(2) == ["low", "high"]
    assert _band_names(3) == ["low", "medium", "high"]
    assert _band_names(4) == ["band0", "band1", "band2", "band3"]

    banding = _bucketize([5.0, 10.0, 15.0, 25.0], [20.0, 10.0])
    assert banding.band_order == ["low", "medium", "high"]
    assert banding.per_value == ["low", "medium", "medium", "high"]
    assert pytest.approx(_quantile([1.0, 2.0, 3.0], 0.0)) == 1.0

"""Tests for scripts.calibrate_temperature."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from camera_chess.chessqueries.models.checkpoint import FORMAT_NAME, REQUIRED_METADATA, read_safetensors_metadata
from scripts.calibrate_temperature import bake_temperature


def _make_dummy_ckpt(path: Path) -> dict[str, torch.Tensor]:
    torch.manual_seed(0)
    state = {
        "head.weight": torch.randn(13, 32),
        "head.bias": torch.randn(13),
        "other": torch.randn(4, 4),
    }
    meta = {k: "false" for k in REQUIRED_METADATA}
    meta["format"] = FORMAT_NAME
    meta["resolution"] = "320"
    save_file(state, str(path), metadata=meta)
    return state


def test_bake_temperature_scales_logits_and_preserves_argmax(tmp_path: Path) -> None:
    src = tmp_path / "raw.safetensors"
    dst = tmp_path / "cal.safetensors"
    raw_state = _make_dummy_ckpt(src)

    temp = 1.78
    meta = bake_temperature(src, dst, temp)
    assert float(meta["calibrated_temperature"]) == pytest.approx(temp, rel=1e-5)
    assert read_safetensors_metadata(dst)["calibrated_temperature"] == meta["calibrated_temperature"]

    from safetensors.torch import load_file

    cal_state = load_file(str(dst))
    x = torch.randn(8, 64, 32)
    raw_logits = x @ raw_state["head.weight"].T + raw_state["head.bias"]
    cal_logits = x @ cal_state["head.weight"].T + cal_state["head.bias"]

    assert torch.allclose(cal_logits, raw_logits / temp, atol=1e-5)
    assert torch.equal(cal_logits.argmax(-1), raw_logits.argmax(-1))
    assert torch.equal(cal_state["other"], raw_state["other"])


def test_bake_temperature_refuses_double_calibration_without_force(tmp_path: Path) -> None:
    src = tmp_path / "raw.safetensors"
    cal = tmp_path / "cal.safetensors"
    _make_dummy_ckpt(src)
    bake_temperature(src, cal, 1.5)

    with pytest.raises(ValueError, match="already calibrated"):
        bake_temperature(cal, cal, 1.2)

    meta = bake_temperature(cal, cal, 1.2, force=True)
    assert float(meta["calibrated_temperature"]) == pytest.approx(1.8, rel=1e-5)

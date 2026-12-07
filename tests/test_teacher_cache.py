"""Unit tests for homography-warped attention and clean-teacher distillation cache."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from camera_chess.chessqueries.core import Board, Piece, Split
from camera_chess.chessqueries.data.base import BoardImageDataset, BoardSample, DatasetName
from camera_chess.chessqueries.data.gpu_augment import (
    GpuAugment,
    sample_homographies,
    warp,
    warp_attention,
)
from camera_chess.chessqueries.data.transforms import Augment
from camera_chess.chessqueries.train.lit import LitChessQueriesModel
from camera_chess.chessqueries.train.teacher_cache import (
    CachedTeacherDataset,
    cache_is_complete,
    student_attention_grid_size,
)
from camera_chess.chessqueries.train.training_job import TrainingConfig
from camera_chess.config import get_config


def _blob(size: int, cx_norm: float, cy_norm: float, sigma_norm: float = 0.05) -> torch.Tensor:
    ys = torch.linspace(0.0, 1.0, size)
    xs = torch.linspace(0.0, 1.0, size)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    g = torch.exp(-((xx - cx_norm) ** 2 + (yy - cy_norm) ** 2) / (2 * sigma_norm**2))
    return g / g.sum()


def _centroid(grid: torch.Tensor) -> tuple[float, float]:
    h, w = grid.shape
    ys = torch.linspace(0.0, 1.0, h)
    xs = torch.linspace(0.0, 1.0, w)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    total = grid.sum().clamp_min(1e-8)
    return float((grid * xx).sum() / total), float((grid * yy).sum() / total)


def test_warp_attention_matches_image_homography() -> None:
    """A blob warped at 320px and its 20x20 attention map warped via warp_attention land at the same coordinates."""
    torch.manual_seed(42)
    img_size = 320
    grid_size = 20
    cx, cy = 0.35, 0.62

    img = _blob(img_size, cx, cy)[None, None, :, :].expand(4, 3, img_size, img_size).clone()
    attn = _blob(grid_size, cx, cy)[None, None, :, :].expand(4, 64, grid_size, grid_size).clone()

    homographies = sample_homographies(4, img_size, img_size, Augment.GEOMETRIC_MILD, torch.device("cpu"))
    warped_img = warp(img, homographies)
    warped_attn = warp_attention(attn, homographies, (img_size, img_size))

    # Every square's attention map stays a valid probability distribution summing to 1
    assert torch.allclose(warped_attn.sum(dim=(-2, -1)), torch.ones(4, 64), atol=1e-5)

    for b in range(4):
        ix, iy = _centroid(warped_img[b, 0])
        ax, ay = _centroid(warped_attn[b, 0])
        assert abs(ix - ax) < 0.03
        assert abs(iy - ay) < 0.03


def test_student_attention_grid_size() -> None:
    assert student_attention_grid_size("mobilenetv4_conv_medium.e250_r384_in12k_ft_in1k", 320) == 20
    assert student_attention_grid_size("vit_small_patch16_dinov3.lvd1689m", 448) == 28


def test_training_config_validates_teacher_cache_requires_gpu_augment_for_attn() -> None:
    TrainingConfig(
        dataset="/datasets/d.tar",
        run_name="ok",
        teacher_cache="/teacher-cache/c",
        attn_distill_weight=1.0,
        gpu_augment=True,
    )
    with pytest.raises(ValueError, match="gpu_augment"):
        TrainingConfig(
            dataset="/datasets/d.tar",
            run_name="bad",
            teacher_cache="/teacher-cache/c",
            attn_distill_weight=1.0,
            gpu_augment=False,
        )


def test_cached_teacher_dataset_and_training_step(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """CachedTeacherDataset streams memmapped logits+attn, GpuAugment warps attn, and training_step backprops."""
    import cv2

    data_root = tmp_path / "data"
    img_dir = data_root / "chesscam"
    img_dir.mkdir(parents=True)
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    get_config.cache_clear()

    samples: list[BoardSample] = []
    index: dict[str, int] = {}
    empty_board = Board(tuple(Piece.EMPTY for _ in range(64)))
    for i in range(4):
        p = img_dir / f"img_{i}.jpg"
        cv2.imwrite(str(p), np.full((64, 64, 3), 120 + i * 10, dtype=np.uint8))
        samples.append(
            BoardSample(
                image_path=p, board=empty_board, dataset=DatasetName.CHESSCAM, sample_id=str(i), split=Split.TRAIN
            )
        )
        index[f"chesscam/img_{i}.jpg"] = i

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    rng = np.random.default_rng(0)
    logits = rng.standard_normal((4, 64, 13)).astype(np.float16)
    attn = rng.uniform(0.1, 1.0, size=(4, 64, 14, 14)).astype(np.float32)
    attn /= attn.sum(axis=(-2, -1), keepdims=True)
    np.save(cache_dir / "logits.npy", logits)
    np.save(cache_dir / "attn.npy", attn.astype(np.float16))
    (cache_dir / "index.json").write_text(json.dumps(index))
    (cache_dir / "meta.json").write_text(
        json.dumps({"teacher": "t", "teacher_resolution": 224, "attn_grid_size": 14, "num_samples": 4})
    )
    assert cache_is_complete(cache_dir, require_attn=True)

    part = BoardImageDataset(samples, uint8=True)
    ds = CachedTeacherDataset([part], cache_dir, require_attn=True, expected_attn_size=14)
    assert len(ds) == 4

    # Batch 2 samples through GpuAugment + warp_attention + LitChessQueriesModel.training_step
    items = [ds[0], ds[1]]
    x_u8 = torch.stack([it[0] for it in items])
    y = torch.stack([it[1] for it in items])
    t_logits = torch.stack([it[2] for it in items])
    t_attn = torch.stack([it[3] for it in items])

    aug = GpuAugment(Augment.GEOMETRIC_MILD)
    x_aug, homographies = aug.forward_with_homography(x_u8, train=True)
    assert homographies is not None
    t_attn_w = warp_attention(t_attn, homographies, (x_u8.shape[-1], x_u8.shape[-2]))

    # Resize to 224 so MobileNetV4 stride-16 grid is 14x14 matching expected_attn_size=14
    x_224 = torch.nn.functional.interpolate(x_aug, size=(224, 224), mode="bilinear", align_corners=False)
    lit = LitChessQueriesModel(
        encoder_name="mobilenetv4_conv_small.e2400_r224_in1k",
        freeze_encoder=True,
        decoder_layers=1,
        distill_weight=1.0,
        attn_distill_weight=1.0,
    )
    monkeypatch.setattr(lit, "log", lambda *a, **kw: None)
    loss = lit.training_step((x_224, y, t_logits, t_attn_w), 0)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in lit.model.parameters() if p.requires_grad)
    get_config.cache_clear()

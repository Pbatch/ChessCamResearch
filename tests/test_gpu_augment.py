"""GPU batch augmentation: the warp maths, and that it matches the CPU presets it replaces."""

from unittest.mock import Mock

import pytest
import torch

from camera_chess.chessqueries.data.gpu_augment import (
    GpuAugment,
    SquareUint8Pair,
    _homography,
    colour_jitter,
    resize_homographies,
    sample_homographies,
    sample_jitter,
    square_uint8,
    warp,
)
from camera_chess.chessqueries.data.transforms import Augment, build_transform
from camera_chess.chessqueries.train.lit import JointDataModule, TeacherStudentBatch


def _image(size: int = 96, seed: int = 0) -> torch.Tensor:
    torch.manual_seed(seed)
    return torch.randint(0, 256, (3, size, size), dtype=torch.uint8)


def test_homography_maps_the_four_points() -> None:
    src = torch.tensor([[[0.0, 0], [99, 0], [99, 79], [0, 79]]])
    dst = torch.tensor([[[5.0, 3], [90, 8], [97, 70], [2, 75]]])
    h = _homography(src, dst)
    mapped = torch.cat([src, torch.ones(1, 4, 1)], dim=2) @ h.transpose(1, 2)
    assert torch.allclose(mapped[..., :2] / mapped[..., 2:], dst, atol=1e-3)


def test_identity_warp_keeps_the_image() -> None:
    x = _image().float()[None] / 255
    assert torch.allclose(warp(x, torch.eye(3)[None]), x, atol=1e-5)


def test_eval_only_normalises_like_the_cpu_pipeline() -> None:
    raw = _image(200)
    gpu = GpuAugment(Augment.GEOMETRIC_MILD)(square_uint8(96)(raw)[None], train=False)[0]
    cpu = build_transform(96, train=False)(raw.float())
    # The only difference is resizing uint8 rather than float
    assert (gpu - cpu).abs().mean() < 0.02


def test_none_preset_does_not_augment_in_training() -> None:
    x = _image()[None]
    aug = GpuAugment(Augment.NONE)
    assert torch.equal(aug(x, train=True), aug(x, train=False))


def _black_share(images: torch.Tensor) -> float:
    return float((images.abs().sum(1) < 1e-6).float().mean())


@pytest.mark.parametrize("preset", [Augment.GEOMETRIC_MILD, Augment.GEOMETRIC])
def test_geometric_coverage_matches_the_cpu_preset(preset: Augment) -> None:
    """Over many draws, the share of black fill should match torchvision's version"""
    torch.manual_seed(0)
    white = torch.ones(400, 3, 64, 64)
    gpu = _black_share(warp(white, sample_homographies(400, 64, 64, preset, "cpu")))
    cpu_tf = build_transform(64, train=True, augment=preset).transforms
    geometric = [t for t in cpu_tf if type(t).__name__ in {"RandomApply", "RandomPerspective", "RandomAffine"}]
    cpu_images = []
    for image in white:
        for t in geometric:
            image = t(image)
        cpu_images.append(image)
    cpu = _black_share(torch.stack(cpu_images))
    assert cpu > 0.02
    assert abs(gpu - cpu) / cpu < 0.2, (gpu, cpu)


def test_colour_jitter_stays_in_range_and_varies() -> None:
    torch.manual_seed(0)
    x = torch.rand(64, 3, 16, 16)
    out = colour_jitter(x)
    assert out.min() >= 0 and out.max() <= 1
    # Brightness alone moves the mean by up to 20%
    ratio = out.mean(dim=(1, 2, 3)) / x.mean(dim=(1, 2, 3))
    assert ratio.min() < 0.95 and ratio.max() > 1.05


def test_datamodule_hook_augments_only_in_training() -> None:
    dm = JointDataModule((), resolution=32, batch_size=2, workers=0, augment=Augment.GEOMETRIC_MILD)
    x = torch.full((2, 3, 32, 32), 128, dtype=torch.uint8)
    y = torch.zeros(2, 64, dtype=torch.long)
    dm.trainer = Mock(training=False)
    evaluated, labels = dm.on_after_batch_transfer((x, y), 0)
    assert evaluated.dtype == torch.float32 and labels is y
    assert torch.allclose(evaluated[0], evaluated[1])
    torch.manual_seed(0)
    dm.trainer = Mock(training=True)
    trained, _ = dm.on_after_batch_transfer((x, y), 0)
    assert not torch.allclose(trained, evaluated)


def test_square_uint8_skips_resize_when_already_square() -> None:
    x = _image(96)
    assert square_uint8(96)(x) is x


def test_image_cache_redirects_matching_samples(tmp_path, monkeypatch) -> None:
    from camera_chess.chessqueries.core import Board
    from camera_chess.chessqueries.data.base import BoardImageDataset, BoardSample, DatasetName
    from camera_chess.config import get_config

    data_root = tmp_path / "data"
    cache_root = tmp_path / "cache"
    raw_img = data_root / "chesscog" / "render" / "train" / "0001.png"
    raw_img.parent.mkdir(parents=True)
    raw_img.write_bytes(b"raw")
    cached_img = cache_root / "chesscog" / "render" / "train" / "0001.jpg"
    cached_img.parent.mkdir(parents=True)
    cached_img.write_bytes(b"cached")
    uncached_img = data_root / "chesscog" / "render" / "train" / "0002.png"
    uncached_img.write_bytes(b"raw2")

    monkeypatch.setenv("DATA_ROOT", str(data_root))
    get_config.cache_clear()
    try:
        board = Board.from_fen("8/8/8/8/8/8/8/8")
        ds = BoardImageDataset(
            [
                BoardSample(raw_img, board, DatasetName.CHESSCOG, "1"),
                BoardSample(uncached_img, board, DatasetName.CHESSCOG, "2"),
            ]
        )
        dm = JointDataModule((), resolution=32, batch_size=2, workers=0, image_cache=cache_root)
        dm._apply_image_cache([ds])
        assert ds.samples[0].image_path == cached_img
        assert ds.samples[1].image_path == uncached_img
    finally:
        get_config.cache_clear()


def _smooth_image(size: int) -> torch.Tensor:
    """A low-frequency uint8 image, so resizing it barely changes it and two resize orders can be compared"""
    ys, xs = torch.meshgrid(torch.linspace(0, 1, size), torch.linspace(0, 1, size), indexing="ij")
    channels = [torch.sin(3 * xs + 1), torch.cos(2 * ys), torch.sin(2 * (xs + ys))]
    return ((torch.stack(channels) + 1) * 127.5).round().to(torch.uint8)


def test_resize_homographies_maps_pixel_centres_between_sizes() -> None:
    torch.manual_seed(0)
    h = sample_homographies(4, 96, 96, Augment.GEOMETRIC, "cpu")
    moved = resize_homographies(h, (96, 96), (64, 64))
    src = torch.rand(4, 10, 2) * 95

    def apply(m, p):
        q = torch.cat([p, torch.ones(*p.shape[:-1], 1)], -1) @ m.transpose(1, 2)
        return q[..., :2] / q[..., 2:]

    def to_small(p):
        return (p + 0.5) * 64 / 96 - 0.5

    assert torch.allclose(apply(moved, to_small(src)), to_small(apply(h, src)), atol=1e-3)


def test_shared_jitter_draws_give_both_sizes_the_same_jitter() -> None:
    torch.manual_seed(0)
    big = torch.rand(8, 3, 1, 1).expand(8, 3, 32, 32)
    small = big[..., :16, :16]
    draws = sample_jitter(8, "cpu")
    assert torch.allclose(colour_jitter(big, draws)[..., :16, :16], colour_jitter(small, draws))


def test_forward_pair_gives_the_student_the_teachers_view_resized_once() -> None:
    raw = _smooth_image(160)[None].expand(4, -1, -1, -1)
    pair = SquareUint8Pair(96, 64)
    teacher_u8, student_u8 = (torch.stack(t) for t in zip(*[pair(img) for img in raw]))
    assert teacher_u8.shape[-1] == 96 and student_u8.shape[-1] == 64
    torch.manual_seed(0)
    xt, xs = GpuAugment(Augment.GEOMETRIC_MILD).forward_pair(teacher_u8, student_u8, train=True)
    shrunk = torch.nn.functional.interpolate(xt, size=(64, 64), mode="bilinear", antialias=True)
    inside = (xs.abs().sum(1) > 1e-3) & (shrunk.abs().sum(1) > 1e-3)
    inside[:, :4], inside[:, -4:], inside[:, :, :4], inside[:, :, -4:] = False, False, False, False
    # Same homography and jitter: away from the black fill's edge, the two views agree
    assert (xs - shrunk).abs().amax(1)[inside].mean() < 0.05
    # And the batch is really augmented
    assert not torch.allclose(xs[0], xs[1])


def test_datamodule_hook_pairs_teacher_and_student_batches() -> None:
    dm = JointDataModule(
        (),
        resolution=48,
        batch_size=2,
        workers=0,
        augment=Augment.GEOMETRIC_MILD,
        student_resolution=32,
    )
    xt = torch.full((2, 3, 48, 48), 128, dtype=torch.uint8)
    xs = torch.full((2, 3, 32, 32), 128, dtype=torch.uint8)
    y = torch.zeros(2, 64, dtype=torch.long)
    dm.trainer = Mock(training=True)
    batch = dm.on_after_batch_transfer(([xt, xs], y), 0)
    assert isinstance(batch, TeacherStudentBatch)
    assert batch.teacher.shape[-1] == 48 and batch.student.shape[-1] == 32 and batch.labels is y
    # Validation batches load at the student's size only and pass through as before
    dm.trainer = Mock(training=False)
    evaluated, labels = dm.on_after_batch_transfer((xs, y), 0)
    assert evaluated.shape[-1] == 32 and labels is y


def test_student_resolution_needs_a_live_teacher(tmp_path) -> None:
    with pytest.raises(ValueError, match="teacher_cache"):
        JointDataModule((), resolution=48, batch_size=2, workers=0, teacher_cache=tmp_path, student_resolution=32)
    # The same size as the teacher's means no second copy
    assert JointDataModule((), resolution=48, batch_size=2, workers=0, student_resolution=48).student_resolution is None

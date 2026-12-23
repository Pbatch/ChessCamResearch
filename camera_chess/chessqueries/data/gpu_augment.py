"""Training augmentation on the GPU, a batch at a time.

The CPU presets in `transforms` make four float32 passes over every 644px image in a loader
worker, which caps a few CPUs at ~150 img/s, below what an A100 trains ViT-S at. Here workers only
decode and resize (`square_uint8`), and `GpuAugment` does the rest on the GPU: the rotation,
perspective and affine of a geometric preset compose into one homography per image, applied with
a single bilinear `grid_sample`, then colour jitter and normalisation run as batch tensor ops.

The random draws match the CPU presets (same probabilities, ranges and perspective corner
jitter, black fill), with two deliberate differences: one bilinear resample instead of three
(two of them nearest), and the colour jitter order is drawn per batch rather than per image.
"""

from __future__ import annotations

import functools

import torch
from torch import nn
from torch.nn import functional as F
from torchvision import transforms

from camera_chess.chessqueries.data.transforms import _GEOMETRIC_PRESETS, IMAGENET_MEAN, IMAGENET_STD, Augment

ROTATION_P = 0.9
PERSPECTIVE_P = 0.7
TRANSLATE = 0.08
JITTER = 0.2  # brightness, contrast and saturation factors are drawn from [1 - JITTER, 1 + JITTER]
GRAY = (0.299, 0.587, 0.114)


class _SquareUint8:
    """Worker-side transform for GPU augmentation: resize to square uint8, skipping when already exact."""

    def __init__(self, resolution: int) -> None:
        self.resolution = resolution
        self.resize = transforms.Resize((resolution, resolution), antialias=True)

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        if img.shape[-2] == self.resolution and img.shape[-1] == self.resolution:
            return img
        return self.resize(img)


def square_uint8(resolution: int) -> _SquareUint8:
    """Worker-side transform for GPU augmentation: a plain (stretching) resize, kept uint8"""
    return _SquareUint8(resolution)


class SquareUint8Pair:
    """Worker-side transform for distillation from a larger teacher: the image resized once to each size, so the
    student's copy is not shrunk a second time from the teacher's"""

    def __init__(self, teacher_resolution: int, student_resolution: int) -> None:
        self.teacher = _SquareUint8(teacher_resolution)
        self.student = _SquareUint8(student_resolution)

    def __call__(self, img: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.teacher(img), self.student(img)


@functools.lru_cache(maxsize=16)
def _centre_matrices(
    width: int, height: int, dtype: torch.dtype, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    cx, cy = (width - 1) / 2, (height - 1) / 2
    to_centre = torch.tensor([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], dtype=dtype, device=device)
    back = torch.tensor([[1, 0, cx], [0, 1, cy], [0, 0, 1]], dtype=dtype, device=device)
    return to_centre, back


def _about_centre(m: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """Conjugate (B, 3, 3) transforms so they act about the image centre"""
    to_centre, back = _centre_matrices(width, height, m.dtype, m.device)
    return back @ m @ to_centre


@functools.lru_cache(maxsize=16)
def _homography_constants(
    width: int, height: int, perspective: float, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    eye = torch.eye(3, device=device)
    reach = torch.tensor([perspective * (width // 2), perspective * (height // 2)], device=device)
    corners = torch.tensor(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=torch.float32,
        device=device,
    )
    inward = torch.tensor([[1, 1], [-1, 1], [-1, -1], [1, -1]], dtype=torch.float32, device=device)
    size = torch.tensor([width, height], dtype=torch.float32, device=device)
    return eye, reach, corners, inward, size


@functools.lru_cache(maxsize=16)
def _output_grid(height: int, width: int, device: torch.device) -> torch.Tensor:
    ys, xs = torch.meshgrid(
        torch.arange(height, device=device, dtype=torch.float32),
        torch.arange(width, device=device, dtype=torch.float32),
        indexing="ij",
    )
    return torch.stack([xs, ys, torch.ones_like(xs)], dim=-1).reshape(1, -1, 3)  # (1, H*W, 3)


@functools.lru_cache(maxsize=8)
def _gray_weights(device: torch.device) -> torch.Tensor:
    return torch.tensor(GRAY, device=device).view(1, 3, 1, 1)


def _homography(src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    """(B, 3, 3) maps taking each set of 4 `src` points to `dst`, both (B, 4, 2)"""
    batch = src.shape[0]
    a = src.new_zeros(batch, 8, 8)
    x, y, u, v = src[..., 0], src[..., 1], dst[..., 0], dst[..., 1]
    a[:, 0::2, 0], a[:, 0::2, 1], a[:, 0::2, 2] = x, y, 1
    a[:, 0::2, 6], a[:, 0::2, 7] = -u * x, -u * y
    a[:, 1::2, 3], a[:, 1::2, 4], a[:, 1::2, 5] = x, y, 1
    a[:, 1::2, 6], a[:, 1::2, 7] = -v * x, -v * y
    b = torch.stack([u, v], dim=2).reshape(batch, 8)
    h = torch.linalg.solve(a, b)
    return torch.cat([h, h.new_ones(batch, 1)], dim=1).reshape(batch, 3, 3)


def sample_homographies(batch: int, width: int, height: int, preset: Augment, device) -> torch.Tensor:
    """(B, 3, 3) forward maps, input pixel -> output pixel: rotation, then perspective, then affine"""
    device = torch.device(device)
    params = _GEOMETRIC_PRESETS[preset]
    eye_1, reach, corners_1, inward, size = _homography_constants(width, height, params["perspective"], device)
    eye = eye_1.expand(batch, 3, 3)

    def chance(p: float) -> torch.Tensor:
        return (torch.rand(batch, device=device) < p)[:, None, None]

    # Rotation by up to +-degrees, applied with probability ROTATION_P
    angle = torch.deg2rad((torch.rand(batch, device=device) * 2 - 1) * params["rotation"])
    cos, sin = torch.cos(angle), torch.sin(angle)
    rotation = torch.zeros(batch, 3, 3, device=device)
    rotation[:, 0, 0], rotation[:, 0, 1], rotation[:, 1, 0], rotation[:, 1, 1] = cos, -sin, sin, cos
    rotation[:, 2, 2] = 1
    rotation = torch.where(chance(ROTATION_P), _about_centre(rotation, width, height), eye)

    # Perspective: each corner pulled inwards by up to distortion * half the side, as torchvision draws it
    corners = corners_1.expand(batch, 4, 2)
    moved = corners + inward * torch.rand(batch, 4, 2, device=device) * reach
    perspective = torch.where(chance(PERSPECTIVE_P), _homography(corners, moved), eye)

    # Affine: shift by up to TRANSLATE of each side, scale within the preset's range, always applied
    low, high = params["scale"]
    scale = low + torch.rand(batch, device=device) * (high - low)
    shift = (torch.rand(batch, 2, device=device) * 2 - 1) * TRANSLATE * size
    affine = torch.zeros(batch, 3, 3, device=device)
    affine[:, 0, 0], affine[:, 1, 1], affine[:, 2, 2] = scale, scale, 1
    affine = _about_centre(affine, width, height)
    affine[:, :2, 2] += shift

    return affine @ perspective @ rotation


def warp(images: torch.Tensor, homographies: torch.Tensor) -> torch.Tensor:
    """Apply forward pixel maps to (B, C, H, W) images; pixels from outside the image are black"""
    batch, _, height, width = images.shape
    out = _output_grid(height, width, images.device)
    # Each output pixel samples the input where the inverse map sends it
    src = out @ torch.linalg.inv(homographies).transpose(1, 2)
    src = src[..., :2] / src[..., 2:].clamp_min(1e-8)
    grid = torch.stack([src[..., 0] / (width - 1), src[..., 1] / (height - 1)], dim=-1) * 2 - 1
    return F.grid_sample(
        images,
        grid.reshape(batch, height, width, 2),
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )


JitterDraws = list[tuple[int, torch.Tensor]]


def sample_jitter(batch: int, device) -> JitterDraws:
    """The random part of `colour_jitter`: the step order and each step's (B, 1, 1, 1) factors, drawn in that
    order, so a pair of batches at different sizes can share one jitter"""
    return [
        (step, 1 - JITTER + torch.rand(batch, 1, 1, 1, device=device) * 2 * JITTER)
        for step in torch.randperm(3).tolist()
    ]


def colour_jitter(images: torch.Tensor, draws: JitterDraws | None = None) -> torch.Tensor:
    """torchvision's brightness/contrast/saturation jitter on (B, 3, H, W) images in [0, 1]"""
    if draws is None:
        draws = sample_jitter(images.shape[0], images.device)
    gray_weights = _gray_weights(images.device)
    for step, factor in draws:
        if step == 0:
            images = images * factor
        elif step == 1:
            mean = (images * gray_weights).sum(1, keepdim=True).mean(dim=(2, 3), keepdim=True)
            images = mean + (images - mean) * factor
        else:
            gray = (images * gray_weights).sum(1, keepdim=True)
            images = gray + (images - gray) * factor
        images = images.clamp(0, 1)
    return images


def rescale_homographies(
    homographies: torch.Tensor,
    src_size: tuple[int, int],
    dst_size: tuple[int, int],
) -> torch.Tensor:
    """Conjugate pixel-space homographies from ``src_size`` (W, H) to ``dst_size`` (W, H) for ``align_corners=True``."""
    src_w, src_h = src_size
    dst_w, dst_h = dst_size
    sx = (dst_w - 1) / (src_w - 1)
    sy = (dst_h - 1) / (src_h - 1)
    h = homographies.clone()
    # H_dst = S @ H_src @ S^{-1}, where S = diag(sx, sy, 1)
    h[:, 0, 1] *= sx / sy
    h[:, 0, 2] *= sx
    h[:, 1, 0] *= sy / sx
    h[:, 1, 2] *= sy
    h[:, 2, 0] /= sx
    h[:, 2, 1] /= sy
    return h


def resize_homographies(
    homographies: torch.Tensor,
    src_size: tuple[int, int],
    dst_size: tuple[int, int],
) -> torch.Tensor:
    """Carry pixel-space homographies from an image resized to ``src_size`` (W, H) over to the same image resized
    to ``dst_size``, where both resizes keep pixel centres aligned (``align_corners=False``, as torchvision's
    ``Resize`` does): ``x_dst = (x_src + 0.5) * dst / src - 0.5``"""
    src_w, src_h = src_size
    dst_w, dst_h = dst_size
    sx, sy = dst_w / src_w, dst_h / src_h
    scale = homographies.new_tensor([[sx, 0, 0.5 * sx - 0.5], [0, sy, 0.5 * sy - 0.5], [0, 0, 1]])
    return scale @ homographies @ torch.linalg.inv(scale)


def warp_attention(
    attn: torch.Tensor,
    homographies: torch.Tensor,
    image_size: tuple[int, int],
) -> torch.Tensor:
    """Warp normalised (B, Q, S, S) spatial attention maps with the batch's image homographies and renormalise."""
    _, _, height, width = attn.shape
    h_attn = rescale_homographies(homographies, image_size, (width, height))
    warped = warp(attn.float(), h_attn).clamp_min(1e-7)
    return warped / warped.sum(dim=(-2, -1), keepdim=True)


class GpuAugment(nn.Module):
    """uint8 (B, 3, H, W) batches -> augmented (when training) and ImageNet-normalised float32"""

    mean: torch.Tensor
    std: torch.Tensor

    def __init__(self, augment: Augment | str = Augment.GEOMETRIC_MILD) -> None:
        super().__init__()
        self.augment = Augment(augment)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    @torch.no_grad()
    def forward_with_homography(self, images: torch.Tensor, train: bool) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.mean.device != images.device:
            self.to(images.device)
        x = images.float() * (1.0 / 255.0)
        homographies: torch.Tensor | None = None
        if train and self.augment in _GEOMETRIC_PRESETS:
            batch, _, height, width = x.shape
            homographies = sample_homographies(batch, width, height, self.augment, x.device)
            x = warp(x, homographies)
        if train and self.augment is not Augment.NONE:
            x = colour_jitter(x)
        return (x - self.mean) / self.std, homographies

    @torch.no_grad()
    def forward(self, images: torch.Tensor, train: bool) -> torch.Tensor:
        return self.forward_with_homography(images, train)[0]

    @torch.no_grad()
    def forward_pair(
        self, teacher_images: torch.Tensor, student_images: torch.Tensor, train: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Augment one batch loaded at two sizes as the same view: one homography, carried over to the student's
        size, and one colour jitter"""
        if self.mean.device != teacher_images.device:
            self.to(teacher_images.device)
        xt = teacher_images.float() * (1.0 / 255.0)
        xs = student_images.float() * (1.0 / 255.0)
        batch, _, height, width = xt.shape
        if train and self.augment in _GEOMETRIC_PRESETS:
            homographies = sample_homographies(batch, width, height, self.augment, xt.device)
            xt = warp(xt, homographies)
            xs = warp(xs, resize_homographies(homographies, (width, height), (xs.shape[-1], xs.shape[-2])))
        if train and self.augment is not Augment.NONE:
            draws = sample_jitter(batch, xt.device)
            xt = colour_jitter(xt, draws)
            xs = colour_jitter(xs, draws)
        return (xt - self.mean) / self.std, (xs - self.mean) / self.std

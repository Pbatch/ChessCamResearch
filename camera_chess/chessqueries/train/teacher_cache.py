"""Pre-computed teacher cache for fast knowledge distillation (clean teacher / noisy student).

Runs the frozen teacher once over the un-augmented training images and stores memory-mapped
``float16`` per-square logits ``(N, 64, 13)`` and optional spatial cross-attention maps
``(N, 64, S, S)`` on disk. During training, ``CachedTeacherDataset`` streams cached targets
alongside student-resolution images, and ``JointDataModule`` warps the cached attention maps
with the exact same batch homography applied to the images.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from loguru import logger
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from tqdm import tqdm

from camera_chess.chessqueries.core import NUM_PIECES, Split
from camera_chess.chessqueries.data.base import BoardImageDataset, DatasetName, get_dataset
from camera_chess.chessqueries.data.transforms import build_transform
from camera_chess.chessqueries.models.chessqueries_model import ChessQueriesModel, encoder_stride, is_vit
from camera_chess.config import get_config


def student_attention_grid_size(encoder_name: str, resolution: int) -> int:
    """Spatial grid side length ``S`` produced by ``_spatial_attention_map`` for a student model."""
    if is_vit(encoder_name):
        return resolution // encoder_stride(encoder_name)
    # CNNs project strides 16 and 32 onto the finer stride-16 grid (see _spatial_attention_map).
    return resolution // 16


def cache_is_complete(cache_dir: Path, *, require_attn: bool = False) -> bool:
    """Return True if ``cache_dir`` holds a finished teacher cache matching ``require_attn``."""
    meta_path = cache_dir / "meta.json"
    if not (meta_path.is_file() and (cache_dir / "index.json").is_file() and (cache_dir / "logits.npy").is_file()):
        return False
    if require_attn:
        meta = json.loads(meta_path.read_text())
        if meta.get("attn_grid_size") is None or not (cache_dir / "attn.npy").is_file():
            return False
    return True


def _sample_rel_key(image_path: Path, data_root: Path) -> str:
    return image_path.resolve().relative_to(data_root).as_posix()


@torch.no_grad()
def build_teacher_cache(
    teacher: ChessQueriesModel,
    teacher_resolution: int,
    sources: tuple[DatasetName, ...],
    output_dir: Path,
    *,
    teacher_name: str = "",
    attn_grid_size: int | None = None,
    batch_size: int = 64,
    workers: int = 4,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> Path:
    """Run ``teacher`` once over all ``sources`` TRAIN splits and write a memmap cache to ``output_dir``."""
    from camera_chess.chessqueries.train.lit import _spatial_attention_map

    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    data_root = get_config().DATA_ROOT.resolve()
    tf = build_transform(teacher_resolution, train=False)

    parts: list[BoardImageDataset] = []
    index: dict[str, int] = {}
    row = 0
    for name in sources:
        ds = get_dataset(name)
        if Split.TRAIN not in ds.splits:
            raise ValueError(f"{name.value} lacks a TRAIN split")
        part = ds.torch_dataset(Split.TRAIN, transform=tf)
        parts.append(part)
        for sample in part.samples:
            key = _sample_rel_key(sample.image_path, data_root)
            index[key] = row
            row += 1

    total = row
    if total == 0:
        raise ValueError("No training samples found to build teacher cache")

    logits_path = output_dir / "logits.npy"
    logits_mm = np.lib.format.open_memmap(logits_path, mode="w+", dtype=np.float16, shape=(total, 64, NUM_PIECES))
    attn_mm = (
        np.lib.format.open_memmap(
            output_dir / "attn.npy",
            mode="w+",
            dtype=np.float16,
            shape=(total, 64, attn_grid_size, attn_grid_size),
        )
        if attn_grid_size is not None
        else None
    )

    dev = torch.device(device)
    teacher = teacher.to(device=dev, dtype=dtype).eval()
    loader = DataLoader(
        ConcatDataset(parts),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=dev.type == "cuda",
    )

    offset = 0
    for imgs, _ in tqdm(loader, desc="teacher cache"):
        n = imgs.shape[0]
        x = imgs.to(device=dev, dtype=dtype, non_blocking=True)
        if attn_mm is not None:
            logits, weights = teacher.forward_with_attention(x)
            s_map = _spatial_attention_map(teacher, weights, size=attn_grid_size)
            attn_mm[offset : offset + n] = s_map.to(dtype=torch.float16).cpu().numpy()
        else:
            logits = teacher(x)
        logits_mm[offset : offset + n] = logits.to(dtype=torch.float16).cpu().numpy()
        offset += n

    logits_mm.flush()
    if attn_mm is not None:
        attn_mm.flush()

    (output_dir / "index.json").write_text(json.dumps(index))
    meta: dict[str, Any] = {
        "teacher": teacher_name,
        "teacher_resolution": teacher_resolution,
        "attn_grid_size": attn_grid_size,
        "num_samples": total,
    }
    (output_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    logger.info(
        f"Built teacher cache in {output_dir} ({total:,} samples, attn={attn_grid_size}) "
        f"in {time.perf_counter() - t0:.1f}s"
    )
    return output_dir


class CachedTeacherDataset(Dataset):
    """Wraps training ``BoardImageDataset`` parts and attaches memory-mapped teacher targets."""

    def __init__(
        self,
        parts: list[BoardImageDataset],
        cache_dir: Path,
        *,
        require_attn: bool = False,
        expected_attn_size: int | None = None,
    ) -> None:
        self.base = ConcatDataset(parts)
        self.cache_dir = Path(cache_dir)
        self.require_attn = require_attn

        if not cache_is_complete(self.cache_dir, require_attn=require_attn):
            raise FileNotFoundError(f"Incomplete teacher cache at {self.cache_dir} (require_attn={require_attn})")

        meta = json.loads((self.cache_dir / "meta.json").read_text())
        if require_attn and expected_attn_size is not None and meta.get("attn_grid_size") != expected_attn_size:
            raise ValueError(
                f"Teacher cache attn_grid_size={meta.get('attn_grid_size')} does not match student {expected_attn_size}"
            )

        index: dict[str, int] = json.loads((self.cache_dir / "index.json").read_text())
        data_root = get_config().DATA_ROOT.resolve()
        rows: list[int] = []
        missing = 0
        for part in parts:
            for sample in part.samples:
                key = _sample_rel_key(sample.image_path, data_root)
                if key not in index:
                    missing += 1
                    continue
                rows.append(index[key])
        if missing:
            raise ValueError(f"Teacher cache {self.cache_dir} is missing {missing} training samples")
        self._rows = rows
        # Opened lazily per worker process so forked DataLoader workers don't share file descriptors.
        self._logits: np.ndarray | None = None
        self._attn: np.ndarray | None = None

    def _ensure_open(self) -> None:
        if self._logits is None:
            self._logits = np.load(self.cache_dir / "logits.npy", mmap_mode="r")
        if self.require_attn and self._attn is None:
            self._attn = np.load(self.cache_dir / "attn.npy", mmap_mode="r")

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, index: int):
        self._ensure_open()
        img, label = self.base[index]
        row = self._rows[index]
        assert self._logits is not None
        t_logits = torch.from_numpy(np.array(self._logits[row], copy=True))
        if self.require_attn:
            assert self._attn is not None
            t_attn = torch.from_numpy(np.array(self._attn[row], copy=True))
            return img, label, t_logits, t_attn
        return img, label, t_logits

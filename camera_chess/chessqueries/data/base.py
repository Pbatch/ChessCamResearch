"""Dataset abstractions: the `BoardSample` schema, the `ChessDataset` ABC, and
the dataset registry."""

from __future__ import annotations

import importlib
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import ClassVar

import cv2
import torch
from loguru import logger
from torch.utils.data import Dataset

from camera_chess.chessqueries.core import Board, Split


class DatasetName(str, Enum):
    CHESSRED = "chessred"
    CHESSCOG = "chesscog"
    CVCHESS = "cvchess"
    SLCC = "slcc"
    CHESSCAM = "chesscam"
    SYNTHETIC = "synthetic"
    YUNKER = "yunker"
    DIGITIZER = "digitizer"
    FENIT = "fenit"
    SAMRYAN = "samryan"
    CHESSFLOW = "chessflow"
    MADD_CHESS_CLUB = "madd_chess_club"
    CHARLOTTE_CHESS = "charlotte_chess"
    CHESSBASE_INDIA = "chessbase_india"
    ANNA_CRAMLING = "anna_cramling"
    COFFEECHESS = "coffeechess"
    CHESSQ_TEST = "chessq_test"
    CHESSQ_TEST_WHOLE = "chessq_test_whole"


@dataclass
class BoardSample:
    image_path: Path
    board: Board
    dataset: DatasetName
    sample_id: str
    split: Split | None = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.image_path = Path(self.image_path)

    def __repr__(self) -> str:
        return (
            f"BoardSample(dataset={self.dataset.value!r}, id={self.sample_id!r}, "
            f"split={self.split}, fen={self.board.placement!r})"
        )


class DatasetIncompleteError(ValueError):
    """A labelled dataset does not match the paper evaluation inventory."""


@dataclass(frozen=True)
class DatasetCompleteness:
    """Expected, labelled, and locally available records for one dataset split."""

    dataset: DatasetName
    split: Split | None
    expected_samples: int
    labelled_samples: int
    available_samples: int
    missing_sample_ids: tuple[str, ...]
    allow_partial: bool
    structural_issues: tuple[str, ...] = ()

    @property
    def partial(self) -> bool:
        return (
            self.labelled_samples != self.expected_samples
            or self.available_samples != self.expected_samples
            or bool(self.structural_issues)
        )

    def as_dict(self) -> dict:
        return {
            "dataset": self.dataset.value,
            "split": self.split.value if self.split is not None else None,
            "mode": "allow_partial" if self.allow_partial else "strict",
            "data_complete": not self.partial,
            "expected_samples": self.expected_samples,
            "labelled_samples": self.labelled_samples,
            "available_samples": self.available_samples,
            "missing_images": len(self.missing_sample_ids),
            "structural_issues": list(self.structural_issues),
        }


def decode_image_tensor(path: Path | str, *, rgb: bool = True) -> torch.Tensor:
    """Decode an image file into a uint8 ``(C, H, W)`` RGB/unchanged tensor via OpenCV."""
    flag = cv2.IMREAD_COLOR if rgb else cv2.IMREAD_UNCHANGED
    img = cv2.imread(str(path), flag)
    if img is None:
        raise ValueError(f"Could not decode image: {path}")
    if img.ndim == 2:
        img = img[..., None]
    elif img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)
    return torch.from_numpy(img).permute(2, 0, 1)


class BoardImageDataset(Dataset):
    """torch Dataset over `BoardSample`s. Returns ``(image[C,H,W] float,
    labels[64] long)``; the raw `BoardSample` is at ``ds.samples[i]``.
    With ``uint8``, images stay uint8 RGB for augmentation on the GPU
    (`camera_chess.chessqueries.data.gpu_augment`).

    Every dataset builds one via `ChessDataset.torch_dataset`, which also records
    the split's `completeness`.
    """

    def __init__(
        self,
        samples: list[BoardSample],
        transform=None,
        completeness: DatasetCompleteness | None = None,
        uint8: bool = False,
    ) -> None:
        self.samples = samples
        self.transform = transform
        self.completeness = completeness
        self.uint8 = uint8

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        if self.uint8:
            img = decode_image_tensor(sample.image_path, rgb=True)
        else:
            img = decode_image_tensor(sample.image_path, rgb=False).float()
        if self.transform is not None:
            img = self.transform(img)
        return img, torch.tensor(sample.board.labels, dtype=torch.long)


DATASET_REGISTRY: dict[DatasetName, type[ChessDataset]] = {}


class ChessDataset(ABC):
    name: ClassVar[DatasetName]
    splits: ClassVar[tuple[Split, ...]] = ()  # () = no official split
    expected_samples: Mapping[Split | None, int]  # frozen on the class for paper datasets, else set in __init__

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        if getattr(cls, "name", None) is not None:
            DATASET_REGISTRY[cls.name] = cls

    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root) if root else self.default_root()

    @staticmethod
    @abstractmethod
    def default_root() -> Path: ...

    @abstractmethod
    def _load_samples(self, split: Split | None) -> list[BoardSample]: ...

    def _validate_split(self, split: Split | None) -> None:
        if self.splits and split not in self.splits:
            raise ValueError(f"{self.name.value}: split must be one of {[s.value for s in self.splits]}, got {split!r}")
        if not self.splits and split is not None:
            raise ValueError(f"{self.name.value} has no splits; pass split=None")

    def _structural_issues(self) -> tuple[str, ...]:
        return ()

    def torch_dataset(
        self,
        split: Split | None = None,
        transform=None,
        *,
        allow_partial: bool = False,
        uint8: bool = False,
    ) -> BoardImageDataset:
        """Load a canonical split, refusing missing or unexpected records by default."""
        self._validate_split(split)
        labelled = self._load_samples(split)
        expected = self.expected_samples[split]

        seen: set[str] = set()
        duplicates: set[str] = set()
        for sample in labelled:
            if sample.sample_id in seen:
                duplicates.add(sample.sample_id)
            seen.add(sample.sample_id)
        if duplicates:
            raise ValueError(f"{self.name.value}: duplicate sample IDs: {sorted(duplicates)[:5]}")

        available = [sample for sample in labelled if sample.image_path.is_file()]
        missing = tuple(sample.sample_id for sample in labelled if not sample.image_path.is_file())
        completeness = DatasetCompleteness(
            dataset=self.name,
            split=split,
            expected_samples=expected,
            labelled_samples=len(labelled),
            available_samples=len(available),
            missing_sample_ids=missing,
            allow_partial=allow_partial,
            structural_issues=self._structural_issues(),
        )
        split_name = split.value if split else "all"
        detail = f"expected {expected}, found {len(labelled)} labelled and {len(available)} available sample(s)"
        if not available:
            raise DatasetIncompleteError(f"{self.name.value}[{split_name}] has no available images ({detail})")
        if completeness.partial and not allow_partial:
            examples = f"; missing IDs include {list(missing[:5])}" if missing else ""
            issues = (
                f"; structural issues: {list(completeness.structural_issues)}" if completeness.structural_issues else ""
            )
            raise DatasetIncompleteError(
                f"{self.name.value}[{split_name}] is incomplete: "
                f"{detail}{examples}{issues}. "
                "Pass allow_partial=True only for a diagnostic subset."
            )
        if completeness.partial:
            logger.warning(
                f"[allow_partial] {self.name.value}[{split_name}]: {detail}; paper-comparable evaluation is disabled"
            )
        return BoardImageDataset(available, transform, completeness, uint8=uint8)


def get_dataset(name: DatasetName) -> ChessDataset:
    """Each loader lives in the module named after its dataset (or ``video_crops`` for YouTube
    video-crop sources) and registers itself when that is imported, so only the loaders in use
    (and their dependencies, e.g. cv2 or python-chess) load."""
    if name not in DATASET_REGISTRY:
        from camera_chess.videos.sources import VIDEO_SOURCES

        module = "video_crops" if name.value in VIDEO_SOURCES else name.value
        importlib.import_module(f"{__package__}.{module}")
    return DATASET_REGISTRY[name]()

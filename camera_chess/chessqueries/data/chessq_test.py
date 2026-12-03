"""ChessQ Test dataset (joelseytre/chessq-test): 50 human-reviewed hard photos, test-only.

``ChessQTest`` crops each photo to its hand-drawn board ROI in ``scripts/chessq_test/rois.json``
(matching how ChessCam crops the board before running the model). ``ChessQTestWhole`` evaluates on
the uncropped whole photos.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import MappingProxyType
from typing import ClassVar

from PIL import Image

from camera_chess.chessqueries.core import Board, Split
from camera_chess.chessqueries.data.base import BoardSample, ChessDataset, DatasetName
from camera_chess.config import REPO_ROOT, get_config

HF_REPO = "joelseytre/chessq-test"
HF_REVISION = "e1f55828c9ac1b045efac767f79df6a54bf3f3e4"
DEFAULT_ROIS_PATH = REPO_ROOT / "scripts" / "chessq_test" / "rois.json"


def _resolve_snapshot() -> Path:
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        root = Path(
            snapshot_download(
                HF_REPO,
                repo_type="dataset",
                revision=HF_REVISION,
                allow_patterns=["data/test/*"],
                local_files_only=True,
            )
        )
    except (LocalEntryNotFoundError, OSError):
        root = Path(
            snapshot_download(
                HF_REPO,
                repo_type="dataset",
                revision=HF_REVISION,
                allow_patterns=["data/test/*"],
            )
        )
    return root / "data" / "test"


class ChessQTest(ChessDataset):
    """Board-cropped version of joelseytre/chessq-test (50 test images)."""

    name = DatasetName.CHESSQ_TEST
    splits = (Split.TEST,)
    expected_samples = MappingProxyType({Split.TEST: 50})
    cropped: ClassVar[bool] = True

    def __init__(
        self,
        root: Path | None = None,
        *,
        rois_path: Path | None = None,
        crops_dir: Path | None = None,
    ) -> None:
        super().__init__(root)
        self.rois_path = Path(rois_path) if rois_path else DEFAULT_ROIS_PATH
        self.crops_dir = Path(crops_dir) if crops_dir else (get_config().DATA_ROOT / "chessq_test_crops")

    @staticmethod
    def default_root() -> Path:
        return _resolve_snapshot()

    def _ensure_crop(self, src: Path, dst: Path, roi: list[int]) -> None:
        if dst.is_file() and dst.stat().st_mtime >= self.rois_path.stat().st_mtime:
            return
        dst.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(src) as im:
            im = im.convert("RGB")
            x, y, w, h = roi
            box = (max(0, x), max(0, y), min(im.width, x + w), min(im.height, y + h))
            im.crop(box).save(dst)

    def _load_samples(self, split: Split | None) -> list[BoardSample]:
        assert split == Split.TEST
        meta_path = self.root / "metadata.jsonl"
        if not meta_path.is_file():
            raise FileNotFoundError(f"ChessQ Test metadata not found at {meta_path}")
        rows = [json.loads(line) for line in meta_path.read_text().splitlines() if line.strip()]
        rois = json.loads(self.rois_path.read_text()) if self.cropped else None
        if rois is not None:
            missing = [r["id"] for r in rows if "roi" not in rois.get(r["id"], {})]
            if missing:
                raise ValueError(f"Missing ROIs in {self.rois_path}: {missing}")

        samples: list[BoardSample] = []
        for row in rows:
            src = self.root / row["file_name"]
            if self.cropped and rois is not None:
                img_path = self.crops_dir / row["file_name"]
                if src.is_file():
                    self._ensure_crop(src, img_path, rois[row["id"]]["roi"])
            else:
                img_path = src
            samples.append(
                BoardSample(
                    image_path=img_path,
                    board=Board.from_fen(row["fen"]),
                    dataset=self.name,
                    sample_id=str(row["id"]),
                    split=Split.TEST,
                    meta={"file_name": row["file_name"], "cropped": self.cropped},
                )
            )
        return samples

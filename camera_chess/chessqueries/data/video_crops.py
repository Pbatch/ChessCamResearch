"""YouTube video-crop datasets: 3D board crops labelled from each video's 2D overlay by
``camera_chess/videos/make_training_data.py``, with train/val/test splits by whole video.

All YouTube sources share :class:`VideoCropDataset` and are configured in
``camera_chess/videos/sources.py``.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from camera_chess.chessqueries.core import Board, Split
from camera_chess.chessqueries.data.base import BoardSample, ChessDataset, DatasetName
from camera_chess.config import get_config
from camera_chess.videos.sources import VIDEO_SOURCES


class VideoCropDataset(ChessDataset):
    """Base class for all YouTube video-crop datasets."""

    splits = (Split.TRAIN, Split.VAL, Split.TEST)

    def __init__(self, root: Path | None = None) -> None:
        super().__init__(root)
        annotations_path = self.root / "annotations.json"
        if not annotations_path.is_file():
            raise FileNotFoundError(
                f"{annotations_path} not found; build it with camera_chess.videos.make_training_data"
            )
        self._annotations = json.loads(annotations_path.read_text())
        source = VIDEO_SOURCES[self.name.value]
        if source.require_splits and all(a["split"] == Split.TRAIN.value for a in self._annotations):
            raise ValueError(
                f"{annotations_path} has no val or test crops; write their splits with "
                f"camera_chess.videos.make_hf_dataset --source {self.name.value}"
            )
        # Not frozen like the paper datasets: the conversion decides the counts
        counts = Counter(a["split"] for a in self._annotations)
        self.expected_samples = {split: counts[split.value] for split in self.splits}

    @classmethod
    def default_root(cls) -> Path:
        return get_config().video_crops_root(cls.name.value)

    def _load_samples(self, split: Split | None) -> list[BoardSample]:
        assert split is not None  # _validate_split requires one
        return [
            BoardSample(
                image_path=self.root / a["image"],
                board=Board.from_fen(a["fen"]),
                dataset=self.name,
                sample_id=Path(a["image"]).stem,
                split=split,
                # The board region within the crop, as [x, y, width, height]
                meta={"group": a["group"], "box": a["box"], "model_agreement": a.get("model_agreement")},
            )
            for a in self._annotations
            if a["split"] == split.value
        ]


class Yunker(VideoCropDataset):
    name = DatasetName.YUNKER


class ChessFlow(VideoCropDataset):
    name = DatasetName.CHESSFLOW


class AnnaCramling(VideoCropDataset):
    name = DatasetName.ANNA_CRAMLING


class CharlotteChess(VideoCropDataset):
    name = DatasetName.CHARLOTTE_CHESS


class ChessBaseIndia(VideoCropDataset):
    name = DatasetName.CHESSBASE_INDIA


class MaDDChessClub(VideoCropDataset):
    name = DatasetName.MADD_CHESS_CLUB

"""Charlotte Chess Center dataset: crops of the 3D board in Charlotte Chess Center's videos
(YouTube @charlottechesscenter), labelled with the position the video's 2D overlay shows,
made like Yunker's by ``camera_chess/videos/make_training_data.py``.

Unlike Yunker it has validation and test splits, by whole video: the Hugging Face dataset's
(PBatch23888/charlotte-chess), which ``camera_chess/videos/make_hf_dataset.py --source charlotte_chess``
writes into the crops' annotations.json.
"""

from __future__ import annotations

from pathlib import Path

from camera_chess.chessqueries.core import Split
from camera_chess.chessqueries.data.base import DatasetName
from camera_chess.chessqueries.data.yunker import Yunker
from camera_chess.config import get_config


class CharlotteChess(Yunker):
    name = DatasetName.CHARLOTTE_CHESS
    splits = (Split.TRAIN, Split.VAL, Split.TEST)

    def __init__(self, root: Path | None = None) -> None:
        super().__init__(root)
        if all(a["split"] == Split.TRAIN.value for a in self._annotations):
            raise ValueError(
                f"{self.root / 'annotations.json'} has no val or test crops; write their splits with "
                "camera_chess.videos.make_hf_dataset --source charlotte_chess"
            )

    @staticmethod
    def default_root() -> Path:
        return get_config().charlotte_chess_root

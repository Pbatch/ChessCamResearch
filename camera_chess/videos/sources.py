"""Declarative registry of YouTube video-crop dataset sources.

Adding a new YouTube channel here wires it into:
  - ``camera_chess/config.py`` (``Settings.video_crops_root``)
  - ``camera_chess/chessqueries/data/video_crops.py`` (``VideoCropDataset``)
  - ``camera_chess/videos/harvest.py`` (channel URLs)
  - ``camera_chess/videos/make_hf_dataset.py`` (HF dataset builder & crop script)
  - ``scripts/pack_datasets.py`` (dataset tar packing)
  - ``scripts/eval_image_benchmark.py`` & ``scripts/render_hf_card.py`` (benchmarks & card tables)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from camera_chess.config import REPO_ROOT


@dataclass(frozen=True)
class VideoSource:
    """Metadata for a YouTube channel whose 3D board crops are labelled from its 2D overlay."""

    name: str
    display_name: str
    short_label: str
    hf_slug: str
    hf_repo: str
    youtube_url: str | None = None
    # True when the test split is the videos of data/<name>/benchmark.txt, not held out by a hash of their ids.
    benchmark: bool = False
    # Seconds the board changes after the overlay shows a move, the median over the source's games. Only for crops from
    # before make_training_data recorded since_move and until_move, which it times by when the board is seen to change
    offset: float = 0.0

    @property
    def prefix(self) -> str:
        return self.name

    @property
    def crops_dir_name(self) -> str:
        return f"{self.name}_crops"

    @property
    def card_dir(self) -> Path:
        return REPO_ROOT / "hf" / self.hf_slug

    @property
    def script(self) -> str:
        return f"crop_{self.name}.py"

    @property
    def script_renames(self) -> tuple[tuple[str, str], ...]:
        """Replacements that turn ``hf/yunker-chess/crop_yunker.py`` into this source's crop script."""
        if self.name == "yunker":
            return ()
        base = VIDEO_SOURCES["yunker"]
        return (
            (base.hf_repo, self.hf_repo),
            (f"path/to/{base.hf_slug}", f"path/to/{self.hf_slug}"),
            (base.display_name, self.display_name),
            (base.crops_dir_name, self.crops_dir_name),
            (base.script, self.script),
        )


VIDEO_SOURCES: dict[str, VideoSource] = {
    s.name: s
    for s in (
        VideoSource(
            name="yunker",
            display_name="YunkerChess",
            short_label="YunkerChess",
            hf_slug="yunker-chess",
            hf_repo="PBatch23888/chesscam-yunker",
            offset=-0.3,
            benchmark=True,
        ),
        VideoSource(
            name="chessflow",
            display_name="ChessFlow",
            short_label="ChessFlow",
            hf_slug="chessflow",
            hf_repo="PBatch23888/chesscam-chessflow",
            offset=-0.1,
            youtube_url="https://www.youtube.com/@ChessHistoricalGames",
        ),
        VideoSource(
            name="anna_cramling",
            display_name="Anna Cramling",
            short_label="Anna Cramling",
            hf_slug="anna-cramling",
            hf_repo="PBatch23888/chesscam-anna-cramling",
            youtube_url="https://www.youtube.com/@AnnaCramling",
        ),
        VideoSource(
            name="charlotte_chess",
            display_name="Charlotte Chess Center",
            short_label="Charlotte",
            hf_slug="charlotte-chess",
            hf_repo="PBatch23888/chesscam-charlotte-chess",
            offset=-0.2,
            youtube_url="https://www.youtube.com/@charlottechesscenter",
        ),
        VideoSource(
            name="chessbase_india",
            display_name="ChessBase India",
            short_label="ChessBase India",
            hf_slug="chessbase-india",
            hf_repo="PBatch23888/chesscam-chessbase-india",
            offset=-0.4,
            youtube_url="https://www.youtube.com/@ChessBaseIndiachannel",
        ),
        VideoSource(
            name="madd_chess_club",
            display_name="MaDD Chess Club",
            short_label="MaDD",
            hf_slug="madd-chess-club",
            hf_repo="PBatch23888/chesscam-madd-chess-club",
            offset=0.05,
            youtube_url="https://www.youtube.com/@MelthamandDenbyDaleChessClub",
        ),
    )
}

# Sources still being harvested and labelled, which harvest and make_hf_dataset take but training doesn't, as it would
# fail without their crops and splits. Move one into VIDEO_SOURCES, and add its DatasetName and VideoCropDataset, once
# make_training_data has written its crops and camera_chess.videos.splits its splits.
PENDING_SOURCES: dict[str, VideoSource] = {
    s.name: s
    for s in (
        VideoSource(
            name="coffeechess",
            display_name="CoffeeChess",
            short_label="CoffeeChess",
            hf_slug="coffeechess",
            hf_repo="PBatch23888/chesscam-coffeechess",
            youtube_url="https://www.youtube.com/@CoffeeChess",
        ),
    )
}

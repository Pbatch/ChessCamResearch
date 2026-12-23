"""The split of every video in the YouTube crop datasets, frozen in SPLITS_PATH, which is committed.

A video keeps its split for good, so one a released model was tested on is never trained on later. Videos of the same
game (a game uploaded twice, or by two channels) are always in the same split, across all the sources.

After make_training_data has added videos, run this to give them splits, then commit the file:
    python -m camera_chess.videos.splits [--dry-run]

A new video joins the split of any copy of its game already there. Otherwise a hash of its id decides, except that a
new source has whole videos held out until test and validation each have HELD_OUT of its frames. Yunker's test videos
are only those of data/yunker/benchmark.txt.
"""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Hashable
from collections.abc import Set as AbstractSet
from pathlib import Path

from loguru import logger

from camera_chess.config import REPO_ROOT, get_config
from camera_chess.videos.sources import PENDING_SOURCES, VIDEO_SOURCES

# With those not trained on yet, so that their splits are ready when they are
SOURCES = VIDEO_SOURCES | PENDING_SOURCES
# In the resources folder as that is what the Modal image copies besides .py files
SPLITS_PATH = REPO_ROOT / "camera_chess" / "chessqueries" / "data" / "resources" / "video_splits.json"
SPLITS = ("train", "val", "test")
# The share of a source's frames in each of val and test
HELD_OUT = 0.1
# Positions up to this ply are left out when comparing games, as different games share openings
OPENING_PLIES = 15
# Two videos show the same game when they share this much of the shorter one's positions. Copies share all of them;
# the most two different games have shared is 0.3
SAME_GAME = 0.5
MIN_SHARED = 5

Splits = dict[str, dict[str, str]]
# A piece placement, as bitboards: the white pieces, then each piece type
Position = tuple[int, ...]


def video_of(group: str) -> str:
    """The YouTube id in a group: <source>/<id>, or <source>/<id>_game_N for a clip of one game"""
    return group.split("/")[-1].split("_game_")[0]


def load_splits(path: Path = SPLITS_PATH) -> Splits:
    """{source: {video id: split}}"""
    return json.loads(path.read_text())


def split_of(splits: Splits, source: str, group: str) -> str:
    try:
        return splits[source][video_of(group)]
    except KeyError:
        raise ValueError(
            f"{group} has no split in {SPLITS_PATH.name}; run camera_chess.videos.splits and commit the file"
        ) from None


def late_positions(moves: list[str]) -> set[Position]:
    """The piece placements after OPENING_PLIES"""
    import chess  # here so that loading a dataset doesn't import it

    board = chess.Board()
    out = set()
    for ply, move in enumerate(moves, 1):
        board.push_uci(move)
        if ply > OPENING_PLIES:
            # What board_fen() is made from, and much faster to get
            pieces = (board.pawns, board.knights, board.bishops, board.rooks, board.queens, board.kings)
            out.add((board.occupied_co[chess.WHITE], *pieces))
    return out


def same_games[P: Hashable](games: dict[str, set[P]]) -> list[set[str]]:
    """Sets of two or more groups showing the same game, given each group's late_positions"""
    showing = defaultdict(list)
    for group, positions in games.items():
        for position in positions:
            showing[position].append(group)
    shared = Counter((a, b) for groups in showing.values() for i, a in enumerate(groups) for b in groups[i + 1 :])
    out: list[set[str]] = []
    for (a, b), n in shared.items():
        if n >= MIN_SHARED and n >= SAME_GAME * min(len(games[a]), len(games[b])):
            joined = [s for s in out if a in s or b in s]
            out = [s for s in out if s not in joined] + [{a, b}.union(*joined)]
    return out


def hold_out(frames: dict[str, int], share: float) -> set[str]:
    """Whole videos, in an order set by their ids, until they have `share` of the frames"""
    held, count = set(), 0
    for video in sorted(frames, key=lambda v: hashlib.sha256(v.encode()).hexdigest()):
        if count >= share * sum(frames.values()):
            break
        held.add(video)
        count += frames[video]
    return held


def first_split(source: str, video: str, benchmark: AbstractSet[str]) -> str:
    """A new video's split, from its id alone, so that it doesn't depend on which others are added"""
    if SOURCES[source].benchmark and video in benchmark:
        return "test"
    u = int(hashlib.sha256(video.encode()).hexdigest(), 16) / 2**256
    if u < HELD_OUT:
        return "val"
    return "test" if u < 2 * HELD_OUT and not SOURCES[source].benchmark else "train"


def assign(
    splits: Splits, frames: dict[str, dict[str, int]], copies: list[set[str]], benchmark: AbstractSet[str] = frozenset()
) -> Splits:
    """`splits` with the videos of `frames` ({source: {video: frames}}) that it lacks added, and none changed.
    `copies` are the groups (<source>/<id>) that show the same game."""
    out = {source: dict(videos) for source, videos in splits.items()}
    for source, videos in frames.items():
        known = out.setdefault(source, {})
        new = {v: n for v, n in videos.items() if v not in known}
        if known or SOURCES[source].benchmark:
            known.update({v: first_split(source, v, benchmark) for v in new})
            continue
        test = hold_out(new, HELD_OUT)
        rest = {v: n for v, n in new.items() if v not in test}
        val = hold_out(rest, HELD_OUT / (1 - HELD_OUT))
        known.update({v: "test" if v in test else "val" if v in val else "train" for v in new})

    # Videos linked by copies, as a video of several games can link more than one set
    linked: list[set[tuple[str, str]]] = []
    for groups in copies:
        videos = {(g.split("/")[0], video_of(g)) for g in groups}
        joined = [s for s in linked if s & videos]
        linked = [s for s in linked if s not in joined] + [videos.union(*joined)]
    for videos in linked:
        frozen = {splits[s][v] for s, v in videos if v in splits.get(s, {})}
        if len(frozen) > 1:
            raise ValueError(
                f"videos of the same game are frozen in different splits {sorted(frozen)}: {sorted(videos)}"
            )
        split = frozen.pop() if frozen else max((out[s][v] for s, v in videos), key=SPLITS.index)
        for s, v in videos:
            out[s][v] = split
    return out


def local_videos() -> tuple[dict[str, dict[str, int]], dict[str, set[Position]]]:
    """({source: {video: frames}}, {group: late_positions}) of the crops under data/"""
    root = get_config().DATA_ROOT
    frames, games = {}, {}
    for source in SOURCES:
        path = root / f"{source}_crops" / "annotations.json"
        if source in PENDING_SOURCES and not path.is_file():
            continue
        annotations = json.loads(path.read_text())
        frames[source] = dict(Counter(video_of(a["group"]) for a in annotations))
        for group in {a["group"] for a in annotations}:
            (game,) = json.loads((root / group / "overlay_moves.json").read_text())
            games[group] = late_positions(game["moves"])
    return frames, games


def main(dry_run: bool = False) -> None:
    splits = load_splits()
    frames, games = local_videos()
    lines = (get_config().DATA_ROOT / "yunker" / "benchmark.txt").read_text().splitlines()
    out = assign(splits, frames, same_games(games), {video_of(line.strip()) for line in lines if line.strip()})
    for source, videos in out.items():
        added = Counter(split for v, split in videos.items() if v not in splits.get(source, {}))
        logger.info(f"{source}: {len(videos)} videos, added {dict(added)}")
    if not dry_run:
        SPLITS_PATH.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="report what would be added, write nothing")
    main(parser.parse_args().dry_run)

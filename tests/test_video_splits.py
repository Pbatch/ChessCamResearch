"""The frozen splits of the YouTube videos: kept as sources grow, and never splitting a game between them."""

import pytest

from camera_chess.config import get_config
from camera_chess.videos import splits as video_splits_module
from camera_chess.videos.sources import VIDEO_SOURCES
from camera_chess.videos.splits import SPLITS, assign, hold_out, load_splits, same_games, split_of


def _positions(prefix, n):
    return {f"{prefix}{i}" for i in range(n)}


def test_whole_videos_are_held_out_until_they_have_their_share():
    frames = {v: 4 for v in "abcdefghij"}
    held = hold_out(frames, 0.1)
    assert len(held) == 1
    assert hold_out(frames, 0.1) == held


def test_adding_videos_changes_no_frozen_split():
    first = assign({}, {"chessflow": {f"v{i}": 10 for i in range(20)}}, [])
    assert set(first["chessflow"].values()) == set(SPLITS)
    grown = assign(first, {"chessflow": {f"v{i}": 10 for i in range(200)}}, [])
    assert {v: grown["chessflow"][v] for v in first["chessflow"]} == first["chessflow"]
    assert len(grown["chessflow"]) == 200


def test_a_new_videos_split_does_not_depend_on_the_others_added():
    frozen = {"chessflow": {"old": "train"}}
    alone = assign(frozen, {"chessflow": {"new": 10}}, [])
    among = assign(frozen, {"chessflow": {"new": 10, **{f"v{i}": 10 for i in range(50)}}}, [])
    assert alone["chessflow"]["new"] == among["chessflow"]["new"]


@pytest.mark.parametrize("split", SPLITS)
def test_a_copy_of_a_frozen_game_joins_its_split(split):
    frozen = {"chessbase_india": {"a": split}, "chessflow": {"old": "train"}}
    out = assign(frozen, {"chessflow": {"b": 10}}, [{"chessbase_india/a", "chessflow/b_game_2"}])
    assert out["chessflow"]["b"] == split


def test_new_copies_share_a_split():
    videos = {f"v{i}": 10 for i in range(100)}
    copies = [{f"chessflow/v{i}", f"anna_cramling/v{i + 50}"} for i in range(50)]
    out = assign({}, {"chessflow": videos, "anna_cramling": videos}, copies)
    assert all(out["chessflow"][f"v{i}"] == out["anna_cramling"][f"v{i + 50}"] for i in range(50))


def test_copies_frozen_apart_are_refused():
    frozen = {"chessflow": {"a": "train", "b": "test"}}
    with pytest.raises(ValueError, match="same game"):
        assign(frozen, {}, [{"chessflow/a", "chessflow/b"}])


def test_only_benchmark_videos_are_yunkers_test():
    out = assign({}, {"yunker": {f"v{i}": 10 for i in range(100)}}, [], {"v7"})
    assert [v for v, split in out["yunker"].items() if split == "test"] == ["v7"]


def test_the_same_game_is_found_when_one_copy_is_cut_short_but_not_from_a_shared_line():
    game = _positions("a", 40)
    games = {
        "chessflow/whole": game,
        "chessflow/short": _positions("a", 12),
        "chessflow/same_line": _positions("a", 10) | _positions("b", 30),
        "chessflow/other": _positions("c", 40),
    }
    assert same_games({k: games[k] for k in ("chessflow/whole", "chessflow/same_line", "chessflow/other")}) == []
    assert {"chessflow/whole", "chessflow/short"} in same_games(
        {k: games[k] for k in ("chessflow/whole", "chessflow/short", "chessflow/other")}
    )


def test_the_committed_splits_are_valid():
    frozen = load_splits()
    assert set(frozen) >= set(VIDEO_SOURCES)
    for videos in frozen.values():
        assert set(videos.values()) == set(SPLITS)


@pytest.mark.data
@pytest.mark.skipif(
    not all((get_config().DATA_ROOT / s.crops_dir_name / "annotations.json").is_file() for s in VIDEO_SOURCES.values()),
    reason="needs every source's crops",
)
def test_no_game_is_in_two_splits():
    frozen = load_splits()
    _, games = video_splits_module.local_videos()
    copies = same_games(games)
    assert copies
    crossing = [g for g in copies if len({split_of(frozen, x.split("/")[0], x) for x in g}) > 1]
    assert not crossing

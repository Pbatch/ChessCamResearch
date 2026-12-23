import json

import chess
import numpy as np
import pytest

from camera_chess.videos import make_training_data
from camera_chess.videos.make_training_data import (
    AFTER,
    BEFORE,
    CLASSES,
    LEAD_OUT,
    PER_POSITION,
    crop,
    crop_box,
    frame_times,
    labels,
    positions,
    snap_times,
)

GAME = {"moves": ["e2e4", "e7e5", "g1f3"], "times": [10.0, 20.0, 21.0]}


def test_labels_are_in_fen_order():
    out = labels(chess.Board())
    assert "".join(CLASSES[i] for i in out[:8]) == "rnbqkbnr"
    assert "".join(CLASSES[i] for i in out[-8:]) == "RNBQKBNR"
    assert (out[16:48] == 0).all()


def test_positions_run_from_move_to_move():
    out = positions(GAME)
    assert [board.board_fen() for board, _, _ in out][-1] == "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R"
    assert [(start, end) for _, start, end in out] == [
        pytest.approx((10.0, 20.0)),
        pytest.approx((20.0, 21.0)),
        pytest.approx((21.0, 21.0 + LEAD_OUT)),
    ]


def test_frame_times_keep_clear_of_moves():
    chosen = frame_times(GAME)
    by_ply = {}
    for board, t in chosen:
        by_ply.setdefault(board.ply(), []).append(t)
    # After e7e5 the position stands 1s, too short once the windows around moves are cut
    assert set(by_ply) == {1, 3}
    assert len(by_ply[1]) == PER_POSITION
    assert all(10.0 + AFTER < t < 20.0 - BEFORE for t in by_ply[1])
    # The last position has no move after it, so runs to LEAD_OUT
    assert all(21.0 + AFTER < t < 21.0 + LEAD_OUT for t in by_ply[3])


def test_frame_times_are_capped_per_video(monkeypatch):
    monkeypatch.setattr(make_training_data, "MAX_FRAMES", 4)
    board, moves = chess.Board(), []
    for _ in range(10):
        move = next(iter(board.legal_moves))
        board.push(move)
        moves.append(move.uci())
    chosen = frame_times({"moves": moves, "times": [10.0 * (i + 1) for i in range(10)]})
    times = [t for _, t in chosen]
    assert len(times) == 4 and times == sorted(times)
    assert chosen[0][0].ply() == 1 and chosen[-1][0].ply() == 10


def test_crop_box_is_the_board_region_within_the_frame():
    # Board region 100x100 at (50, 120)
    assert crop_box((50, 120, 100, 100), width=500, height=500) == (50, 120, 150, 220)
    assert crop_box((50, 150, 100, 100), width=120, height=230) == (50, 150, 120, 230)


def test_crop_blacks_out_the_overlay():
    frame = np.full((100, 100, 3), 255, np.uint8)
    out = crop(frame, (10, 10, 60, 60), overlay=(50, 0, 40, 30))
    assert out.shape == (50, 50, 3)
    assert (out[:20, 40:] == 0).all()
    assert (out[20:] == 255).all() and (out[:, :40] == 255).all()


def test_benchmark_games_are_refused(tmp_path, monkeypatch):
    benchmark = tmp_path / "benchmark.txt"
    benchmark.write_text("D81hFXZ0Cp4\n")
    monkeypatch.setattr(make_training_data, "benchmark_path", lambda: benchmark)
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(ValueError, match="tracker replay"):
        make_training_data.main(["yunker/other", "yunker/D81hFXZ0Cp4_game_2"], out)
    # Refused before the output folder is rebuilt
    assert out.exists()


@pytest.fixture
def dataset(monkeypatch):
    """A dataset whose probabilities read the start position after e4 on every frame"""
    board = chess.Board()
    board.push_uci("e2e4")
    probs = np.zeros((400, 64, len(CLASSES)), np.float32)
    probs[:, np.arange(64), labels(board)] = 1
    monkeypatch.setattr(make_training_data, "load_config", lambda d: {"roi": [0, 0, 8, 8], "overlay_roi": [0, 0, 1, 1]})
    monkeypatch.setattr(make_training_data, "load_probs", lambda d: (probs, {"fps": 4, "roi": [0, 0, 8, 8]}))
    return probs


def test_videos_the_model_mostly_disagrees_with_are_skipped(dataset, monkeypatch, tmp_path):
    # Every position after the first is a different one, so most frames disagree
    game = {"moves": ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5"], "times": [10.0, 20.0, 30.0, 40.0, 50.0]}
    monkeypatch.setattr(make_training_data, "load_game", lambda d: game)
    dataset[:] = 0
    dataset[:, :, 0] = 1
    assert make_training_data.make("yunker/x", tmp_path) == []


@pytest.mark.parametrize(("end_mismatches", "plies"), [(1, {1, 2, 3}), (2, {1, 2})])
def test_only_the_last_position_is_dropped_when_the_overlay_ends_elsewhere(dataset, monkeypatch, end_mismatches, plies):
    game = {"moves": ["e2e4", "e7e5", "g1f3"], "times": [10.0, 20.0, 30.0], "end_mismatches": end_mismatches}
    monkeypatch.setattr(make_training_data, "load_game", lambda d: game)
    # Read each position from its move on
    dataset[:] = 0
    for board, start, _ in positions(game):
        dataset[round(start * 4) :] = 0
        dataset[round(start * 4) :, np.arange(64), labels(board)] = 1
    kept, _ = make_training_data.choose("yunker/x")
    assert {ply for _, _, _, ply, _, _ in kept} == plies


def test_frames_in_an_excluded_range_are_left_out(dataset, monkeypatch):
    monkeypatch.setattr(make_training_data, "load_game", lambda d: {"moves": ["e2e4"], "times": [10.0]})
    kept, _ = make_training_data.choose("yunker/x")
    times = [t for _, t, *_ in kept]
    config = make_training_data.load_config("yunker/x") | {"exclude": [[0, 1], [times[1] - 0.01, times[1] + 0.01]]}
    monkeypatch.setattr(make_training_data, "load_config", lambda d: config)
    kept, _ = make_training_data.choose("yunker/x")
    assert [t for _, t, *_ in kept] == [times[0], *times[2:]]


def test_a_frame_the_video_lacks_moves_to_the_nearest_unused_one():
    kept = [("a", 4.0, 64, 1, 1.0, 5.0), ("b", 5.0, 64, 1, 2.0, None), ("c", 6.0, 64, 1, 3.0, 3.0)]
    # Of frames 4, 5 and 6 there is no 5, and 4 and 6 are taken
    out = make_training_data.on_frames(kept, {2, 4, 6, 7}, 1.0, 10)
    assert out == [kept[0], ("b", 7.0, 64, 1, 4.0, None), kept[2]]
    assert make_training_data.on_frames(kept, {4, 5, 6}, 1.0, 10) == kept
    # The later of two as near
    assert make_training_data.on_frames(kept[1:2], {4, 6}, 1.0, 10)[0][1] == 6.0


def test_probabilities_for_another_region_are_refused(dataset, monkeypatch, tmp_path):
    monkeypatch.setattr(make_training_data, "load_game", lambda d: GAME)
    monkeypatch.setattr(make_training_data, "load_config", lambda d: {"roi": [1, 1, 8, 8], "overlay_roi": [0, 0, 1, 1]})
    with pytest.raises(ValueError, match="another region"):
        make_training_data.make("yunker/x", tmp_path)


def test_each_crop_is_hashed_as_crop_yunker_hashes_it(dataset, monkeypatch, tmp_path):
    rng = np.random.default_rng(0)
    frames = rng.integers(0, 255, (400, 8, 8, 3), np.uint8)

    monkeypatch.setattr(make_training_data, "load_game", lambda d: {"moves": ["e2e4"], "times": [10.0]})
    monkeypatch.setattr(make_training_data, "video_meta", lambda p: (len(frames), 4.0, 8, 8))
    monkeypatch.setattr(make_training_data, "read_video_frames", lambda p, indices: [frames[i] for i in indices])
    monkeypatch.setattr(make_training_data, "frame_indices", lambda p: set(range(len(frames))))
    monkeypatch.setattr(make_training_data, "video_path", lambda d: tmp_path / "x.mp4")
    (tmp_path / "images" / "train").mkdir(parents=True)
    annotations = make_training_data.make("yunker/x", tmp_path)
    assert annotations
    script = make_training_data.crop_script()
    for a in annotations:
        frame = frames[make_training_data.frame_index(a["time"], 4, len(frames))]
        bgr = script.crop(frame, [0, 0, 8, 8], [0, 0, 1, 1])
        assert a["crop_hash"] == script.dhash(bgr)


def test_neighbor_position_better_match_is_dropped(monkeypatch):
    # 5 positions (15 frames); one frame in position 2 still shows position 1 (prev fits +2 squares better)
    game = {"moves": ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5"], "times": [10.0, 20.0, 30.0, 40.0, 50.0]}
    fps = 4
    probs = np.zeros((300, 64, len(CLASSES)), np.float32)
    stood = positions(game)
    for board, start, end in stood:
        lo, hi = max(0, round(start * fps)), min(len(probs), round(end * fps) + 1)
        probs[lo:hi, np.arange(64), labels(board)] = 1.0

    # Corrupt one chosen frame of position 2 (after e7e5) to read position 1 (after e2e4) instead
    chosen = frame_times(game)
    lagged_t = next(t for b, t in chosen if b.ply() == 2)
    lagged_idx = make_training_data.frame_index(lagged_t, fps, len(probs))
    probs[lagged_idx] = 0.0
    probs[lagged_idx, np.arange(64), labels(stood[0][0])] = 1.0

    monkeypatch.setattr(make_training_data, "load_config", lambda d: {"roi": [0, 0, 8, 8], "overlay_roi": [0, 0, 1, 1]})
    monkeypatch.setattr(make_training_data, "load_probs", lambda d: (probs, {"fps": fps, "roi": [0, 0, 8, 8]}))
    monkeypatch.setattr(make_training_data, "load_game", lambda d: game)

    kept, note = make_training_data.choose("yunker/x")
    assert note == "1 dropped"
    assert len(kept) == len(chosen) - 1
    assert all(t != lagged_t for _, t, *_ in kept)


def test_snap_times_snaps_transitions_and_falls_back_to_video_median():
    game = {"moves": ["e2e4", "e7e5", "g1f3", "b8c6"], "times": [10.0, 20.0, 30.0, 40.0]}
    fps = 4
    # True transitions are at 9.5s (-0.5s), 19.5s (-0.5s), 30.75s (+0.75s), and move 4 is occluded (all empty)
    true_times = [9.5, 19.5, 30.75, 40.0]
    probs = np.zeros((220, 64, len(CLASSES)), np.float32)
    board = chess.Board()
    probs[: round(true_times[0] * fps), np.arange(64), labels(board)] = 1.0
    for i, move in enumerate(game["moves"]):
        board.push_uci(move)
        lo = round(true_times[i] * fps)
        hi = round(true_times[i + 1] * fps) if i + 1 < len(true_times) else len(probs)
        if i == 3:
            # Occluded move 4: model reads empty board
            probs[lo:hi, :, 0] = 1.0
        else:
            probs[lo:hi, np.arange(64), labels(board)] = 1.0

    snapped = snap_times(game, probs, fps)
    # Moves 1-3 snap directly; move 4 falls back to overlay_time (40.0) + video median (-0.5) = 39.5
    assert snapped == pytest.approx([9.5, 19.5, 30.75, 39.5])


# White's pawn takes the rook on g8 and promotes; Black's knight then takes the new piece
PROMOTION = {
    "moves": ["e2e4", "f7f5", "e4f5", "g7g6", "f5g6", "g8f6", "g6h7", "h8g8", "h7g8q", "f6g8"],
    "times": [10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0, 24.0, 26.0, 40.0],
}


def piece_on(board, square):
    piece = board.piece_at(chess.parse_square(square))
    return None if piece is None else piece.symbol()


def test_a_pawn_left_on_the_board_is_labelled_as_the_pawn_until_its_square_changes():
    out = positions({**PROMOTION, "pawns_left": {8: None}})
    assert len(out) == len(PROMOTION["moves"])
    # The promotion is the true move, but a white pawn stood on g8 until the knight took it
    board, start, end = out[8]
    assert piece_on(board, "g8") == "P"
    assert (start, end) == (pytest.approx(26.0), pytest.approx(40.0))
    assert piece_on(out[9][0], "g8") == "n"


def test_a_pawn_swapped_later_splits_its_position_at_the_swap():
    out = positions({**PROMOTION, "pawns_left": {8: 30.0}})
    assert len(out) == len(PROMOTION["moves"]) + 1
    assert [(piece_on(board, "g8"), start, end) for board, start, end in out[8:10]] == [
        ("P", pytest.approx(26.0), 30.0),
        ("Q", 30.0, pytest.approx(40.0)),
    ]
    # Frames keep clear of the hand making the swap, as of a move
    chosen = [(piece_on(board, "g8"), t) for board, t in frame_times({**PROMOTION, "pawns_left": {8: 30.0}})]
    assert all(t < 30.0 - BEFORE for symbol, t in chosen if symbol == "P")
    assert all(30.0 + AFTER < t < 40.0 - BEFORE for symbol, t in chosen if symbol == "Q")


def test_add_keeps_the_other_datasets_and_redoes_these(tmp_path, monkeypatch):
    benchmark = tmp_path / "benchmark.txt"
    benchmark.write_text("")
    monkeypatch.setattr(make_training_data, "benchmark_path", lambda: benchmark)
    out = tmp_path / "out"
    (out / "images" / "train").mkdir(parents=True)
    old = [{"image": f"images/train/{g}.jpg", "group": f"yunker/{g}"} for g in ("kept", "redone")]
    for a in old:
        (out / a["image"]).write_bytes(b"")
    (out / "annotations.json").write_text(json.dumps(old))

    def make(dataset, out_dir, checked=True):
        image = f"images/train/{dataset.split('/')[1]}_new.jpg"
        (out_dir / image).write_bytes(b"")
        return [{"image": image, "group": dataset}]

    monkeypatch.setattr(make_training_data, "make", make)
    make_training_data.main(["yunker/redone", "yunker/added"], out, add=True)
    images = [a["image"] for a in json.loads((out / "annotations.json").read_text())]
    assert images == ["images/train/kept.jpg", "images/train/redone_new.jpg", "images/train/added_new.jpg"]
    assert sorted(p.name for p in (out / "images" / "train").iterdir()) == [
        "added_new.jpg",
        "kept.jpg",
        "redone_new.jpg",
    ]

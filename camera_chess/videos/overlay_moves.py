"""Reads a game's moves from the 2D board some videos draw over the camera view, for use as ground truth.

Each video needs `overlay_roi` ([x, y, width, height] of the 2D board, white or black at the bottom) in
video_config.yaml, which camera_chess.videos.find_boards or roi_labeller writes. Each frame's board is read by
ChessQ Lite V6 Nano on TensorRT (`NanoClassifier`), or ChessQ Lite V6 (`LiteClassifier`).
The game is followed by accepting the legal move (or pair of moves) that best explains the overlay, by the summed
log-probability of every square, for several frames in a row. Scoring with probabilities, not hard labels, stops one
confidently misread piece from picking the wrong move.

Only frames that a reachable position explains are used: the current one, one or two legal moves on, or the start
position. Anything else, such as the camera view or the wall once the overlay is taken away, is ignored. So are frames
where the overlay's 8x8 grid doesn't fill its box, such as a full-screen board on an end screen, part of which can pass
for a position late in a game (see is_overlay).

Usage: python -m camera_chess.videos.overlay_moves -d yunker/Br8Y3kCJRCs [-d ...] [--classifier nano|lite] [--retry] [--jobs 4]
By default uses ChessQ Lite V6 Nano (`nano`, 384px on TensorRT). With --retry, reads again with ChessQ Lite V6 (`lite`,
644px) any video where `nano` finds no games or ends with >1 mismatched squares, whose last position make_training_data drops.
That takes about 2 minutes a video, one at a time.
Writes gt.pgn and overlay_moves.json (with each move's time) to the dataset. A new game starts whenever the start
position comes back, and a video of several games is cut into a dataset per game, `<dataset>_game_N` (see write).

A promotion whose pawn the players left on the board, as blitz players often do, is marked by hand in gt.pgn with a
comment on the move: `{ [%pawn_left] }` if the pawn stood there until the square next changed, or
`{ [%pawn_left 433.0] }` if it was swapped for the new piece at that second of the video. The overlay shows the new
piece either way, so it stays the true move, but camera_chess.videos.make_training_data labels the square as the pawn.
Rerunning this keeps such comments on moves that are read the same again.
"""

import argparse
import copy
import gc
import itertools
import json
import multiprocessing
import queue
import re
import subprocess
import threading

import chess
import chess.pgn
import numpy as np
from loguru import logger

from camera_chess.chessqueries.core import PIECE_SYMBOLS
from camera_chess.config import get_config
from camera_chess.videos import ffmpeg
from camera_chess.videos.config import load_all, load_config, save_all, video_path

# Output classes, with '.' for an empty square, in python-chess's piece order
SYMBOLS = PIECE_SYMBOLS
# The label of a square read with less confidence than MIN_CONFIDENCE, e.g. under an arrow
UNKNOWN = -1
MIN_CONFIDENCE = 0.5
# Lowest probability a square's reading can give, so one misread square costs at most -log(this) when scoring
MIN_PROBABILITY = 1e-4
# Frames grouped per classify_batch call
BATCH = 32
SIZE = 384
# Frames read per second of video
FPS = 5
# Frames in a row a position must be seen for before it is accepted
STABLE = 3
# Log-likelihood a candidate must beat the current position by
MARGIN = 4.0
# Readable squares the accepted position may disagree on
MAX_MISMATCHES = 3
# Log-likelihood each extra move costs, so a pair that only adds a reply on unreadable squares loses
MOVE_COST = 2.0
# Start-position squares that may disagree, as arrows and highlights can hide a few
START_MISMATCHES = 2
# Lowest grid_score of a frame showing the overlay. Real ones score 0.69 or more (median 0.97), and end screens and the
# camera view 0.02 or less.
MIN_GRID_SCORE = 0.5
# Seconds a game's part of a video starts before its start position is seen, as the overlay can be hidden while the
# board is set up and only come back as the first move is played
LEAD_IN = 3.0


# Frames decoded ahead of the classifier
READ_AHEAD = 32


def grid_score(board):
    """How much of the colour variance between an (N, N, 3) crop's 64 squares the light and dark pattern explains, 0 to
    1, from the squares' corners, which pieces leave clear. Works for any two board colours."""
    size = len(board) // 8
    near, far = slice(size // 10, size // 4), slice(size - size // 4, size - size // 10)
    squares = board[: 8 * size, : 8 * size].reshape(8, size, 8, size, 3).transpose(0, 2, 1, 3, 4)
    corners = [squares[:, :, rows, cols].reshape(64, -1, 3) for rows in (near, far) for cols in (near, far)]
    colors = np.median(np.concatenate(corners, axis=1), axis=1)
    dark = np.add.outer(np.arange(8), np.arange(8)).ravel() % 2 == 1
    total = ((colors - colors.mean(axis=0)) ** 2).sum()
    within = sum(((c - c.mean(axis=0)) ** 2).sum() for c in (colors[dark], colors[~dark]))
    return float(1 - within / total) if total > 0 else 0.0


def is_overlay(board):
    """Whether a crop of the overlay's box holds the whole overlay, not the camera view or part of a bigger board"""
    return grid_score(board) >= MIN_GRID_SCORE


def read_frames(path, roi, size=SIZE):
    """Yields (time, size x size x 3 crop) at FPS of the frames showing the overlay, read on a thread, so ffmpeg keeps decoding while the
    classifier runs instead of waiting on a full pipe (a frame is far bigger than the pipe's buffer)."""
    frames = queue.Queue(maxsize=READ_AHEAD)
    errors = []

    def read():
        try:
            for t, frame in ffmpeg.read_frames(path, roi, size, FPS):
                if is_overlay(frame):
                    frames.put((t, frame))
        except Exception as error:  # noqa: BLE001 - re-raised below, on the caller's thread
            errors.append(error)
        finally:
            frames.put(None)

    threading.Thread(target=read, daemon=True).start()
    while (item := frames.get()) is not None:
        yield item
    if errors:
        raise errors[0]


def classified(path, roi, classifier):
    """Yields (time, each square's label, log-probabilities) for each frame, classified BATCH frames at a time"""
    size = getattr(classifier, "size", SIZE)
    stream = read_frames(path, roi) if size == SIZE else read_frames(path, roi, size=size)
    for batch in itertools.batched(stream, BATCH):
        times, frames = zip(*batch)
        labels, log_probs = classifier.classify_batch(np.stack(frames))
        yield from zip(times, labels, log_probs)


# Frames with fewer readable squares than this are skipped, as a frame of unreadable squares matches any position
MIN_KNOWN = 56


# The piece of each symbol after '.', for reading a board's bitboards
PIECES = [chess.Piece.from_symbol(symbol) for symbol in SYMBOLS[1:]]


def placement(board):
    """Each square's index in SYMBOLS, from the board's 12 piece bitboards at once, as reading 64 squares one by one
    is slow when it is done for every candidate"""
    masks = np.array([board.pieces_mask(p.piece_type, p.color) for p in PIECES], dtype="<u8")
    bits = np.unpackbits(masks.view(np.uint8).reshape(12, 8), axis=1, bitorder="little")
    return (bits * np.arange(1, 13)[:, None]).sum(axis=0)


def mismatches(observed, expected):
    """Squares, of those readable, where the observed placement differs from each expected one"""
    return ((observed != expected) & (observed != UNKNOWN)).sum(axis=-1)


def after_replies(board, before, replies):
    """The placement after each reply, as a (len(replies), 64) array, from the placement `before` them: each reply moves
    a piece (promoting it), and a castle its rook or an en passant capture removes the pawn taken. Much quicker than
    pushing every reply and reading its board."""
    rows = np.arange(len(replies))
    after = np.tile(before, (len(replies), 1))
    origins = np.array([m.from_square for m in replies], dtype=int)
    pieces = before[origins]
    for i, move in enumerate(replies):
        if move.promotion:
            pieces[i] = SYMBOLS.index(chess.Piece(move.promotion, board.turn).symbol())
        if board.is_castling(move):
            rank = chess.square_rank(move.from_square)
            files = (7, 5) if chess.square_file(move.to_square) > chess.square_file(move.from_square) else (0, 3)
            rook_from, rook_to = (chess.square(f, rank) for f in files)
            after[i, rook_to], after[i, rook_from] = before[rook_from], 0
        elif board.is_en_passant(move):
            after[i, chess.square(chess.square_file(move.to_square), chess.square_rank(move.from_square))] = 0
    after[rows, [m.to_square for m in replies]] = pieces
    after[rows, origins] = 0
    return after


def candidates(board):
    """Move lists one or two moves on, and their placements as an (N, 64) array. Only the first moves are pushed, and
    the replies' placements patched from theirs (see after_replies), as pushing and reading ~1000 boards is slow."""
    moves, placements = [], []
    for move1 in board.legal_moves:
        board.push(move1)
        before = placement(board)
        replies = list(board.legal_moves)
        moves += [[move1], *([move1, move2] for move2 in replies)]
        placements += [before[None], after_replies(board, before, replies)] if replies else [before[None]]
        board.pop()
    return moves, np.concatenate(placements).astype(int) if placements else np.zeros((0, 64), dtype=int)


def track(path, roi, classifier):
    """Games from the overlay, starting a new one whenever the start position comes back. Each game has the `start`
    time its start position was first seen, its moves as (time, uci) and `end_mismatches`, the squares its last
    explained frame disagrees with the final position on, which is 0 unless a move was still waiting to be seen for
    long enough."""
    start = placement(chess.Board())
    games: list[dict] = []
    board = None
    flipped = False
    moves, placements, costs = [], np.zeros((0, 64), dtype=int), np.zeros(0)
    last = None
    # The candidate seen on the last frames, and for how many frames in a row
    pending, count = None, 0

    def finish():
        if games and last is not None:
            games[-1]["end_mismatches"] = int(mismatches(last, placement(board)))

    for t, observed, log_probs in classified(path, roi, classifier):
        if (observed != UNKNOWN).sum() < MIN_KNOWN:
            continue
        if board is None or len(board.move_stack) > 1:
            is_normal = mismatches(observed, start) <= START_MISMATCHES
            is_flipped = not is_normal and mismatches(observed[::-1], start) <= START_MISMATCHES
            if is_normal or is_flipped:
                finish()
                flipped = is_flipped
                logger.info(f"Game {len(games) + 1} starts at {t:.1f}s{' (flipped)' if flipped else ''}")
                games.append({"start": round(t, 1), "moves": []})
                board = chess.Board()
                moves, placements = candidates(board)
                costs = MOVE_COST * np.array([len(m) for m in moves])
                pending, count = None, 0
                continue
        if board is None:
            continue
        if flipped:
            observed, log_probs = observed[::-1], log_probs[::-1]
        # Only frames a reachable position explains count, so others don't end a move's run of frames or the game
        off = mismatches(observed, placements)
        if mismatches(observed, placement(board)) > MAX_MISMATCHES and not (off <= MAX_MISMATCHES).any():
            continue
        last = observed
        # The game is over
        if not moves:
            continue
        current = log_probs[np.arange(64), placement(board)].sum()
        scores = log_probs[np.arange(64), placements].sum(axis=1) - costs
        index = int(scores.argmax())
        if scores[index] < current + MARGIN or off[index] > MAX_MISMATCHES:
            pending, count = None, 0
            continue
        key = tuple(m.uci() for m in moves[index])
        pending, count = (key, count + 1) if key == pending else (key, 1)
        if count >= STABLE:
            for move in moves[index]:
                games[-1]["moves"].append((round(t - (STABLE - 1) / FPS, 1), move.uci()))
                board.push(move)
            moves, placements = candidates(board)
            costs = MOVE_COST * np.array([len(m) for m in moves])
            pending, count = None, 0
    finish()
    # A start position seen again after a single move is a reset, not a game
    return [game for game in games if len(game["moves"]) > 1]


def keyframes(path):
    """The video's keyframe timestamps in seconds, which read_frames' times and ffmpeg's -ss both count in (the first
    frame's isn't always 0)"""
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-of", "json", "-show_entries", "packet=pts_time,flags"]
    packets = json.loads(subprocess.run([*cmd, path], check=True, capture_output=True, text=True).stdout)["packets"]
    return sorted(float(p["pts_time"]) for p in packets if "K" in p.get("flags", ""))


def frame_at(path, t):
    """0-based display-order frame index nearest to `t` seconds in `path`, for recording where a cut clip starts."""
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-of", "json", "-show_entries", "packet=pts_time"]
    packets = json.loads(subprocess.run([*cmd, path], check=True, capture_output=True, text=True).stdout)["packets"]
    pts = sorted(float(p["pts_time"]) for p in packets if "pts_time" in p)
    return int(np.argmin(np.abs(np.array(pts) - t))) if pts else 0


# Seconds past a keyframe to seek to so that ffmpeg starts a copy at that keyframe (see cut_video)
SEEK_MARGIN = 0.2


def cut_video(path, out_path, start, end, earliest=0.0, latest=None):
    """Copies the video from a keyframe up to `end` seconds (None: the end of the video) and returns the second it
    starts at, as copying the stream can only start at a keyframe: the last at or before `start` that is no earlier than
    `earliest`, else the first after `start` and no later than `latest`. With neither (keyframes are 5s apart in the
    Yunker videos) it re-encodes from `start`, which takes about a minute for ten minutes of 720p."""
    times = keyframes(path)
    before = [k for k in times if earliest <= k <= start]
    after = [k for k in times if start < k and (latest is None or k <= latest)]
    duration = lambda s: [] if end is None else ["-t", f"{end - s:.3f}"]
    if before or after:
        s = before[-1] if before else after[0]
        # Input seeking with a copied stream starts at the last keyframe at or before -ss, but on a video with B-frames
        # (in an MKV, or YouTube's fragmented MP4s) ffmpeg first moves -ss back by 3/23 s, which without the margin
        # lands on the keyframe before
        cmd = ["ffmpeg", "-v", "error", "-y", "-ss", f"{s + SEEK_MARGIN:.3f}", "-i", path, *duration(s), "-an"]
        subprocess.run([*cmd, "-c:v", "copy", "-avoid_negative_ts", "make_zero", out_path], check=True)
        return s
    cmd = ["ffmpeg", "-v", "error", "-y", "-ss", str(start), "-i", path, *duration(start), "-an", "-c:v", "libx264"]
    subprocess.run([*cmd, "-crf", "18", "-preset", "fast", out_path], check=True)
    return start


PAWN_LEFT = re.compile(r"\[%pawn_left(?:\s+([\d.]+))?\]")


def read_comments(path):
    """Each move's comment in a gt.pgn, by its index in the game, as (uci, comment)"""
    if not path.exists():
        return {}
    with path.open() as f:
        game = chess.pgn.read_game(f)
    if game is None:
        return {}
    return {i: (node.move.uci(), node.comment) for i, node in enumerate(game.mainline()) if node.comment}


def read_pawns_left(dataset):
    """The promotions whose pawn was left on the board, by move index: the second of the video the pawn was swapped
    for the new piece, or None if it stood until the square next changed"""
    out = {}
    for i, (uci, comment) in read_comments(get_config().DATA_ROOT / dataset / "gt.pgn").items():
        if (match := PAWN_LEFT.search(comment)) is not None:
            if len(uci) != 5:
                raise ValueError(f"{dataset}: move {i + 1}, {uci}, is marked [%pawn_left] but isn't a promotion")
            out[i] = None if match.group(1) is None else float(match.group(1))
    return out


def write_game(dataset, game):
    d = get_config().DATA_ROOT / dataset
    # Comments added by hand, kept on the moves that are read the same again
    comments = read_comments(d / "gt.pgn")
    pgn = chess.pgn.Game()
    node = pgn
    for i, (_, uci) in enumerate(game["moves"]):
        node = node.add_variation(chess.Move.from_uci(uci))
        if i in comments and comments[i][0] == uci:
            node.comment = comments[i][1]
    pgn.headers["Result"] = node.board().result()
    (d / "gt.pgn").write_text(str(pgn) + "\n")
    entry = {
        "times": [t for t, _ in game["moves"]],
        "moves": [m for _, m in game["moves"]],
        "end_mismatches": game["end_mismatches"],
    }
    if "cut_start_frame" in game:
        entry["cut_start_frame"] = int(game["cut_start_frame"])
    if "cut_start" in game:
        entry["cut_start"] = round(float(game["cut_start"]), 6)
    (d / "overlay_moves.json").write_text(json.dumps([entry], indent=1))


def write(dataset, games):
    """Writes gt.pgn and overlay_moves.json to the dataset. A video of several games is instead cut into a dataset per
    game, `<dataset>_game_N`, from about LEAD_IN before its start position is first seen (the keyframe nearest it, but
    after the last game's last move; see cut_video) to where the next part starts, with its times from the cut and its own entry in video_config.yaml, so each
    dataset is one game from its video's start."""
    if len(games) == 1:
        write_game(dataset, games[0])
        return
    config = load_config(dataset)
    parts = {}
    cuts = [
        max(game["start"] - LEAD_IN, prev["moves"][-1][0] if prev else 0) for prev, game in zip([None, *games], games)
    ]
    for n, (prev, game) in enumerate(zip([None, *games], games), 1):
        part = f"{dataset}_game_{n}"
        end = round(cuts[n], 1) if n < len(games) else None
        part_dir = get_config().DATA_ROOT / part
        part_dir.mkdir(parents=True, exist_ok=True)
        # From a keyframe after the last game's last move, and at least a second before this game's first
        earliest = prev["moves"][-1][0] if prev else 0.0
        start = cut_video(
            video_path(dataset), part_dir / "video.mp4", cuts[n - 1], end, earliest, game["moves"][0][0] - 1
        )
        cut_frame = frame_at(video_path(dataset), start)
        logger.info(
            f"Cut {start:.2f}s (frame {cut_frame}) to {end if end is not None else 'the end'}s of {dataset} into {part}"
        )
        moves = [(round(t - start, 1), uci) for t, uci in game["moves"]]
        write_game(part, {**game, "moves": moves, "cut_start": start, "cut_start_frame": cut_frame})
        # A deep copy, as safe_dump writes lists shared between entries as aliases
        parts[part] = copy.deepcopy(config)
    # Read again, as video_config.yaml may have changed while the video was cut (e.g. boxes saved by roi_labeller)
    save_all(load_all() | parts)


class ChessQClassifier:
    """Whole-board ChessQueries model on TensorRT.
    Reads 2D boards across all themes and skips static frames via _changed()."""

    NAME: str = ""

    def __init__(self, name: str | None = None):
        from camera_chess.videos.chesscam_model import BATCH as MODEL_BATCH
        from camera_chess.videos.chesscam_model import ChessCamModel

        model_name = name or self.NAME
        models = get_config().MODELS_ROOT
        self.model = ChessCamModel(models / f"{model_name}.onnx", models / f"{model_name}.engine")
        self.batch = MODEL_BATCH
        self.size = self.model.size
        # Last classified board crop and its (label, log_probs), to reuse while the 2D overlay stands still
        self._prev_board: np.ndarray | None = None
        self._prev_result: tuple[np.ndarray, np.ndarray] | None = None

    @staticmethod
    def _changed(a: np.ndarray, b: np.ndarray) -> bool:
        """True if two 2D board crops differ by more than H.264 static-frame jitter (a move changes >=1 square)."""
        diff = np.abs(a.astype(np.int16) - b.astype(np.int16))
        return bool(diff.mean() > 1.0 or (diff.max(-1) > 20).mean() > 0.002)

    def classify_batch(self, boards):
        """Returns (labels (N, 64), log_probs (N, 64, 13)) in python-chess square order (a1..h8) from (N, H, W, 3) RGB
        boards of any N. Only runs the model on frames where the 2D board actually changed from the last classified frame."""
        import cv2

        run_indices: list[int] = []
        # Map each slot i to either -1 (use self._prev_result) or index into run_indices
        source: list[int] = []
        ref = self._prev_board
        for i, board in enumerate(boards):
            if ref is None or self._changed(board, ref):
                source.append(len(run_indices))
                run_indices.append(i)
                ref = board
            else:
                source.append(len(run_indices) - 1)

        if run_indices:
            changed = boards[run_indices]
            rgba = np.stack(
                [
                    cv2.cvtColor(
                        b
                        if b.shape[0] == self.size and b.shape[1] == self.size
                        else cv2.resize(b, (self.size, self.size)),
                        cv2.COLOR_RGB2RGBA,
                    )
                    for b in changed
                ]
            )
            probs = np.concatenate(
                [self.model.probabilities(c) for c in np.array_split(rgba, -(-len(rgba) // self.batch))]
            )
            # The model's squares are a8..h1 and its classes SYMBOLS' order; the tracker's squares are a1..h8
            probs = probs.reshape(-1, 8, 8, len(SYMBOLS))[:, ::-1].reshape(-1, 64, len(SYMBOLS))
            run_labels = np.where(probs.max(-1) >= MIN_CONFIDENCE, probs.argmax(-1), UNKNOWN)
            run_log_probs = np.log(np.maximum(probs, MIN_PROBABILITY))
            self._prev_board = boards[run_indices[-1]]
            prev_label, prev_log_probs = (
                self._prev_result if self._prev_result is not None else (run_labels[0], run_log_probs[0])
            )
            self._prev_result = (run_labels[-1], run_log_probs[-1])
        else:
            assert self._prev_result is not None
            prev_label, prev_log_probs = self._prev_result
            return (
                np.repeat(prev_label[None], len(source), axis=0),
                np.repeat(prev_log_probs[None], len(source), axis=0),
            )

        labels = np.stack([prev_label if s < 0 else run_labels[s] for s in source])
        log_probs = np.stack([prev_log_probs if s < 0 else run_log_probs[s] for s in source])
        return labels, log_probs


class NanoClassifier(ChessQClassifier):
    """ChessQ Lite V6 Nano (MobileNetV4-Conv-M, 384px) on TensorRT: fast default for 2D overlays."""

    NAME = "chessq-nano-v6-384"


class LiteClassifier(ChessQClassifier):
    """ChessQ Lite V6 (ViT-S, 644px) on TensorRT: slower, higher-capacity fallback."""

    NAME = "chessq-lite-v6-644"


CLASSIFIERS = ("nano", "lite")
# Acceptable end_mismatches before --retry reads a video again with lite
RETRY_MISMATCHES = 1


# The worker process's classifier, built once by start_worker
worker_classifier = None


def start_worker(classifier="nano"):
    global worker_classifier
    # Looked up here, not stored with the names, so a test can swap a class
    worker_classifier = {"nano": NanoClassifier, "lite": LiteClassifier}[classifier]()


def track_dataset(dataset):
    """The dataset's games, read with this process's classifier"""
    path, roi = video_path(dataset), load_config(dataset)["overlay_roi"]
    return dataset, track(path, roi, worker_classifier)


def tracked(datasets, jobs, classifier="nano"):
    """(dataset, games) for each dataset as it finishes, `jobs` videos at a time. Each worker process builds its own
    classifier, which takes a few seconds; four at once read about twice as fast as one, as each mostly waits on
    ffmpeg decoding."""
    jobs = min(jobs, len(datasets))
    if jobs <= 1:
        start_worker(classifier)
        yield from map(track_dataset, datasets)
        return
    # Spawned, not forked, as CUDA can't be used in a forked child
    with multiprocessing.get_context("spawn").Pool(jobs, initializer=start_worker, initargs=(classifier,)) as pool:
        yield from pool.imap_unordered(track_dataset, datasets)


def _needs_retry(games: list[dict]) -> bool:
    return not games or any(g.get("end_mismatches", 0) > RETRY_MISMATCHES for g in games)


def _is_better(candidate: list[dict], baseline: list[dict]) -> bool:
    if not candidate:
        return False
    if not baseline:
        return True
    return (
        sum(g.get("end_mismatches", 0) for g in candidate),
        -sum(len(g["moves"]) for g in candidate),
    ) < (
        sum(g.get("end_mismatches", 0) for g in baseline),
        -sum(len(g["moves"]) for g in baseline),
    )


def _log_games(dataset: str, games: list[dict]) -> None:
    for i, game in enumerate(games):
        board = chess.Board()
        sans = []
        for _, uci in game["moves"]:
            move = chess.Move.from_uci(uci)
            sans.append(board.san(move))
            board.push(move)
        logger.info(
            f"{dataset} game {i + 1}: {len(sans)} plies, last at {game['moves'][-1][0]}s, "
            f"{game['end_mismatches']} squares off the overlay at the end: {' '.join(sans)}"
        )


def _release_worker() -> None:
    global worker_classifier
    if worker_classifier is not None:
        worker_classifier = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass


def main(datasets, jobs=4, classifier="nano", retry_failed=False):
    if classifier == "lite" and jobs > 1:
        # Its TensorRT context takes about 2.9 GB, so a second one doesn't fit beside it on a 6 GB GPU
        logger.info("Reading one video at a time, as ChessQ Lite takes most of the GPU's memory")
        jobs = 1
    retry: dict[str, list[dict]] = {}
    # Written here, one at a time, as cutting a video of several games saves the shared video_config.yaml
    for dataset, games in tracked(datasets, jobs, classifier):
        if classifier == "nano" and _needs_retry(games):
            if retry_failed:
                logger.warning(f"{dataset}: nano incomplete ({len(games)} games); queuing retry with lite")
                retry[dataset] = games
                continue
            logger.warning(f"{dataset}: nano incomplete ({len(games)} games); --retry reads it again with lite")
        write(dataset, games)
        _log_games(dataset, games)

    if retry:
        # Free nano's GPU context before loading LiteClassifier (~2.9 GB VRAM)
        _release_worker()
        logger.info(f"Retrying {len(retry)} video(s) with ChessQ Lite: {sorted(retry)}")
        for dataset, lite_games in tracked(list(retry), jobs=1, classifier="lite"):
            chosen = lite_games if _is_better(lite_games, retry[dataset]) else retry[dataset]
            if chosen is lite_games:
                logger.info(f"{dataset}: using lite's result")
            else:
                logger.warning(f"{dataset}: lite did not improve on nano; keeping nano result")
            if chosen:
                write(dataset, chosen)
                _log_games(dataset, chosen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", "-d", action="append", required=True)
    parser.add_argument("--jobs", "-j", type=int, default=4, help="videos read at once, each by its own process")
    parser.add_argument(
        "--classifier",
        choices=CLASSIFIERS,
        default="nano",
        help="nano (default, ChessQ Lite V6 Nano) or lite (ChessQ Lite V6)",
    )
    parser.add_argument(
        "--retry",
        action="store_true",
        help="read videos again with lite when nano finds 0 games or >1 end_mismatches (slow)",
    )
    args = parser.parse_args()
    main(args.dataset, args.jobs, args.classifier, retry_failed=args.retry)

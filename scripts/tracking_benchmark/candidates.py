"""Shared candidate-move packing and saved per-frame probability loaders for play-mode move scoring."""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass

import chess
import numpy as np

from scripts.tracking_benchmark.run import GameSpec, _labels

MODEL_NAME = "chessq-mnv4-conv-m-320-v3"
DEFAULT_LEAD = 2.0
DEFAULT_TAIL = 5.0
EPS = 1e-6
MAX_CHG = 4  # max squares changed by any legal chess move (castling = 4)


def find_probs_stem(g: GameSpec) -> str | None:
    """Return the saved probability file stem for MODEL_NAME in a game directory, if present."""
    for stem in (f"chesscam_probs_{MODEL_NAME}", "chesscam_probs"):
        meta_p = g.dir / f"{stem}.json"
        if meta_p.is_file() and json.loads(meta_p.read_text())["model"] == MODEL_NAME:
            return stem
    return None


@dataclass
class PackedCandidates:
    sans: list[str | None]
    root: np.ndarray  # (64,) int64
    sq: np.ndarray  # (C, 4) int64
    lbl: np.ndarray  # (C, 4) int64
    valid: np.ndarray  # (C, 4) bool
    from_mask: np.ndarray  # (C, 4) bool
    to_mask: np.ndarray  # (C, 4) bool
    count: np.ndarray  # (C,) float32
    from_count: np.ndarray  # (C,) float32
    to_count: np.ndarray  # (C,) float32
    kind: np.ndarray  # (C,) int64 (0=root, 1=behind, 2=move)
    is_special: np.ndarray  # (C,) float32
    has_behind: bool


def build_candidates(board: chess.Board, prev_board: chess.Board | None) -> PackedCandidates:
    """Pack root ('no move yet'), optional 'behind' (previous board), and all legal moves."""
    root = _labels(board)
    rows_sq = [np.zeros(MAX_CHG, dtype=np.int64)]
    rows_lbl = [np.zeros(MAX_CHG, dtype=np.int64)]
    rows_val = [np.zeros(MAX_CHG, dtype=bool)]
    rows_frm = [np.zeros(MAX_CHG, dtype=bool)]
    rows_to = [np.zeros(MAX_CHG, dtype=bool)]
    sans: list[str | None] = [None]
    kinds = [0]
    specials = [0.0]

    def _pack(diff: np.ndarray, after: np.ndarray, san: str | None, kind: int, spec: bool) -> None:
        m = min(len(diff), MAX_CHG)
        sq = np.zeros(MAX_CHG, dtype=np.int64)
        lbl = np.zeros(MAX_CHG, dtype=np.int64)
        val = np.zeros(MAX_CHG, dtype=bool)
        frm = np.zeros(MAX_CHG, dtype=bool)
        to = np.zeros(MAX_CHG, dtype=bool)
        sq[:m] = diff[:m]
        lbl[:m] = after[diff[:m]]
        val[:m] = True
        frm[:m] = lbl[:m] == 0
        to[:m] = lbl[:m] != 0
        rows_sq.append(sq)
        rows_lbl.append(lbl)
        rows_val.append(val)
        rows_frm.append(frm)
        rows_to.append(to)
        sans.append(san)
        kinds.append(kind)
        specials.append(1.0 if spec else 0.0)

    has_behind = prev_board is not None
    if prev_board is not None:
        was = _labels(prev_board)
        diff = np.where(was != root)[0]
        _pack(diff, was, None, 1, False)

    # Every legal move, under-promotions included, in a fixed order
    legal = list(board.legal_moves)
    promo_rank = {chess.QUEEN: 0, chess.ROOK: 1, chess.BISHOP: 2, chess.KNIGHT: 3, None: 0}
    legal.sort(key=lambda m: (m.uci()[:4], promo_rank.get(m.promotion, 4)))

    for mv in legal:
        san = board.san(mv)
        spec = board.is_capture(mv) or board.is_castling(mv) or (mv.promotion is not None)
        board.push(mv)
        after = _labels(board)
        board.pop()
        diff = np.where(after != root)[0]
        _pack(diff, after, san, 2, spec)

    valid = np.stack(rows_val, axis=0)
    from_mask = np.stack(rows_frm, axis=0)
    to_mask = np.stack(rows_to, axis=0)
    return PackedCandidates(
        sans=sans,
        root=root,
        sq=np.stack(rows_sq, axis=0),
        lbl=np.stack(rows_lbl, axis=0),
        valid=valid,
        from_mask=from_mask,
        to_mask=to_mask,
        count=valid.sum(axis=1).astype(np.float32),
        from_count=from_mask.sum(axis=1).astype(np.float32),
        to_count=to_mask.sum(axis=1).astype(np.float32),
        kind=np.array(kinds, dtype=np.int64),
        is_special=np.array(specials, dtype=np.float32),
        has_behind=has_behind,
    )


def in_move_mask(pc: PackedCandidates) -> np.ndarray:
    """(C, 64) bool: the squares each candidate changes."""
    mask = np.zeros((len(pc.sans), 64), dtype=bool)
    rows = np.repeat(np.arange(len(pc.sans)), pc.sq.shape[1])
    mask[rows[pc.valid.ravel()], pc.sq.ravel()[pc.valid.ravel()]] = True
    return mask


def load_game_probs(g: GameSpec) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Load saved per-frame (T, 64, 13) probabilities, ground-truth SANs, and move timestamps."""
    stem = find_probs_stem(g)
    assert stem is not None
    meta = json.loads((g.dir / f"{stem}.json").read_text())
    n = meta["shape"][0]
    raw = gzip.decompress((g.dir / f"{stem}.f32.gz").read_bytes())
    probs = np.frombuffer(raw, "<f4").reshape(n, 64, 13).copy()
    bad = ~np.isfinite(probs).all(axis=(1, 2))
    if bad.any():
        probs[bad] = 1.0 / 13.0

    game = json.loads((g.dir / "overlay_moves.json").read_text())[0]
    board = chess.Board()
    sans = []
    for uci in game["moves"]:
        mv = chess.Move.from_uci(uci)
        sans.append(board.san(mv))
        board.push(mv)
    times = np.array(game["times"], dtype=np.float64)
    return probs, sans, times

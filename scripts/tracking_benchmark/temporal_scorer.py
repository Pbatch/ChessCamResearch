"""Learned temporal move scorer for play mode (TemporalMoveScorer).

For every legal candidate move, 20 features per frame over a 2 s window of the classifier's square probabilities
(how strongly the move's squares read as after the move, how much they and the rest of the board changed, entropy,
motion, the margin over the next best candidate), scored by a small conv + GRU network.

Uses the exact same replayPlay simulator semantics as @chesscam/recorder 0.4.2:
  - Train on the 130 train games with v3 probs
  - Tune the single probability threshold tau on the 95 validation games (190 sides)
  - Evaluate frozen on the 78 held-out test games (156 sides)

Usage (trains, saves the checkpoint beside --out as .pt, then evaluates on validation at tau 0.90):
    uv run python -m scripts.tracking_benchmark.temporal_scorer --out outputs/temporal_scorer/v1.json
    uv run python -m scripts.tracking_benchmark.temporal_scorer --out outputs/temporal_scorer/v1.json \
        --splits validation test --taus 0.90 0.95 0.98 0.992
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chess
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from scripts.tracking_benchmark.run import (
    GameSpec,
    _labels,
    discover_games,
    load_config,
)

MODEL_NAME = "chessq-mnv4-conv-m-320-v3"
WINDOW = 8  # 2.0s at 4 fps
DEFAULT_LEAD = 2.0
DEFAULT_TAIL = 5.0
EPS = 1e-6
MAX_CHG = 4  # max squares changed by any legal chess move (castling = 4)
IN_DIM = 20  # features per candidate per frame


def find_probs_stem(g: GameSpec) -> str | None:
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
    root = _labels(board)
    rows_sq = [np.zeros(MAX_CHG, dtype=np.int64)]
    rows_lbl = [np.zeros(MAX_CHG, dtype=np.int64)]
    rows_val = [np.zeros(MAX_CHG, dtype=bool)]
    rows_frm = [np.zeros(MAX_CHG, dtype=bool)]
    rows_to = [np.zeros(MAX_CHG, dtype=bool)]
    sans: list[str | None] = [None]
    kinds = [0]
    specials = [0.0]

    def _pack(diff: np.ndarray, after: np.ndarray, san: str | None, kind: int, spec: bool):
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


class GameFrames:
    """Per-frame values of one game, padded at the front as the original windows are."""

    def __init__(self, probs: np.ndarray):
        pad = np.repeat(probs[:1], WINDOW - 1, axis=0)
        self.p = np.concatenate([pad, probs], axis=0)  # frame fi's window is rows fi : fi + WINDOW
        self.lp = np.log(np.clip(self.p, EPS, 1.0))
        self.ent = -(self.p * self.lp).sum(axis=-1)  # (n + W - 1, 64)
        self.mean_ent = self.ent.mean(axis=-1)
        mot = np.zeros(self.p.shape[:2], dtype=np.float32)
        mot[1:] = np.abs(self.p[1:] - self.p[:-1]).sum(axis=-1) * 0.5
        self.mot = mot
        self.mean_mot = mot.mean(axis=-1)

    def window(self, fi: int):
        sl = slice(fi, fi + WINDOW)
        l1_mot = self.mot[sl].copy()
        l1_mot[0] = 0.0  # the original's motion is within the window, so its first frame has none
        global_mot = self.mean_mot[sl].copy()
        global_mot[0] = 0.0
        return self.p[sl], self.lp[sl], self.ent[sl], self.mean_ent[sl], l1_mot, global_mot


def _in_move_mask(pc: PackedCandidates) -> np.ndarray:
    """(C, 64) bool: the squares each candidate changes."""
    mask = np.zeros((len(pc.sans), 64), dtype=bool)
    rows = np.repeat(np.arange(len(pc.sans)), pc.sq.shape[1])
    mask[rows[pc.valid.ravel()], pc.sq.ravel()[pc.valid.ravel()]] = True
    return mask


def frame_features(gf: GameFrames, fi: int, p_ref: np.ndarray, pc: PackedCandidates, in_move: np.ndarray) -> np.ndarray:
    """(C, WINDOW, IN_DIM) features of frame fi's window for each candidate, against the reference board p_ref."""
    p_win, lp_win, ent_win, mean_ent_all, l1_mot, global_mot = gf.window(fi)
    W = WINDOW
    C = len(pc.sans)

    lp_ref = np.log(np.clip(p_ref, EPS, 1.0))
    l1_ref = np.abs(p_win - p_ref[None, :, :]).sum(axis=-1) * 0.5  # (W, 64)
    sum_l1_ref = l1_ref.sum(axis=-1)
    root_lp_win = lp_win[:, np.arange(64), pc.root]
    root_lp_ref = lp_ref[np.arange(64), pc.root]

    sq, lbl, val = pc.sq, pc.lbl, pc.valid
    val_f = val.astype(np.float32)[None, :, :]
    cnt = np.maximum(pc.count, 1.0)[None, :]

    after_lp = lp_win[:, sq, lbl]
    before_lp = root_lp_win[:, sq]
    llr = (after_lp - before_lp) * val_f
    sum_llr = llr.sum(axis=-1)
    mean_llr = sum_llr / cnt
    min_llr = np.where(val[None, :, :], after_lp - before_lp, 1e9).min(axis=-1)
    min_llr[:, 0] = 0.0

    min_after = np.where(val[None, :, :], after_lp, 1e9).min(axis=-1)
    min_after[:, 0] = 0.0
    mean_after = (after_lp * val_f).sum(axis=-1) / cnt
    mean_after[:, 0] = 0.0

    from_after = (after_lp * pc.from_mask[None, :, :]).sum(axis=-1) / np.maximum(pc.from_count, 1.0)[None, :]
    to_after = (after_lp * pc.to_mask[None, :, :]).sum(axis=-1) / np.maximum(pc.to_count, 1.0)[None, :]

    after_ref = lp_ref[sq, lbl][None, :, :]
    before_ref = root_lp_ref[sq][None, :, :]
    sum_delta_after = ((after_lp - after_ref) * val_f).sum(axis=-1)
    sum_delta_before = ((before_ref - before_lp) * val_f).sum(axis=-1)

    l1_sq = l1_ref[:, sq]
    min_l1_chg = np.where(val[None, :, :], l1_sq, 1e9).min(axis=-1)
    min_l1_chg[:, 0] = 0.0
    # Largest change on any square the candidate leaves alone: (C, W)
    max_other_l1 = np.where(in_move[:, None, :], -1e9, l1_ref[None, :, :]).max(axis=-1)
    mean_other_l1 = (sum_l1_ref[:, None] - (l1_sq * val_f).sum(axis=-1)) / np.maximum(64.0 - pc.count[None, :], 1.0)

    ent_sq = ent_win[:, sq]
    mean_ent_chg = (ent_sq * val_f).sum(axis=-1) / cnt
    mean_ent_chg[:, 0] = mean_ent_all

    mot_sq = l1_mot[:, sq]
    max_mot_chg = (mot_sq * val_f).max(axis=-1)
    max_mot_chg[:, 0] = global_mot

    feats = np.zeros((C, W, IN_DIM), dtype=np.float32)
    feats[:, :, 0] = (sum_llr / 10.0).T
    feats[:, :, 1] = (mean_llr / 5.0).T
    feats[:, :, 2] = (min_llr / 5.0).T
    feats[:, :, 3] = (min_after / 5.0).T
    feats[:, :, 4] = (mean_after / 5.0).T
    feats[:, :, 5] = (from_after / 5.0).T
    feats[:, :, 6] = (to_after / 5.0).T
    feats[:, :, 7] = (sum_delta_after / 10.0).T
    feats[:, :, 8] = (sum_delta_before / 10.0).T
    feats[:, :, 9] = min_l1_chg.T
    feats[:, :, 10] = max_other_l1
    feats[:, :, 11] = mean_other_l1.T
    feats[:, :, 12] = mean_ent_chg.T
    feats[:, :, 13] = mean_ent_all[None, :]
    feats[:, :, 14] = max_mot_chg.T
    feats[:, :, 15] = global_mot[None, :]
    feats[:, :, 17] = (pc.kind == 0).astype(np.float32)[:, None]
    feats[:, :, 18] = (pc.kind == 1).astype(np.float32)[:, None]
    feats[:, :, 19] = pc.is_special[:, None]

    if C > 1:
        sl = sum_llr.T
        top2_idx = np.argpartition(sl, -2, axis=0)[-2:]
        t0, t1 = top2_idx[0], top2_idx[1]
        v0 = sl[t0, np.arange(W)]
        v1 = sl[t1, np.arange(W)]
        best_idx = np.where(v0 >= v1, t0, t1)
        best_val = np.maximum(v0, v1)
        second_val = np.minimum(v0, v1)
        other_best = np.where(best_idx[None, :] == np.arange(C)[:, None], second_val[None, :], best_val[None, :])
        feats[:, :, 16] = np.clip((sl - other_best) / 10.0, -3.0, 3.0)
    return feats


class TemporalMoveScorer(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 48):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.conv1 = nn.Conv1d(in_dim, hidden, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1)
        self.gru = nn.GRU(hidden, hidden, num_layers=1, batch_first=True)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x).transpose(1, 2)
        h = F.gelu(self.conv1(h))
        h = F.gelu(self.conv2(h))
        h = h.transpose(1, 2)
        out, _ = self.gru(h)
        return self.head(out[:, -1, :]).squeeze(-1)


def load_game_probs(g: GameSpec) -> tuple[np.ndarray, list[str], np.ndarray]:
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


@dataclass
class PackedSamples:
    """Training samples packed flat: sample i's candidates are feats[offsets[i]:offsets[i + 1]]."""

    feats: np.ndarray  # (total candidates, WINDOW, F) float32
    offsets: np.ndarray  # (n + 1,) int64
    targets: np.ndarray  # (n,) int64

    def __len__(self) -> int:
        return len(self.targets)


def _game_samples(args: tuple) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One game's samples, packed: (feats, candidate counts, targets)."""
    g, fps, lead_in, stride = args
    feats_list: list[np.ndarray] = []
    targets: list[int] = []
    probs, sans, times = load_game_probs(g)
    n = len(probs)
    gf = GameFrames(probs)
    start_f = max(WINDOW, math.ceil(max(0.0, times[0] - lead_in) * fps))
    boards = [chess.Board()]
    for san in sans:
        b = boards[-1].copy()
        b.push_san(san)
        boards.append(b)

    for ply in range(len(sans)):
        pc = build_candidates(boards[ply], boards[ply - 1] if ply > 0 else None)
        mask = _in_move_mask(pc)
        true_san = sans[ply]
        true_idx = next((i for i, s in enumerate(pc.sans) if s == true_san), None)
        if true_idx is None:
            continue

        opp_time = times[ply - 1] if ply > 0 else max(0.0, times[0] - lead_in)
        opp_due = max(0.0, opp_time - DEFAULT_LEAD) if ply > 0 else opp_time
        move_time = times[ply]
        next_time = times[ply + 1] if ply + 1 < len(sans) else (times[-1] + DEFAULT_TAIL)

        ref_t = max(0.0, opp_time - 0.75) if ply > 0 else max(0.0, times[0] - lead_in)
        ref_f = min(max(0, round(ref_t * fps)), n - 1)
        cu_ref_t = max(opp_time + 0.5, move_time - 0.75)
        cu_ref_f = min(max(0, round(cu_ref_t * fps)), n - 1)

        f_lo = max(start_f, math.floor(opp_due * fps))
        f_hi = min(n - 1, math.floor(min(next_time - 0.25, move_time + 3.5) * fps))
        if f_hi <= f_lo:
            continue

        for fi in range(f_lo, f_hi + 1, stride):
            t = fi / fps
            if ply > 0 and t < opp_time - 0.25:
                target = 1
                p_ref = probs[ref_f]
            elif t < move_time + 0.25:
                target = 0
                p_ref = probs[cu_ref_f] if t >= opp_time + 0.75 else probs[ref_f]
            else:
                target = true_idx
                p_ref = probs[cu_ref_f] if (move_time - opp_time) >= 1.25 else probs[ref_f]

            feats_list.append(frame_features(gf, fi, p_ref, pc, mask))
            targets.append(target)

    feats = np.concatenate(feats_list) if feats_list else np.zeros((0, WINDOW, IN_DIM), np.float32)
    counts = np.array([f.shape[0] for f in feats_list], dtype=np.int64)
    return feats, counts, np.array(targets, dtype=np.int64)


def extract_training_samples(
    games: list[GameSpec],
    fps: float,
    lead_in: float,
    stride: int = 3,
    workers: int = 8,
) -> PackedSamples:
    """Samples for every game, built in parallel; same order as building them one game at a time."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    jobs = [(g, fps, lead_in, stride) for g in games]
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
        parts = list(ex.map(_game_samples, jobs, chunksize=1))
    feats = np.concatenate([p[0] for p in parts])
    counts = np.concatenate([p[1] for p in parts])
    targets = np.concatenate([p[2] for p in parts])
    offsets = np.zeros(len(counts) + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    return PackedSamples(feats=feats, offsets=offsets, targets=targets)


def train_model(
    train_samples: PackedSamples,
    in_dim: int = 20,
    epochs: int = 8,
    batch_size: int = 128,
    lr: float = 2e-3,
    fp_weight: float = 2.0,
) -> TemporalMoveScorer:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TemporalMoveScorer(in_dim=in_dim, hidden=48).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    # Row len(feats) of the padded store is zeros: padding slots gather from it.
    feats = torch.from_numpy(np.concatenate([train_samples.feats, np.zeros((1, WINDOW, in_dim), np.float32)]))
    pad_row = len(train_samples.feats)
    starts = train_samples.offsets[:-1]
    counts = np.diff(train_samples.offsets)
    targets = torch.from_numpy(train_samples.targets).to(device)

    rng = np.random.default_rng(42)
    n = len(train_samples)
    for ep in range(epochs):
        model.train()
        order = rng.permutation(n)
        total_loss = torch.zeros((), device=device)
        correct = torch.zeros((), dtype=torch.long, device=device)
        steps = 0
        for start in range(0, n, batch_size):
            idxs = order[start : start + batch_size]
            B = len(idxs)
            c = counts[idxs]
            max_c = int(c.max())
            slot = np.arange(max_c)[None, :]
            mask = slot < c[:, None]  # (B, max_c)
            rows = np.where(mask, starts[idxs][:, None] + slot, pad_row)

            xt = feats[torch.from_numpy(rows.reshape(-1))].pin_memory().to(device, non_blocking=True)
            mt = torch.from_numpy(mask).to(device, non_blocking=True)
            yt = targets[torch.from_numpy(idxs).to(device)]

            logits = model(xt).reshape(B, max_c)
            logits = logits.masked_fill(~mt, -1e9)

            ce = F.cross_entropy(logits, yt)
            probs = F.softmax(logits, dim=-1)
            wrong_move_prob = probs.clone()
            wrong_move_prob[torch.arange(B, device=device), yt] = 0.0
            wrong_move_prob[:, 0] = 0.0
            fp_pen = -torch.log((1.0 - wrong_move_prob.sum(dim=-1)).clamp_min(1e-6)).mean()
            loss = ce + fp_weight * fp_pen

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

            total_loss += loss.detach()
            correct += (logits.argmax(dim=-1) == yt).sum()
            steps += 1
        sched.step()
        print(
            f"  epoch {ep + 1}/{epochs}: loss={float(total_loss) / steps:.4f}, frame_acc={int(correct) / n:.4f}",
            flush=True,
        )
    return model.eval()


class Replay:
    """One colour at one tau: the per-replay state of the original loop."""

    def __init__(self, color: str, tau: float, p_ref: np.ndarray, pc: PackedCandidates, hold: int = 0):
        self.color = color
        self.tau = tau
        self.hold = hold
        self.streak = 0  # consecutive scored frames with streak_san as the best move at or above tau
        self.streak_san: str | None = None
        self.held = 0
        self.sent_at: dict[int, float] = {}
        self.sends: list[dict[str, Any]] = []
        self.game_ply = 0
        self.done_this_turn = False
        self.p_ref = p_ref
        self.pc = pc
        self.local_history: list[str] = []

    def is_users(self, ply: int) -> bool:
        return ("white" if ply % 2 == 0 else "black") == self.color


@torch.inference_mode()
def replay_play_neural(
    model: TemporalMoveScorer,
    games: list[GameSpec],
    fps: float,
    lead_in: float,
    thresholds: list[float],
    hold: int = 0,
    min_gap: float = 5.0,
    skip_plies: dict[str, list[int] | set[int]] | None = None,
) -> dict[float, list[dict[str, Any]]]:
    """Play-mode replay of each game for both colours at each tau. A move is sent once it has been the best
    candidate at or above tau for 1 + hold consecutive scored frames."""
    results_by_tau: dict[float, list[dict[str, Any]]] = {tau: [] for tau in thresholds}

    for g in games:
        probs, truth, times = load_game_probs(g)
        n = len(probs)
        start = max(0.0, times[0] - lead_in)
        end = times[-1] + DEFAULT_TAIL
        start_i = math.ceil(start * fps)
        gf = GameFrames(probs)

        true_boards = [chess.Board()]
        for san in truth:
            b = true_boards[-1].copy()
            b.push_san(san)
            true_boards.append(b)
        ply_cands = [
            build_candidates(true_boards[p], true_boards[p - 1] if p > 0 else None) for p in range(len(truth) + 1)
        ]
        # Keyed by id: ply_cands keeps every candidate set alive for the game, so no id is reused.
        in_move = {id(pc): _in_move_mask(pc) for pc in ply_cands}

        p_ref0 = probs[min(start_i, n - 1)]
        replays = [Replay(c, tau, p_ref0.copy(), ply_cands[0], hold) for c in ("white", "black") for tau in thresholds]

        for fi in range(start_i, n):
            t = fi / fps
            if t > end:
                break

            active: list[Replay] = []
            for r in replays:
                while r.held < len(truth):
                    if r.is_users(r.held):
                        if r.held + 1 < len(truth) and t >= times[r.held + 1]:
                            r.held += 1
                            continue
                        break
                    prev = -math.inf if r.held == 0 else r.sent_at.get(r.held - 1, math.inf)
                    due = min(times[r.held], max(times[r.held] - DEFAULT_LEAD, prev))
                    if t < due:
                        break
                    target_hist = truth[: r.held + 1]
                    if not (
                        len(r.local_history) >= len(target_hist) and r.local_history[: len(target_hist)] == target_hist
                    ):
                        r.local_history = list(target_hist)
                        r.game_ply = len(r.local_history)
                        r.done_this_turn = False
                        r.pc = ply_cands[r.game_ply]
                        r.streak, r.streak_san = 0, None
                    r.held += 1

                waiting = r.done_this_turn or (not r.is_users(r.game_ply))
                if waiting or len(r.pc.sans) <= 1:
                    r.p_ref = 0.8 * r.p_ref + 0.2 * probs[fi]
                    r.streak, r.streak_san = 0, None
                    continue
                active.append(r)

            if not active:
                continue

            # Replays in identical states share features and scores.
            groups: dict[tuple[int, bytes], list[Replay]] = {}
            for r in active:
                groups.setdefault((id(r.pc), r.p_ref.tobytes()), []).append(r)
            group_list = list(groups.values())
            feats = [frame_features(gf, fi, grp[0].p_ref, grp[0].pc, in_move[id(grp[0].pc)]) for grp in group_list]
            logits = model(torch.from_numpy(np.concatenate(feats)))
            bounds = np.cumsum([0] + [f.shape[0] for f in feats])

            for k, grp in enumerate(group_list):
                cp = F.softmax(logits[bounds[k] : bounds[k + 1]], dim=-1).numpy()
                for r in grp:
                    if cp[0] > 0.75:
                        r.p_ref = 0.85 * r.p_ref + 0.15 * probs[fi]
                    pc = r.pc
                    move_start = 2 if pc.has_behind else 1
                    if move_start < len(pc.sans):
                        best_m = move_start + int(np.argmax(cp[move_start:]))
                        if cp[best_m] < r.tau:
                            r.streak, r.streak_san = 0, None
                            continue
                        san = pc.sans[best_m]
                        assert san is not None
                        r.streak = r.streak + 1 if san == r.streak_san else 1
                        r.streak_san = san
                        if r.streak > r.hold:
                            r.streak, r.streak_san = 0, None
                            r.local_history.append(san)
                            ply = len(r.local_history) - 1
                            accepted = (ply < len(truth)) and (ply == r.held) and (r.local_history[:ply] == truth[:ply])
                            r.sends.append(
                                {"ply": ply, "san": san, "time": t, "accepted": accepted, "prob": float(cp[best_m])}
                            )
                            r.done_this_turn = True
                            if accepted:
                                r.sent_at[ply] = t
                                r.held += 1

        # Scored as replay.mjs's scorePlay: right, unsent and delays over the user's plies whose reply came at least
        # min_gap later (and the last ply); a wrong send anywhere counts, but not one after the game's last ply.
        # Plies listed in config.json's takeback_plies are skipped in both scorable and wrong counts.
        skipped = set((skip_plies or {}).get(g.dataset_key, ()))
        for r in replays:
            scorable = {
                p
                for p in range(len(truth))
                if r.is_users(p) and p not in skipped and (p == len(truth) - 1 or times[p + 1] - times[p] >= min_gap)
            }
            right = 0
            wrong = 0
            delays = []
            for s in r.sends:
                if s["ply"] in skipped:
                    continue
                if s["accepted"] and s["ply"] < len(truth) and s["san"] == truth[s["ply"]]:
                    if s["ply"] in scorable:
                        right += 1
                        delays.append(round(s["time"] - float(times[s["ply"]]), 3))
                elif s["ply"] < len(truth):
                    wrong += 1
            user_plies = len(scorable)
            unsent = user_plies - right
            results_by_tau[r.tau].append(
                {
                    "channel": g.channel,
                    "game": g.name,
                    "color": r.color,
                    "userPlies": user_plies,
                    "rightMoves": right,
                    "wrongMoves": wrong,
                    "unsentMoves": unsent,
                    "perfect": (wrong == 0 and unsent == 0),
                    "delays": delays,
                    "sends": r.sends,
                }
            )
    return results_by_tau


def load_model(ckpt: Path) -> TemporalMoveScorer:
    model = TemporalMoveScorer(in_dim=IN_DIM, hidden=48)
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    return model.eval()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--fp-weight", type=float, default=2.0)
    p.add_argument("--out", type=Path, required=True, help="results JSON; the checkpoint is saved beside it as .pt")
    p.add_argument("--splits", nargs="+", choices=["validation", "test"], default=["validation"])
    p.add_argument("--taus", nargs="+", type=float, default=[0.90])
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--hold", type=int, default=0, help="extra consecutive frames a move must stay above tau")
    args = p.parse_args()

    cfg = load_config()
    train_games = [g for g in discover_games(cfg, "train") if find_probs_stem(g) is not None]
    print(f"Train games: {len(train_games)}", flush=True)
    t0 = time.perf_counter()
    train_samples = extract_training_samples(train_games, cfg["fps"], cfg["lead_in_s"], stride=3, workers=args.workers)
    print(f"Extracted {len(train_samples)} training samples in {time.perf_counter() - t0:.1f}s", flush=True)

    model = train_model(train_samples, epochs=args.epochs, fp_weight=args.fp_weight)
    ckpt_path = args.out.with_suffix(".pt")
    torch.save(model.state_dict(), ckpt_path)
    print(f"Saved model weights to {ckpt_path}", flush=True)

    from scripts.tracking_benchmark.eval_temporal_scorer import evaluate

    evaluate(ckpt_path, args.out, args.splits, args.taus, args.workers, args.hold)


if __name__ == "__main__":
    main()

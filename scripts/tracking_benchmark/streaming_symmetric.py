"""Class-symmetric streaming per-(square, class) GRU move scorer (~6K params).

Design principles:
  - Tiny parameter count (~6K params) and 100% piece-identity invariant to prevent overfitting.
  - Shared GRU(8, 8) runs on every (square, class) scalar probability stream [p, log_p] —
    learns per-class resting baseline, rise/drop, and settling with NO p_ref EMA and NO WINDOW=8.
  - Exact leave-one-out `other_best` across candidates via topk(2) so close competitors
    (e.g. Qb3 vs Qa4, Rd1 vs Ra1) directly see each other.

Usage:
    uv run python -m scripts.tracking_benchmark.streaming_symmetric --out outputs/temporal_scorer/optA_sym.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chess
import numpy as np
import torch
import torch.nn.functional as F

from scripts.tracking_benchmark.candidates import (
    DEFAULT_LEAD,
    DEFAULT_TAIL,
    PackedCandidates,
    build_candidates,
    find_probs_stem,
    in_move_mask,
    load_game_probs,
)
from scripts.tracking_benchmark.run import (
    GameSpec,
    discover_games,
    load_config,
    summarise_play,
)
from scripts.tracking_benchmark.symmetric_model import SymmetricSquareScorer


@dataclass
class TurnSample:
    """One contiguous turn sequence for training."""

    probs: np.ndarray  # (T_total, 64, 13) float32 (includes warmup prefix)
    warmup: int  # number of prefix warmup frames before f_lo
    targets: np.ndarray  # (T_active,) int64
    pc: PackedCandidates
    in_move: np.ndarray  # (C, 64) bool


def extract_turn_samples(
    games: list[GameSpec],
    fps: float,
    lead_in: float,
    warmup: int = 16,
) -> list[TurnSample]:
    """Extract contiguous turn sequences (stride=1) for all games."""
    samples: list[TurnSample] = []
    for g in games:
        probs, sans, times = load_game_probs(g)
        n = len(probs)
        start_f = math.ceil(max(0.0, times[0] - lead_in) * fps)
        boards = [chess.Board()]
        for san in sans:
            b = boards[-1].copy()
            b.push_san(san)
            boards.append(b)

        for ply in range(len(sans)):
            pc = build_candidates(boards[ply], boards[ply - 1] if ply > 0 else None)
            true_san = sans[ply]
            true_idx = next((i for i, s in enumerate(pc.sans) if s == true_san), None)
            if true_idx is None:
                continue

            opp_time = times[ply - 1] if ply > 0 else max(0.0, times[0] - lead_in)
            opp_due = max(0.0, opp_time - DEFAULT_LEAD) if ply > 0 else opp_time
            move_time = times[ply]
            next_time = times[ply + 1] if ply + 1 < len(sans) else (times[-1] + DEFAULT_TAIL)

            f_lo = max(start_f, math.floor(opp_due * fps))
            f_hi = min(n - 1, math.floor(min(next_time - 0.25, move_time + 3.5) * fps))
            if f_hi <= f_lo:
                continue
            if f_hi - f_lo > 64:
                f_lo = f_hi - 64

            w_lo = max(0, f_lo - warmup)
            actual_warmup = f_lo - w_lo
            seq_probs = probs[w_lo : f_hi + 1]

            t_arr = np.arange(f_lo, f_hi + 1, dtype=np.float64) / fps
            targets = np.full(len(t_arr), true_idx, dtype=np.int64)
            targets[t_arr < move_time + 0.25] = 0
            if ply > 0:
                targets[t_arr < opp_time - 0.25] = 1

            samples.append(
                TurnSample(
                    probs=seq_probs,
                    warmup=actual_warmup,
                    targets=targets,
                    pc=pc,
                    in_move=in_move_mask(pc),
                )
            )
    return samples


def _collate_turns(batch: list[TurnSample], device: torch.device) -> dict[str, Any]:
    B = len(batch)
    max_w = max(s.warmup for s in batch)
    max_act = max(len(s.targets) for s in batch)
    max_tot = max_w + max_act
    max_c = max(len(s.pc.sans) for s in batch)

    probs = np.zeros((B, max_tot, 64, 13), dtype=np.float32)
    targets = np.zeros((B, max_act), dtype=np.int64)
    t_mask = np.zeros((B, max_act), dtype=bool)
    root = np.zeros((B, 64), dtype=np.int64)
    sq = np.zeros((B, max_c, 4), dtype=np.int64)
    lbl = np.zeros((B, max_c, 4), dtype=np.int64)
    valid = np.zeros((B, max_c, 4), dtype=bool)
    in_move = np.zeros((B, max_c, 64), dtype=bool)
    count = np.zeros((B, max_c), dtype=np.float32)
    kind = np.zeros((B, max_c), dtype=np.int64)
    is_special = np.zeros((B, max_c), dtype=np.float32)
    cand_mask = np.zeros((B, max_c), dtype=bool)

    for i, s in enumerate(batch):
        pad_left = max_w - s.warmup
        L = len(s.probs)
        if pad_left > 0:
            probs[i, :pad_left] = s.probs[0]
        probs[i, pad_left : pad_left + L] = s.probs
        if pad_left + L < max_tot:
            probs[i, pad_left + L :] = s.probs[-1]

        Ta = len(s.targets)
        targets[i, :Ta] = s.targets
        t_mask[i, :Ta] = True

        C = len(s.pc.sans)
        root[i] = s.pc.root
        sq[i, :C] = s.pc.sq
        lbl[i, :C] = s.pc.lbl
        valid[i, :C] = s.pc.valid
        in_move[i, :C] = s.in_move
        count[i, :C] = s.pc.count
        kind[i, :C] = s.pc.kind
        is_special[i, :C] = s.pc.is_special
        cand_mask[i, :C] = True

    return {
        "probs": torch.from_numpy(probs).to(device, non_blocking=True),
        "max_w": max_w,
        "targets": torch.from_numpy(targets).to(device, non_blocking=True),
        "t_mask": torch.from_numpy(t_mask).to(device, non_blocking=True),
        "root": torch.from_numpy(root).to(device, non_blocking=True),
        "sq": torch.from_numpy(sq).to(device, non_blocking=True),
        "lbl": torch.from_numpy(lbl).to(device, non_blocking=True),
        "valid": torch.from_numpy(valid).to(device, non_blocking=True),
        "in_move": torch.from_numpy(in_move).to(device, non_blocking=True),
        "count": torch.from_numpy(count).to(device, non_blocking=True),
        "kind": torch.from_numpy(kind).to(device, non_blocking=True),
        "is_special": torch.from_numpy(is_special).to(device, non_blocking=True),
        "cand_mask": torch.from_numpy(cand_mask).to(device, non_blocking=True),
    }


class StreamReplay:
    """One colour at one (hold, tau) — no p_ref, no sliding window."""

    def __init__(self, color: str, tau: float, pc: PackedCandidates, hold: int = 0):
        self.color = color
        self.tau = tau
        self.hold = hold
        self.streak = 0
        self.streak_san: str | None = None
        self.held = 0
        self.sent_at: dict[int, float] = {}
        self.sends: list[dict[str, Any]] = []
        self.game_ply = 0
        self.done_this_turn = False
        self.pc = pc
        self.local_history: list[str] = []

    def is_users(self, ply: int) -> bool:
        return ("white" if ply % 2 == 0 else "black") == self.color

    def reset_streak(self) -> None:
        self.streak, self.streak_san = 0, None

    def catch_up(self, t: float, truth: list[str], times: np.ndarray, ply_cands: list[PackedCandidates]) -> None:
        """Take the moves due by time ``t``: the opponent's, and the user's once the next move has been played"""
        while self.held < len(truth):
            if self.is_users(self.held):
                if self.held + 1 < len(truth) and t >= times[self.held + 1]:
                    self.held += 1
                    continue
                break
            prev = -math.inf if self.held == 0 else self.sent_at.get(self.held - 1, math.inf)
            due = min(times[self.held], max(times[self.held] - DEFAULT_LEAD, prev))
            if t < due:
                break
            target = truth[: self.held + 1]
            if self.local_history[: len(target)] != target:
                self.local_history = list(target)
                self.game_ply = len(self.local_history)
                self.done_this_turn = False
                self.pc = ply_cands[self.game_ply]
                self.reset_streak()
            self.held += 1

    def is_waiting(self) -> bool:
        """Whether there is no user move to look for"""
        return self.done_this_turn or not self.is_users(self.game_ply) or len(self.pc.sans) <= 1

    def observe(self, cand_probs: np.ndarray, t: float, truth: list[str]) -> None:
        """Send the likeliest move once it has been over tau for more than ``hold`` frames in a row"""
        move_start = 2 if self.pc.has_behind else 1
        if move_start >= len(self.pc.sans):
            return
        best = move_start + int(np.argmax(cand_probs[move_start:]))
        if cand_probs[best] < self.tau:
            self.reset_streak()
            return
        san = self.pc.sans[best]
        assert san is not None
        self.streak = self.streak + 1 if san == self.streak_san else 1
        self.streak_san = san
        if self.streak <= self.hold:
            return
        self.reset_streak()
        ply = len(self.local_history)
        accepted = ply < len(truth) and ply == self.held and self.local_history == truth[:ply]
        self.local_history.append(san)
        self.sends.append({"ply": ply, "san": san, "time": t, "accepted": accepted, "prob": float(cand_probs[best])})
        self.done_this_turn = True
        if accepted:
            self.sent_at[ply] = t
            self.held += 1

    def score(self, truth: list[str], times: np.ndarray, min_gap: float) -> dict[str, Any]:
        """Right, wrong and unsent moves, over the user's plies that lasted at least ``min_gap`` seconds"""
        scorable = {
            p
            for p in range(len(truth))
            if self.is_users(p) and (p == len(truth) - 1 or times[p + 1] - times[p] >= min_gap)
        }
        right = 0
        wrong = 0
        delays = []
        for s in self.sends:
            if s["accepted"] and s["ply"] < len(truth) and s["san"] == truth[s["ply"]]:
                if s["ply"] in scorable:
                    right += 1
                    delays.append(round(s["time"] - float(times[s["ply"]]), 3))
            elif s["ply"] < len(truth):
                wrong += 1
        unsent = len(scorable) - right
        return {
            "color": self.color,
            "userPlies": len(scorable),
            "rightMoves": right,
            "wrongMoves": wrong,
            "unsentMoves": unsent,
            "perfect": (wrong == 0 and unsent == 0),
            "delays": delays,
            "sends": self.sends,
        }


def _augment_turn_fps(s: TurnSample, fps: float, rng: np.random.Generator) -> tuple[TurnSample, np.ndarray]:
    """Subsample a turn to simulate 4 fps, 2 fps, or irregular variable FPS, returning (new_sample, dt_arr)."""
    L = len(s.probs)
    mode = rng.random()
    if mode < 0.40 or L <= 3:
        keep = np.arange(L, dtype=np.int64)
    elif mode < 0.70:
        # 2 fps (every 2nd frame), ensuring at least 1 active frame
        offset = int(rng.integers(0, 2))
        keep = np.arange(offset, L, 2, dtype=np.int64)
        if keep[0] != 0:
            keep = np.concatenate([[0], keep])
    else:
        p_drop = float(rng.uniform(0.15, 0.55))
        mask = rng.random(L) >= p_drop
        mask[0] = True
        keep = np.where(mask)[0]

    # Ensure at least one frame in the active region [s.warmup, L)
    act_mask = keep >= s.warmup
    if not act_mask.any():
        keep = np.append(keep, s.warmup)
        act_mask = keep >= s.warmup

    new_warmup = int((~act_mask).sum())
    new_probs = s.probs[keep]
    new_targets = s.targets[keep[act_mask] - s.warmup]
    dt = np.zeros(len(keep), dtype=np.float32)
    dt[1:] = np.diff(keep).astype(np.float32) / float(fps)
    return TurnSample(probs=new_probs, warmup=new_warmup, targets=new_targets, pc=s.pc, in_move=s.in_move), dt


def _collate_turns_dt(items: list[tuple[TurnSample, np.ndarray]], device: torch.device) -> dict[str, Any]:
    samples = [it[0] for it in items]
    batch = _collate_turns(samples, device)
    B = len(samples)
    max_w = batch["max_w"]
    max_tot = batch["probs"].shape[1]
    dt_arr = np.zeros((B, max_tot), dtype=np.float32)
    for i, (s, dt) in enumerate(items):
        pad_left = max_w - s.warmup
        L = len(dt)
        dt_arr[i, pad_left : pad_left + L] = dt
    batch["dt"] = torch.from_numpy(dt_arr).to(device, non_blocking=True)
    return batch


def train_model(
    samples: list[TurnSample],
    epochs: int = 12,
    batch_size: int = 16,
    lr: float = 2e-3,
    fp_weight: float = 2.0,
    seq_fp_weight: float = 0.4,
    loo_max: bool = True,
    use_other_max: bool = True,
    use_c_mean: bool = True,
    use_dt: bool = False,
    fps: float = 4.0,
) -> SymmetricSquareScorer:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SymmetricSquareScorer(
        loo_max=loo_max, use_other_max=use_other_max, use_c_mean=use_c_mean, use_dt=use_dt
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"SymmetricSquareScorer params: {n_params:,} on {device} (use_dt={use_dt})", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    rng = np.random.default_rng(42)
    n = len(samples)
    lengths = np.array([len(s.targets) for s in samples], dtype=np.float32)

    for ep in range(epochs):
        t0 = time.perf_counter()
        model.train()
        noisy_order = np.argsort(lengths + rng.uniform(-8.0, 8.0, size=n))
        batches = [noisy_order[i : i + batch_size] for i in range(0, n, batch_size)]
        rng.shuffle(batches)

        total_loss = 0.0
        total_correct = 0
        total_frames = 0
        steps = 0

        for idxs in batches:
            if use_dt:
                aug = [_augment_turn_fps(samples[i], fps, rng) for i in idxs]
                batch = _collate_turns_dt(aug, device)
                dt = batch["dt"]
            else:
                batch = _collate_turns([samples[i] for i in idxs], device)
                dt = None
            probs = batch["probs"]
            max_w = batch["max_w"]

            h_cell, _ = model.encode_cells(probs, dt=dt)
            logits = model.score_candidates(
                probs[:, max_w:],
                h_cell[:, max_w:],
                batch["root"],
                batch["sq"],
                batch["lbl"],
                batch["valid"],
                batch["in_move"],
                batch["count"],
                batch["kind"],
                batch["is_special"],
                batch["cand_mask"],
            )

            t_mask = batch["t_mask"]
            yt = batch["targets"]
            flat_logits = logits[t_mask]
            flat_yt = yt[t_mask]

            ce = F.cross_entropy(flat_logits, flat_yt)
            cp = F.softmax(logits, dim=-1)
            wrong = cp.clone()
            wrong.scatter_(-1, yt.unsqueeze(-1), 0.0)
            wrong[:, :, 0] = 0.0
            wrong_sum = wrong.sum(dim=-1)
            fp_pen = -torch.log((1.0 - wrong_sum[t_mask]).clamp_min(1e-6)).mean()

            if seq_fp_weight > 0.0:
                peak_wrong = wrong_sum.masked_fill(~t_mask, 0.0).amax(dim=1)
                seq_fp_pen = -torch.log((1.0 - peak_wrong).clamp_min(1e-6)).mean()
            else:
                seq_fp_pen = torch.zeros((), device=device)

            loss = ce + fp_weight * fp_pen + seq_fp_weight * seq_fp_pen

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

            total_loss += float(loss.detach())
            total_correct += int((flat_logits.argmax(dim=-1) == flat_yt).sum())
            total_frames += int(t_mask.sum())
            steps += 1

        sched.step()
        print(
            f"  epoch {ep + 1:2d}/{epochs}: loss={total_loss / steps:.4f}, "
            f"frame_acc={total_correct / total_frames:.4f} ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )
    return model.eval()


def frame_drop_seed(channel: str, name: str) -> int:
    """A game's seed, the same in every process (unlike ``hash``, which Python salts per process for strings)"""
    return zlib.crc32(f"{channel}/{name}".encode())


def select_frames(
    n: int, times: np.ndarray, fps: float, lead_in: float, stride: int = 1, drop: float = 0.0, seed: int = 0
) -> np.ndarray:
    """The frames of a game to replay: from ``lead_in`` seconds before its first move to just after its last, every
    ``stride``-th one, less a random ``drop`` share of them, the same ones for the same ``seed``"""
    start = math.ceil(max(0.0, times[0] - lead_in) * fps)
    end = min(n, math.floor((times[-1] + DEFAULT_TAIL) * fps) + 1)
    frames = np.arange(start, end, stride, dtype=np.int64)
    if drop > 0.0 and len(frames) > 1:
        keep = np.random.default_rng(seed).random(len(frames)) >= drop
        keep[0] = True
        frames = frames[keep]
    return frames


def candidates_by_ply(truth: list[str]) -> list[PackedCandidates]:
    """The candidates before the first move and after every ply"""
    board = chess.Board()
    out = [build_candidates(board, None)]
    for san in truth:
        prev = board.copy()
        board.push_san(san)
        out.append(build_candidates(board, prev))
    return out


def candidate_tensors(pc: PackedCandidates, device: torch.device) -> tuple[torch.Tensor, ...]:
    """One position's candidates as a batch of 1, in the order score_candidates takes them"""
    arrays = (pc.root, pc.sq, pc.lbl, pc.valid, in_move_mask(pc), pc.count, pc.kind, pc.is_special)
    return tuple(torch.from_numpy(a).unsqueeze(0).to(device) for a in arrays)


@torch.inference_mode()
def replay_play_symmetric(
    model: SymmetricSquareScorer,
    games: list[GameSpec],
    fps: float,
    lead_in: float,
    thresholds: list[float],
    holds: list[int],
    min_gap: float = 5.0,
    eval_stride: int = 1,
    eval_drop: float = 0.0,
) -> dict[tuple[int, float], list[dict[str, Any]]]:
    device = next(model.parameters()).device
    results: dict[tuple[int, float], list[dict[str, Any]]] = {(h, tau): [] for h in holds for tau in thresholds}

    for g in games:
        probs, truth, times = load_game_probs(g)
        end = times[-1] + DEFAULT_TAIL
        # Seeded per game, so A/B comparisons see the exact same dropped frames
        frame_idxs = select_frames(
            len(probs), times, fps, lead_in, eval_stride, eval_drop, frame_drop_seed(g.channel, g.name)
        )

        dt_np = np.zeros(len(frame_idxs), dtype=np.float32)
        dt_np[1:] = np.diff(frame_idxs).astype(np.float32) / float(fps)

        p_tensor = torch.from_numpy(probs[frame_idxs]).unsqueeze(0).to(device)
        dt_tensor = torch.from_numpy(dt_np).unsqueeze(0).to(device) if model.use_dt else None
        h_game, _ = model.encode_cells(p_tensor, dt=dt_tensor)

        ply_cands = candidates_by_ply(truth)
        pc_tensors = {id(pc): candidate_tensors(pc, device) for pc in ply_cands}
        replays = [
            StreamReplay(c, tau, ply_cands[0], h) for c in ("white", "black") for h in holds for tau in thresholds
        ]

        for offset, fi in enumerate(frame_idxs):
            t = int(fi) / fps
            if t > end:
                break

            # Replays at the same position share one scoring pass
            groups: dict[int, list[StreamReplay]] = {}
            for r in replays:
                r.catch_up(t, truth, times, ply_cands)
                if r.is_waiting():
                    r.reset_streak()
                else:
                    groups.setdefault(id(r.pc), []).append(r)

            frame = slice(offset, offset + 1)
            for pc_id, group in groups.items():
                logits = model.score_candidates(p_tensor[:, frame], h_game[:, frame], *pc_tensors[pc_id])
                cand_probs = F.softmax(logits[0, 0], dim=-1).cpu().numpy()
                for r in group:
                    r.observe(cand_probs, t, truth)

        for r in replays:
            results[(r.hold, r.tau)].append({"channel": g.channel, "game": g.name, **r.score(truth, times, min_gap)})
    return results


def _eval_chunk(args):
    (
        ckpt_path,
        games,
        fps,
        lead_in,
        taus,
        holds,
        min_gap,
        loo_max,
        use_other_max,
        use_c_mean,
        use_dt,
        eval_stride,
        eval_drop,
    ) = args
    torch.set_num_threads(1)
    model = SymmetricSquareScorer(loo_max=loo_max, use_other_max=use_other_max, use_c_mean=use_c_mean, use_dt=use_dt)
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    model.eval()
    return replay_play_symmetric(
        model, games, fps, lead_in, taus, holds, min_gap, eval_stride=eval_stride, eval_drop=eval_drop
    )


def eval_parallel(
    ckpt: Path,
    games: list[GameSpec],
    fps: float,
    lead_in: float,
    taus: list[float],
    holds: list[int],
    workers: int,
    min_gap: float = 5.0,
    loo_max: bool = True,
    use_other_max: bool = True,
    use_c_mean: bool = True,
    use_dt: bool = False,
    eval_stride: int = 1,
    eval_drop: float = 0.0,
) -> dict[tuple[int, float], list[dict[str, Any]]]:
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    chunks = [games[i::workers] for i in range(workers) if games[i::workers]]
    merged: dict[tuple[int, float], list[dict[str, Any]]] = {(h, tau): [] for h in holds for tau in taus}
    with ProcessPoolExecutor(max_workers=len(chunks), mp_context=mp.get_context("spawn")) as ex:
        for part in ex.map(
            _eval_chunk,
            [
                (
                    ckpt,
                    ch,
                    fps,
                    lead_in,
                    taus,
                    holds,
                    min_gap,
                    loo_max,
                    use_other_max,
                    use_c_mean,
                    use_dt,
                    eval_stride,
                    eval_drop,
                )
                for ch in chunks
            ],
        ):
            for key, rows in part.items():
                merged[key].extend(rows)
    return merged


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--fp-weight", type=float, default=2.0)
    p.add_argument("--seq-fp-weight", type=float, default=0.4)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--taus", nargs="+", type=float, default=[0.80, 0.85, 0.90, 0.95])
    p.add_argument("--holds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--no-loo-max", action="store_true", help="use plain c_max instead of leave-one-out max")
    p.add_argument("--no-other-max", action="store_true", help="drop topk(5) other_max (keep only other_mean)")
    p.add_argument("--no-c-mean", action="store_true", help="drop c_mean from head (keep only cand_h and other_best)")
    p.add_argument("--use-dt", action="store_true", help="feed frame dt (seconds) and train with variable-FPS aug")
    p.add_argument("--eval-stride", type=int, default=1, help="frame stride at eval (2 = 2 fps)")
    p.add_argument(
        "--eval-drop", type=float, default=0.0, help="random frame drop rate at eval (simulates jittered FPS)"
    )
    p.add_argument("--ckpt", type=Path, default=None)
    args = p.parse_args()
    loo_max = not args.no_loo_max
    use_other_max = not args.no_other_max
    use_c_mean = not args.no_c_mean

    cfg = load_config()
    if args.ckpt is not None:
        ckpt_path = args.ckpt
    else:
        train_games = [g for g in discover_games(cfg, "train") if find_probs_stem(g) is not None]
        print(f"Train games: {len(train_games)}", flush=True)
        t0 = time.perf_counter()
        samples = extract_turn_samples(train_games, cfg["fps"], cfg["lead_in_s"])
        print(f"Extracted {len(samples)} turn sequences in {time.perf_counter() - t0:.1f}s", flush=True)

        model = train_model(
            samples,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            fp_weight=args.fp_weight,
            seq_fp_weight=args.seq_fp_weight,
            loo_max=loo_max,
            use_other_max=use_other_max,
            use_c_mean=use_c_mean,
            use_dt=args.use_dt,
            fps=cfg["fps"],
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        ckpt_path = args.out.with_suffix(".pt")
        torch.save(model.state_dict(), ckpt_path)
        print(f"Saved model weights to {ckpt_path}", flush=True)

    val_games = [g for g in discover_games(cfg, "validation") if find_probs_stem(g) is not None]
    out: dict[str, Any] = {
        "ckpt": str(ckpt_path),
        "seq_fp_weight": args.seq_fp_weight,
        "loo_max": loo_max,
        "use_other_max": use_other_max,
        "use_c_mean": use_c_mean,
        "use_dt": args.use_dt,
        "eval_stride": args.eval_stride,
        "eval_drop": args.eval_drop,
        "validation": {},
    }
    t0 = time.perf_counter()
    res = eval_parallel(
        ckpt_path,
        val_games,
        cfg["fps"],
        cfg["lead_in_s"],
        args.taus,
        args.holds,
        args.workers,
        cfg["play_min_gap_s"],
        loo_max=loo_max,
        use_other_max=use_other_max,
        use_c_mean=use_c_mean,
        use_dt=args.use_dt,
        eval_stride=args.eval_stride,
        eval_drop=args.eval_drop,
    )
    print(f"\nEvaluated {len(val_games)} validation games across holds {args.holds} in {time.perf_counter() - t0:.1f}s")
    for hold in args.holds:
        print(f"\n--- Validation (hold={hold}, {len(val_games)} games / {2 * len(val_games)} sides) ---")
        print(f"{'tau':>6} | {'Perf':>9} {'Wrong':>6} {'W/1k':>5} {'Unsnt':>6} {'U%':>5} {'Delay':>6}")
        print("-" * 58)
        out["validation"][f"hold_{hold}"] = {}
        for tau in args.taus:
            s = summarise_play(res[(hold, tau)])
            out["validation"][f"hold_{hold}"][str(tau)] = s
            print(
                f"{tau:6.3f} | {s['perfect_sides']:>3}/{s['game_sides']:<5} "
                f"{s['wrong_moves']:>6} {s['wrong_per_1k_moves']:>5.1f} "
                f"{s['unsent_moves']:>6} {100 * s['unsent_rate']:>4.1f}% {s['median_delay_s']:>5.2f}s",
                flush=True,
            )
    args.out.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

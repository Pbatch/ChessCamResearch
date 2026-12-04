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
    discover_games,
    load_config,
    summarise_play,
)
from scripts.tracking_benchmark.temporal_scorer import (
    DEFAULT_LEAD,
    DEFAULT_TAIL,
    EPS,
    PackedCandidates,
    _in_move_mask,
    build_candidates,
    find_probs_stem,
    load_game_probs,
)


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
                    in_move=_in_move_mask(pc),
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


class SymmetricSquareScorer(nn.Module):
    """100% piece-identity invariant streaming per-(square, class) GRU + candidate readout."""

    def __init__(
        self,
        d_cell: int = 8,
        d_sq: int = 16,
        d_other: int = 4,
        d_chg: int = 24,
        d_cand: int = 32,
        loo_max: bool = True,
        use_other_max: bool = True,
        use_c_mean: bool = True,
        use_dt: bool = False,
    ):
        super().__init__()
        self.d_cell = d_cell
        self.d_sq = d_sq
        self.d_other = d_other
        self.loo_max = loo_max
        self.use_other_max = use_other_max
        self.use_c_mean = use_c_mean
        self.use_dt = use_dt

        # 1. Shared temporal filter for every (square, class) pair: [p, log_p (, dt)] -> d_cell
        self.cell_in = nn.Sequential(
            nn.Linear(3 if use_dt else 2, d_cell),
            nn.GELU(),
        )
        self.cell_gru = nn.GRU(d_cell, d_cell, num_layers=1, batch_first=True)

        # 2. Board-conditioned square agreement state: [h_root (d_cell), p_root, lp_root, ent] -> d_sq
        self.sq_board = nn.Sequential(
            nn.Linear(d_cell + 3, d_sq),
            nn.LayerNorm(d_sq),
            nn.GELU(),
        )
        if use_other_max:
            self.other_proj = nn.Linear(d_sq, d_other)

        # 3. Changed-square encoder: [h_after, h_root, p_after, lp_after, p_root, lp_root, llr, is_from] -> d_chg
        self.chg_mlp = nn.Sequential(
            nn.Linear(d_cell * 2 + 6, d_chg),
            nn.LayerNorm(d_chg),
            nn.GELU(),
        )

        # 4. Candidate encoder + leave-one-out cross-candidate readout
        cand_in = d_chg * 2 + d_sq + (d_other if use_other_max else 0) + 4
        self.cand_mlp = nn.Sequential(
            nn.Linear(cand_in, d_cand),
            nn.LayerNorm(d_cand),
            nn.GELU(),
        )
        head_in = d_cand * (3 if use_c_mean else 2)
        self.head = nn.Sequential(
            nn.Linear(head_in, d_cand // 2),
            nn.LayerNorm(d_cand // 2),
            nn.GELU(),
            nn.Linear(d_cand // 2, 1),
        )

    def encode_cells(
        self,
        probs: torch.Tensor,
        h_prev: torch.Tensor | None = None,
        dt: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run shared GRU over every (square, class) time series.

        probs: (..., T, 64, 13)
        dt: (..., T) seconds since previous frame (used when use_dt=True)
        Returns: h_cell (..., T, 64, 13, d_cell), h_next (1, ...*64*13, d_cell)
        """
        prefix = probs.shape[:-3]
        T = probs.shape[-3]
        log_p = torch.log(probs.clamp_min(EPS))
        if self.use_dt:
            assert dt is not None
            dt_exp = dt.clamp(0.0, 2.0)[..., None, None].expand_as(probs)
            inp = torch.stack([probs, log_p, dt_exp], dim=-1)
        else:
            inp = torch.stack([probs, log_p], dim=-1)
        x = self.cell_in(inp)  # (..., T, 64, 13, d_cell)
        # Move (64, 13) before T so GRU runs along T for each (square, class) independently
        x_flat = x.permute(*range(len(prefix)), len(prefix) + 1, len(prefix) + 2, len(prefix), len(prefix) + 3)
        x_flat = x_flat.reshape(-1, T, self.d_cell)
        out, h_next = self.cell_gru(x_flat, h_prev)
        h_cell = out.reshape(*prefix, 64, 13, T, self.d_cell)
        h_cell = h_cell.permute(*range(len(prefix)), len(prefix) + 2, len(prefix), len(prefix) + 1, len(prefix) + 3)
        return h_cell, h_next

    def score_candidates(
        self,
        probs: torch.Tensor,
        h_cell: torch.Tensor,
        root: torch.Tensor,
        sq: torch.Tensor,
        lbl: torch.Tensor,
        valid: torch.Tensor,
        in_move: torch.Tensor,
        count: torch.Tensor,
        kind: torch.Tensor,
        is_special: torch.Tensor,
        cand_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Score candidates for a batch of frames.

        probs: (B, T, 64, 13)
        h_cell: (B, T, 64, 13, d_cell)
        Returns: logits (B, T, C)
        """
        B, T, _, _ = probs.shape
        C = sq.shape[1]
        log_p = torch.log(probs.clamp_min(EPS))
        ent = -(probs * log_p).sum(dim=-1, keepdim=True)  # (B, T, 64, 1)

        # Gather root piece's temporal state and probs on all 64 squares
        root_idx_1 = root[:, None, :, None].expand(B, T, 64, 1)
        p_root = probs.gather(-1, root_idx_1)  # (B, T, 64, 1)
        lp_root = log_p.gather(-1, root_idx_1)  # (B, T, 64, 1)
        root_idx_d = root[:, None, :, None, None].expand(B, T, 64, 1, self.d_cell)
        h_root = h_cell.gather(3, root_idx_d).squeeze(3)  # (B, T, 64, d_cell)

        sq_state = self.sq_board(torch.cat([h_root, p_root, lp_root, ent], dim=-1))  # (B, T, 64, d_sq)

        # Gather changed squares for each candidate: (B, T, C, 4, ...)
        sq_flat = sq.reshape(B, C * 4)
        lbl_flat = lbl.reshape(B, C * 4)

        sq_idx_sq = sq_flat[:, None, :, None].expand(B, T, C * 4, self.d_sq)
        chg_sq_state = sq_state.gather(2, sq_idx_sq).reshape(B, T, C, 4, self.d_sq)

        # Gather h_root, p_root, lp_root at changed squares
        sq_idx_d = sq_flat[:, None, :, None].expand(B, T, C * 4, self.d_cell)
        chg_h_root = h_root.gather(2, sq_idx_d).reshape(B, T, C, 4, self.d_cell)
        sq_idx_1 = sq_flat[:, None, :, None].expand(B, T, C * 4, 1)
        chg_p_root = p_root.gather(2, sq_idx_1).reshape(B, T, C, 4, 1)
        chg_lp_root = lp_root.gather(2, sq_idx_1).reshape(B, T, C, 4, 1)

        # Gather h_after, p_after, lp_after at (sq, lbl)
        # Flatten (64, 13) -> 832 so we do one clean gather!
        cell_flat_idx = sq_flat * 13 + lbl_flat  # (B, C*4)
        h_cell_832 = h_cell.reshape(B, T, 64 * 13, self.d_cell)
        chg_h_after = h_cell_832.gather(2, cell_flat_idx[:, None, :, None].expand(B, T, C * 4, self.d_cell)).reshape(
            B, T, C, 4, self.d_cell
        )

        p_832 = probs.reshape(B, T, 64 * 13)
        lp_832 = log_p.reshape(B, T, 64 * 13)
        idx_832 = cell_flat_idx[:, None, :].expand(B, T, C * 4)
        chg_p_after = p_832.gather(2, idx_832).reshape(B, T, C, 4, 1)
        chg_lp_after = lp_832.gather(2, idx_832).reshape(B, T, C, 4, 1)

        chg_llr = chg_lp_after - chg_lp_root
        is_from = (lbl == 0)[:, None, :, :, None].expand(B, T, C, 4, 1).to(probs.dtype)

        chg_h = self.chg_mlp(
            torch.cat(
                [chg_h_after, chg_h_root, chg_p_after, chg_lp_after, chg_p_root, chg_lp_root, chg_llr, is_from],
                dim=-1,
            )
        )  # (B, T, C, 4, d_chg)

        val_f = valid[:, None, :, :, None].to(chg_h.dtype)
        cnt = count[:, None, :, None].clamp_min(1.0)
        chg_mean = (chg_h * val_f).sum(dim=-2) / cnt
        chg_min = chg_h.masked_fill(~valid[:, None, :, :, None], 1e9).amin(dim=-2)
        chg_min = torch.where((count > 0)[:, None, :, None], chg_min, torch.zeros_like(chg_min))

        # Unchanged ("other") squares mean (& optional exact top-5 max)
        sum_all = sq_state.sum(dim=2, keepdim=True)
        sum_chg = (chg_sq_state * val_f).sum(dim=-2)
        other_mean = (sum_all - sum_chg) / (64.0 - count[:, None, :, None]).clamp_min(1.0)

        kind_oh = F.one_hot(kind, num_classes=3).to(probs.dtype)[:, None, :, :].expand(B, T, C, 3)
        spec_f = is_special[:, None, :, None].expand(B, T, C, 1)

        if self.use_other_max:
            other_feat = self.other_proj(sq_state)  # (B, T, 64, d_other)
            top_vals, top_idx = other_feat.topk(5, dim=2)  # (B, T, 5, d_other)
            top_idx_flat = top_idx.reshape(B, T * 5 * self.d_other)
            top_in_move = (
                in_move.gather(2, top_idx_flat[:, None, :].expand(B, C, T * 5 * self.d_other))
                .reshape(B, C, T, 5, self.d_other)
                .transpose(1, 2)
            )
            other_max = (
                top_vals[:, :, None, :, :].expand(B, T, C, 5, self.d_other).masked_fill(top_in_move, -1e9).amax(dim=-2)
            )
            cand_parts = [chg_mean, chg_min, other_mean, other_max, kind_oh, spec_f]
        else:
            cand_parts = [chg_mean, chg_min, other_mean, kind_oh, spec_f]

        cand_h = self.cand_mlp(torch.cat(cand_parts, dim=-1))  # (B, T, C, d_cand)

        # Leave-one-out cross-candidate max via topk(2) (+ optional mean)
        if cand_mask is not None:
            cm = cand_mask[:, None, :, None]
            cand_masked = cand_h.masked_fill(~cm, -1e9)
            c_mean = (cand_h * cm.to(cand_h.dtype)).sum(dim=2, keepdim=True) / cm.sum(dim=2, keepdim=True).clamp_min(1)
            c_mean = c_mean.expand_as(cand_h)
        else:
            cand_masked = cand_h
            c_mean = cand_h.mean(dim=2, keepdim=True).expand_as(cand_h)

        if self.loo_max and C > 1:
            top2_v, top2_i = cand_masked.topk(2, dim=2)  # (B, T, 2, d_cand)
            c_arange = torch.arange(C, device=cand_h.device)[None, None, :, None]
            is_top1 = c_arange == top2_i[:, :, 0:1, :]
            other_best = torch.where(is_top1, top2_v[:, :, 1:2, :], top2_v[:, :, 0:1, :])
        else:
            other_best = cand_masked.amax(dim=2, keepdim=True).expand_as(cand_h)

        head_in = (
            torch.cat([cand_h, other_best, c_mean], dim=-1)
            if self.use_c_mean
            else torch.cat([cand_h, other_best], dim=-1)
        )
        logits = self.head(head_in).squeeze(-1)  # (B, T, C)
        if cand_mask is not None:
            logits = logits.masked_fill(~cand_mask[:, None, :], -1e9)
        return logits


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
        n = len(probs)
        start = max(0.0, times[0] - lead_in)
        end = times[-1] + DEFAULT_TAIL
        start_i = math.ceil(start * fps)
        end_i = min(n, math.floor(end * fps) + 1)

        frame_idxs = np.arange(start_i, end_i, eval_stride, dtype=np.int64)
        if eval_drop > 0.0 and len(frame_idxs) > 1:
            # Deterministic per-game frame drops so A/B comparisons see the exact same dropped frames
            seed = abs(hash((g.channel, g.name))) % (2**32)
            drng = np.random.default_rng(seed)
            keep_m = drng.random(len(frame_idxs)) >= eval_drop
            keep_m[0] = True
            frame_idxs = frame_idxs[keep_m]

        dt_np = np.zeros(len(frame_idxs), dtype=np.float32)
        dt_np[1:] = np.diff(frame_idxs).astype(np.float32) / float(fps)

        p_tensor = torch.from_numpy(probs[frame_idxs]).unsqueeze(0).to(device)
        dt_tensor = torch.from_numpy(dt_np).unsqueeze(0).to(device) if model.use_dt else None
        h_game, _ = model.encode_cells(p_tensor, dt=dt_tensor)

        true_boards = [chess.Board()]
        for san in truth:
            b = true_boards[-1].copy()
            b.push_san(san)
            true_boards.append(b)
        ply_cands = [
            build_candidates(true_boards[p], true_boards[p - 1] if p > 0 else None) for p in range(len(truth) + 1)
        ]

        pc_tensors: dict[int, tuple[torch.Tensor, ...]] = {}
        for pc in ply_cands:
            im = _in_move_mask(pc)
            pc_tensors[id(pc)] = (
                torch.from_numpy(pc.root).unsqueeze(0).to(device),
                torch.from_numpy(pc.sq).unsqueeze(0).to(device),
                torch.from_numpy(pc.lbl).unsqueeze(0).to(device),
                torch.from_numpy(pc.valid).unsqueeze(0).to(device),
                torch.from_numpy(im).unsqueeze(0).to(device),
                torch.from_numpy(pc.count).unsqueeze(0).to(device),
                torch.from_numpy(pc.kind).unsqueeze(0).to(device),
                torch.from_numpy(pc.is_special).unsqueeze(0).to(device),
            )

        replays = [
            StreamReplay(c, tau, ply_cands[0], h) for c in ("white", "black") for h in holds for tau in thresholds
        ]

        for offset, fi in enumerate(frame_idxs):
            t = int(fi) / fps
            if t > end:
                break

            active: list[StreamReplay] = []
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
                    r.streak, r.streak_san = 0, None
                    continue
                active.append(r)

            if not active:
                continue

            groups: dict[int, list[StreamReplay]] = {}
            for r in active:
                groups.setdefault(id(r.pc), []).append(r)

            p_f = p_tensor[:, offset : offset + 1]
            h_f = h_game[:, offset : offset + 1]

            for pc_id, grp in groups.items():
                root_t, sq_t, lbl_t, val_t, im_t, cnt_t, kind_t, spec_t = pc_tensors[pc_id]
                logits = model.score_candidates(p_f, h_f, root_t, sq_t, lbl_t, val_t, im_t, cnt_t, kind_t, spec_t)
                cp = F.softmax(logits[0, 0], dim=-1).cpu().numpy()

                for r in grp:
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

        for r in replays:
            scorable = {
                p
                for p in range(len(truth))
                if r.is_users(p) and (p == len(truth) - 1 or times[p + 1] - times[p] >= min_gap)
            }
            right = 0
            wrong = 0
            delays = []
            for s in r.sends:
                if s["accepted"] and s["ply"] < len(truth) and s["san"] == truth[s["ply"]]:
                    if s["ply"] in scorable:
                        right += 1
                        delays.append(round(s["time"] - float(times[s["ply"]]), 3))
                elif s["ply"] < len(truth):
                    wrong += 1
            user_plies = len(scorable)
            unsent = user_plies - right
            results[(r.hold, r.tau)].append(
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

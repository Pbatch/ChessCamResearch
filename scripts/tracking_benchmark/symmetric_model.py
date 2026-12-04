"""Class-symmetric streaming per-(square, class) GRU move scorer (~5.4K params)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from scripts.tracking_benchmark.candidates import EPS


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

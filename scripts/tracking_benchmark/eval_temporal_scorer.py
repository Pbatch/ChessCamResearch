"""Parallel play-mode evaluator for saved TemporalMoveScorer checkpoints (see temporal_scorer.py).

Defaults to the validation split at tau 0.90; pass --splits validation test for a final run, and --taus to compare thresholds.

Usage:
    uv run python -m scripts.tracking_benchmark.eval_temporal_scorer --ckpt models/temporal-scorer-v1.pt \
        --out outputs/temporal_scorer/v1_eval.json --splits validation test --taus 0.90 0.95 0.98 0.992
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from scripts.tracking_benchmark.run import GameSpec, discover_games, load_config, summarise_play
from scripts.tracking_benchmark.temporal_scorer import load_model, replay_play_neural

SPLIT_NAMES = {"validation": "Validation", "test": "Held-Out Test"}


def _eval_chunk(args):
    ckpt_path, games, fps, lead_in, taus, hold, min_gap, skip_plies = args
    torch.set_num_threads(1)
    return replay_play_neural(load_model(ckpt_path), games, fps, lead_in, taus, hold, min_gap, skip_plies)


def run_parallel(
    ckpt: Path,
    games: list[GameSpec],
    fps: float,
    lead_in: float,
    taus: list[float],
    workers: int,
    hold: int = 0,
    min_gap: float = 5.0,
    skip_plies: dict[str, list[int]] | None = None,
):
    chunks = [games[i::workers] for i in range(workers) if games[i::workers]]
    merged = {tau: [] for tau in taus}
    with ProcessPoolExecutor(max_workers=len(chunks), mp_context=mp.get_context("spawn")) as ex:
        for part in ex.map(_eval_chunk, [(ckpt, ch, fps, lead_in, taus, hold, min_gap, skip_plies) for ch in chunks]):
            for tau in taus:
                merged[tau].extend(part[tau])
    return merged


def evaluate(ckpt: Path, out_path: Path, splits: list[str], taus: list[float], workers: int = 8, hold: int = 0) -> dict:
    cfg = load_config()
    skip_plies = cfg.get("takeback_plies", {})
    out: dict = {"ckpt": str(ckpt), "hold": hold}
    for split in splits:
        games = discover_games(cfg, split)
        t0 = time.perf_counter()
        res = run_parallel(
            ckpt, games, cfg["fps"], cfg["lead_in_s"], taus, workers, hold, cfg["play_min_gap_s"], skip_plies
        )
        print(
            f"--- {SPLIT_NAMES[split]} ({len(games)} games / {2 * len(games)} sides) in {time.perf_counter() - t0:.0f}s ---"
        )
        print(f"{'tau':>6} | {'Perf':>9} {'Wrong':>6} {'W/1k':>5} {'Unsnt':>6} {'U%':>5} {'Delay':>6}")
        print("-" * 58)
        out[split] = {}
        for tau in taus:
            s = summarise_play(res[tau])
            out[split][str(tau)] = s
            print(
                f"{tau:6.3f} | {s['perfect_sides']:>3}/{s['game_sides']:<5} "
                f"{s['wrong_moves']:>6} {s['wrong_per_1k_moves']:>5.1f} "
                f"{s['unsent_moves']:>6} {100 * s['unsent_rate']:>4.1f}% {s['median_delay_s']:>5.2f}s",
                flush=True,
            )
    out_path.write_text(json.dumps(out, indent=2))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--splits", nargs="+", choices=list(SPLIT_NAMES), default=["validation"])
    p.add_argument("--taus", nargs="+", type=float, default=[0.90])
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--hold", type=int, default=0, help="extra consecutive frames a move must stay above tau")
    args = p.parse_args()
    evaluate(args.ckpt, args.out, args.splits, args.taus, args.workers, args.hold)


if __name__ == "__main__":
    main()

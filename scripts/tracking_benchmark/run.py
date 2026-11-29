"""Scores ChessCam's move tracking with each model in config.json, as the chessq-chesscam model card reports it:
sweeps the tracker's temperature and evidence weight, keeps the best setting, and counts the squares misread on
frames where the position stood still. Writes results.json beside this file.

Needs node, `npm ci` run in scripts/tracking_benchmark, and each model's saved outputs on the benchmark games (see
each model's `make` in config.json).

Usage: uv run python -m scripts.tracking_benchmark.run [--model NAME ...] [--jobs N]
"""

import argparse
import gzip
import hashlib
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import chess
import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
CLASSES = ".PNBRQKpnbrqk"


def load_config() -> dict:
    return json.loads((HERE / "config.json").read_text())


def settings(sweep: dict) -> list[dict]:
    return [
        {"temperature": t, "evidenceWeight": round(r * t, 2)}
        for t in sweep["temperatures"]
        for r in sweep["evidence_weight_ratios"]
    ]


def replay(config: dict, dirs: list[Path], probs: str, setting: dict) -> list[dict]:
    """Each game's score at one setting, from replay.mjs"""
    job = {
        "games": [{"dir": str(d), "probs": probs} for d in dirs],
        "fps": config["fps"],
        "leadIn": config["lead_in_s"],
        "settings": [setting],
    }
    out = subprocess.run(
        ["node", "replay.mjs"], cwd=HERE, input=json.dumps(job), capture_output=True, text=True, check=True
    )
    return json.loads(out.stdout)[0]


def summarise(games: list[dict], cap: int) -> dict:
    return {
        "games": len(games),
        "plies": sum(g["plies"] for g in games),
        "perfect_games": sum(g["editDistance"] == 0 for g in games),
        "correct_before_first_mistake": sum(g["correctPrefix"] for g in games),
        "corrections": sum(g["editDistance"] for g in games),
        "capped_corrections": sum(min(g["editDistance"], cap) for g in games),
    }


def labels(board: chess.Board) -> np.ndarray:
    """The board's 64 classes, in FEN order (a8..h1)"""
    squares = [chess.square(file, rank) for rank in range(7, -1, -1) for file in range(8)]
    return np.array([CLASSES.index(p.symbol()) if (p := board.piece_at(s)) else 0 for s in squares])


def misread(config: dict, dirs: list[Path], probs: str) -> dict:
    """Squares misread per frame where the position stood still (see config.json's misread)"""
    gap, fps, lead_in = config["misread"]["still_gap_s"], config["fps"], config["lead_in_s"]
    frames = wrong = 0
    per_game = {}
    for d in dirs:
        n = json.loads((d / f"{probs}.json").read_text())["shape"][0]
        raw = gzip.decompress((d / f"{probs}.f32.gz").read_bytes())
        pred = np.frombuffer(raw, "<f4").reshape(n, 64, 13).argmax(-1)
        game = json.loads((d / "overlay_moves.json").read_text())[0]
        times = np.array(game["times"])
        board = chess.Board()
        boards = [labels(board)]
        for move in game["moves"]:
            board.push_uci(move)
            boards.append(labels(board))
        t = np.arange(n) / fps
        keep = (t >= max(0, times[0] - lead_in)) & (t <= times[-1])
        keep &= np.abs(t[:, None] - times[None, :]).min(1) >= gap
        truth = np.stack(boards)[np.searchsorted(times, t, side="right")]
        misses = (pred != truth).sum(1)[keep]
        frames += int(keep.sum())
        wrong += int(misses.sum())
        per_game[d.name] = {"frames": int(keep.sum()), "misread": int(misses.sum())}
    return {"frames": frames, "misread_squares": wrong, "per_frame": wrong / frames, "per_game": per_game}


def sha256(dirs: list[Path], probs: str) -> dict:
    return {d.name: hashlib.sha256((d / f"{probs}.f32.gz").read_bytes()).hexdigest() for d in dirs}


def main(models: list[str] | None, jobs: int) -> None:
    config = load_config()
    dirs = [REPO_ROOT / config["data_root"] / g for g in config["games"]]
    cap = config["sweep"]["max_edits_per_game"]
    out_path = HERE / "results.json"
    results = json.loads(out_path.read_text()) if out_path.is_file() else {}
    for name in models or config["models"]:
        probs = config["models"][name]["probs"]
        missing = [d.name for d in dirs if not (d / f"{probs}.f32.gz").is_file()]
        if missing:
            raise SystemExit(f"{name}: no {probs} for {missing}; make them with: {config['models'][name]['make']}")
        # A model given a `setting` is scored at that alone, e.g. to compare it with another model at that model's best
        grid = [config["models"][name]["setting"]] if "setting" in config["models"][name] else settings(config["sweep"])
        with ThreadPoolExecutor(jobs) as pool:
            scored = list(pool.map(replay, [config] * len(grid), [dirs] * len(grid), [probs] * len(grid), grid))
        sweep = [{**s, **summarise(games, cap)} for s, games in zip(grid, scored)]
        best = min(
            range(len(grid)),
            key=lambda i: (
                sweep[i]["capped_corrections"],
                sweep[i]["corrections"],
                -sweep[i]["perfect_games"],
                grid[i]["temperature"],
            ),
        )
        results[name] = {
            "label": config["models"][name]["label"],
            "probs": probs,
            "probs_sha256": sha256(dirs, probs),
            "best_setting": grid[best],
            "tracking": sweep[best],
            "per_game": scored[best],
            "misread": misread(config, dirs, probs),
            "sweep": sweep,
        }
        r = results[name]
        print(
            f"{name}: temperature {grid[best]['temperature']}, evidence weight {grid[best]['evidenceWeight']}: "
            f"{r['tracking']['perfect_games']}/{r['tracking']['games']} games perfect, "
            f"{r['tracking']['correct_before_first_mistake']}/{r['tracking']['plies']} moves right before the first "
            f"mistake, {r['tracking']['corrections']} corrections, "
            f"{r['misread']['per_frame']:.2f} squares misread per frame ({r['misread']['frames']} frames)"
        )
    out_path.write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", action="append", help="a model in config.json (default: all)")
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    args = parser.parse_args()
    main(args.model, args.jobs)

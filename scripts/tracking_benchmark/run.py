"""Unified multi-channel video-level benchmark (Record mode + Play mode).

Auto-discovers validation and test games from data/hf_<channel>/games/{validation,test}.jsonl across
all 6 video channels, excludes unusable/takeback games, tunes tracker settings on the validation
split, and evaluates Record mode (BeamTracker) and Play mode (PlayTracker) on the held-out test
split. Writes canonical JSON per model to benchmarks/video/<model_id>.json.

Usage:
    uv run python -m scripts.tracking_benchmark.run --model chessq-chesscam-mnv4m-320-v3
    uv run python -m scripts.tracking_benchmark.run --model chessq-lite-v6 --generate-missing
    uv run python -m scripts.tracking_benchmark.run --model chessq-chesscam-mnv4m-320-v3 --no-val-tune
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import statistics
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import chess
import numpy as np
from loguru import logger

from camera_chess.config import REPO_ROOT, get_config
from camera_chess.videos.config import is_unusable, load_all

HERE = Path(__file__).resolve().parent
BENCHMARKS_DIR = REPO_ROOT / "benchmarks"
MODELS_REGISTRY = BENCHMARKS_DIR / "models.json"
VIDEO_OUT_DIR = BENCHMARKS_DIR / "video"
CLASSES = ".PNBRQKpnbrqk"


@dataclass(frozen=True)
class GameSpec:
    channel: str
    name: str
    dataset_key: str  # e.g. "yunker/1cglIHK5S-8"
    dir: Path


def load_config() -> dict[str, Any]:
    return json.loads((HERE / "config.json").read_text())


def load_registry() -> dict[str, dict[str, Any]]:
    if not MODELS_REGISTRY.is_file():
        return {}
    return json.loads(MODELS_REGISTRY.read_text()).get("models", {})


def discover_games(
    config: dict[str, Any],
    split: str,
    *,
    channels: list[str] | None = None,
    data_root: Path | None = None,
    video_cfg: dict[str, Any] | None = None,
) -> list[GameSpec]:
    """Discover clean games for ``split`` ('validation' or 'test') across channels."""
    root = data_root or get_config().DATA_ROOT
    vcfg = load_all() if video_cfg is None else video_cfg
    excluded = set(config.get("exclude", []))
    target_channels = channels or config["channels"]

    games: list[GameSpec] = []
    for channel in target_channels:
        jsonl = root / f"hf_{channel}" / "games" / f"{split}.jsonl"
        if not jsonl.is_file():
            logger.warning(f"Missing {jsonl}; skipping channel {channel} for {split}")
            continue
        rows = [json.loads(line) for line in jsonl.read_text().splitlines() if line.strip()]
        for row in rows:
            gid = row["id"]
            vid = row["video_id"]
            cand1 = root / channel / gid
            cand2 = root / channel / vid
            game_dir = cand1 if cand1.is_dir() else (cand2 if cand2.is_dir() else None)
            if game_dir is None:
                logger.warning(f"Skipping {channel}/{gid}: directory not found under {root / channel}")
                continue
            key = f"{channel}/{game_dir.name}"
            if key in excluded or f"{channel}/{vid}" in excluded:
                continue
            if is_unusable(key, vcfg):
                continue
            if not (game_dir / "overlay_moves.json").is_file():
                logger.warning(f"Skipping {key}: missing overlay_moves.json")
                continue
            games.append(GameSpec(channel=channel, name=game_dir.name, dataset_key=key, dir=game_dir))
    return games


def probs_stem(video_model: str, fps: float) -> str:
    base = "chesscam_probs" if video_model == get_config().CHESSCAM_MODEL else f"chesscam_probs_{video_model}"
    return base if fps == 4 else f"{base}_{fps:g}fps"


def sweep_grid(sweep_cfg: dict[str, Any]) -> list[dict[str, float]]:
    return [
        {"temperature": t, "evidenceWeight": round(r * t, 2)}
        for t in sweep_cfg["temperatures"]
        for r in sweep_cfg["evidence_weight_ratios"]
    ]


def _run_replay_chunk(
    config: dict[str, Any],
    games: list[GameSpec],
    probs: str,
    settings: list[dict[str, float]],
    mode: str,
    speed: int = 1,
) -> list[list[dict[str, Any]]]:
    job = {
        "mode": mode,
        "speed": speed,
        "games": [{"channel": g.channel, "name": g.name, "dir": str(g.dir), "probs": probs} for g in games],
        "fps": config["fps"],
        "leadIn": config["lead_in_s"],
        "playMinGap": config.get("play_min_gap_s", 5),
        "settings": settings,
    }
    out = subprocess.run(
        ["node", "replay.mjs"], check=False, cwd=HERE, input=json.dumps(job), capture_output=True, text=True
    )
    if out.returncode != 0:
        raise RuntimeError(f"replay.mjs failed (rc={out.returncode}):\n{out.stderr}")
    return json.loads(out.stdout)


def run_replay_grid(
    config: dict[str, Any],
    games: list[GameSpec],
    probs: str,
    settings: list[dict[str, float]],
    mode: str,
    *,
    speed: int = 1,
    jobs: int = 1,
) -> list[list[dict[str, Any]]]:
    """Run all ``settings`` over ``games`` by parallelizing across game chunks (1 game in RAM per worker)."""
    n_workers = max(1, min(jobs, len(games)))
    if n_workers == 1:
        return _run_replay_chunk(config, games, probs, settings, mode, speed)
    chunks = [games[i::n_workers] for i in range(n_workers)]
    with ThreadPoolExecutor(n_workers) as pool:
        chunk_results = list(
            pool.map(
                _run_replay_chunk,
                [config] * n_workers,
                chunks,
                [probs] * n_workers,
                [settings] * n_workers,
                [mode] * n_workers,
                [speed] * n_workers,
            )
        )
    merged: list[list[dict[str, Any]]] = [[] for _ in settings]
    for res in chunk_results:
        for s_idx, rows in enumerate(res):
            merged[s_idx].extend(rows)
    return merged


def run_replay(
    config: dict[str, Any],
    games: list[GameSpec],
    probs: str,
    setting: dict[str, float],
    mode: str,
    speed: int = 1,
    jobs: int = 1,
) -> list[dict[str, Any]]:
    return run_replay_grid(config, games, probs, [setting], mode, speed=speed, jobs=jobs)[0]


def summarise_record(games: list[dict[str, Any]], cap: int) -> dict[str, Any]:
    n = len(games)
    plies = sum(g["plies"] for g in games)
    perfect = sum(g["editDistance"] == 0 for g in games)
    prefix = sum(g["correctPrefix"] for g in games)
    corrections = sum(g["editDistance"] for g in games)
    capped = sum(min(g["editDistance"], cap) for g in games)
    return {
        "games": n,
        "plies": plies,
        "perfect_games": perfect,
        "perfect_rate": perfect / n if n else 0.0,
        "correct_before_first_mistake": prefix,
        "correct_prefix_rate": prefix / plies if plies else 0.0,
        "corrections": corrections,
        "corrections_per_game": corrections / n if n else 0.0,
        "capped_corrections": capped,
    }


def summarise_play(sides: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(sides)
    user_plies = sum(s["userPlies"] for s in sides)
    right = sum(s["rightMoves"] for s in sides)
    wrong = sum(s["wrongMoves"] for s in sides)
    unsent = sum(s["unsentMoves"] for s in sides)
    perfect = sum(bool(s["perfect"]) for s in sides)
    all_delays = [d for s in sides for d in s.get("delays", [])]
    return {
        "game_sides": n,
        "user_plies": user_plies,
        "perfect_sides": perfect,
        "perfect_rate": perfect / n if n else 0.0,
        "right_moves": right,
        "wrong_moves": wrong,
        "wrong_per_1k_moves": (1000.0 * wrong / user_plies) if user_plies else 0.0,
        "unsent_moves": unsent,
        "unsent_rate": unsent / user_plies if user_plies else 0.0,
        "median_delay_s": round(statistics.median(all_delays), 3) if all_delays else None,
    }


def _labels(board: chess.Board) -> np.ndarray:
    squares = [chess.square(file, rank) for rank in range(7, -1, -1) for file in range(8)]
    return np.array([CLASSES.index(p.symbol()) if (p := board.piece_at(s)) else 0 for s in squares])


def compute_misread(config: dict[str, Any], games: list[GameSpec], probs: str) -> dict[str, Any]:
    gap, fps, lead_in = config["misread"]["still_gap_s"], config["fps"], config["lead_in_s"]
    frames = wrong = 0
    by_channel: dict[str, dict[str, int]] = defaultdict(lambda: {"frames": 0, "misread": 0})
    per_game: dict[str, dict[str, int]] = {}
    for g in games:
        n = json.loads((g.dir / f"{probs}.json").read_text())["shape"][0]
        raw = gzip.decompress((g.dir / f"{probs}.f32.gz").read_bytes())
        pred = np.frombuffer(raw, "<f4").reshape(n, 64, 13).argmax(-1)
        game = json.loads((g.dir / "overlay_moves.json").read_text())[0]
        times = np.array(game["times"])
        board = chess.Board()
        boards = [_labels(board)]
        for move in game["moves"]:
            board.push_uci(move)
            boards.append(_labels(board))
        t = np.arange(n) / fps
        keep = (t >= max(0, times[0] - lead_in)) & (t <= times[-1])
        keep &= np.abs(t[:, None] - times[None, :]).min(1) >= gap
        truth = np.stack(boards)[np.searchsorted(times, t, side="right")]
        misses = (pred != truth).sum(1)[keep]
        f_cnt, w_cnt = int(keep.sum()), int(misses.sum())
        frames += f_cnt
        wrong += w_cnt
        by_channel[g.channel]["frames"] += f_cnt
        by_channel[g.channel]["misread"] += w_cnt
        per_game[g.dataset_key] = {"frames": f_cnt, "misread": w_cnt}
    per_channel = {
        ch: {**vals, "per_frame": (vals["misread"] / vals["frames"]) if vals["frames"] else 0.0}
        for ch, vals in sorted(by_channel.items())
    }
    return {
        "frames": frames,
        "misread_squares": wrong,
        "per_frame": wrong / frames if frames else 0.0,
        "per_channel": per_channel,
        "per_game": per_game,
    }


def _group_by_channel(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["channel"]].append(row)
    return dict(sorted(grouped.items()))


def _manifest_sha256(games: list[GameSpec]) -> str:
    payload = "\n".join(g.dataset_key for g in games).encode()
    return hashlib.sha256(payload).hexdigest()


def _probs_sha256(games: list[GameSpec], probs: str) -> dict[str, str]:
    return {g.dataset_key: hashlib.sha256((g.dir / f"{probs}.f32.gz").read_bytes()).hexdigest() for g in games}


def _probs_match_model(game_dir: Path, probs: str, video_model: str) -> bool:
    f32 = game_dir / f"{probs}.f32.gz"
    meta_path = game_dir / f"{probs}.json"
    if not (f32.is_file() and meta_path.is_file()):
        return False
    try:
        meta = json.loads(meta_path.read_text())
    except json.JSONDecodeError:
        return False
    return meta.get("model") == video_model


def _ensure_probs(games: list[GameSpec], video_model: str, fps: float, generate_missing: bool) -> str:
    probs = probs_stem(video_model, fps)
    missing = [g for g in games if not _probs_match_model(g.dir, probs, video_model)]
    if not missing:
        return probs
    if not generate_missing:
        sample = [g.dataset_key for g in missing[:5]]
        raise SystemExit(
            f"Missing or stale {probs}.f32.gz (expected model={video_model}) for {len(missing)} games (e.g. {sample}). "
            f"Re-run with --generate-missing or run camera_chess.videos.chesscam_model --model {video_model}."
        )
    logger.info(
        f"Generating {probs} ({video_model}) for {len(missing)} missing/stale games via camera_chess.videos.chesscam_model..."
    )
    from camera_chess.videos import chesscam_model

    chesscam_model.main([g.dataset_key for g in missing], fps=fps, name=video_model)
    return probs


def tune_on_val(
    config: dict[str, Any],
    val_games: list[GameSpec],
    probs: str,
    jobs: int,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    grid = sweep_grid(config["sweep"])
    cap = config["sweep"]["max_edits_per_game"]
    scored = run_replay_grid(config, val_games, probs, grid, mode="record", speed=1, jobs=jobs)
    sweep = [{**s, **summarise_record(g, cap)} for s, g in zip(grid, scored)]
    best_i = min(
        range(len(grid)),
        key=lambda i: (
            sweep[i]["capped_corrections"],
            sweep[i]["corrections"],
            -sweep[i]["perfect_games"],
            grid[i]["temperature"],
        ),
    )
    return grid[best_i], sweep


def evaluate_video_model(
    *,
    model_id: str,
    label: str,
    video_model: str,
    channels: list[str] | None = None,
    val_tune: bool = False,
    fixed_setting: dict[str, float] | None = None,
    generate_missing: bool = False,
    jobs: int = os.cpu_count() or 4,
    out_dir: Path = VIDEO_OUT_DIR,
) -> dict[str, Any]:
    config = load_config()
    fps = config["fps"]
    cap = config["sweep"]["max_edits_per_game"]

    test_games = discover_games(config, "test", channels=channels)
    if not test_games:
        raise SystemExit("No test games discovered.")

    val_tuning_info: dict[str, Any]
    if fixed_setting is not None:
        setting = fixed_setting
        val_tuning_info = {"source": "fixed_cli", "setting": setting}
        probs = _ensure_probs(test_games, video_model, fps, generate_missing)
    elif val_tune:
        val_games = discover_games(config, "validation", channels=channels)
        probs = _ensure_probs(val_games + test_games, video_model, fps, generate_missing)
        logger.info(f"[{model_id}] Tuning tracker settings on {len(val_games)} validation games...")
        setting, sweep = tune_on_val(config, val_games, probs, jobs)
        val_tuning_info = {
            "source": "validation_sweep",
            "val_games": len(val_games),
            "val_manifest_sha256": _manifest_sha256(val_games),
            "best_setting": setting,
            "best_val_summary": next(
                s
                for s in sweep
                if s["temperature"] == setting["temperature"] and s["evidenceWeight"] == setting["evidenceWeight"]
            ),
        }
        logger.info(f"[{model_id}] Val-tuned setting: {setting}")
    else:
        setting = {}
        val_tuning_info = {"source": "recorder_default"}
        probs = _ensure_probs(test_games, video_model, fps, generate_missing)

    record_speeds: list[int] = config.get("record_speeds", [1, 2, 4])
    record_by_speed: dict[str, dict[str, Any]] = {}
    for speed in record_speeds:
        logger.info(f"[{model_id}] Evaluating Record/Upload mode ({speed}x) on {len(test_games)} test games...")
        rec_games = run_replay(config, test_games, probs, setting, mode="record", speed=speed, jobs=jobs)
        record_by_speed[f"{speed}x"] = {
            "speed": speed,
            "effective_fps": fps / speed,
            "overall": summarise_record(rec_games, cap),
            "per_channel": {ch: summarise_record(rows, cap) for ch, rows in _group_by_channel(rec_games).items()},
            "per_game": rec_games,
        }
    record_1x = record_by_speed["1x"]
    record_overall = record_1x["overall"]
    record_by_ch = record_1x["per_channel"]
    record_games = record_1x["per_game"]
    misread = compute_misread(config, test_games, probs)

    logger.info(f"[{model_id}] Evaluating Play mode on {len(test_games)} test games ({len(test_games) * 2} sides)...")
    # PlayTracker has its own tuned evidenceWeight (0.4); keep @chesscam/recorder's defaults unless fixed_setting was passed
    play_setting = fixed_setting if fixed_setting is not None else {}
    play_sides = run_replay(config, test_games, probs, play_setting, mode="play", jobs=jobs)
    play_overall = summarise_play(play_sides)
    play_by_ch = {ch: summarise_play(rows) for ch, rows in _group_by_channel(play_sides).items()}
    # Strip verbose per-move delay arrays from persisted per-side records
    play_sides_compact = [{k: v for k, v in s.items() if k != "delays"} for s in play_sides]

    payload: dict[str, Any] = {
        "model_id": model_id,
        "label": label,
        "video_model": video_model,
        "probs": probs,
        "fps": fps,
        "evaluated_at": datetime.now(UTC).isoformat(),
        "channels": sorted({g.channel for g in test_games}),
        "test_manifest_sha256": _manifest_sha256(test_games),
        "probs_sha256": _probs_sha256(test_games, probs),
        "setting": setting,
        "val_tuning": val_tuning_info,
        "record": {
            "overall": record_overall,
            "per_channel": record_by_ch,
            "misread": misread,
            "by_speed": record_by_speed,
            "per_game": record_games,
        },
        "play": {
            "overall": play_overall,
            "per_channel": play_by_ch,
            "per_side": play_sides_compact,
        },
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{model_id}.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    logger.info(
        f"[{model_id}] Record: {record_overall['perfect_games']}/{record_overall['games']} perfect, "
        f"{record_overall['correct_prefix_rate'] * 100:.1f}% prefix, "
        f"{record_overall['corrections_per_game']:.2f} corr/game, {misread['per_frame']:.2f} sq/frame"
    )
    logger.info(
        f"[{model_id}] Play:   {play_overall['perfect_sides']}/{play_overall['game_sides']} perfect sides, "
        f"{play_overall['wrong_moves']} wrong, {play_overall['unsent_moves']} unsent, "
        f"median delay {play_overall['median_delay_s']}s -> {out_path}"
    )
    return payload


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", help="Model ID from benchmarks/models.json")
    p.add_argument("--model-id", help="Model ID for ad-hoc runs")
    p.add_argument("--label", help="Display label for ad-hoc runs")
    p.add_argument("--video-model", help="Video model name (<MODELS_ROOT>/<name>.onnx) for ad-hoc runs")
    p.add_argument("--channels", default=None, help="Comma-separated channel subset (default: all 6)")
    p.add_argument(
        "--val-tune",
        action="store_true",
        help="Sweep Record tracker settings on the validation split (default: @chesscam/recorder defaults)",
    )
    p.add_argument("--setting", default=None, help="Fixed 'temperature,evidenceWeight' (e.g. '3.0,2.5')")
    p.add_argument("--generate-missing", action="store_true", help="Run chesscam_model on games missing saved probs")
    p.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    p.add_argument("--out-dir", type=Path, default=VIDEO_OUT_DIR)
    args = p.parse_args()

    registry = load_registry()
    if args.model:
        if args.model not in registry:
            p.error(f"Unknown --model {args.model!r}; available: {sorted(registry)}")
        entry = registry[args.model]
        model_id = args.model
        label = args.label or entry["label"]
        video_model = args.video_model or entry["video_model"]
    else:
        if not args.model_id or not args.video_model:
            p.error("Pass either --model <registry_id> or both --model-id and --video-model")
        model_id = args.model_id
        label = args.label or model_id
        video_model = args.video_model

    fixed = None
    if args.setting:
        t_str, ew_str = args.setting.split(",")
        fixed = {"temperature": float(t_str), "evidenceWeight": float(ew_str)}

    channels = [c.strip() for c in args.channels.split(",") if c.strip()] if args.channels else None
    evaluate_video_model(
        model_id=model_id,
        label=label,
        video_model=video_model,
        channels=channels,
        val_tune=args.val_tune,
        fixed_setting=fixed,
        generate_missing=args.generate_missing,
        jobs=args.jobs,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()

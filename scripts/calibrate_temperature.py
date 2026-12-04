"""Fit and bake NLL-optimal temperature scaling into a ChessQueries safetensors checkpoint.

Scales ``head.weight`` and ``head.bias`` in-place (by ``1 / T``), which is mathematically
identical to dividing logits by ``T`` before softmax:
  - Zero extra ops in PyTorch, ONNX, TensorRT, and LiteRT/WebGPU graphs
  - 100% invariant argmax (square/board accuracy unchanged)
  - Eliminates the need for tracker-side ``temperature`` / ``floor`` / ``evidenceWeight`` hacks

Usage:
    # Fit T on validation video frames and inspect NLL/ECE without writing
    uv run python -m scripts.calibrate_temperature \\
        models/chessq-mnv4-conv-m-320-v3-fp32.safetensors \\
        --video-model chessq-mnv4-conv-m-320-v3 --dry-run

    # Bake fitted T into a new calibrated checkpoint
    uv run python -m scripts.calibrate_temperature \\
        models/chessq-mnv4-conv-m-320-v3-fp32.safetensors \\
        --video-model chessq-mnv4-conv-m-320-v3 \\
        -o models/chessq-mnv4-conv-m-320-v3-cal-fp32.safetensors
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import chess
import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger
from safetensors.torch import load_file, save_file

from camera_chess.chessqueries.models.checkpoint import read_safetensors_metadata
from scripts.tracking_benchmark.run import GameSpec, _labels, discover_games, load_config


def _find_probs_stem(g: GameSpec, video_model: str) -> str | None:
    for stem in (f"chesscam_probs_{video_model}", "chesscam_probs"):
        meta_p = g.dir / f"{stem}.json"
        if meta_p.is_file() and json.loads(meta_p.read_text()).get("model") == video_model:
            return stem
    return None


def fit_temperature_on_val_videos(video_model: str, *, stride: int = 2) -> tuple[float, float, float]:
    """Fit scalar temperature T minimizing per-square NLL across validation video frames.

    Returns ``(T, nll_before, nll_after)``.
    """
    cfg = load_config()
    fps = cfg["fps"]
    lead_in = cfg["lead_in_s"]
    val_games = discover_games(cfg, "validation")

    all_probs = []
    all_truth = []
    used = 0
    for g in val_games:
        stem = _find_probs_stem(g, video_model)
        if stem is None:
            continue
        used += 1
        n = json.loads((g.dir / f"{stem}.json").read_text())["shape"][0]
        raw = gzip.decompress((g.dir / f"{stem}.f32.gz").read_bytes())
        probs = np.frombuffer(raw, "<f4").reshape(n, 64, 13)

        game = json.loads((g.dir / "overlay_moves.json").read_text())[0]
        times = np.array(game["times"], dtype=np.float64)
        board = chess.Board()
        boards = [_labels(board)]
        for move in game["moves"]:
            board.push_uci(move)
            boards.append(_labels(board))

        t = np.arange(n, dtype=np.float64) / fps
        keep = (t >= max(0.0, times[0] - lead_in)) & (t <= times[-1]) & np.isfinite(probs).all(axis=(1, 2))
        if not keep.any():
            continue
        truth = np.stack(boards)[np.searchsorted(times, t[keep], side="right")]
        all_probs.append(probs[keep][::stride])
        all_truth.append(truth[::stride])

    if not all_probs:
        raise RuntimeError(f"No validation video probability caches found for model {video_model!r}")

    probs_cat = np.concatenate(all_probs, axis=0)
    truth_cat = np.concatenate(all_truth, axis=0)
    logger.info(f"Fitting temperature on {len(probs_cat)} val frames from {used}/{len(val_games)} games")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lp = torch.from_numpy(np.log(np.clip(probs_cat, 1e-30, 1.0)).reshape(-1, 13)).to(device)
    yt = torch.from_numpy(truth_cat.reshape(-1).astype(np.int64)).to(device)

    with torch.no_grad():
        nll_before = float(F.cross_entropy(lp, yt).item())

    log_t = torch.zeros(1, device=device, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.5, max_iter=50)

    def closure() -> torch.Tensor:
        opt.zero_grad()
        loss = F.cross_entropy(lp / torch.exp(log_t), yt)
        loss.backward()
        return loss

    opt.step(closure)
    temp = float(torch.exp(log_t).item())
    with torch.no_grad():
        nll_after = float(F.cross_entropy(lp / temp, yt).item())
    return temp, nll_before, nll_after


def bake_temperature(
    checkpoint: Path,
    output: Path,
    temperature: float,
    *,
    force: bool = False,
) -> dict[str, str]:
    """Scale ``head.weight`` and ``head.bias`` by ``1 / temperature`` and save safetensors."""
    if temperature <= 0 or not np.isfinite(temperature):
        raise ValueError(f"temperature must be positive and finite, got {temperature!r}")

    metadata = dict(read_safetensors_metadata(checkpoint))
    if "calibrated_temperature" in metadata and not force:
        raise ValueError(
            f"{checkpoint} is already calibrated (calibrated_temperature={metadata['calibrated_temperature']}). "
            "Pass --force to apply an additional temperature scale."
        )

    state = load_file(str(checkpoint), device="cpu")
    for key in ("head.weight", "head.bias"):
        if key not in state:
            raise KeyError(f"Checkpoint {checkpoint} is missing expected tensor {key!r}")
        orig_dtype = state[key].dtype
        state[key] = (state[key].float() / temperature).to(orig_dtype).contiguous()

    prev = float(metadata.get("calibrated_temperature", "1.0"))
    metadata["calibrated_temperature"] = f"{prev * temperature:.6f}"
    output.parent.mkdir(parents=True, exist_ok=True)
    save_file(state, str(output), metadata=metadata)
    return metadata


def main() -> None:
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("checkpoint", type=Path, help="Input ChessQueries .safetensors checkpoint")
    p.add_argument("-o", "--output", type=Path, default=None, help="Output .safetensors path (defaults to in-place)")
    p.add_argument("--video-model", type=str, default=None, help="Cached video model name to fit T on val split")
    p.add_argument("--temperature", type=float, default=None, help="Explicit temperature T (skips val NLL fit)")
    p.add_argument("--stride", type=int, default=2, help="Frame subsample stride during val NLL fit")
    p.add_argument("--dry-run", action="store_true", help="Fit and log T without writing a checkpoint")
    p.add_argument("--force", action="store_true", help="Allow calibrating an already-calibrated checkpoint")
    args = p.parse_args()

    if args.temperature is not None:
        temp = args.temperature
        logger.info(f"Using explicit temperature T = {temp:.6f}")
    elif args.video_model is not None:
        temp, nll_before, nll_after = fit_temperature_on_val_videos(args.video_model, stride=args.stride)
        logger.info(f"Fitted T = {temp:.6f} (val NLL {nll_before:.5f} -> {nll_after:.5f})")
    else:
        raise SystemExit("Pass either --video-model (to fit T on val videos) or --temperature <T>.")

    if args.dry_run:
        return

    out = args.output or args.checkpoint
    meta = bake_temperature(args.checkpoint, out, temp, force=args.force)
    logger.info(f"Saved calibrated checkpoint -> {out} (calibrated_temperature={meta['calibrated_temperature']})")


if __name__ == "__main__":
    main()

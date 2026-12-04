"""Export a SymmetricSquareScorer checkpoint (.pt) to a compact JSON file (base64 IEEE-754 float32)
for direct loading in TypeScript / @chesscam/recorder.

Usage:
    uv run python -m scripts.tracking_benchmark.export_symmetric_weights \
        --ckpt outputs/temporal_scorer/optA_sym_dt.pt \
        --out outputs/temporal_scorer/symmetric_dt_weights.json
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np
import torch


def export_weights(ckpt: Path, out: Path, tau: float = 0.95, hold: int = 0) -> None:
    sd = torch.load(ckpt, map_location="cpu", weights_only=True)
    tensors: dict[str, dict] = {}
    total_params = 0
    for name, t in sd.items():
        arr = np.ascontiguousarray(t.detach().cpu().numpy(), dtype="<f4")
        total_params += arr.size
        tensors[name] = {
            "shape": list(arr.shape),
            "data_b64": base64.b64encode(arr.tobytes()).decode("ascii"),
        }
    payload = {
        "format": "symmetric_square_scorer_v1",
        "use_dt": sd["cell_in.0.weight"].shape[1] == 3,
        "default_tau": tau,
        "default_hold": hold,
        "total_params": total_params,
        "tensors": tensors,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(f"Exported {total_params:,} float32 params ({out.stat().st_size:,} bytes) to {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, default=Path("outputs/temporal_scorer/optA_sym_dt.pt"))
    p.add_argument("--out", type=Path, default=Path("outputs/temporal_scorer/symmetric_dt_weights.json"))
    p.add_argument("--tau", type=float, default=0.95)
    p.add_argument("--hold", type=int, default=0)
    args = p.parse_args()
    export_weights(args.ckpt, args.out, args.tau, args.hold)


if __name__ == "__main__":
    main()

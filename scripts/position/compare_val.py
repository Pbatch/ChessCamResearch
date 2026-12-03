"""Compare several Stage 2 runs side by side on the packed validation sets (exact, centred, and full-frame crops),
plus off-crop uncertainty calibration on left-half-cropped YunkerChess and ChessFlow boards.

Usage:
    uv run python -m scripts.position.compare_val \\
        outputs/position/runs/pos-v3-ft-unfreeze-1ep \\
        outputs/position/runs/pos-v4-all-12ep-b32 \\
        outputs/position/runs/pos-v4-ft-unfreeze-1ep
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from camera_chess.chessqueries.data.transforms import IMAGENET_MEAN, IMAGENET_STD
from camera_chess.config import REPO_ROOT, get_config
from scripts.position.train import Located, build_model, crop_box, resolve_resolution, validate


@torch.no_grad()
def off_crop(
    model: Located,
    val: dict[str, list[dict]],
    data_root: Path,
    res: int,
    device: str = "cuda",
) -> dict[str, float]:
    """Median sigma (fraction of input) of in-bounds vs cut-off squares, and share of cut-off squares with sigma < 0.05."""
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    model.eval()
    ins: list[float] = []
    offs: list[float] = []
    items = [it for src in ("yunker_pos", "chessflow_pos") for it in val.get(src, [])]
    for k in range(0, len(items), 64):
        xs, masks = [], []
        for it in items[k : k + 64]:
            img = cv2.cvtColor(cv2.imread(str(data_root / it["image"])), cv2.COLOR_BGR2RGB)
            c = np.asarray(it["corners"], dtype=np.float32)
            lo, hi = c.min(0), c.max(0)
            w, h = hi - lo
            box = (float(lo[0] - 0.05 * w), float(lo[1] - 0.12 * w), float(lo[0] + 0.5 * w), float(hi[1] + 0.05 * h))
            crop, pts = crop_box(img, c, box, res)
            xs.append(torch.from_numpy(crop).permute(2, 0, 1))
            masks.append(((pts / res > -0.1) & (pts / res < 1.1)).all(-1))
        x = (torch.stack(xs).to(device).float() / 255.0 - mean) / std
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            _, _, logs = model(x)
        sig = torch.exp(logs.float()).cpu().numpy()
        for s, m in zip(sig, masks):
            ins.extend(s[m].tolist())
            offs.extend(s[~m].tolist())
    ins_arr, offs_arr = np.array(ins), np.array(offs)
    return {
        "off/in_median_sigma": float(np.median(ins_arr)),
        "off/off_median_sigma": float(np.median(offs_arr)),
        "off/off_sure_share": float((offs_arr < 0.05).mean()),
    }


def main() -> None:
    default_init = get_config().MODELS_ROOT / "chessq-mnv4-conv-m-320-v3-fp32.safetensors"
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", type=Path, help="Run directories (each containing located.pt) or .pt paths")
    p.add_argument("--init", type=Path, default=default_init, help="Stage 1 .safetensors checkpoint for architecture")
    p.add_argument("--data", type=Path, default=REPO_ROOT / "dist" / "posdata-v3", help="Packed posdata directory")
    p.add_argument("--resolution", type=int, default=None, help="Input size (auto-detected from --init metadata)")
    p.add_argument(
        "--json-out",
        type=Path,
        default=REPO_ROOT / "outputs" / "position" / "compare_val.json",
        help="Where to write raw JSON metrics",
    )
    args = p.parse_args()

    res = resolve_resolution(args.init, args.resolution)
    val = json.loads((args.data / "items.json").read_text())["val"]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    out: dict[str, dict[str, float]] = {}
    labels: list[str] = []
    for run in args.runs:
        ckpt = run if run.is_file() else run / "located.pt"
        label = run.stem if run.is_file() else run.name
        labels.append(label)
        model, _ = build_model(args.init, device=device, unfreeze=False, resume_path=ckpt)
        out[str(run)] = {**validate(model, val, args.data, res, device), **off_crop(model, val, args.data, res, device)}

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(out, indent=1) + "\n")

    vals = list(out.values())
    print(f"{'':40} " + "  ".join(f"{name[:14]:>14}" for name in labels))
    for k in sorted(vals[0]):
        if k.endswith(("/acc", "median_err_sq", "p90_err_sq")) or k.startswith("off/"):
            print(f"{k.replace('val/', ''):40} " + "  ".join(f"{o[k]:14.4f}" for o in vals))


if __name__ == "__main__":
    main()

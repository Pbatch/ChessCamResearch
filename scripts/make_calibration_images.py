"""Sample validation images for static INT8 calibration of the LiteRT export.

Draws images from every dataset's ``Split.VAL`` (never a test split), resized to the export
resolution the way the browser feeds the model: PIL bilinear to RGBA uint8. Saves one
``(N, R, R, 4)`` uint8 array as .npy, for ``export/export_litert.py --int8 CALIBRATION``,
which runs outside the project environment and cannot load the datasets itself.

    uv run python -m scripts.make_calibration_images outputs/calibration-320.npy --resolution 320
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
from loguru import logger
from PIL import Image

from camera_chess.chessqueries.core import Split
from camera_chess.chessqueries.data import DatasetIncompleteError, DatasetName, get_dataset


def load_rgba(path: Path, resolution: int) -> np.ndarray:
    with Image.open(path) as im:
        return np.array(im.convert("RGBA").resize((resolution, resolution), Image.Resampling.BILINEAR), dtype=np.uint8)


def main() -> None:
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("output", type=Path)
    p.add_argument("--resolution", type=int, default=320)
    p.add_argument("--per-dataset", type=int, default=48, help="images drawn from each dataset's VAL split")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    rng = random.Random(args.seed)
    images = []
    for name in DatasetName:
        try:
            samples = get_dataset(name).torch_dataset(Split.VAL).samples
        except (FileNotFoundError, DatasetIncompleteError, ValueError, KeyError) as exc:
            logger.info(f"{name.value}: no VAL split ({exc})")
            continue
        chosen = rng.sample(samples, min(args.per_dataset, len(samples)))
        images += [load_rgba(s.image_path, args.resolution) for s in chosen]
        logger.info(f"{name.value}: {len(chosen)} of {len(samples)}")
    if not images:
        raise SystemExit("no VAL images found")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, np.stack(images))
    logger.info(f"-> {args.output}: {len(images)} images")


if __name__ == "__main__":
    main()

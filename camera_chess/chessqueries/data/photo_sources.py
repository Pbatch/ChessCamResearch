"""What the datasets built from other projects' photos (Digitizer, Fenit and Samryan) share: checked downloads,
piece placements read from file names, and board crops."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from pathlib import Path

import chess
import requests
from PIL import Image


def fetch(session: requests.Session, url: str, dest: Path, *, is_valid: Callable[[bytes], bool] | None = None) -> Path:
    """``url``, downloaded once to ``dest``. With ``is_valid``, a file already there is fetched again if it fails the
    check, and a download that fails it is an error."""
    if dest.is_file() and (is_valid is None or is_valid(dest.read_bytes())):
        return dest
    r = session.get(url, timeout=120)
    r.raise_for_status()
    if is_valid is not None and not is_valid(r.content):
        raise RuntimeError(f"checksum mismatch for {dest.name}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    part.write_bytes(r.content)
    part.replace(dest)
    return dest


def match_placement(pattern: re.Pattern[str], name: str) -> str | None:
    """The piece placement in a photo's file name, whose ranks ``pattern``'s first group finds joined by ``_`` or
    ``-``, or None when it names none"""
    m = pattern.fullmatch(Path(name).stem)
    if m is None:
        return None
    placement = re.sub("[_-]", "/", m.group(1))
    try:
        chess.Board(f"{placement} w - - 0 1")
    except ValueError:  # a rank that isn't eight squares
        return None
    return placement


def crop_box(corners: Sequence[tuple[float, float]], width: int, height: int) -> tuple[int, int, int, int]:
    """(x0, y0, x1, y1): the bounding box of corners in pixels, kept within the photo"""
    xs, ys = [x for x, _ in corners], [y for _, y in corners]
    return (
        max(0, round(min(xs))),
        max(0, round(min(ys))),
        min(width, round(max(xs))),
        min(height, round(max(ys))),
    )


def shrink(crop: Image.Image, shorter_side: int) -> tuple[Image.Image, float]:
    """The crop, shrunk to ``shorter_side`` if it is larger, and the scale used"""
    scale = min(1.0, shorter_side / min(crop.size))
    if scale < 1:
        crop = crop.resize((round(crop.width * scale), round(crop.height * scale)), Image.Resampling.LANCZOS)
    return crop, scale

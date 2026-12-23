"""Serves a page for drawing each video's board boxes, and saves them to video_config.yaml.

`roi` is the 3D board as [x, y, width, height] in video pixels. camera_chess.videos.find_boards finds
both it and the 2D board (`overlay_roi`), so this is for the videos it can't box and for correcting it. The 2D board
is only shown, never saved, unless run with --overlay, when either can be drawn. A video can instead be marked `unusable: true`, e.g. when the board can't
be seen.

Usage: python -m camera_chess.videos.roi_labeller [--port 8000] [--overlay], then open http://localhost:8000
"""

import argparse
import json
from pathlib import Path

from loguru import logger

from camera_chess.config import get_config
from camera_chess.local_server import LocalHandler, serve
from camera_chess.videos.config import config_path, load_all, save_all

PAGE_PATH = Path(__file__).with_name("roi_labeller.html")
ROI_KEYS = ("roi",)
# Drawn when the server runs with --overlay
OVERLAY_KEYS = ("overlay_roi",)


def find_video_path(dataset: str) -> Path | None:
    """Resolve a single `<source>/<id>` dataset's video file without scanning all datasets."""
    parts = Path(dataset).parts
    if len(parts) != 2 or any(p in ("", ".", "..") for p in parts):
        return None
    data_root = get_config().DATA_ROOT.resolve()
    folder = (data_root / dataset).resolve()
    if not folder.is_relative_to(data_root) or not folder.is_dir():
        return None
    for path in sorted(folder.glob("video.*")):
        if path.suffix not in (".json", ".part", ".ytdl"):
            return path
    return None


def find_videos():
    """Datasets are the folders, two deep under data, that hold a video, e.g. yunker/Br8Y3kCJRCs"""
    config = load_all()
    videos = []
    data_root = get_config().DATA_ROOT
    for path in sorted(data_root.glob("*/*/video.*")):
        # .part/.ytdl are yt-dlp downloads still in progress
        if path.suffix in (".json", ".part", ".ytdl"):
            continue
        dataset = path.parent.relative_to(data_root).as_posix()
        info_path = path.with_name("video.info.json")
        title = dataset
        if info_path.is_file():
            title = json.loads(info_path.read_text()).get("title", dataset)
        d = config.get(dataset) or {}
        start_time = None
        if not d.get("unusable") and not d.get("roi"):
            moves_path = path.with_name("overlay_moves.json")
            if moves_path.is_file():
                try:
                    games = json.loads(moves_path.read_text())
                    times = games[0].get("times") if games else None
                    if times:
                        start_time = times[min(4, len(times) - 1)]
                except (OSError, ValueError, IndexError, TypeError):
                    pass
        videos.append(
            {
                "dataset": dataset,
                "title": title,
                "path": path,
                "unusable": bool(d.get("unusable")),
                "start_time": start_time,
                **{k: d.get(k) for k in (*ROI_KEYS, "overlay_roi")},
            }
        )
    return videos


def save_labels(dataset, labels, keys=ROI_KEYS):
    config = load_all()
    d = config.setdefault(dataset, {})
    for k in keys:
        if labels.get(k) is not None:
            d[k] = [round(v) for v in labels[k]]
            if k == "roi":
                d.pop("roi_auto", None)  # drawn or confirmed by hand, no longer find_boards'
    if labels.get("unusable") is True:
        d["unusable"] = True
    elif labels.get("unusable") is False:
        d.pop("unusable", None)
    save_all(config)
    logger.info(f"Saved {dataset}: { ({k: d.get(k) for k in (*keys, 'unusable')}) }")


class Handler(LocalHandler):
    # Whether the 2D box can be drawn and saved too
    overlay = False

    def do_GET(self):
        path = self.route
        if path == "/":
            self.send_page(PAGE_PATH)
        elif path == "/api/settings":
            self.send_json({"overlay": self.overlay})
        elif path == "/api/videos":
            self.send_json([{k: v for k, v in video.items() if k != "path"} for video in find_videos()])
        elif path.startswith("/video/"):
            dataset = path[len("/video/") :]
            video_file = find_video_path(dataset)
            if video_file is None:
                self.send_error(404)
                return
            self.send_video(video_file)
        else:
            self.send_error(404)

    def do_POST(self):
        if self.route != "/api/labels":
            self.send_error(404)
            return
        body = self.read_json()
        if find_video_path(body["dataset"]) is None:
            self.send_error(404)
            return
        save_labels(body["dataset"], body, ROI_KEYS + OVERLAY_KEYS if self.overlay else ROI_KEYS)
        self.send_json({"ok": True})


def main(port, overlay=False):
    Handler.overlay = overlay
    boxes = "3D and 2D boxes" if overlay else "3D boxes"
    serve(
        Handler, port, f"Labelling {boxes} of {len(find_videos())} videos, saving to {config_path()}", host="localhost"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", "-p", type=int, default=8000)
    parser.add_argument("--overlay", action="store_true", help="also draw the 2D box, for videos find_boards can't box")
    args = parser.parse_args()
    main(args.port, args.overlay)

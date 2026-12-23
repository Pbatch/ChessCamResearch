"""Downloads blitz videos from a YouTube channel into data/<source>/<id>/video.mp4, a few from each of
the channel's playlists, for labelling with roi_labeller.

Many playlists have no camera footage of a real board (historical games drawn in 2D, online events). A playlist is
banned, and nothing more is taken from it, once every video downloaded from it is marked `unusable` in
video_config.yaml. data/<source>/sources.tsv records each video's playlists, so the bans follow the labels.

Within a playlist, titles naming a fast time control (blitz, rapid, armageddon) come first. Videos over 20 minutes
are skipped, as they are usually several games or a whole round.

Usage: python -m camera_chess.videos.harvest [--source chessflow] [--per-playlist 3] [--match REGEX]
       [--clean-only] [--max-minutes 20] [--cookies-from-browser BROWSER] [--dry-run]
"""

import argparse
import csv
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor

from loguru import logger

from camera_chess.config import get_config
from camera_chess.videos.config import load_all
from camera_chess.videos.sources import PENDING_CHANNELS, VIDEO_SOURCES

CHANNELS = {**{s.name: s.youtube_url for s in VIDEO_SOURCES.values() if s.youtube_url}, **PENDING_CHANNELS}
CHANNEL = CHANNELS["chessflow"]
DATASET = "chessflow"
FAST = re.compile(r"blitz|rapid|armageddon|bullet", re.IGNORECASE)
MAX_DURATION = 20 * 60
FIELDS = ("video_id", "url", "playlists", "title")
SEP = "; "


def sources_path(dataset=DATASET):
    return get_config().DATA_ROOT / dataset / "sources.tsv"


def load_sources(dataset=DATASET):
    """{video_id: row} from sources.tsv, with row["playlists"] as a list"""
    path = sources_path(dataset)
    if not path.is_file():
        return {}
    with path.open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    return {r["video_id"]: {**r, "playlists": [p for p in r["playlists"].split(SEP) if p]} for r in rows}


def save_sources(sources, dataset=DATASET):
    path = sources_path(dataset)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, FIELDS, delimiter="\t", lineterminator="\n")
        w.writeheader()
        for r in sources.values():
            w.writerow({**r, "playlists": SEP.join(r["playlists"])})


def banned_playlists(sources, config, dataset=DATASET):
    """Playlists every downloaded video of which is marked unusable"""
    videos = {}
    for vid, r in sources.items():
        for p in r["playlists"]:
            videos.setdefault(p, []).append(vid)
    unusable = {vid for vid in sources if (config.get(f"{dataset}/{vid}") or {}).get("unusable")}
    return sorted(p for p, vids in videos.items() if all(v in unusable for v in vids))


def clean_playlists(sources, config, dataset=DATASET):
    """Playlists with videos downloaded and none of them marked unusable"""
    playlists = {p for r in sources.values() for p in r["playlists"]}
    unusable = {vid for vid in sources if (config.get(f"{dataset}/{vid}") or {}).get("unusable")}
    return sorted(p for p in playlists if not any(p in sources[v]["playlists"] for v in unusable))


def pick(playlist_entries, sources, banned, per_playlist, max_duration=MAX_DURATION, fast_first=True):
    """[(playlist, entry)] of new videos: up to per_playlist (0: all) from each playlist not banned, counting those
    already downloaded from it, fast time controls first (unless fast_first is False), each video once. Entries
    without a duration (private, deleted or upcoming videos) are skipped."""
    taken = set(sources)
    picks = []
    for playlist, entries in playlist_entries:
        if playlist in banned:
            continue
        entries = [e for e in entries if e.get("id") and e.get("duration") and e["duration"] <= max_duration]
        if fast_first:
            entries = sorted(entries, key=lambda e: not FAST.search(e.get("title") or ""))
        have = sum(playlist in r["playlists"] for r in sources.values())
        for e in entries:
            if per_playlist and have >= per_playlist:
                break
            if e["id"] not in taken:
                picks.append((playlist, e))
                taken.add(e["id"])
                have += 1
    return picks


def list_entries(url, cookies_from_browser=None):
    cmd = ["yt-dlp", "--flat-playlist", "-J"]
    if cookies_from_browser:
        cmd += ["--cookies-from-browser", cookies_from_browser]
    out = subprocess.run([*cmd, url], capture_output=True, text=True, check=True).stdout
    return json.loads(out).get("entries") or []


def download(video_id, dataset=DATASET, cookies_from_browser=None):
    """Video only at up to 1080p, H.264 when offered, retried as YouTube sometimes answers 403"""
    out = get_config().DATA_ROOT / dataset / video_id
    for _ in range(3):
        cmd = ["yt-dlp", "-q", "--no-warnings", "-f", "bv*[height<=1080][vcodec^=avc1]/bv*[height<=1080]"]
        if cookies_from_browser:
            cmd += ["--cookies-from-browser", cookies_from_browser]
        cmd += ["--remux-video", "mp4", "-o", str(out / "video.%(ext)s"), "--", video_id]
        if subprocess.run(cmd, check=False).returncode == 0:
            return True
        for p in out.glob("video.*"):
            p.unlink()
    logger.error(f"Failed to download {video_id}")
    return False


def main(
    per_playlist,
    dry_run,
    match=None,
    clean_only=False,
    max_minutes=MAX_DURATION / 60,
    source=DATASET,
    cookies_from_browser=None,
    videos=False,
    jobs=4,
):
    channel = CHANNELS[source]
    sources = load_sources(source)
    config = load_all()
    banned = banned_playlists(sources, config, source)
    logger.info(f"[{source}] Banned, all their videos unusable: {banned}")

    playlists = (
        [] if videos else [(e["title"], e["url"]) for e in list_entries(f"{channel}/playlists", cookies_from_browser)]
    )
    if not playlists:
        playlists = [("videos", f"{channel}/videos")]
    if match:
        playlists = [(t, u) for t, u in playlists if re.search(match, t)]
    if clean_only:
        clean = set(clean_playlists(sources, config, source))
        playlists = [(t, u) for t, u in playlists if t in clean]
    logger.info(f"[{source}] Taking from: {[t for t, _ in playlists]}")
    with ThreadPoolExecutor(8) as ex:
        playlist_entries = list(
            zip(
                [t for t, _ in playlists],
                ex.map(lambda u: list_entries(u, cookies_from_browser), [u for _, u in playlists]),
            )
        )

    # record playlists of videos already downloaded that turn up in more playlists
    for playlist, entries in playlist_entries:
        for e in entries:
            if e.get("id") in sources and playlist not in sources[e["id"]]["playlists"]:
                sources[e["id"]]["playlists"].append(playlist)

    picks = pick(playlist_entries, sources, banned, per_playlist, max_minutes * 60, fast_first=not videos)
    for playlist, e in picks:
        logger.info(f"{playlist}: {e['id']} {e.get('title')}")
    if dry_run:
        logger.info(f"{len(picks)} to download (dry run)")
        return

    with ThreadPoolExecutor(jobs) as ex:
        ok = list(ex.map(lambda vid: download(vid, source, cookies_from_browser), [e["id"] for _, e in picks]))
    for (playlist, e), done in zip(picks, ok):
        if done:
            sources[e["id"]] = {
                "video_id": e["id"],
                "url": f"https://www.youtube.com/watch?v={e['id']}",
                "playlists": [p for p, es in playlist_entries if any(x.get("id") == e["id"] for x in es)],
                "title": e.get("title") or "",
            }
    save_sources(sources, source)
    logger.info(f"[{source}] Downloaded {sum(ok)}/{len(picks)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=sorted(CHANNELS), default=DATASET, help="channel to harvest from")
    parser.add_argument("--per-playlist", type=int, default=3, help="videos to have from each playlist, 0 for all")
    parser.add_argument("--match", help="only playlists whose title matches this regex, e.g. '^FIDE '")
    parser.add_argument("--clean-only", action="store_true", help="only playlists with no video marked unusable")
    parser.add_argument("--max-minutes", type=float, default=MAX_DURATION / 60, help="skip longer videos")
    parser.add_argument("--cookies-from-browser", help="browser to pass to yt-dlp --cookies-from-browser, e.g. chrome")
    parser.add_argument(
        "--videos", action="store_true", help="take from the channel's /videos tab instead of playlists"
    )
    parser.add_argument("--jobs", type=int, default=4, help="videos downloaded at once, fewer to go easy on YouTube")
    parser.add_argument("--dry-run", action="store_true", help="list the bans and picks, download nothing")
    args = parser.parse_args()
    main(
        args.per_playlist,
        args.dry_run,
        args.match,
        args.clean_only,
        args.max_minutes,
        args.source,
        args.cookies_from_browser,
        args.videos,
        args.jobs,
    )

"""Render standardized evaluation tables for hf/chesscam-mobilenetv4/README.md from benchmark JSONs.

Reads:
  - benchmarks/models.json
  - benchmarks/image/<model_id>.json
  - benchmarks/video/<model_id>.json

And renders Markdown tables for:
  1. Image-Level Evaluation (summary + per-dataset test-split matrix, with '-' for leaked splits)
  2. Video-Level Evaluation — Record Mode (overall + per-channel breakdown)
  3. Video-Level Evaluation — Play Mode (overall + per-channel breakdown)

Usage:
    # Preview rendered markdown on stdout
    uv run python -m scripts.render_hf_card --dry-run

    # Update hf/chesscam-mobilenetv4/README.md between BEGIN/END markers
    uv run python -m scripts.render_hf_card --write
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from camera_chess.config import REPO_ROOT
from camera_chess.videos.sources import VIDEO_SOURCES

BENCHMARKS_DIR = REPO_ROOT / "benchmarks"
MODELS_REGISTRY = BENCHMARKS_DIR / "models.json"
IMAGE_DIR = BENCHMARKS_DIR / "image"
VIDEO_DIR = BENCHMARKS_DIR / "video"
DEFAULT_CARD = REPO_ROOT / "hf" / "chesscam-mobilenetv4" / "README.md"

BEGIN_MARKER = "<!-- BEGIN:EVAL_TABLES -->"
END_MARKER = "<!-- END:EVAL_TABLES -->"

CHANNEL_LABELS: list[tuple[str, str]] = [(s.name, s.short_label) for s in VIDEO_SOURCES.values()]

DATASET_LABELS: list[tuple[str, str]] = [
    ("chessq_test", "ChessQ Test (crop)"),
    ("chessq_test_whole", "ChessQ Test (whole)"),
    ("chessred", "ChessReD"),
    ("chesscog", "ChessCog"),
    ("chesscam", "ChessCam"),
    ("slcc", "SLCC"),
    ("cvchess", "CVChess"),
    ("synthetic", "Synthetic"),
    ("digitizer", "Digitizer"),
    ("fenit", "Fenit"),
    ("samryan", "Samryan"),
    *CHANNEL_LABELS,
]


def _fmt_board_sq(entry: dict[str, Any] | None) -> str:
    if not entry or entry.get("leaked") or "board_accuracy" not in entry:
        return "-"
    b = 100.0 * entry["board_accuracy"]
    s = 100.0 * entry["per_square_accuracy"]
    return f"{b:.1f}% / {s:.2f}%"


def _fmt_group_macro(summary: dict[str, Any] | None) -> str:
    if not summary or not summary.get("n_datasets"):
        return "-"
    b = 100.0 * summary["macro_board_accuracy"]
    s = 100.0 * summary["macro_per_square_accuracy"]
    suffix = "" if summary.get("complete") else f" ({summary['n_datasets']}/{summary['expected_datasets']})"
    return f"{b:.1f}% / {s:.2f}%{suffix}"


def _md_table(headers: list[str], alignments: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(alignments) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def render_image_section(
    model_order: list[str],
    registry: dict[str, dict[str, Any]],
    image_data: dict[str, dict[str, Any]],
) -> str:
    present = [mid for mid in model_order if mid in image_data]
    if not present:
        return (
            "### Image-Level Evaluation\n\n_No image benchmark results yet. Run `scripts/eval_image_benchmark.py`._\n"
        )

    summary_rows = []
    for mid in present:
        d = image_data[mid]
        label = d.get("label") or registry.get(mid, {}).get("label", mid)
        res = d.get("resolution") or registry.get(mid, {}).get("resolution", "?")
        ds = d.get("datasets", {})
        summ = d.get("summary", {})
        summary_rows.append(
            [
                label,
                f"{res} × {res}",
                _fmt_board_sq(ds.get("chessq_test")),
                _fmt_board_sq(ds.get("chessq_test_whole")),
                _fmt_group_macro(summ.get("static")),
                _fmt_group_macro(summ.get("video_frames")),
            ]
        )

    summary_table = _md_table(
        [
            "Model",
            "Input",
            "ChessQ Test (cropped)",
            "ChessQ Test (whole)",
            "Static Test Splits (macro)",
            "Video-Frame Test Splits (macro)",
        ],
        [":---", "---:", "---:", "---:", "---:", "---:"],
        summary_rows,
    )

    detail_headers = ["Dataset (test split)"] + [
        image_data[mid].get("label") or registry.get(mid, {}).get("label", mid) for mid in present
    ]
    detail_align = [":---"] + ["---:"] * len(present)
    detail_rows = []
    for ds_key, ds_label in DATASET_LABELS:
        row = [ds_label]
        for mid in present:
            row.append(_fmt_board_sq(image_data[mid].get("datasets", {}).get(ds_key)))
        detail_rows.append(row)
    detail_table = _md_table(detail_headers, detail_align, detail_rows)

    return (
        "### Image-Level Evaluation\n\n"
        "Format: **Exact Board % / Per-Square %** on each held-out test split (`-` indicates the model trained on that split or was not evaluated on it).\n\n"
        f"{summary_table}\n\n"
        "<details>\n<summary>Per-dataset test split breakdown (all 16 test splits)</summary>\n\n"
        f"{detail_table}\n\n"
        "</details>\n"
    )


def render_video_record_section(
    model_order: list[str],
    registry: dict[str, dict[str, Any]],
    video_data: dict[str, dict[str, Any]],
) -> str:
    present = [mid for mid in model_order if mid in video_data and "record" in video_data[mid]]
    if not present:
        return "### Video-Level Evaluation — Record Mode\n\n_No video benchmark results yet. Run `scripts/tracking_benchmark/run.py`._\n"

    summary_rows = []
    for mid in present:
        d = video_data[mid]
        label = d.get("label") or registry.get(mid, {}).get("label", mid)
        ov = d["record"]["overall"]
        mis = d["record"]["misread"]
        by_speed = d["record"].get("by_speed", {})
        st = d.get("setting", {})
        setting_str = f"T={st.get('temperature')}, w={st.get('evidenceWeight')}" if st else "recorder default"

        def _fmt_speed(sp_key: str, by_speed: dict[str, Any] = by_speed) -> str:
            sp = by_speed.get(sp_key, {}).get("overall")
            if not sp:
                return "-"
            return f"{sp['perfect_games']}/{sp['games']} ({sp['corrections_per_game']:.2f} corr/g)"

        summary_rows.append(
            [
                label,
                f"{ov['perfect_games']}/{ov['games']} ({100 * ov['perfect_rate']:.1f}%)",
                f"{100 * ov['correct_prefix_rate']:.1f}%",
                f"{ov['corrections']} ({ov['corrections_per_game']:.2f}/game)",
                _fmt_speed("2x"),
                _fmt_speed("4x"),
                f"{mis['per_frame']:.2f}",
                setting_str,
            ]
        )

    summary_table = _md_table(
        [
            "Model",
            "1× Perfect Games",
            "1× Correct Prefix",
            "1× Corrections",
            "2× Speed",
            "4× Speed",
            "Misread Sq/Frame",
            "Val-Tuned Setting",
        ],
        [":---", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
        summary_rows,
    )

    ch_headers = ["Channel"] + [
        video_data[mid].get("label") or registry.get(mid, {}).get("label", mid) for mid in present
    ]
    ch_align = [":---"] + ["---:"] * len(present)
    ch_rows = []
    for ch_key, ch_label in CHANNEL_LABELS:
        row = [ch_label]
        for mid in present:
            ch = video_data[mid]["record"].get("per_channel", {}).get(ch_key)
            if not ch:
                row.append("-")
            else:
                row.append(f"{ch['perfect_games']}/{ch['games']} ({ch['corrections_per_game']:.2f} corr/g)")
        ch_rows.append(row)
    ch_table = _md_table(ch_headers, ch_align, ch_rows)

    return (
        "### Video-Level Evaluation — Record / Upload Mode\n\n"
        "Replayed with `@chesscam/recorder` `BeamTracker` (app defaults: `T=3.0, w=2.5`) on the 78 held-out test games across all 6 channels at 1× (4 fps), 2× (2 fps), and 4× (1 fps) playback speeds.\n\n"
        f"{summary_table}\n\n"
        "<details>\n<summary>Per-channel Record mode breakdown</summary>\n\n"
        f"{ch_table}\n\n"
        "</details>\n"
    )


def render_video_play_section(
    model_order: list[str],
    registry: dict[str, dict[str, Any]],
    video_data: dict[str, dict[str, Any]],
) -> str:
    present = [mid for mid in model_order if mid in video_data and "play" in video_data[mid]]
    if not present:
        return "### Video-Level Evaluation — Play Mode\n\n_No Play mode results yet. Run `scripts/tracking_benchmark/run.py`._\n"

    summary_rows = []
    for mid in present:
        d = video_data[mid]
        label = d.get("label") or registry.get(mid, {}).get("label", mid)
        ov = d["play"]["overall"]
        delay = f"{ov['median_delay_s']:.2f} s" if ov.get("median_delay_s") is not None else "-"
        summary_rows.append(
            [
                label,
                f"{ov['perfect_sides']}/{ov['game_sides']} ({100 * ov['perfect_rate']:.1f}%)",
                f"{ov['wrong_moves']} ({ov['wrong_per_1k_moves']:.1f}/1k)",
                f"{ov['unsent_moves']} ({100 * ov['unsent_rate']:.1f}%)",
                delay,
            ]
        )

    summary_table = _md_table(
        ["Model", "Perfect Game-Sides", "Wrong Moves Sent", "Unsent User Moves", "Median Delay"],
        [":---", "---:", "---:", "---:", "---:"],
        summary_rows,
    )

    ch_headers = ["Channel"] + [
        video_data[mid].get("label") or registry.get(mid, {}).get("label", mid) for mid in present
    ]
    ch_align = [":---"] + ["---:"] * len(present)
    ch_rows = []
    for ch_key, ch_label in CHANNEL_LABELS:
        row = [ch_label]
        for mid in present:
            ch = video_data[mid]["play"].get("per_channel", {}).get(ch_key)
            if not ch:
                row.append("-")
            else:
                row.append(f"{ch['perfect_sides']}/{ch['game_sides']} ({ch['wrong_moves']}w / {ch['unsent_moves']}u)")
        ch_rows.append(row)
    ch_table = _md_table(ch_headers, ch_align, ch_rows)

    return (
        "### Video-Level Evaluation — Play Mode\n\n"
        "Replayed from both White and Black sides per test game (156 game-sides across 6 channels) with `@chesscam/recorder` `PlayTracker` (app defaults: `T=3.0, w=0.4`).\n\n"
        f"{summary_table}\n\n"
        "<details>\n<summary>Per-channel Play mode breakdown (perfect sides, wrong / unsent moves)</summary>\n\n"
        f"{ch_table}\n\n"
        "</details>\n"
    )


def render_all(
    registry_path: Path = MODELS_REGISTRY,
    image_dir: Path = IMAGE_DIR,
    video_dir: Path = VIDEO_DIR,
) -> str:
    registry = json.loads(registry_path.read_text()).get("models", {}) if registry_path.is_file() else {}
    image_data = (
        {p.stem: json.loads(p.read_text()) for p in sorted(image_dir.glob("*.json"))} if image_dir.is_dir() else {}
    )
    video_data = (
        {p.stem: json.loads(p.read_text()) for p in sorted(video_dir.glob("*.json"))} if video_dir.is_dir() else {}
    )

    # Preserve registry order first, then any extra ad-hoc models alphabetically
    model_order = [
        *registry.keys(),
        *sorted((set(image_data) | set(video_data)) - set(registry)),
    ]

    sections = [
        render_image_section(model_order, registry, image_data),
        render_video_record_section(model_order, registry, video_data),
        render_video_play_section(model_order, registry, video_data),
    ]
    return "\n".join(sections).strip() + "\n"


def update_card(card_path: Path, rendered: str) -> None:
    text = card_path.read_text()
    if BEGIN_MARKER not in text or END_MARKER not in text:
        raise SystemExit(f"{card_path} must contain {BEGIN_MARKER} and {END_MARKER} markers to update in-place.")
    before, rest = text.split(BEGIN_MARKER, 1)
    _, after = rest.split(END_MARKER, 1)
    updated = f"{before}{BEGIN_MARKER}\n{rendered}{END_MARKER}{after}"
    card_path.write_text(updated)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--card", type=Path, default=DEFAULT_CARD)
    p.add_argument("--registry", type=Path, default=MODELS_REGISTRY)
    p.add_argument("--image-dir", type=Path, default=IMAGE_DIR)
    p.add_argument("--video-dir", type=Path, default=VIDEO_DIR)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="Print rendered markdown to stdout")
    mode.add_argument("--write", action="store_true", help="Write rendered tables between markers in --card")
    args = p.parse_args()

    rendered = render_all(args.registry, args.image_dir, args.video_dir)
    if args.dry_run:
        print(rendered)
    else:
        update_card(args.card, rendered)
        print(f"Updated {args.card}")


if __name__ == "__main__":
    main()

"""Unit tests for the unified image benchmark, multi-channel video benchmark, and HF card renderer."""

import json

from camera_chess.chessqueries.data import DatasetName
from scripts.eval_image_benchmark import compute_group_summary
from scripts.render_hf_card import BEGIN_MARKER, END_MARKER, render_all, update_card
from scripts.tracking_benchmark.run import discover_games, summarise_play, summarise_record


def test_compute_group_summary_skips_leaked():
    ds_out = {
        "chessred": {"n_boards": 100, "board_accuracy": 0.9, "per_square_accuracy": 0.99, "mean_wrong_squares": 0.2},
        "chesscog": {"leaked": True},
    }
    summary = compute_group_summary(ds_out, (DatasetName.CHESSRED, DatasetName.CHESSCOG))
    assert summary["n_datasets"] == 1
    assert summary["expected_datasets"] == 2
    assert summary["complete"] is False
    assert summary["macro_board_accuracy"] == 0.9


def test_discover_games_filters_excluded_and_unusable(tmp_path):
    # Create fake channel with 3 games: 1 good, 1 excluded, 1 unusable
    hf_games = tmp_path / "hf_yunker" / "games"
    hf_games.mkdir(parents=True)
    rows = [
        {"id": "good1_game_1", "video_id": "good1"},
        {"id": "bad1_game_1", "video_id": "bad1"},
        {"id": "unusable1_game_1", "video_id": "unusable1"},
    ]
    (hf_games / "test.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    for vid in ("good1", "bad1", "unusable1"):
        d = tmp_path / "yunker" / vid
        d.mkdir(parents=True)
        (d / "overlay_moves.json").write_text("[]")

    cfg = {"channels": ["yunker"], "exclude": ["yunker/bad1"]}
    vcfg = {"yunker/unusable1": {"unusable": True}}
    found = discover_games(cfg, "test", data_root=tmp_path, video_cfg=vcfg)
    assert [g.dataset_key for g in found] == ["yunker/good1"]


def test_summarise_record_and_play():
    rec = summarise_record(
        [
            {"plies": 40, "correctPrefix": 40, "editDistance": 0},
            {"plies": 60, "correctPrefix": 50, "editDistance": 2},
        ],
        cap=10,
    )
    assert rec["perfect_games"] == 1
    assert rec["corrections"] == 2
    assert rec["correct_prefix_rate"] == 0.9

    play = summarise_play(
        [
            {
                "userPlies": 20,
                "rightMoves": 20,
                "wrongMoves": 0,
                "unsentMoves": 0,
                "perfect": True,
                "delays": [1.0, 2.0],
            },
            {"userPlies": 20, "rightMoves": 18, "wrongMoves": 1, "unsentMoves": 2, "perfect": False, "delays": [3.0]},
        ]
    )
    assert play["perfect_sides"] == 1
    assert play["wrong_moves"] == 1
    assert play["unsent_moves"] == 2
    assert play["median_delay_s"] == 2.0


def test_render_hf_card_leaked_and_markers(tmp_path):
    reg = tmp_path / "models.json"
    reg.write_text(
        json.dumps(
            {
                "models": {
                    "m1": {"label": "Model v3", "resolution": 320},
                }
            }
        )
    )
    img_dir = tmp_path / "image"
    img_dir.mkdir()
    (img_dir / "m1.json").write_text(
        json.dumps(
            {
                "model_id": "m1",
                "label": "Model v3",
                "resolution": 320,
                "datasets": {
                    "chessq_test": {
                        "n_boards": 50,
                        "board_accuracy": 0.34,
                        "per_square_accuracy": 0.9431,
                        "mean_wrong_squares": 3.64,
                    },
                    "chessred": {"leaked": True},
                },
                "summary": {"static": {"n_datasets": 0, "expected_datasets": 9, "complete": False}, "video_frames": {}},
            }
        )
    )
    vid_dir = tmp_path / "video"
    vid_dir.mkdir()
    (vid_dir / "m1.json").write_text(
        json.dumps(
            {
                "model_id": "m1",
                "label": "Model v3",
                "setting": {"temperature": 2.5, "evidenceWeight": 1.75},
                "record": {
                    "overall": {
                        "games": 78,
                        "perfect_games": 70,
                        "perfect_rate": 70 / 78,
                        "correct_prefix_rate": 0.95,
                        "corrections": 40,
                        "corrections_per_game": 40 / 78,
                    },
                    "per_channel": {"yunker": {"games": 42, "perfect_games": 39, "corrections_per_game": 0.5}},
                    "misread": {"per_frame": 0.55},
                },
                "play": {
                    "overall": {
                        "game_sides": 156,
                        "perfect_sides": 120,
                        "perfect_rate": 120 / 156,
                        "wrong_moves": 3,
                        "wrong_per_1k_moves": 0.8,
                        "unsent_moves": 25,
                        "unsent_rate": 0.01,
                        "median_delay_s": 1.85,
                    },
                    "per_channel": {
                        "yunker": {"game_sides": 84, "perfect_sides": 70, "wrong_moves": 1, "unsent_moves": 10}
                    },
                },
            }
        )
    )

    rendered = render_all(reg, img_dir, vid_dir)
    assert "34.0% / 94.31%" in rendered
    assert "| ChessReD | - |" in rendered
    assert "Video-Level Evaluation — Record / Upload Mode" in rendered
    assert "Video-Level Evaluation — Play Mode" in rendered
    assert "1.85 s" in rendered

    card = tmp_path / "README.md"
    card.write_text(f"# Card\n{BEGIN_MARKER}\nold\n{END_MARKER}\nFooter\n")
    update_card(card, rendered)
    updated = card.read_text()
    assert "old" not in updated
    assert "Model v3" in updated
    assert updated.endswith("Footer\n")

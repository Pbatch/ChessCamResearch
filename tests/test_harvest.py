"""Which ChessFlow playlists are banned, and what is picked from the rest."""

from camera_chess.videos import harvest


def _src(vid, *playlists):
    return {"video_id": vid, "url": "", "playlists": list(playlists), "title": ""}


def test_bans_a_playlist_only_when_all_its_videos_are_unusable():
    sources = {v["video_id"]: v for v in [_src("a", "2D"), _src("b", "2D", "Blitz"), _src("c", "Blitz")]}
    config = {"chessflow/a": {"unusable": True}, "chessflow/b": {"unusable": True}}
    assert harvest.banned_playlists(sources, config) == ["2D"]


def test_picks_fast_games_first_skips_banned_and_counts_downloaded():
    def e(vid, title="", duration=500):
        return {"id": vid, "title": title, "duration": duration}

    entries = [
        ("2D", [e("x1"), e("x2")]),
        ("Mixed", [e("m1", "Classical"), e("m2", "Blitz game"), e("long", "Blitz", 3600), e("m3")]),
        ("Have one", [e("h0"), e("h1"), e("m2")]),
    ]
    sources = {"h0": _src("h0", "Have one")}
    picks = harvest.pick(entries, sources, banned=["2D"], per_playlist=2)
    assert [(p, x["id"]) for p, x in picks] == [("Mixed", "m2"), ("Mixed", "m1"), ("Have one", "h1")]


def test_all_per_playlist_with_a_shorter_limit_and_clean_playlists():
    entries = [("FIDE", [{"id": i, "title": "", "duration": d} for i, d in [("a", 600), ("b", 1000), ("c", None)]])]
    picks = harvest.pick(entries, {}, banned=[], per_playlist=0, max_duration=900)
    assert [x["id"] for _, x in picks] == ["a"]

    sources = {v["video_id"]: v for v in [_src("a", "Clean", "Mixed"), _src("b", "Mixed")]}
    assert harvest.clean_playlists(sources, {"chessflow/b": {"unusable": True}}) == ["Clean"]


def test_banned_and_clean_respect_dataset_prefix():
    sources = {v["video_id"]: v for v in [_src("a", "Blitz"), _src("b", "Recaps")]}
    config = {"charlotte_chess/b": {"unusable": True}}
    assert harvest.banned_playlists(sources, config, dataset="charlotte_chess") == ["Recaps"]
    assert harvest.clean_playlists(sources, config, dataset="charlotte_chess") == ["Blitz"]

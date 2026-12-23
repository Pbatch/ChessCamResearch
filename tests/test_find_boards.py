from camera_chess.videos import roi_labeller
from camera_chess.videos.find_boards import summarise, wanted

HAND = {"roi": [1, 2, 3, 4]}
AUTO = {**HAND, "roi_auto": True}


def test_wanted_never_replaces_a_hand_drawn_board():
    assert wanted({}) == ["overlay_roi", "roi"]
    assert wanted(HAND) == wanted(HAND, overwrite=True) == ["overlay_roi"]
    assert wanted(AUTO) == ["overlay_roi"]
    assert wanted(AUTO, overwrite=True) == ["overlay_roi", "roi"]
    assert wanted({**HAND, "overlay_roi": [1, 1, 1, 1]}) == []


def test_check_compares_only_with_hand_drawn_boards():
    assert wanted(HAND, check=True) == ["roi"]
    assert wanted({**AUTO, "overlay_roi": [1, 1, 1, 1]}, check=True) == ["overlay_roi"]


def test_summarise_takes_the_median_and_rejects_rare_or_moving_boxes():
    still = [[100, 100, 200, 200]] * 4
    assert summarise(still, [0.9] * 4, 12).box == [100, 100, 200, 200]
    assert summarise(still[:2], [0.9] * 2, 12).box is None
    assert summarise([*still, *[[300, 100, 200, 200]] * 2], [0.9] * 6, 12).box is None


def test_saving_in_the_labeller_makes_an_automatic_box_hand_drawn(monkeypatch):
    config = {"d": dict(AUTO)}
    monkeypatch.setattr(roi_labeller, "load_all", lambda: config)
    monkeypatch.setattr(roi_labeller, "save_all", lambda c: None)
    roi_labeller.save_labels("d", {"unusable": False})
    assert config["d"]["roi_auto"]
    roi_labeller.save_labels("d", {"roi": [5, 6, 7, 8]})
    assert config["d"] == {"roi": [5, 6, 7, 8]}

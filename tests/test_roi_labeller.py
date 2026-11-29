"""The labeller saves the 2D box only when run with --overlay."""

from camera_chess.videos import roi_labeller


def test_saves_the_2d_box_only_when_allowed(monkeypatch):
    config = {}
    monkeypatch.setattr(roi_labeller, "load_all", lambda: config)
    monkeypatch.setattr(roi_labeller, "save_all", lambda c: None)
    labels = {"dataset": "d", "roi": [1, 2, 3, 4], "overlay_roi": [5.4, 6, 7, 8]}

    roi_labeller.save_labels("d", labels)
    assert config == {"d": {"roi": [1, 2, 3, 4]}}

    roi_labeller.save_labels("d", labels, roi_labeller.ROI_KEYS + roi_labeller.OVERLAY_KEYS)
    assert config == {"d": {"roi": [1, 2, 3, 4], "overlay_roi": [5, 6, 7, 8]}}

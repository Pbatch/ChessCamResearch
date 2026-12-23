"""Downloads and crops shared by the datasets built from other projects' photos."""

from unittest.mock import Mock

import pytest
from PIL import Image

from camera_chess.chessqueries.data.photo_sources import fetch, shrink


def _session(content: bytes) -> Mock:
    return Mock(get=Mock(return_value=Mock(content=content)))


def test_fetch_downloads_once(tmp_path):
    session = _session(b"photo")
    dest = tmp_path / "a" / "b.jpg"
    assert fetch(session, "https://x/b.jpg", dest).read_bytes() == b"photo"
    fetch(session, "https://x/b.jpg", dest)
    session.get.assert_called_once()
    assert [p.name for p in dest.parent.iterdir()] == ["b.jpg"]


def test_fetch_replaces_a_corrupt_file_and_refuses_a_corrupt_download(tmp_path):
    dest = tmp_path / "b.jpg"
    dest.write_bytes(b"corrupt")
    assert fetch(_session(b"good"), "u", dest, is_valid=lambda d: d == b"good").read_bytes() == b"good"
    with pytest.raises(RuntimeError, match="checksum"):
        fetch(_session(b"bad"), "u", dest, is_valid=lambda d: d == b"other")
    assert dest.read_bytes() == b"good"


def test_shrink_only_shrinks():
    small, scale = shrink(Image.new("RGB", (50, 80)), 100)
    assert (small.size, scale) == ((50, 80), 1.0)
    large, scale = shrink(Image.new("RGB", (200, 400)), 100)
    assert (large.size, scale) == ((100, 200), 0.5)

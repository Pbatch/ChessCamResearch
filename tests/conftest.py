import json

import pytest
from loguru import logger


@pytest.fixture
def video_splits(tmp_path_factory, monkeypatch):
    """Makes the frozen video splits the ones it is called with, as {source: {video id: split}}"""
    from camera_chess.videos import splits

    path = tmp_path_factory.mktemp("splits") / "video_splits.json"
    monkeypatch.setattr(splits.load_splits, "__defaults__", (path,))
    return lambda frozen: path.write_text(json.dumps(frozen))


@pytest.fixture
def log_messages():
    """What loguru logs during the test, each as '<LEVEL> <message>'"""
    messages: list[str] = []
    handler = logger.add(messages.append, format="{level} {message}")
    yield messages
    logger.remove(handler)

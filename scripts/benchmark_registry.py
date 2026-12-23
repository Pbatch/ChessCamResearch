"""The registry of benchmarked models, benchmarks/models.json."""

import json
from pathlib import Path
from typing import Any

from camera_chess.config import REPO_ROOT

BENCHMARKS_DIR = REPO_ROOT / "benchmarks"
MODELS_REGISTRY = BENCHMARKS_DIR / "models.json"


def load_registry(path: Path = MODELS_REGISTRY) -> dict[str, dict[str, Any]]:
    """Model id -> its entry, or nothing when there is no registry"""
    return json.loads(path.read_text()).get("models", {}) if path.is_file() else {}

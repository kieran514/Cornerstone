"""Load optional local anchor coordinates from an untracked JSON file outside the git repo.
Set CORNERSTONE_ANCHORS=/path/to/anchors.json or place local_anchors.json in your local data directory."""
import json
import os
from pathlib import Path


def load_anchors(default_dir=None):
    p = os.environ.get("CORNERSTONE_ANCHORS")
    cand = Path(p) if p else ((Path(default_dir) / "local_anchors.json") if default_dir else Path(__file__).resolve().parent.parent.parent / "dashcam/local_anchors.json")
    if cand.exists():
        raw = json.loads(cand.read_text())
        return {k: tuple(v) for k, v in raw.items()}
    return {}

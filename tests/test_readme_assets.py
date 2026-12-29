"""Tests for auto-updating live README SVG stats card & animated coverage GIF."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from render_live_readme_assets import render_growth_gif, render_stats_svg


def test_render_stats_svg_and_gif_offline(tmp_path: Path):
    manifest = {
        "cells": ["4870a4abd", "4870a4ab9", "4870a4d55"],
        "files": {
            "4870a4abd": ["4870a4abd.mly_r42.cbin"],
            "4870a4ab9": ["4870a4ab9.mly_r42.cbin"],
            "4870a4d55": ["4870a4d55.d02.cbin"],
        },
        "total_points": 42_500,
        "total_mb": 1.2,
    }
    contrib = {"pioneers": [{"handle": "@kieran514", "cells": 3, "km": 0.48}]}

    svg = render_stats_svg(manifest, contrib)
    assert "<svg" in svg and "0 PHOTOS STORED" in svg
    assert "@kieran514" in svg and "Birmingham" in svg

    gif_path = tmp_path / "map_growth_live.gif"
    render_growth_gif(manifest, gif_path, allow_net=False)
    assert gif_path.exists() and gif_path.stat().st_size > 1_000
    with Image.open(gif_path) as im:
        assert im.is_animated and im.n_frames >= 3

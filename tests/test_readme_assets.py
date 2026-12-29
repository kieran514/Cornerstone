"""Tests for auto-updating live README SVG stats card & animated coverage GIF."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from render_live_readme_assets import render_growth_gif, render_stats_svg
from render_mapped_so_far import MAX_BYTES, group_areas, render
from vps import s2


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


def _cells(lat: float, lon: float, n: int) -> list[str]:
    return sorted({s2.token(s2.cell(lat + 0.002 * i, lon, 16)) for i in range(n)})


def test_mapped_so_far_shows_new_squares_and_new_cities(tmp_path: Path):
    before = _cells(52.48, -1.89, 5)
    last = []
    for i, cells in enumerate((before, before + _cells(52.46, -1.95, 5), before + _cells(53.48, -2.24, 5))):
        out = tmp_path / f"{i}.gif"
        render({"cells": cells}, out, net=False)
        assert out.stat().st_size <= MAX_BYTES
        with Image.open(out) as im:
            im.seek(im.n_frames - 1)
            last.append(np.asarray(im.convert("RGB")).astype(int))
    main, small = np.s_[80:500, :580], np.s_[128:360, 604:934]
    assert np.abs(last[1] - last[0])[main].sum() > 0 and np.abs(last[1] - last[0])[small].sum() == 0
    assert np.abs(last[2] - last[0])[main].sum() == 0 and np.abs(last[2] - last[0])[small].sum() > 0


def test_places_without_a_known_city_stay_together():
    paris = [np.array(s2.corners(s2.number(t))) for t in _cells(48.80, 2.35, 60)]
    york = [np.array(s2.corners(s2.number(t))) for t in _cells(53.96, -1.08, 3)]
    areas = group_areas(paris + york)
    assert [len(q) for _, q in areas] == [len(paris), len(york)] and areas[1][0] == "York"

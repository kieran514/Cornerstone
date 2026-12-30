"""Tests for verified Map Pioneers leaderboard builder (`tools/build_contributors.py`)."""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from build_contributors import build_contributors


def _fake_cbin(path: Path, n_views: int = 12, n_pts: int = 480) -> None:
    hdr = struct.pack(
        "<4s5I6dfI",
        b"CS2B", 1, n_views, n_pts, 128, 32,
        52.5, -1.85, 100.0, 0.0, 0.0, 0.0, 0.004, 384,
    ).ljust(96, b"\x00")
    path.write_bytes(hdr)


def test_build_contributors_counts_merged_cells_only(tmp_path: Path):
    cdn = tmp_path / "cdn"
    cdn.mkdir()
    comm = tmp_path / "community_tiles"
    (comm / "alice").mkdir(parents=True)
    (comm / "kieran514").mkdir(parents=True)

    _fake_cbin(cdn / "4870a1111.d02.cbin", 10, 500)
    _fake_cbin(cdn / "4870a1111.walk_fwd.cbin", 8, 400)  # same cell for @kieran514 -> 1 unique cell
    _fake_cbin(cdn / "4870a2222.alice_highst.cbin", 15, 700)
    _fake_cbin(comm / "alice" / "4870a2222.alice_highst.cbin", 15, 700)
    _fake_cbin(cdn / "4870a3333.mly_r42.cbin", 20, 900)
    _fake_cbin(comm / "kieran514" / "4870a3333.mly_r42.cbin", 20, 900)

    idx = {
        "kind": "cornerstone-mobile-s2-v1",
        "cells": ["4870a1111", "4870a2222", "4870a3333"],
        "files": {
            "4870a1111": ["4870a1111.d02.cbin", "4870a1111.walk_fwd.cbin"],
            "4870a2222": ["4870a2222.alice_highst.cbin"],
            "4870a3333": ["4870a3333.mly_r42.cbin"],
        },
    }
    idx_path = cdn / "index.json"
    idx_path.write_text(json.dumps(idx))

    res = build_contributors(idx_path, tiles_dir=cdn, community_dir=comm)
    assert res["kind"] == "cornerstone-pioneers-v1"
    assert res["total_cells"] == 3
    by_h = {p["handle"]: p for p in res["pioneers"]}
    assert by_h["@kieran514"]["cells"] == 2  # core cell + Mapillary tile processed & submitted by kieran514
    assert by_h["@kieran514"]["tiles"] == 3
    assert by_h["@kieran514"]["views"] == 38
    assert by_h["@alice"]["cells"] == 1
    assert by_h["@alice"]["views"] == 15


def test_counts_come_from_the_index_when_the_tiles_are_not_here(tmp_path: Path):
    stats = lambda v, by: {"views": v, "points": v * 100, "bytes": 1, "by": by}
    idx = tmp_path / "index.json"
    idx.write_text(json.dumps({
        "cells": ["4870a1111", "4870a2222"],
        "files": {"4870a1111": ["4870a1111.d02.cbin"], "4870a2222": ["4870a2222.alice_x.cbin", "4870a2222.d02.cbin"]},
        "tile_stats": {"4870a1111.d02.cbin": stats(7, "@kieran514"), "4870a2222.alice_x.cbin": stats(3, "@Alice"), "4870a2222.d02.cbin": stats(5, "@kieran514")},
    }))
    by_h = {p["handle"]: p for p in build_contributors(idx, tiles_dir=tmp_path)["pioneers"]}
    assert (by_h["@kieran514"]["views"], by_h["@kieran514"]["points"], by_h["@kieran514"]["cells"]) == (12, 1200, 2)
    assert (by_h["@Alice"]["views"], by_h["@Alice"]["points"]) == (3, 300)

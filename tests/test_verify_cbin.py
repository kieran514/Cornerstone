"""Adversarial / malicious-submission tests for tools/verify_cbin.py and tools/merge_cdn_index.py."""
from __future__ import annotations

import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from vps import s2
from tools.verify_cbin import HEADER_FMT, HEADER_SIZE, MAGIC, verify_directory
from tools.merge_cdn_index import merge_into_staging


def _make_valid_bundle(
    tmp_path: Path,
    n_views: int = 3,
    pts_per_view: int = 10,
    lat: float = 52.48,
    lon: float = -1.89,
    M: int = 32,
    desc_dim: int = 128,
    look_dim: int = 384,
    pad: bytes = b"\x00" * 16,
    filename: str | None = None,
    subdir: str | None = None,
) -> tuple[Path, Path]:
    d = tmp_path / "tiles"
    d.mkdir(parents=True, exist_ok=True)
    target_dir = d / subdir if subdir else d
    target_dir.mkdir(parents=True, exist_ok=True)

    cb = struct.pack("<3I", 32, 256, 4) + np.zeros((32, 256, 4), dtype="<f4").tobytes()
    (d / "codebook.bin").write_bytes(cb)

    tok = s2.token(s2.cell(lat, lon, 16))
    fname = filename or f"{tok}.test.cbin"
    n_pts = n_views * pts_per_view
    hdr = struct.pack(
        HEADER_FMT, MAGIC, 1, n_views, n_pts, desc_dim, M,
        lat, lon, 120.0, 0.0, 0.0, 0.0, 0.004, look_dim,
    ) + pad
    assert len(hdr) == HEADER_SIZE
    c2w = np.broadcast_to(np.eye(4, dtype="<f4"), (n_views, 4, 4)).copy()
    look = (np.ones((n_views, look_dim), dtype="<f4") / np.sqrt(float(look_dim))).astype("<f4")
    counts = np.full(n_views, pts_per_view, dtype="<u4")
    xyz = np.zeros((n_pts, 3), dtype="<i2")
    pq = np.zeros((n_pts, M), dtype=np.uint8)
    blob = hdr + c2w.tobytes() + look.tobytes() + counts.tobytes() + xyz.tobytes() + pq.tobytes()
    tile_p = target_dir / fname
    tile_p.write_bytes(blob)

    if subdir is None:
        idx = {
            "level": 16,
            "codebook": "codebook.bin",
            "cells": [tok],
            "files": {tok: [fname]},
            "sha256": {
                "codebook.bin": hashlib.sha256(cb).hexdigest(),
                fname: hashlib.sha256(blob).hexdigest(),
            },
        }
        (d / "index.json").write_text(json.dumps(idx))
    return d, tile_p


def test_valid_submission_passes(tmp_path):
    d, _ = _make_valid_bundle(tmp_path)
    assert verify_directory(d) == 0


def test_rejects_smuggled_script_or_image(tmp_path):
    d, _ = _make_valid_bundle(tmp_path)
    (d / "evil.py").write_text("import os; os.system('id')")
    with pytest.raises(ValueError, match="Disallowed file type"):
        verify_directory(d)


def test_rejects_trailing_hidden_payload(tmp_path):
    d, p = _make_valid_bundle(tmp_path)
    p.write_bytes(p.read_bytes() + b"HIDDEN_PAYLOAD")
    with pytest.raises(ValueError, match="exact size mismatch"):
        verify_directory(d)


def test_rejects_oversized_tile_bomb(tmp_path):
    d, _ = _make_valid_bundle(tmp_path)
    (d / "48709e123.bomb.cbin").write_bytes(b"\x00" * (5 * 1024 * 1024 + 10))
    with pytest.raises(ValueError, match="exceeds"):
        verify_directory(d)


def test_rejects_nan_poison_in_poses(tmp_path):
    d, p = _make_valid_bundle(tmp_path)
    buf = bytearray(p.read_bytes())
    struct.pack_into("<f", buf, HEADER_SIZE, float("nan"))
    p.write_bytes(bytes(buf))
    with pytest.raises(ValueError, match="NaN/Inf"):
        verify_directory(d)


def test_rejects_bad_magic(tmp_path):
    d, p = _make_valid_bundle(tmp_path)
    buf = bytearray(p.read_bytes())
    buf[0:4] = b"EVIL"
    p.write_bytes(bytes(buf))
    with pytest.raises(ValueError, match="bad magic"):
        verify_directory(d)


def test_rejects_invalid_gps_origin(tmp_path):
    d, _ = _make_valid_bundle(tmp_path, lat=84.0, lon=-1.89)
    p = next(d.glob("*.cbin"))
    buf = bytearray(p.read_bytes())
    struct.pack_into("<d", buf, 24, 99.0)  # overwrite lat with 99.0
    p.write_bytes(bytes(buf))
    with pytest.raises(ValueError, match="invalid origin"):
        verify_directory(d)


def test_rejects_tokyo_coords_in_birmingham_filename(tmp_path):
    bham_tok = s2.token(s2.cell(52.48, -1.89, 16))
    d, _ = _make_valid_bundle(tmp_path, lat=35.6762, lon=139.6503, filename=f"{bham_tok}.tokyo.cbin")
    with pytest.raises(ValueError, match="does not match coordinates"):
        verify_directory(d)


def test_rejects_non_so3_rotation(tmp_path):
    d, p = _make_valid_bundle(tmp_path)
    buf = bytearray(p.read_bytes())
    # Corrupt R[0,0] = 5.0 (not orthogonal, det=5)
    struct.pack_into("<f", buf, HEADER_SIZE, 5.0)
    p.write_bytes(bytes(buf))
    with pytest.raises(ValueError, match="invalid SE\\(3\\) pose"):
        verify_directory(d)


def test_rejects_nonzero_header_padding(tmp_path):
    d, _ = _make_valid_bundle(tmp_path, pad=b"\x01" + b"\x00" * 15)
    with pytest.raises(ValueError, match="non-zero header padding"):
        verify_directory(d)


def test_rejects_wrong_dimensions(tmp_path):
    d, _ = _make_valid_bundle(tmp_path, M=16)
    with pytest.raises(ValueError, match="unsupported dims"):
        verify_directory(d)


def test_rejects_sha256_tampering(tmp_path):
    d, p = _make_valid_bundle(tmp_path)
    buf = bytearray(p.read_bytes())
    buf[-1] ^= 0xFF
    p.write_bytes(bytes(buf))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_directory(d)


def test_rejects_filename_overwrite_and_requires_prefix(tmp_path):
    live_dir, live_p = _make_valid_bundle(tmp_path / "live")
    contrib_dir, contrib_p = _make_valid_bundle(tmp_path / "pr", subdir="alice", filename=live_p.name)
    with pytest.raises(ValueError, match="already exists"):
        verify_directory(contrib_dir, only_files=[contrib_p], existing_index=live_dir / "index.json", require_prefix=True)


@pytest.mark.parametrize("folder,ok", [("contributor1", True), ("Some-One", True), ("<img src=x onerror=alert(1)>", False), ("your_github_handle", False), ("-a", False), ("a--b", False), ("a" * 40, False), ("a\n", False)])
def test_contributor_folder_must_be_a_github_name(tmp_path, folder, ok):
    """The folder is shown as the contributor's name on the website and in the app."""
    d, p = _make_valid_bundle(tmp_path, subdir=folder)
    if ok:
        assert verify_directory(d, only_files=[p], require_prefix=True) == 0
    else:
        with pytest.raises(ValueError, match="GitHub username"):
            verify_directory(d, only_files=[p], require_prefix=True)


def test_merge_refuses_missing_base_index_and_supports_takedown(tmp_path):
    live_dir, live_p = _make_valid_bundle(tmp_path / "live")
    contrib_dir, _ = _make_valid_bundle(tmp_path / "pr", lat=52.49, lon=-1.88, subdir="alice")

    # Missing base index MUST fail hard (never wipe live cells!)
    with pytest.raises(RuntimeError, match="missing or empty"):
        merge_into_staging(contrib_dir, tmp_path / "nonexistent.json", tmp_path / "stage0")

    # Normal merge grows 1 -> 2 cells
    stage1 = tmp_path / "stage1"
    m1 = merge_into_staging(contrib_dir, live_dir / "index.json", stage1)
    assert len(m1["cells"]) == 2

    # Explicit maintainer takedown (.github/takedowns.txt) removes revoked tile cleanly
    td = tmp_path / "takedowns.txt"
    td.write_text(f"{live_p.name}\n")
    stage2 = tmp_path / "stage2"
    m2 = merge_into_staging(contrib_dir, stage1 / "index.json", stage2, takedown_file=td)
    assert len(m2["cells"]) == 1
    assert live_p.name not in m2["sha256"]

    # Unexpected cell count drop without a matching takedown must be refused
    bad_idx = tmp_path / "bad_index.json"
    bad_manifest = json.loads((stage1 / "index.json").read_text())
    bad_manifest["cells"].append("4870a9999")  # claims 3 cells live, but files only has 2
    bad_idx.write_text(json.dumps(bad_manifest))
    empty_dir = tmp_path / "empty"; empty_dir.mkdir()
    with pytest.raises(RuntimeError, match="cell count dropped"):
        merge_into_staging(empty_dir, bad_idx, tmp_path / "stage3", takedown_file=tmp_path / "none.txt")


def test_totals_count_live_tiles_that_are_not_in_the_repo(tmp_path):
    """The leaderboard showed 612 views of 7,285: only the tiles added by that run were counted, and old totals were never put right."""
    from tools.build_contributors import build_contributors
    from tools.merge_cdn_index import uncounted
    live, old = _make_valid_bundle(tmp_path / "live", n_views=4, pts_per_view=100, filename=None)  # live, not in the repo
    community, new = _make_valid_bundle(tmp_path / "pr", n_views=2, pts_per_view=50, lat=52.49, lon=-1.88, subdir="alice")
    base = json.loads((live / "index.json").read_text()) | {"total_views": 999, "total_points": 999, "total_mb": 9.9}
    (live / "index.json").write_text(json.dumps(base))
    assert uncounted(base, community) == [old.name]

    stage = tmp_path / "stage"
    m = merge_into_staging(community, live / "index.json", stage, live_dir=live)
    assert (m["total_views"], m["total_points"]) == (6, 500)
    assert m["total_mb"] == round((old.stat().st_size + new.stat().st_size) / 1e6, 2)
    assert m["tile_stats"][new.name] == {"views": 2, "points": 100, "bytes": new.stat().st_size, "by": "@alice"}
    assert uncounted(m, community) == []
    for key in ("level", "codebook", "cells", "files", "sha256"):  # what the iPhone app reads
        assert type(m[key]) is type(base[key])

    board = build_contributors(stage / "index.json", tiles_dir=stage, community_dir=community)["pioneers"]
    assert sum(p["views"] for p in board) == 6 and sum(p["points"] for p in board) == 500
    assert next(p for p in board if p["handle"] == "@alice")["points"] == 100

    # The next run needs no download, and a takedown lowers the totals
    td = tmp_path / "takedowns.txt"
    td.write_text(f"{old.name}\n")
    m = merge_into_staging(community, stage / "index.json", tmp_path / "stage2", takedown_file=td)
    assert (m["total_views"], m["total_points"]) == (2, 100) and list(m["tile_stats"]) == [new.name]


def test_totals_are_left_alone_when_a_tile_cannot_be_counted(tmp_path, capsys):
    from tools.build_contributors import build_contributors
    live, old = _make_valid_bundle(tmp_path / "live")
    (live / "index.json").write_text(json.dumps(json.loads((live / "index.json").read_text()) | {"total_views": 3, "total_points": 30, "total_mb": 0.01}))
    community, new = _make_valid_bundle(tmp_path / "pr", lat=52.49, lon=-1.88, subdir="alice")
    m = merge_into_staging(community, live / "index.json", tmp_path / "stage", live_dir=tmp_path / "nothing")
    assert m["total_views"] == 3 and old.name in capsys.readouterr().out
    board = {p["handle"]: p for p in build_contributors(tmp_path / "stage/index.json", tiles_dir=tmp_path / "stage", community_dir=community)["pioneers"]}
    assert board["@alice"]["points"] == 30
    assert sum("points" not in p for p in board.values()) == 1  # no number, rather than one that is too low


def test_rejects_takedowns_inside_community_tiles_and_far_camera_and_flag_injection(tmp_path):
    import subprocess
    # 1. PR trying to add takedowns.txt inside community_tiles/ must FAIL
    d, _ = _make_valid_bundle(tmp_path / "td")
    (d / "takedowns.txt").write_text("evil.cbin\n")
    with pytest.raises(ValueError, match="maintainer-only"):
        verify_directory(d)

    # 2. Camera 500 km away from tile origin must FAIL
    d2, p2 = _make_valid_bundle(tmp_path / "far")
    buf = bytearray(p2.read_bytes())
    struct.pack_into("<f", buf, HEADER_SIZE + 3 * 4, 500_000.0)  # tx = 500 km
    p2.write_bytes(bytes(buf))
    with pytest.raises(ValueError, match="> 500 m cap"):
        verify_directory(d2)

    # 3. Accented filename & flag-injection filename passed via --files-from-stdin-nul must FAIL
    d3 = tmp_path / "inj"
    (d3 / "alice").mkdir(parents=True)
    bad1 = d3 / "alice" / "café.cbin"
    bad2 = d3 / "alice" / "z --files README.md"
    bad1.write_bytes(b"NOT_A_VALID_TILE")
    bad2.write_bytes(b"NOT_A_VALID_TILE")
    nul_payload = f"{bad1}\x00{bad2}\x00".encode("utf-8")
    proc = subprocess.run(
        [sys.executable, str(ROOT / "tools/verify_cbin.py"), str(d3), "--require-prefix", "--files-from-stdin-nul"],
        input=nul_payload, capture_output=True,
    )
    assert proc.returncode == 1


def test_clean_geo_utils_osm_classes_and_simple_camera(tmp_path):
    from tools.geo_utils import BoundaryBox, OSMTileManager, Projection, SimpleCamera
    proj = Projection(52.48, -1.89)
    # Minimal OSM JSON with 1 building polygon, 1 adjacent residential road, 1 adjacent footway
    osm = {
        "elements": [
            {"type": "node", "id": 1, "lat": 52.4800, "lon": -1.8900},
            {"type": "node", "id": 2, "lat": 52.4800, "lon": -1.8898},
            {"type": "node", "id": 3, "lat": 52.4802, "lon": -1.8898},
            {"type": "node", "id": 4, "lat": 52.4802, "lon": -1.8900},
            {"type": "node", "id": 5, "lat": 52.4799, "lon": -1.8901},
            {"type": "node", "id": 6, "lat": 52.4799, "lon": -1.8897},
            {"type": "node", "id": 7, "lat": 52.4799, "lon": -1.8896},
            {"type": "node", "id": 8, "lat": 52.4803, "lon": -1.8896},
            {"type": "way", "id": 10, "nodes": [1, 2, 3, 4, 1], "tags": {"building": "yes"}},
            {"type": "way", "id": 11, "nodes": [5, 6], "tags": {"highway": "residential"}},
            {"type": "way", "id": 12, "nodes": [7, 8], "tags": {"highway": "footway"}},
        ]
    }
    osm_p = tmp_path / "mini.json"
    osm_p.write_text(json.dumps(osm))
    tm = OSMTileManager.from_bbox(proj, BoundaryBox([-50, -50], [50, 50]), 2.0, osm_p)
    c = tm.query(BoundaryBox([-40, -40], [40, 40]))
    # Exact Cornerstone-Compass v2 class IDs: building=1 (area), building_outline=5 (way), road=8 (way), footway=7 (way)
    assert (c.raster[0] == 1).any()
    assert (c.raster[1] == 5).any()  # 1px building outline
    assert (c.raster[1] == 8).any()
    assert (c.raster[1] == 7).any()
    # Roads must be 1px centerlines (not bloated 12px corridors)
    assert int((c.raster[1] == 8).sum()) < 80
    cam = SimpleCamera(320, 240, 256.0, 256.0, 160.0, 120.0).float()
    assert cam.size.tolist() == [320.0, 240.0] and cam.f.tolist() == [256.0, 256.0]


def test_rejects_far_3d_corners_and_loads_codebook_bin_and_locks_privacy(tmp_path):
    from vps import tiles

    # 1. Tile with 3D corner 32 km away (step=1.0, xyz_q=32000) MUST be rejected!
    d, p = _make_valid_bundle(tmp_path / "far_corner")
    buf = bytearray(p.read_bytes())
    struct.pack_into("<f", buf, 72, 1.0)  # step = 1.0 m
    xyz_off = HEADER_SIZE + 3 * 16 * 4 + 3 * 384 * 4 + 3 * 4
    struct.pack_into("<h", buf, xyz_off, 32000)  # 32 km away!
    p.write_bytes(bytes(buf))
    with pytest.raises(ValueError, match="> 250 m cap"):
        verify_directory(d)

    # 2. vps/tiles.py loads shared codebook.bin directly without needing fingerprints.npy
    cb = tiles.load_codebook_file(d / "codebook.bin")
    assert cb.shape == (32, 256, 4) and cb.dtype == np.float32

    # 3. Privacy zones: omitted jitter_m defaults to off-center jitter, unchanged zones reuse exact lock,
    #    AND adding a 2nd address or editing an existing address IMMEDIATELY hides the new/edited address!
    pz_file = tmp_path / "my_privacy.json"
    pz_file.write_text(json.dumps([{"lat": 52.48, "lon": -1.89, "radius_m": 200}]))
    z1 = tiles.load_privacy_zones(pz_file)
    z2 = tiles.load_privacy_zones(pz_file)
    assert (tmp_path / "my_privacy.json.locked.json").exists()
    assert z1 == z2  # identical hole reused on every rebuild (immune to multi-upload averaging!)
    assert z1[0]["lat"] != 52.48 or z1[0]["lon"] != -1.89  # never a plain centered circle!

    # Add a second address -> first keeps exact lock, second is ALSO masked!
    pz_file.write_text(json.dumps([
        {"lat": 52.48, "lon": -1.89, "radius_m": 200},
        {"lat": 52.55, "lon": -1.80, "radius_m": 200},
    ]))
    z3 = tiles.load_privacy_zones(pz_file)
    assert len(z3) == 2 and z3[0] == z1[0]
    assert tiles.mask_privacy_points(np.array([52.48, 52.55]), np.array([-1.89, -1.80]), z3).all()

    # Correct the first address -> immediately gets a new lock hiding the corrected coordinates!
    pz_file.write_text(json.dumps([
        {"lat": 52.60, "lon": -1.75, "radius_m": 200},
        {"lat": 52.55, "lon": -1.80, "radius_m": 200},
    ]))
    z4 = tiles.load_privacy_zones(pz_file)
    assert z4[1] == z3[1]  # unchanged 2nd zone kept its lock
    assert z4[0] != z3[0]  # edited 1st zone generated a new lock
    assert tiles.mask_privacy_points(np.array([52.60, 52.55]), np.array([-1.75, -1.80]), z4).all()

"""Vigorous unit, parity, and edge-case tests for Tier-2 On-Device Cornerstone-Compass v2 fallback:
  1. Compiled Swift `OSMRasterizer` 1:1 parity against Python `geo_utils.OSMTileManager` on real UK OSM JSONs
     + malformed JSON, empty/ocean rejection, out-of-range coords, clipping, and lowest-ID priority.
  2. Compiled Swift `CompassMatcher` 2D FFT 3-DoF correlation exact parity (< 2e-4 max abs diff)
     against PyTorch `autocompass_v2.fft_correlate_3dof_v2`, including 0°/360° cone wrap-around.
  3. Compiled Swift 5-frame ARKit VIO rigid volume fusion breaking straight-road longitudinal ambiguity,
     plus low-confidence rejection, extreme-outlier clamping, and NaN/Inf resilience.
  4. Compiled Swift `Fusion.swift` Tier-1 / Tier-2 invariants:
     - Unmapped street immediately snaps heading & reports `.compass` (honest metre-level error).
     - Strict Tier-1 priority: wrong 20 m Compass fix NEVER degrades active Tier-1 centimetre VPS.
     - Seamless Unmapped (.compass) -> Mapped (.vps) upgrade AND Mapped (.vps) -> Unmapped (.compass) handoff.
     - Outlier Compass fix rejected by `compassGroup()`, NaNs safely ignored.
  5. PyTorch CoreML export wrapper parity (`CompassBEVCoreML`, `CompassOSMCoreML`) across portrait & landscape FOVs.
"""
from __future__ import annotations

import base64
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]

SWIFTC = os.environ.get("SWIFTC") or shutil.which("swiftc") or str(ROOT.parent / "iosbuild/swift/usr/bin/swiftc")
SWIFT_SRC = ROOT / "ios/Sources/CornerstoneLive"
HAS_SWIFT = Path(SWIFTC).exists()


@pytest.fixture(scope="module")
def compass_bin(tmp_path_factory):
    if not HAS_SWIFT:
        pytest.skip("no Swift compiler")
    d = tmp_path_factory.mktemp("swift_compass")
    out = d / "compass_test"
    subprocess.run(
        [
            SWIFTC, "-O",
            str(SWIFT_SRC / "Fusion.swift"),
            str(SWIFT_SRC / "OSMCompassEngine.swift"),
            *(str(SWIFT_SRC / f"{f}.swift") for f in ("Game", "Strings", "LocalVPSEngine")),
            str(ROOT / "ios/test/compass/main.swift"),
            "-o", str(out),
            "-module-cache-path", str(d / "cache"),
        ],
        check=True, capture_output=True, text=True,
    )
    return out


@pytest.fixture(scope="module")
def fusion_bin(tmp_path_factory):
    if not HAS_SWIFT:
        pytest.skip("no Swift compiler")
    d = tmp_path_factory.mktemp("swift_fusion")
    out = d / "fusion_test"
    subprocess.run(
        [
            SWIFTC, "-O",
            str(SWIFT_SRC / "Fusion.swift"),
            str(ROOT / "ios/test/fusion/main.swift"),
            "-o", str(out),
            "-module-cache-path", str(d / "cache"),
        ],
        check=True, capture_output=True, text=True,
    )
    return out


def _run_bin(binary: Path, lines: list[str]) -> list[str]:
    r = subprocess.run([str(binary)], input="\n".join(lines) + "\n", capture_output=True, text=True, check=True)
    return r.stdout.splitlines()


# ---------------------------------------------------------------------------
# 1. Compiled Swift OSMRasterizer parity & edge cases
# ---------------------------------------------------------------------------

def test_swift_osm_rasterizer_parity_with_python(compass_bin, tmp_path):
    from geo_utils import BoundaryBox, OSMTileManager, Projection

    # Synthetic realistic street intersection with building, park overlap, road, path, and tree/crossing nodes
    lat0, lon0 = 52.4862, -1.8904
    dlat = 1.0 / 111_195.0
    dlon = 1.0 / (111_195.0 * math.cos(math.radians(lat0)))
    osm = {
        "elements": [
            # Park covering [-20..20, -20..20] (class 5)
            {"type": "node", "id": 1, "lat": lat0 - 20 * dlat, "lon": lon0 - 20 * dlon},
            {"type": "node", "id": 2, "lat": lat0 - 20 * dlat, "lon": lon0 + 20 * dlon},
            {"type": "node", "id": 3, "lat": lat0 + 20 * dlat, "lon": lon0 + 20 * dlon},
            {"type": "node", "id": 4, "lat": lat0 + 20 * dlat, "lon": lon0 - 20 * dlon},
            # Building inside the park at [4..16, 4..16] (class 1 -> MUST beat park class 5!)
            {"type": "node", "id": 10, "lat": lat0 + 4 * dlat, "lon": lon0 + 4 * dlon},
            {"type": "node", "id": 11, "lat": lat0 + 4 * dlat, "lon": lon0 + 16 * dlon},
            {"type": "node", "id": 12, "lat": lat0 + 16 * dlat, "lon": lon0 + 16 * dlon},
            {"type": "node", "id": 13, "lat": lat0 + 16 * dlat, "lon": lon0 + 4 * dlon},
            # Road running North-South along x=-4 (way class 8)
            {"type": "node", "id": 20, "lat": lat0 - 25 * dlat, "lon": lon0 - 4 * dlon},
            {"type": "node", "id": 21, "lat": lat0 + 25 * dlat, "lon": lon0 - 4 * dlon},
            # Tree node (class 1) and traffic_signals node (class 5)
            {"type": "node", "id": 30, "lat": lat0, "lon": lon0 - 8 * dlon, "tags": {"natural": "tree"}},
            {"type": "node", "id": 31, "lat": lat0 + 10 * dlat, "lon": lon0 - 4 * dlon, "tags": {"highway": "traffic_signals"}},
            # Ways (put building BEFORE park to verify lowest-ID-wins regardless of draw order!)
            {"type": "way", "id": 100, "nodes": [10, 11, 12, 13, 10], "tags": {"building": "yes"}},
            {"type": "way", "id": 101, "nodes": [1, 2, 3, 4, 1], "tags": {"leisure": "park"}},
            {"type": "way", "id": 102, "nodes": [20, 21], "tags": {"highway": "residential"}},
        ]
    }
    osm_p = tmp_path / "street.json"
    osm_p.write_text(json.dumps(osm))
    out_bin = tmp_path / "swift_raster.bin"

    res = _run_bin(compass_bin, [f"RASTER {osm_p} {lat0} {lon0} {out_bin}"])[0]
    assert res.startswith("OK ") and res.endswith(" true"), res
    sw = np.fromfile(out_bin, dtype=np.int32).reshape(3, 128, 128)

    # Python reference via tools/geo_utils.OSMTileManager
    proj = Projection(lat0, lon0)
    tm = OSMTileManager.from_bbox(proj, BoundaryBox(np.array([-32.0, -32.0]), np.array([32.0, 32.0])), ppm=2.0, osm_json_path=osm_p)
    py = tm.raster.astype(np.int32)

    # Exact parity on interior area, way, and node channels (>98% exact match; tiny 1px boundary raster diffs allowed)
    for ch, name in enumerate(("area", "way", "node")):
        match_rate = float((sw[ch] == py[ch]).mean())
        assert match_rate > 0.98, f"Channel {name} parity too low: {match_rate:.4f}"
    # Building (1) must override Park (5) at building interior (E=+10, N=+10 -> u=84, v=44)
    assert sw[0, 44, 84] == 1 and py[0, 44, 84] == 1
    # Park (5) visible outside building at (E=-10, N=-10 -> u=44, v=84)
    assert sw[0, 84, 44] == 5 and py[0, 84, 44] == 5
    # Building outline (5) and residential road (8) both present in way channel
    assert (sw[1] == 5).sum() > 40 and (sw[1] == 8).sum() > 80
    # Both landmark nodes present
    assert (sw[2] == 1).sum() == 1 and (sw[2] == 5).sum() == 1


def test_swift_osm_rasterizer_edge_cases(compass_bin):
    def b64(s: str) -> str:
        return base64.b64encode(s.encode()).decode()

    # 1. Malformed JSON -> NIL
    # 2. Out-of-range latitude (95.0) -> NIL
    # 3. Empty ocean/rural elements -> OK 0 0 0 false (hasEnoughContext == false!)
    # 4. Way with missing nodes / degenerate 1-node way -> safe, hasEnoughContext == false
    # 5. Huge building polygon completely enclosing [-100..+100 m] -> clipped cleanly to full 128x128 (area=16384)!
    huge = json.dumps({
        "elements": [
            {"type": "node", "id": 1, "lat": 52.480, "lon": -1.900},
            {"type": "node", "id": 2, "lat": 52.480, "lon": -1.880},
            {"type": "node", "id": 3, "lat": 52.495, "lon": -1.880},
            {"type": "node", "id": 4, "lat": 52.495, "lon": -1.900},
            {"type": "way", "id": 1, "nodes": [1, 2, 3, 4, 1], "tags": {"building": "yes"}},
        ]
    })
    degen = json.dumps({
        "elements": [
            {"type": "way", "id": 1, "nodes": [999, 1000, 1001, 999], "tags": {"building": "yes"}},
            {"type": "node", "id": 5, "lat": 52.4862, "lon": -1.8904},
            {"type": "way", "id": 2, "nodes": [5], "tags": {"highway": "residential"}},
        ]
    })
    bad_b64 = b64("{not json")
    empty_b64 = b64('{"elements":[]}')
    out = _run_bin(compass_bin, [
        f"RASTER_RAW {bad_b64} 52.4862 -1.8904",
        f"RASTER_RAW {empty_b64} 95.0 -1.8904",
        f"RASTER_RAW {empty_b64} 52.4862 -1.8904",
        f"RASTER_RAW {b64(degen)} 52.4862 -1.8904",
        f"RASTER_RAW {b64(huge)} 52.4862 -1.8904",
    ])
    assert out[0] == "NIL"
    assert out[1] == "NIL"
    assert out[2].startswith("OK 0 0 0 false")
    assert out[3].startswith("OK 0 0 0 false")
    assert out[4].startswith("OK 16384 0 0 true 1"), out[4]


# ---------------------------------------------------------------------------
# 1b. What the app asks OpenStreetMap for: the square, never the position
# ---------------------------------------------------------------------------

PLACES = [(51.5101, -0.0859), (52.4862, -1.8904), (40.7, -74.0), (-33.9, 151.2), (64.1, -21.9), (-54.8, -68.3), (0.0004, 0.0003), (78.2, 15.6), (-17.8, 179.9999), (-17.8, -179.9999)]


def _inside(square, n=7):
    """Points all over a square, right up to its edges."""
    sys.path.insert(0, str(ROOT / "vps"))
    import s2
    (a, b, c, d), k = np.array(s2.corners(square)), np.linspace(1e-4, 1 - 1e-4, n)  # 15 mm in: the edges bow slightly
    lon0 = a[1]
    for p in (b, c, d): p[1] = lon0 + math.remainder(p[1] - lon0, 360)
    pts = [(1 - u) * (1 - v) * a + u * (1 - v) * b + u * v * c + (1 - u) * v * d for u in k for v in k]
    pts = [(la, math.remainder(lo, 360)) for la, lo in pts]
    return [p for p in pts if s2.cell(*p, 16) == square]


@pytest.mark.parametrize("lat,lon", PLACES)
def test_osm_request_gives_away_only_the_square(compass_bin, lat, lon):
    sys.path.insert(0, str(ROOT / "vps"))
    import re
    import s2
    from geo_utils import Projection

    square = s2.cell(lat, lon, 16)
    pts = _inside(square)
    assert len(pts) == 49
    out = _run_bin(compass_bin, [f"QUERY {la!r} {lo!r}" for la, lo in pts])
    assert len(set(out)) == 1, "the request changes with the position inside the square"
    token, query = out[0].split(" ", 1)
    assert token == s2.token(square)

    boxes = re.findall(r"(?:node|way)\(([^)]*)\)", query)
    assert len(boxes) == 2 and boxes[0] == boxes[1]
    s, w, n, e = map(float, boxes[0].split(","))
    assert -90 < s < n < 90 and -180 <= w <= 180 and -180 <= e <= 180
    # A 64 m crop centred anywhere in the square must lie inside the box
    for la, lo in pts:
        x, y = Projection(la, lo).project(np.array([[s, lo + math.remainder(w - lo, 360)], [n, lo + math.remainder(e - lo, 360)]])).T[:2]
        assert x[0] <= -32 and y[0] <= -32 and x[1] >= 32 and y[1] >= 32, (la, lo, x, y)
        assert max(-x[0], -y[0], x[1], y[1]) < 320  # and the download stays small


def test_osm_request_differs_between_squares_and_refuses_the_poles(compass_bin):
    a, b, pole = _run_bin(compass_bin, ["QUERY 52.4862 -1.8904", "QUERY 52.4900 -1.8904", "QUERY 89.9 10"])
    assert a != b and pole.endswith(" NIL")


def test_app_never_puts_its_position_in_a_request():
    """The runner may turn a position into a square, and nothing else, before the request goes out."""
    src = (SWIFT_SRC / "OSMCompassRunner.swift").read_text()
    body = src[src.index("func fetchOSMJSON("):src.index("/// Aspect-preserving")]
    code = "\n".join(l.split("//")[0] for l in body.splitlines()[1:])
    import re
    assert re.findall(r".*\b(?:lat|lon)\b.*", code) == ["        let tok = Square.at(lat, lon)"]


def test_only_whole_overpass_answers_are_kept(compass_bin):
    """Overpass answers 200 with a "remark" when it ran out of time: keeping that would break the square for good."""
    import base64
    said = {b'{"elements": []}': "true", b'{"elements": [{"type": "node"}]}': "true", b'{"elements": [], "remark": "runtime error: Query timed out"}': "false",
            b"<html>busy</html>": "false", b'{"elements": [{"type": "no': "false", b"[]": "false", b"{}": "false"}
    assert _run_bin(compass_bin, ["USABLE " + base64.b64encode(k).decode() for k in said]) == list(said.values())


# ---------------------------------------------------------------------------
# 2. Compiled Swift 2D FFT 3-DoF correlation 1:1 parity vs PyTorch
# ---------------------------------------------------------------------------

def test_swift_fft_correlate_matches_pytorch_exactly(compass_bin, tmp_path):
    import torch
    from autocompass_v2 import fft_correlate_3dof_v2

    rng = np.random.default_rng(7)
    map_f = rng.normal(size=(1, 24, 64, 64)).astype(np.float32)
    map_f /= np.linalg.norm(map_f, axis=1, keepdims=True) + 1e-6
    bev_f = rng.normal(size=(1, 24, 64, 64)).astype(np.float32)
    bev_f /= np.linalg.norm(bev_f, axis=1, keepdims=True) + 1e-6
    val_f = np.zeros((1, 1, 64, 64), dtype=np.float32)
    val_f[:, :, :32, 16:48] = 1.0
    bev_f *= val_f

    with torch.no_grad():
        ref = fft_correlate_3dof_v2(
            torch.from_numpy(map_f), torch.from_numpy(bev_f), torch.from_numpy(val_f), n_rot=64
        )[0].numpy()  # (64, 64, 64)

    p_map = tmp_path / "map.f32"; map_f.tofile(p_map)
    p_bev = tmp_path / "bev.f32"; bev_f.tofile(p_bev)
    p_val = tmp_path / "val.f32"; val_f.tofile(p_val)
    p_full = tmp_path / "out_full.f32"
    p_cone = tmp_path / "out_cone.f32"

    # Full 360° correlation AND narrow +-65° cone centered right across the 0°/360° wrap (compass=358°)
    out = _run_bin(compass_bin, [
        f"CORR {p_map} {p_bev} {p_val} 28.88 nan 180.0 {p_full}",
        f"CORR {p_map} {p_bev} {p_val} 28.88 358.0 65.0 {p_cone}",
    ])
    assert out[0] == "OK 64"
    n_cone = int(out[1].split()[1])
    assert 20 <= n_cone <= 25

    got_full = np.fromfile(p_full, dtype=np.float32).reshape(64, 64, 64)
    max_diff = float(np.max(np.abs(got_full - ref)))
    assert max_diff < 2e-4, f"Swift FFT 3-DoF correlation diverged from PyTorch: max_diff={max_diff}"

    # Verify wrap-around cone includes both bin 0 (0°) and bin 63 (354.375°) and matches full exactly
    got_cone = np.fromfile(p_cone, dtype=np.float32).reshape(64, 64, 64)
    assert np.allclose(got_cone[0], got_full[0], atol=1e-6)
    assert np.allclose(got_cone[63], got_full[63], atol=1e-6)
    assert float(got_cone[32].max()) < -1e8  # opposite direction (180°) skipped


# ---------------------------------------------------------------------------
# 3. Compiled Swift 5-frame VIO fusion & Bayesian safety gates
# ---------------------------------------------------------------------------

def test_swift_5frame_vio_breaks_straight_road_ambiguity(compass_bin):
    out = _run_bin(compass_bin, ["FUSE5"])[0]
    assert out.startswith("FUSE5_OK "), out
    _, e, n, yaw, n_fr, conf = out.split()
    e, n, yaw, n_fr, conf = float(e), float(n), float(yaw), int(n_fr), float(conf)
    # True anchor frame-4 pose is (E=14.0, N=4.0, yaw=90.0) despite each individual frame having full longitudinal ambiguity!
    assert n_fr == 5
    assert abs(e - 14.0) < 1.5, f"East error too high: {e}"
    assert abs(n - 4.0) < 1.5, f"North error too high: {n}"
    assert abs(((yaw - 90.0 + 180) % 360) - 180) < 4.0, f"Yaw error too high: {yaw}"
    assert conf > 0.30


def test_swift_decode_rejects_flat_ambiguous_and_extreme_outliers_and_nans(compass_bin, tmp_path):
    # 1. Flat / featureless volume (e.g. blank wall or bus occlusion) -> MUST return NIL
    flat = np.zeros((64, 64, 64), dtype=np.float32)
    p_flat = tmp_path / "flat.f32"; flat.tofile(p_flat)

    # 2. Extreme outlier peak 30 m away from GPS (gps at 0,0; sigma=8m -> max allowed shift=24m) -> MUST return NIL
    outl = np.zeros((64, 64, 64), dtype=np.float32)
    outl[10, 1, 62] = 5.0  # E=+30.5m, N=+30.5m -> 43m from GPS!
    p_outl = tmp_path / "outl.f32"; outl.tofile(p_outl)

    # 3. Volume contaminated with NaNs around the peak -> valid finite peak still safely decoded or rejected, zero NaN output!
    nanny = np.zeros((64, 64, 64), dtype=np.float32)
    nanny[:, :5, :5] = np.nan
    nanny[0, 31, 31] = 3.0  # clean peak near (0, 0, yaw=0°)
    p_nan = tmp_path / "nan.f32"; nanny.tofile(p_nan)

    # 4. Peak right across 0°/360° boundary (bins 63 and 0 both high) -> yaw wraps smoothly near 0°/360° (not 180°!)
    wrap = np.zeros((64, 64, 64), dtype=np.float32)
    wrap[0, 31, 31] = 3.0
    wrap[63, 31, 31] = 2.95
    p_wrap = tmp_path / "wrap.f32"; wrap.tofile(p_wrap)

    out = _run_bin(compass_bin, [
        f"DECODE {p_flat} 12.0 52.4862 -1.8904 0.0 0.0 10.0 90.0 1",
        f"DECODE {p_outl} 12.0 52.4862 -1.8904 0.0 0.0 8.0 56.0 1",
        f"DECODE {p_nan} 12.0 52.4862 -1.8904 0.0 0.0 10.0 0.0 3",
        f"DECODE {p_wrap} 12.0 52.4862 -1.8904 0.0 0.0 10.0 359.0 3",
    ])
    assert out[0] == "NIL", f"Flat volume should be rejected: {out[0]}"
    assert out[1] == "NIL", f"43m outlier should be rejected: {out[1]}"
    assert out[2].startswith("FIX ") and "nan" not in out[2].lower()
    assert out[3].startswith("FIX ")
    yaw_wrap = float(out[3].split()[3])
    assert min(yaw_wrap, 360.0 - yaw_wrap) < 4.0, f"360° wrap broken: {yaw_wrap}"


# ---------------------------------------------------------------------------
# 4. Compiled Swift Fusion.swift Tier-1 / Tier-2 Priority & Handoff Invariants
# ---------------------------------------------------------------------------

def test_fusion_tier2_compass_and_strict_tier1_vps_priority(fusion_bin):
    K = (111229.0, 71695.8)
    turn = 1.1
    c, s = math.cos(turn), math.sin(turn)
    geo = lambda e, m: f"{50 + m / K[0]:.9f} {e / K[1]:.9f}"

    lines = []
    # Phase 1 (t=0..20s): UNMAPPED street -> noisy GPS (8m off) + Tier-2 OSM Compass (2m off, 2° yaw off)
    for i in range(200):
        t, m = i / 10.0, 0.13 * i
        v = f"{-s * m + 7} {c * m - 3} 0.5 {-turn}"
        lines.append(f"V {t} {v}")
        if i % 10 == 0:
            lines.append(f"G {geo(8.0, m - 5.0)} 10.0")
        if i % 20 == 5:
            lines.append(f"C {geo(1.5, m + 1.0)} 2.0 4.0 5.5 {v}")
    # Inject a wild 45 m Compass outlier + NaN Compass fix to verify resilience!
    lines.append(f"C {geo(45.0, 26.0)} 130.0 4.0 5.5 {-s * 26.0 + 7} {c * 26.0 - 3} 0.5 {-turn}")
    lines.append(f"C nan -1.5 0.0 4.0 5.5 0 0 0 0")

    # Phase 2 (t=20..40s): Step onto MAPPED street -> Tier-1 VPS locks cleanly while a 20m wrong Compass fix also arrives!
    for i in range(200, 400):
        t, m = i / 10.0, 0.13 * i
        v = f"{-s * m + 7} {c * m - 3} 0.5 {-turn}"
        lines.append(f"V {t} {v}")
        if i % 10 == 0:
            lines.append(f"G {geo(8.0, m - 5.0)} 10.0")
        if i % 10 == 5:
            lines.append(f"P {geo(0.0, m)} 101.5 0.0 80 {v}")
        if i % 20 == 8:
            # 20m wrong Tier-2 compass fix MUST be completely ignored while Tier-1 VPS is active!
            lines.append(f"C {geo(-20.0, m + 15.0)} 25.0 3.0 4.0 {v}")

    o = np.array([l.split() for l in _run_bin(fusion_bin, lines)], float)
    err_m = np.hypot((o[:, 1] - 50.0) * K[0] - 1.3 * o[:, 0], o[:, 2] * K[1])
    yaw_err = np.abs(((o[:, 4] + 180.0) % 360.0) - 180.0)
    src = o[:, 6]

    # Phase 1 assertions: Tier-2 OSM Compass active (source == 3), accurate heading (< 5°), honest error (>= 2.5 m), beats 8m GPS!
    p1 = (o[:, 0] >= 3.0) & (o[:, 0] <= 19.5)
    assert (src[p1] == 3).all(), f"Expected Tier-2 source=3 in Phase 1, got {set(src[p1])}"
    assert np.median(yaw_err[p1]) < 4.0, f"Phase 1 heading error too high: {np.median(yaw_err[p1])}"
    assert np.median(err_m[p1]) < 4.0, f"Phase 1 position didn't improve over 8m GPS: {np.median(err_m[p1])}"
    assert (o[p1, 5] >= 2.5).all(), "Tier-2 must report honest metre-level error, never fake cm!"

    # Phase 2 assertions: Immediate upgrade to Tier-1 VPS (source == 2), < 0.15 m error despite 20m wrong Compass fixes!
    p2 = o[:, 0] >= 23.0
    assert (src[p2] == 2).all(), f"Expected Tier-1 source=2 in Phase 2, got {set(src[p2])}"
    assert err_m[p2].max() < 0.15, f"Tier-2 compass polluted Tier-1 VPS! max_err={err_m[p2].max()}"
    assert yaw_err[p2].max() < 1.0


def test_fusion_mapped_to_unmapped_seamless_fallback(fusion_bin):
    """Walk on a mapped street (Tier-1 VPS), then walk >120 m onto an unmapped street where
    Tier-1 VPS expires and Tier-2 OSM Compass seamlessly takes over with accurate heading."""
    K = (111229.0, 71695.8)
    turn = -0.8
    c, s = math.cos(turn), math.sin(turn)
    geo = lambda e, m: f"{50 + m / K[0]:.9f} {e / K[1]:.9f}"

    lines = []
    # 0..20s (~26 m): Mapped street with Tier-1 VPS
    for i in range(200):
        t, m = i / 10.0, 0.13 * i
        v = f"{-s * m} {c * m} 0.5 {-turn}"
        lines.append(f"V {t} {v}")
        if i % 10 == 0:
            lines.append(f"G {geo(7.0, m - 4.0)} 10.0")
        if i % 10 == 5:
            lines.append(f"P {geo(0.0, m)} 101.5 0.0 80 {v}")
    # 20..160s (~182 m further): Unmapped street — no VPS fixes, only noisy GPS + Tier-2 OSM Compass
    for i in range(200, 1600):
        t, m = i / 10.0, 0.13 * i
        v = f"{-s * m} {c * m} 0.5 {-turn}"
        lines.append(f"V {t} {v}")
        if i % 20 == 0:
            lines.append(f"G {geo(9.0, m - 6.0)} 11.0")
        if i % 30 == 10:
            lines.append(f"C {geo(1.0, m + 1.0)} 1.5 4.0 5.0 {v}")

    o = np.array([l.split() for l in _run_bin(fusion_bin, lines)], float)
    src = o[:, 6]
    yaw_err = np.abs(((o[:, 4] + 180.0) % 360.0) - 180.0)

    # First 20s: Tier-1 VPS (2)
    assert (src[(o[:, 0] >= 3.0) & (o[:, 0] <= 19.5)] == 2).all()
    # After walking >150 m past last VPS fix (t >= 145s): seamlessly on Tier-2 OSM Compass (3) with < 4° heading error!
    tail = o[:, 0] >= 145.0
    assert (src[tail] == 3).all(), f"Expected Tier-2 source=3 after VPS expired, got {set(src[tail])}"
    assert np.median(yaw_err[tail]) < 4.0


def test_swift_osm_rasterizer_on_real_uk_overpass_cache(compass_bin, tmp_path):
    """Verify compiled Swift OSMRasterizer matches Python geo_utils.py on real London & Birmingham Overpass JSONs."""
    from geo_utils import BoundaryBox, OSMTileManager, Projection

    cache_dir = ROOT / "cache"
    samples = [
        (cache_dir / "osm_51.51261_-0.08469.json", 51.51261, -0.08469),
        (cache_dir / "osm_52.54656_-1.82228.json", 52.54656, -1.82228),
    ]
    ran = 0
    for osm_p, lat0, lon0 in samples:
        if not osm_p.is_file():
            continue
        ran += 1
        out_bin = tmp_path / f"real_{ran}.bin"
        res = _run_bin(compass_bin, [f"RASTER {osm_p} {lat0} {lon0} {out_bin}"])[0]
        assert res.startswith("OK ") and res.endswith(" true"), f"Real UK OSM failed: {res}"
        sw = np.fromfile(out_bin, dtype=np.int32).reshape(3, 128, 128)
        proj = Projection(lat0, lon0)
        tm = OSMTileManager.from_bbox(proj, BoundaryBox(np.array([-32.0, -32.0]), np.array([32.0, 32.0])), ppm=2.0, osm_json_path=osm_p)
        py = tm.raster.astype(np.int32)
        for ch, cname in enumerate(("area", "way", "node")):
            # Allow tiny sub-pixel boundary raster differences between OpenCV fillPoly and Swift scanline
            agree = float((sw[ch] == py[ch]).mean())
            assert agree > 0.94, f"Real UK {osm_p.name} ch={cname} agreement too low: {agree:.4f}"
    if ran == 0:
        pytest.skip("local UK OSM cache not present in CI")


# ---------------------------------------------------------------------------
# 5. PyTorch CoreML export wrapper parity (portrait & landscape FOVs)
# ---------------------------------------------------------------------------

def test_coreml_compass_wrappers_exact_parity():
    import torch
    from autocompass_v2 import CornerstoneCompassV2
    from export_coreml_compass import CompassBEVCoreML, CompassOSMCoreML, verify_wrapper_parity

    ckpt_candidates = [
        Path(os.environ["COMPASS_CKPT"]) if os.environ.get("COMPASS_CKPT") else None,
        ROOT.parent / "experiments/selfteach/autocompass_v3/best_night.pt",
        ROOT.parent / "experiments/selfteach/autocompass_v2/best.pt",
    ]
    ckpt = next((p for p in ckpt_candidates if p is not None and p.is_file()), None)
    if ckpt is None:
        pytest.skip("local autocompass checkpoint not present in CI")

    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    compass = CornerstoneCompassV2(
        feat_dim=int(ck.get("feat_dim", 24)),
        n_rot=int(ck.get("n_rot", 64)),
        backbone=str(ck.get("backbone", "dinov2_vits14_reg")),
        load_dino=True,
    ).eval()
    compass.bev_lifter.bev_x = compass.bev_lifter.bev_x.contiguous().clone()
    compass.bev_lifter.bev_z = compass.bev_lifter.bev_z.contiguous().clone()
    compass.load_state_dict(ck["model"], strict=False)

    bev_w = CompassBEVCoreML(compass, img_size=280).eval()
    osm_w = CompassOSMCoreML(compass).eval()
    bev_d, map_d = verify_wrapper_parity(compass, bev_w, osm_w)
    assert bev_d < 1e-4 and map_d < 1e-5

    # Verify both narrow portrait FOV (~50°) and wide landscape FOV (~95°)
    img = torch.randn(1, 3, 280, 280)
    for fov_rad in (0.87, 1.22, 1.66):
        with torch.no_grad():
            ref_b, ref_v, _ = compass.bev_lifter(compass.extract_dino(img), torch.tensor([fov_rad]))
            got_b, got_v = bev_w(img, torch.tensor([fov_rad]))
        assert float((ref_b - got_b).abs().max()) < 1e-4
        assert float((ref_v - got_v).abs().max()) < 1e-6


# ---------------------------------------------------------------------------
# 6. Calibrated 2x2 Anisotropic Covariance & Precision WLS (Tier-2 Fusion Upgrade)
# ---------------------------------------------------------------------------

def test_swift_decode_extracts_calibrated_anisotropic_covariance(compass_bin, tmp_path):
    """Verify decodeBayesian preserves sdPosM^2 on the sharp axis and inflates only the ambiguous ridge (<= 2.0x)."""
    R, H = 64, 64
    lat0, lon0 = 52.4862, -1.8904
    yy, xx = np.mgrid[0:H, 0:H]
    de = (xx - 31.5) - 4.0
    dn = (31.5 - yy) - (-3.0)

    # 1. Elongated N-S ridge (sharp East sig=1.5 m, flat North sig=8.0 m)
    ridge = np.zeros((R, H, H), dtype=np.float32)
    ridge[0] = np.exp(-0.5 * (de**2 / (1.5**2) + dn**2 / (8.0**2))).astype(np.float32)
    ridge_p = tmp_path / "ridge.bin"
    ridge.tofile(ridge_p)
    out_r = _run_bin(compass_bin, [f"DECODE {ridge_p} 24.0 {lat0} {lon0} 0.0 0.0 12.0 0.0 5"])[0].split()
    assert out_r[0] == "FIX"
    sd_r, var_e, cov_en, var_n = float(out_r[4]), float(out_r[8]), float(out_r[9]), float(out_r[10])
    assert var_e >= sd_r * sd_r - 1e-4 and var_n >= sd_r * sd_r - 1e-4
    ratio_ns = math.sqrt(var_n / var_e)
    assert 1.5 < ratio_ns <= 2.01, f"Expected N/E anisotropy in (1.5, 2.0], got {ratio_ns:.3f}"

    # 2. Circular isotropic peak (sig=2.0 m both axes)
    iso = np.zeros((R, H, H), dtype=np.float32)
    iso[0] = np.exp(-0.5 * (de**2 + dn**2) / (2.0**2)).astype(np.float32)
    iso_p = tmp_path / "iso.bin"
    iso.tofile(iso_p)
    out_i = _run_bin(compass_bin, [f"DECODE {iso_p} 24.0 {lat0} {lon0} 0.0 0.0 12.0 0.0 5"])[0].split()
    assert out_i[0] == "FIX"
    ve_i, vn_i = float(out_i[8]), float(out_i[10])
    assert math.sqrt(max(ve_i, vn_i) / min(ve_i, vn_i)) < 1.15


def test_fusion_anisotropic_2x2_wls_resolves_orthogonal_street_ridges(fusion_bin):
    """Verify Fusion.swift 2x2 precision-matrix WLS resolves orthogonal L-turn street biases far better
    than isotropic averaging, safely ignores NaN/Inf/negative variances, and never perturbs Tier-1 VPS."""
    lat0, lon0 = 52.4862, -1.8904
    kn = 111194.9266
    ke = kn * math.cos(math.radians(lat0))

    def geo(e, n):
        return f"{lat0 + n / kn:.8f} {lon0 + e / ke:.8f}"

    pts = [
        (0.0,  4.0,  6.25, 64.0,  0.0,  0.0,  0.0, 1.0),
        (0.0, 14.0,  6.25, 64.0,  0.0, 10.0,  0.0, 4.0),
        (0.0, 24.0,  6.25, 64.0,  0.0, 20.0,  0.0, 7.0),
        (14.0, 20.0, 64.0,  6.25, 10.0, 20.0, 90.0, 10.0),
        (24.0, 20.0, 64.0,  6.25, 20.0, 20.0, 90.0, 13.0),
    ]

    def run_mode(aniso: bool) -> tuple[float, float]:
        lines = []
        for e, n, ve, vn, va, vb, yaw, t in pts:
            vyaw = math.radians(yaw)
            lines.append(f"V {t} {va} {vb} 0.0 {vyaw}")
            if aniso:
                lines.append(f"CA {geo(e, n)} {yaw} 2.5 4.5 {ve} 0.0 {vn} {va} {vb} 0.0 {vyaw}")
            else:
                lines.append(f"C {geo(e, n)} {yaw} 2.5 4.5 {va} {vb} 0.0 {vyaw}")
        lines.append(f"V 13.5 20.0 20.0 0.0 {math.radians(90.0)}")
        out = [l.split() for l in _run_bin(fusion_bin, lines)]
        la, lo = float(out[-1][1]), float(out[-1][2])
        return (lo - lon0) * ke, (la - lat0) * kn

    e_iso, n_iso = run_mode(False)
    e_aniso, n_aniso = run_mode(True)
    err_iso = math.hypot(e_iso - 20.0, n_iso - 20.0)
    err_aniso = math.hypot(e_aniso - 20.0, n_aniso - 20.0)
    assert err_aniso < 1.2 and err_aniso < 0.45 * err_iso, (
        f"Expected 2x2 anisotropic WLS ({err_aniso:.2f} m) to strongly beat isotropic ({err_iso:.2f} m)"
    )

"""Tests for tools/repair_tiles.py and coarse-to-fine tools/fuse_maps.py."""
from __future__ import annotations

import math
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
import fuse_maps
import repair_tiles as R
from verify_cbin import verify_cbin
from vps import s2


def _synthetic_tile(path: Path, lat0: float, lon0: float, positions_xy: np.ndarray, ups: np.ndarray, yaws: np.ndarray, looks: np.ndarray):
    nv = len(positions_xy)
    pts_per = 30
    C, X, Q = [], [], []
    rng = np.random.default_rng(7)
    for i in range(nv):
        th = float(yaws[i])
        c, s = math.cos(th), math.sin(th)
        # Yaw clockwise from North (+Y); camera +Z forward, +X right, +Y down
        R_c2w = np.array([[c, 0.0, s], [-s, 0.0, c], [0.0, -1.0, 0.0]], dtype=np.float64)
        p = np.array([positions_xy[i, 0], positions_xy[i, 1], ups[i]], dtype=np.float64)
        m = np.eye(4); m[:3, :3] = R_c2w; m[:3, 3] = p
        C.append(m)
        pcam = np.c_[rng.uniform(-4, 4, pts_per), rng.uniform(-2, 2, pts_per), rng.uniform(5, 18, pts_per)]
        X.append(pcam @ R_c2w.T + p)
        Q.append(rng.integers(0, 256, size=(pts_per, 32), dtype=np.uint8))
    X_all = np.concatenate(X)
    step = 0.004
    header = struct.pack("<4s5I6dfI", b"CS2B", 1, nv, len(X_all), 128, 32, lat0, lon0, 100.0, 0.0, 0.0, 0.0, step, 384).ljust(96, b"\0")
    raw = (
        header
        + np.array(C, "<f4").tobytes()
        + looks.astype("<f4").tobytes()
        + np.full(nv, pts_per, "<u4").tobytes()
        + np.round(X_all / step).astype("<i2").tobytes()
        + np.concatenate(Q).tobytes()
    )
    path.write_bytes(raw)


def test_repair_tiles_recovers_shifted_scaled_street_and_verifies(tmp_path):
    lat0, lon0 = 52.5000, -1.9000
    ky, kx = 110574.0, 111320.0 * math.cos(math.radians(lat0))
    n = 16
    rng = np.random.default_rng(42)
    looks = rng.normal(size=(n, 384)).astype(np.float32)
    looks /= np.linalg.norm(looks, axis=1, keepdims=True)
    # True GPS track: going North 120 m, 8 m per photo
    true_xy = np.c_[np.zeros(n), np.arange(n) * 8.0]
    src_ll = np.c_[lat0 + true_xy[:, 1] / ky, lon0 + true_xy[:, 0] / kx]
    # Misplaced tile: shrunk 0.5x and shifted 45 m East + 20 m North, yaw rotated 15 deg
    th = math.radians(15.0)
    Rot = np.array([[math.cos(th), math.sin(th)], [-math.sin(th), math.cos(th)]])
    bad_xy = (true_xy * 0.5) @ Rot.T + np.array([45.0, 20.0])
    bad_yaws = np.full(n, th)
    src_tile = tmp_path / f"{s2.token(s2.cell(lat0, lon0, 16))}.mly_test_s0.cbin"
    _synthetic_tile(src_tile, lat0, lon0, bad_xy, np.zeros(n), bad_yaws, looks)

    views, G, _, frame = R.match_recording([src_tile], looks, src_ll)
    keep = R.repair_views(views, G)
    assert len(keep) == n
    assert np.median([e for _, _, e, _ in keep]) < 0.5

    out_dir = tmp_path / "fixed"
    written = R.write_repaired_tiles(views, keep, frame, "mly_test_s0_p", out_dir)
    assert len(written) >= 1
    for p in written:
        info = verify_cbin(p)
        assert info["views"] > 0


def test_repair_tiles_drops_vertical_z_jump(tmp_path):
    lat0, lon0 = 52.5000, -1.9000
    ky, kx = 110574.0, 111320.0 * math.cos(math.radians(lat0))
    n = 16
    rng = np.random.default_rng(3)
    looks = rng.normal(size=(n, 384)).astype(np.float32)
    looks /= np.linalg.norm(looks, axis=1, keepdims=True)
    true_xy = np.c_[np.zeros(n), np.arange(n) * 8.0]
    src_ll = np.c_[lat0 + true_xy[:, 1] / ky, lon0 + true_xy[:, 0] / kx]
    ups = np.r_[np.zeros(8), np.full(8, 25.0)]  # +25 m vertical step jump in the middle!
    src_tile = tmp_path / f"{s2.token(s2.cell(lat0, lon0, 16))}.mly_jump_s0.cbin"
    _synthetic_tile(src_tile, lat0, lon0, true_xy, ups, np.zeros(n), looks)

    views, G, _, frame = R.match_recording([src_tile], looks, src_ll)
    stretches = R.find_sound_stretches(np.array([v["xy"] for v in views]), G, np.array([v["up"] for v in views]), max_z_jump=10.0)
    # Must split across the 25 m vertical jump, never straddle indices 7 and 8
    assert all(not (a <= 7 and b >= 9) for a, b in stretches)


def test_coarse_submap_bev_shift_recovers_12m_offset():
    """Per-submap BEV wall FFT must recover a large (10 m East, 6 m North) shift on an L-shaped street corner."""
    rng = np.random.default_rng(1)
    # L-shaped corridor walls: vertical walls along X=0 (Y in 0..40) and Y=40 (X in 0..40)
    w1 = np.c_[np.zeros(200), rng.uniform(0, 40, 200), rng.uniform(0.5, 4.0, 200)]
    w2 = np.c_[rng.uniform(0, 40, 200), np.full(200, 40.0), rng.uniform(0.5, 4.0, 200)]
    anc_pts = np.vstack([w1, w2])
    anc_nrm = np.vstack([np.tile([1.0, 0.0, 0.0], (200, 1)), np.tile([0.0, -1.0, 0.0], (200, 1))])
    true_shift = np.array([10.0, 6.0, 0.0])
    src_pts = anc_pts - true_shift
    shift_xy, snr = fuse_maps.coarse_submap_bev_shift(src_pts, anc_nrm, anc_pts, anc_nrm, search_m=16.0)
    assert snr > 5.0
    assert np.linalg.norm(shift_xy - true_shift[:2]) < 1.0


def test_repair_command_line_finds_a_recording_and_names_its_tiles(tmp_path, monkeypatch, capsys):
    lat0, lon0, n = 52.5, -1.9, 16
    ky, kx = 110574.0, 111320.0 * math.cos(math.radians(lat0))
    looks = np.random.default_rng(1).normal(size=(n, 384)).astype(np.float32)
    looks /= np.linalg.norm(looks, axis=1, keepdims=True)
    true = np.c_[np.zeros(n), np.arange(n) * 8.0]
    tok = s2.token(s2.cell(lat0, lon0, 16))
    _synthetic_tile(tmp_path / f"{tok}.mly_x.cbin", lat0, lon0, true * 0.5 + [45, 20], np.zeros(n), np.zeros(n), looks)
    np.savez(tmp_path / "p.npz", q=looks, ll=np.c_[lat0 + true[:, 1] / ky, lon0 + true[:, 0] / kx])
    monkeypatch.setattr(sys, "argv", ["repair_tiles.py", "mly_x", str(tmp_path), str(tmp_path / "p.npz"), str(tmp_path / "out")])
    assert R.main() == 0
    made = list((tmp_path / "out").glob("*.mly_x_p.cbin"))
    assert made and all(verify_cbin(p) for p in made)
    assert "kept 16 of 16" in capsys.readouterr().out


def test_a_tile_keeps_its_longest_run_without_a_height_jump(tmp_path):
    lat0, lon0, n = 52.5, -1.9, 12
    k = np.array([111320.0 * math.cos(math.radians(lat0)), 110574.0])
    ups = [0.0] * 3 + [9.0] * 6 + [-9.0] * 3  # every height is within 10 m of the middle one, yet two neighbours are 18 m apart
    view = lambda i: dict(xy=np.zeros(2), up=ups[i], look=np.ones(384, np.float32), yaw=0.0, R=np.eye(3), q=np.zeros((30, 32), np.uint8),
                          X=np.random.default_rng(i).uniform(-5, 5, (30, 3)))
    keep = [(i, np.array([0.0, i * 2.0, 0.0, 0.0]), 0.0, False) for i in range(n)]
    made = R.write_repaired_tiles([view(i) for i in range(n)], keep, (lat0, lon0, k), "t", tmp_path)
    for p in made:
        assert np.abs(np.diff(R.load_cbin(p)["up"])).max(initial=0) <= 10.0

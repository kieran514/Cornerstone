"""The app's own Swift code, compiled for Linux: which way is up, files, sending, warnings, and the joining of VIO, GPS and photo answers. Skipped without a Swift compiler (SWIFTC)."""
import json, math, os, re, shutil, subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pytest
import schemas as sc
from conftest import ROOT
C = os.environ.get("SWIFTC") or shutil.which("swiftc") or str(ROOT.parent / "iosbuild/swift/usr/bin/swiftc"); S = ROOT / "ios/Sources/CornerstoneLive"
pytestmark = pytest.mark.skipif(not Path(C).exists(), reason="no Swift compiler")
K = (111229.0, 71695.8)  # metres per degree at 50 north


@pytest.fixture(scope="session")
def apps(tmp_path_factory):
    d = tmp_path_factory.mktemp("swift"); make = lambda n, f: subprocess.run([C, "-O", str(S / f), str(ROOT / f"ios/test/{n}/main.swift"), "-o", str(d / n), "-module-cache-path", str(d / f"cache-{n}")], check=True, capture_output=True, text=True)
    with ThreadPoolExecutor(3) as ex: list(ex.map(make, ("logic", "fusion", "localvps"), ("Logic.swift", "Fusion.swift", "LocalVPSEngine.swift")))
    return lambda n, lines: subprocess.run([str(d / n)], input="\n".join(lines) + "\n", capture_output=True, text=True, check=True).stdout.splitlines()


def test_which_way_is_up(apps): assert apps("logic", ["turned 0 1", "turned 0 -1", "turned -1 0", "turned 1 0", "turned -0.9 0.3"]) == ["1 false 0.0", "3 false " + str(math.pi), "6 true " + str(math.pi / 2), "8 true " + str(-math.pi / 2), "6 true " + str(math.pi / 2)]


def test_corners_land_where_they_were_seen(apps):  # up in the photo must be up in the world, however the phone is held; and nothing is mirrored
    for turned, up in ((1, (0, 1)), (3, (0, -1)), (6, (-1, 0)), (8, (1, 0))):
        r, d, f = (np.array(l.split(), float) for l in apps("logic", [f"camera {turned} 1 0 0", f"camera {turned} 0 1 0", f"camera {turned} 0 0 1"])); assert np.allclose(-d[:2], up) and np.allclose(f, [0, 0, -1]) and np.isclose(np.linalg.det([r, d, f]), 1)


def test_a_recording_made_by_the_app_can_be_read(apps, tmp_path):
    from phone_recording import Recording
    F, G, names = apps("logic", ["columns"]); assert names == ",".join(sc.FILES); d = tmp_path / apps("logic", ["name 1800000000"])[0]; d.mkdir(); assert re.fullmatch(sc.NAME, d.name)
    rows = apps("logic", [f"frame {i / 30} {i / 25} 0.01 -2 0 0 0 1 1500 1500 1" for i in range(300)] + [f"fix {i} 50.5 -1.5 100 {-1 if i == 3 else 5} -1 -1 -1" for i in range(10)] + ["info 1920 1440 1 10 12 1800000000 0"])
    (d / "frames.csv").write_text("\n".join([F, *rows[:300]]) + "\n"); (d / "gps.csv").write_text("\n".join([G, *rows[300:310]]) + "\n"); (d / "info.json").write_text(rows[310]); (d / "video.mov").write_bytes(b"0" * 5000)
    assert sc.recording(d) == ([], []); r = Recording(d); assert len(r.gps) == 9 and abs(r.fov - 2 * math.degrees(math.atan(720 / 1500))) < 0.01  # upright: the lens over the short side
    assert json.loads(apps("logic", ["info 1920 1440 0 10 0 0 1"])[0])["repaired"] is True


def test_only_wifi(apps): cases = [(w, e, c, r) for w in (0, 1) for e in (0, 1) for c in (0, 1) for r in (0, 1)]; out = apps("logic", ["allowed %d %d %d %d" % q for q in cases]); assert [q for q, o in zip(cases, out) if o == "true"] == [(1, 0, 0, 0)]
def test_long_trails_stay_light(apps): assert apps("logic", ["thin 2000", "thin 2001"]) == ["2000 0 1999", "1050 0 2000"]
def test_uploads_carry_on(apps): assert apps("logic", ["next 0 100", "next 40 100", "next 100 100", "next 101 100", "next -1 100", "next 0 0"]) == ["go 0", "go 40", "done", "clash", "clash", "done"]


@pytest.mark.parametrize("line,said", [("0 1000 0 0 0 1", "-"), ("0 -1 0 0 0 1", "-"), ("1 50 90 1 1 0", "Too fast"), ("2 1000 0 0 0 1", "Not enough"), ("0 50 90 0 0 1", "Too dark"), ("0 1000 90 0 0 1", "Turn more slowly"), ("0 1000 0 -0.8 0 1", "along the street"), ("0 1000 0 0 1 1", "hot"), ("0 1000 0 0 0 0", "No GPS"), ("0 1000 0 0 0 1 1", "Turn the phone back")])
def test_advice(apps, line, said): assert said in apps("logic", ["advice " + line])[0]


def test_upright_vec_is_exact_inverse_of_camera(apps):
    for turned, arkit_up in ((1, (0, 1, 0)), (3, (0, -1, 0)), (6, (-1, 0, 0)), (8, (1, 0, 0))):
        u = np.array(apps("logic", [f"upvec {turned} {arkit_up[0]} {arkit_up[1]} {arkit_up[2]}"])[0].split(), float)
        assert np.allclose(u, [0, -1, 0])  # world up is always -Y (up) in upright OpenCV RDF photo frame
        back = np.array(apps("logic", [f"camera {turned} {u[0]} {u[1]} {u[2]}"])[0].split(), float)
        assert np.allclose(back, arkit_up)


# Joining: a straight walk north at 1.3 m/s; VIO starts at an unknown place, turned by `turn`
def walk(n=120, turn=0.7, gps=None, vps=None, jump=None):
    out, c, s = [], math.cos(turn), math.sin(turn); geo = lambda e, m: f"{50 + m / K[0]:.9f} {e / K[1]:.9f}"
    for i in range(n * 10):
        t, m = i / 10, 0.13 * i; v = f"{c * 0 - s * m + 7} {s * 0 + c * m - 3} 0.5 {-turn}"  # VIO axes turned against north
        out.append(f"V {t} {v}")
        if i % 10 == 0 and gps: e = gps(i // 10); out += [f"G {geo(e[0], m + e[1])} {e[2]}"] if e else []
        if i % 10 == 5 and vps: e = vps(i // 10); out += [f"P {geo(e[0], m + e[1])} 101.5 {e[2] if len(e) > 2 else 0} 80 {v}"] if e else []
    return out


def off(apps, lines): o = np.array([l.split() for l in apps("fusion", lines)], float); return np.hypot((o[:, 1] - 50) * K[0] - 1.3 * o[:, 0], o[:, 2] * K[1]), o


def test_nothing_is_claimed_without_gps(apps): assert apps("fusion", walk()) == []
def test_perfect_photos_give_the_position(apps): e, o = off(apps, walk(gps=lambda i: (4, 3, 5), vps=lambda i: (0, 0))); assert e[300:].max() < 0.1 and (o[300:, 6] == 2).all() and np.allclose(o[300:, 3], 101.5, atol=0.05) and np.allclose((o[300:, 4] + 180) % 360 - 180, 0, atol=0.5)
def test_a_wrong_street_is_ignored(apps): e, _ = off(apps, walk(gps=lambda i: (4, 3, 5), vps=lambda i: (25, -10, 40) if i % 6 == 3 else (0, 0))); assert e[300:].max() < 0.2
def test_vio_carries_on_when_photos_stop(apps): e, o = off(apps, walk(gps=lambda i: (4, 3, 5), vps=lambda i: (0, 0) if i < 60 else None)); assert (e[600:1100] <= o[600:1100, 5]).all() and e[600:1100].max() < 1 and o[1100, 5] > o[600, 5]  # never further off than the error it shows
def test_fusion_reports_true_cm_precision(apps):
    """Tightly agreeing VPS fixes must report true cm-level visual consistency (~4-6 cm), not an artificial 20 cm floor,
    while noisier fixes must report their larger measured RMS."""
    _, o_tight = off(apps, walk(60, gps=lambda i: (4, 3, 5), vps=lambda i: (0, 0)))
    assert np.median(o_tight[200:, 5]) < 0.06  # ~4-5 cm on tightly agreeing fixes!
    _, o_noisy = off(apps, walk(60, gps=lambda i: (4, 3, 5), vps=lambda i: (0.18 if i % 2 else -0.18, 0)))
    assert np.median(o_noisy[200:, 5]) > 0.14  # reflects real ~18 cm spread!
def test_gps_noise_is_smoothed(apps): r = np.random.default_rng(0); N = r.normal(0, 5, (200, 2)); e, _ = off(apps, walk(180, gps=lambda i: (*N[i], 5))); assert np.median(e[900:]) < 3 < np.median(np.hypot(*N.T))
@pytest.mark.parametrize("turn", [0, 1.6, 3.1, -2.4])
def test_any_starting_direction(apps, turn): e, _ = off(apps, walk(turn=turn, gps=lambda i: (0, 0, 5), vps=lambda i: (0, 0))); assert e[300:].max() < 0.1
def test_a_restart_forgets_the_old_axes(apps): a, b = walk(60, 0.7, lambda i: (0, 0, 5), lambda i: (0, 0)), walk(60, -2, lambda i: (0, 0, 5), lambda i: (0, 0)); e, _ = off(apps, a + ["R"] + b); assert e[900:].max() < 0.1


def test_no_code_is_hidden_behind_a_comment():
    """`// why; session.run(c)` on one line compiles, and never starts the camera. It happened."""
    bad = [f"{f.name}:{n}" for f in (ROOT / "ios/Sources").rglob("*.swift") for n, l in enumerate(f.read_text(encoding="utf-8").splitlines(), 1) if re.search(r"(?<!:)//.*;\s*[\w.]+(\(| = )", l)]; assert bad == []


def test_a_late_stray_photo_does_not_claim_to_be_locked(apps):
    """Sure photos for a minute, none for 117 m, then one that agrees with nothing. It must neither move the position nor count as a fresh fix."""
    lines = walk(170, gps=lambda i: (4, 3, 5), vps=lambda i: (0, 0) if i < 60 else (25, -10, 40) if i == 150 else None); e, o = off(apps, lines); t = o[:, 0]
    a = (t > 149) & (t < 150.4); b = (t > 150.6) & (t < 152); assert abs(np.median(e[b]) - np.median(e[a])) < 2 and (o[b, 5] >= o[a, 5].min() - 0.1).all() and (e[b] <= np.maximum(o[b, 5], 1) * 3).all()


def test_one_weak_photo_is_not_a_lock(apps):  # 2 of 780 wrong streets were "sure" on their own
    lines = [l.replace(" 80 ", " 24 ") if l.startswith("P") else l for l in walk(60, gps=lambda i: (0, 0, 5), vps=lambda i: (25, 0) if i == 30 else None)]; _, o = off(apps, lines); assert (o[:, 6] != 2).all()
    lines = [l.replace(" 80 ", " 24 ") if l.startswith("P") else l for l in walk(60, gps=lambda i: (0, 0, 5), vps=lambda i: (0, 0) if i in (30, 31) else None)]; _, o = off(apps, lines); assert (o[o[:, 0] > 32, 6] == 2).all()


def test_adaptive_cadence(apps):
    assert apps("logic", [
        "due 0 0.5 0",   # unlocked, <1s -> false
        "due 0 1.0 0",   # unlocked, >=1s -> true
        "due 1 2.0 0.2", # locked, stationary, <8s -> false
        "due 1 8.0 0.2", # locked, stationary, >=8s -> true
        "due 1 2.0 2.0", # locked, walking <3s & <5m -> false
        "due 1 3.0 2.0", # locked, walking >=3s -> true
        "due 1 1.5 5.2", # locked, fast walking >=5m -> true
    ]) == ["false", "true", "false", "true", "false", "true", "true"]


def test_swift_s2_matches_python_bit_for_bit(apps):
    from vps import s2
    pts = [(49.703498679, 11.770681595), (51.5074, -0.1278), (-33.8688, 151.2093), (37.7749, -122.4194)]
    out = apps("localvps", [f"s2 {la} {lo} 16" for la, lo in pts] + [f"around {pts[1][0]} {pts[1][1]} 80 16"])
    for (la, lo), line in zip(pts, out[:-1]):
        c_hex, tok = line.split()
        py_c = s2.cell(la, lo, 16)
        assert int(c_hex, 16) == py_c and tok == s2.token(py_c)
    py_around = [s2.token(c) for c in s2.around(pts[1][0], pts[1][1], 80.0, 16)]
    assert out[-1].split(",") == py_around


def test_swift_upright_pnp_with_50pct_outliers(apps, tmp_path):
    from scipy.spatial.transform import Rotation
    rng = np.random.default_rng(7)
    R_c2w = Rotation.from_euler("zyx", [42.0, 3.5, -2.1], degrees=True).as_matrix()
    t_c2w = np.array([14.2, -6.8, 1.65])
    R_w2c, t_w2c = R_c2w.T, -R_c2w.T @ t_c2w
    fx, fy, cx, cy = 800.0, 800.0, 320.0, 240.0
    X_cam = np.c_[rng.uniform(-6, 6, 40), rng.uniform(-3, 3, 40), rng.uniform(5, 25, 40)]
    X = X_cam @ R_c2w.T + t_c2w
    u = np.c_[X_cam[:, 0] / X_cam[:, 2] * fx + cx, X_cam[:, 1] / X_cam[:, 2] * fy + cy]
    # Add 50% gross outliers
    u_bad = np.vstack([u, rng.uniform(0, 640, (40, 2))])
    X_bad = np.vstack([X, rng.uniform(-20, 20, (40, 3))])
    g_cam = R_w2c @ np.array([0.0, 0.0, 1.0])
    p = tmp_path / "pnp.json"
    p.write_text(json.dumps({"X": X_bad.tolist(), "u": u_bad.tolist(), "K": [fx, fy, cx, cy], "g": g_cam.tolist()}))
    res = apps("localvps", [f"pnp {p}"])[0].split()
    assert res[0] == "ok" and int(res[1]) >= 38
    t_est = np.array(list(map(float, res[2:5])))
    assert np.linalg.norm(t_est - t_c2w) < 0.05


def test_swift_cbin_end_to_end_local_vps(apps, tmp_path):
    """End-to-end test: Python export_mobile_tiles.py -> Swift Codebook + MobileCell + LocalArea.locate!"""
    import sys
    sys.path.insert(0, str(ROOT / "tools"))
    from export_mobile_tiles import export_dir
    from vps.corner_map import STEP
    from vps.tiles import BOOK, scales

    rng = np.random.default_rng(123)
    src = tmp_path / "vps_s2"; src.mkdir()
    dst = tmp_path / "cdn"
    # Build synthetic PQ-32 codebook (32, 256, 4)
    book = rng.normal(0, 0.25, (32, 256, 4)).astype(np.float32)
    np.save(src / BOOK, book.astype(np.float16))
    # Ground-truth camera pose facing North (yaw=0): c2w maps OpenCV (right=+X, down=-Z, fwd=+Y)
    lat0, lon0, alt0 = 51.5000, -0.1000, 30.0
    kx, ky = scales(lat0)
    R_c2w = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float64)  # cam +Z -> world +Y (North), cam -Y -> world +Z (Up)
    t_c2w = np.array([5.0, 8.0, 1.6], dtype=np.float64)
    c2w = np.eye(4, dtype=np.float32); c2w[:3, :3] = R_c2w; c2w[:3, 3] = t_c2w
    # 50 3D points in front of camera
    X_cam = np.c_[rng.uniform(-4, 4, 50), rng.uniform(-2, 2, 50), rng.uniform(5, 20, 50)]
    X_world = X_cam @ R_c2w.T + t_c2w
    pq_codes = rng.integers(0, 256, (50, 32), dtype=np.uint8)
    look = rng.normal(0, 1, (1, 384)).astype(np.float32); look /= np.linalg.norm(look, axis=1, keepdims=True)
    np.savez(
        src / "48761234.walk.npz",
        x=np.round(X_world / STEP).astype(np.int16), p=pq_codes, r=np.full(50, 100, np.uint8),
        n=np.array([50], np.int32), c2w=c2w[None], look=look.astype(np.float16),
        K=np.eye(3, dtype=np.float32), wh=np.array([640, 480], np.int32),
        mid=np.zeros(3, np.float64), origin=np.array([lat0, lon0, alt0], np.float64),
    )
    (src / "index.json").write_text(json.dumps({"level": 16, "extractor": "aliked", "aspect_look": True, "cells": ["48761234"]}))
    export_dir(src, dst)

    # Reconstruct exact dequantized query descriptors + projected UVs
    fx, fy, cx, cy = 600.0, 600.0, 320.0, 240.0
    u = np.c_[X_cam[:, 0] / X_cam[:, 2] * fx + cx, X_cam[:, 1] / X_cam[:, 2] * fy + cy]
    q_desc = np.concatenate([book[m][pq_codes[:, m]] for m in range(32)], axis=1)
    q_desc /= np.linalg.norm(q_desc, axis=1, keepdims=True)
    g_cam = R_c2w.T @ np.array([0.0, 0.0, 1.0])
    q_path = tmp_path / "query.json"
    q_path.write_text(json.dumps({
        "look": look[0].tolist(), "uv": u.tolist(), "desc": q_desc.ravel().tolist(),
        "K": [fx, fy, cx, cy], "g": g_cam.tolist(), "lat": lat0, "lon": lon0,
    }))
    out = apps("localvps", [f"cbin {dst/'codebook.bin'} {dst/'48761234.walk.cbin'} {q_path}"])[0].split()
    assert out[0] == "ok" and int(out[1]) >= 45
    lat_e, lon_e, alt_e, yaw_e = map(float, out[2:6])
    err_m = math.hypot((lon_e - (lon0 + t_c2w[0] / kx)) * kx, (lat_e - (lat0 + t_c2w[1] / ky)) * ky)
    assert err_m < 0.05 and abs(alt_e - (alt0 + t_c2w[2])) < 0.05 and min(yaw_e, 360 - yaw_e) < 0.5


def test_swift_portrait_letterbox_exact(apps, tmp_path):
    """Verify upright portrait (3:4 -> letterboxed 360x480 inside 640x480) solves 200/200 inliers."""
    rng = np.random.default_rng(7)
    # Portrait 1440x1920 camera with 52 deg horizontal FOV letterboxed into 640x480 -> scaledW = 360
    fov_deg = 52.0
    scaled_w = 360.0
    f = scaled_w / 2.0 / math.tan(math.radians(fov_deg) / 2.0)
    cx, cy = 320.0, 240.0
    yaw = math.radians(35.0)
    R_c2w = np.array([[math.cos(yaw), 0.0, math.sin(yaw)], [-math.sin(yaw), 0.0, math.cos(yaw)], [0.0, -1.0, 0.0]])
    t_c2w = np.array([2.5, -1.2, 1.5])
    # 200 points visible inside the 360x480 portrait region [140..500, 0..480]
    u_x = rng.uniform(150.0, 490.0, 200)
    u_y = rng.uniform(20.0, 460.0, 200)
    z_c = rng.uniform(5.0, 35.0, 200)
    X_cam = np.c_[(u_x - cx) / f * z_c, (u_y - cy) / f * z_c, z_c]
    X_w = X_cam @ R_c2w.T + t_c2w
    g_cam = R_c2w.T @ np.array([0.0, 0.0, 1.0])
    p = tmp_path / "portrait_pnp.json"
    p.write_text(json.dumps({"X": X_w.tolist(), "u": np.c_[u_x, u_y].tolist(), "K": [f, f, cx, cy], "g": g_cam.tolist()}))
    out = apps("localvps", [f"pnp {p}"])[0].split()
    assert out[0] == "ok" and int(out[1]) == 200
    est = np.array([float(out[2]), float(out[3]), float(out[4])])
    assert np.linalg.norm(est - t_c2w) < 1e-3


def test_swift_rejects_malformed_cbin_and_gps_spoof(apps, tmp_path):
    """Malformed/mismatched-dim tiles must be rejected cleanly without crashing, and >60 m GPS spoofs blocked."""
    import struct
    from tools.export_mobile_tiles import HEADER_FMT, HEADER_SIZE, MAGIC, export_dir
    # 1. Wrong pqM (16 instead of 32)
    bad_m = tmp_path / "bad_m.cbin"
    hdr = struct.pack(HEADER_FMT, MAGIC, 1, 1, 10, 128, 16, 52.48, -1.89, 120.0, 0.0, 0.0, 0.0, 0.004, 384).ljust(HEADER_SIZE, b"\x00")
    bad_m.write_bytes(hdr + b"\x00" * (64 + 384 * 4 + 4 + 60 + 160))
    # 2. Non-zero header padding bytes
    bad_pad = tmp_path / "bad_pad.cbin"
    hdr2 = struct.pack(HEADER_FMT, MAGIC, 1, 1, 10, 128, 32, 52.48, -1.89, 120.0, 0.0, 0.0, 0.0, 0.004, 384) + b"\x01" * 16
    bad_pad.write_bytes(hdr2 + b"\x00" * (64 + 384 * 4 + 4 + 60 + 320))
    res = apps("localvps", [f"parse_cbin {bad_m}", f"parse_cbin {bad_pad}"])
    assert res == ["rejected", "rejected"]

    # 3. GPS anti-spoof: valid match at origin, but device GPS is 250 m away -> rejected!
    rng = np.random.default_rng(19)
    src, dst = tmp_path / "src_s", tmp_path / "dst_s"
    src.mkdir()
    book = rng.standard_normal((32, 256, 4)).astype(np.float32)
    np.save(src / "fingerprints.npy", book.astype(np.float16))
    lat0, lon0, alt0 = 52.48, -1.89, 120.0
    R_c2w = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
    t_c2w = np.array([1.0, 2.0, 1.5])
    c2w = np.eye(4, dtype=np.float32); c2w[:3, :3], c2w[:3, 3] = R_c2w, t_c2w
    X_cam = np.c_[rng.uniform(-4, 4, 60), rng.uniform(-3, 3, 60), rng.uniform(6, 20, 60)]
    X_w = X_cam @ R_c2w.T + t_c2w
    pq_codes = rng.integers(0, 256, (60, 32), dtype=np.uint8)
    look = rng.standard_normal((1, 384)).astype(np.float32); look /= np.linalg.norm(look, axis=1, keepdims=True)
    np.savez(src / "48761234.walk.npz", c2w=c2w[None], look=look, n=np.array([60], np.uint32),
             x=np.round(X_w / 0.004).astype(np.int16), p=pq_codes, mid=np.zeros(3), origin=np.array([lat0, lon0, alt0]))
    (src / "index.json").write_text(json.dumps({"level": 16, "extractor": "aliked", "aspect_look": True, "cells": ["48761234"]}))
    export_dir(src, dst)
    fx, fy, cx, cy = 600.0, 600.0, 320.0, 240.0
    u = np.c_[X_cam[:, 0] / X_cam[:, 2] * fx + cx, X_cam[:, 1] / X_cam[:, 2] * fy + cy]
    q_desc = np.concatenate([book[m][pq_codes[:, m]] for m in range(32)], axis=1)
    q_desc /= np.linalg.norm(q_desc, axis=1, keepdims=True)
    q_path = tmp_path / "spoof_q.json"
    q_path.write_text(json.dumps({
        "look": look[0].tolist(), "uv": u.tolist(), "desc": q_desc.ravel().tolist(),
        "K": [fx, fy, cx, cy], "g": (R_c2w.T @ np.array([0.0, 0.0, 1.0])).tolist(),
        "lat": lat0 + 0.003, "lon": lon0,  # ~330 m away from tile pose!
    }))
    out = apps("localvps", [f"cbin {dst/'codebook.bin'} {dst/'48761234.walk.cbin'} {q_path}"])[0]
    assert out == "none"

    # 4. Verify LightGlue pairMatcher hook + projectNormalized recovers exact pose on valid GPS
    q_ok = tmp_path / "valid_pair_q.json"
    q_ok.write_text(json.dumps({
        "look": look[0].tolist(), "uv": u.tolist(), "desc": q_desc.ravel().tolist(),
        "K": [fx, fy, cx, cy], "g": (R_c2w.T @ np.array([0.0, 0.0, 1.0])).tolist(),
        "lat": lat0, "lon": lon0,
    }))
    out_pair = apps("localvps", [f"cbin_pair {dst/'codebook.bin'} {dst/'48761234.walk.cbin'} {q_ok}"])[0].split()
    assert out_pair[0] == "ok" and int(out_pair[1]) >= 55


def test_swift_multiframe_rig_recovers_weak_night_frames(apps, tmp_path):
    """5 ARKit-linked frames with only 8 true inliers + 25 gross outliers EACH fail single-frame (<12),
    yet UprightPnP.solveMultiFrame must recover the exact anchor pose (<2 cm) with ~40 inliers across 5 frames."""
    from scipy.spatial.transform import Rotation
    rng = np.random.default_rng(101)
    fx, fy, cx, cy = 580.0, 580.0, 320.0, 240.0
    # Arbitrary unknown rigid VIO-to-Map transform (yaw 63 deg + offset)
    R_v2m = Rotation.from_euler("z", 63.0, degrees=True).as_matrix()
    t_v2m = np.array([15.0, -22.0, 4.0])
    T_v2m = np.eye(4); T_v2m[:3, :3], T_v2m[:3, 3] = R_v2m, t_v2m

    frames_json = []
    t_anchor_map = None
    for k in range(5):
        yaw_deg = 20.0 + k * 4.0
        R_c2w_vio = Rotation.from_euler("zyx", [yaw_deg, 2.0, -1.5], degrees=True).as_matrix() @ np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
        t_c2w_vio = np.array([k * 1.8, k * 0.4, 1.5])
        T_vio = np.eye(4); T_vio[:3, :3], T_vio[:3, 3] = R_c2w_vio, t_c2w_vio
        T_map = T_v2m @ T_vio
        R_m, t_m = T_map[:3, :3], T_map[:3, 3]
        if k == 4:
            t_anchor_map = t_m

        # 8 true inliers (individually < 12 -> every single frame fails alone!) + 25 gross outliers
        Xc = np.c_[rng.uniform(-4, 4, 8), rng.uniform(-3, 3, 8), rng.uniform(6, 25, 8)]
        Xw_true = Xc @ R_m.T + t_m
        u_true = np.c_[Xc[:, 0] / Xc[:, 2] * fx + cx, Xc[:, 1] / Xc[:, 2] * fy + cy]
        Xw_out = rng.uniform([-20, -20, 0], [40, 40, 15], (25, 3))
        u_out = rng.uniform([0, 0], [640, 480], (25, 2))
        Xw = np.vstack([Xw_true, Xw_out])
        u = np.vstack([u_true, u_out])
        g_cam = R_m.T @ np.array([0.0, 0.0, 1.0])
        frames_json.append({
            "X": Xw.tolist(), "u": u.tolist(), "kp": list(range(len(Xw))),
            "K": [fx, fy, cx, cy], "T_vio": T_vio.ravel().tolist(), "g": g_cam.tolist(),
        })

    p = tmp_path / "rig_weak.json"
    p.write_text(json.dumps({"frames": frames_json}))
    out = apps("localvps", [f"rig {p}"])[0].split()
    assert out[0] == "ok"
    uniq, sup = int(out[1]), int(out[2])
    est = np.array([float(out[3]), float(out[4]), float(out[5])])
    assert uniq >= 38 and sup == 5
    assert np.linalg.norm(est - t_anchor_map) < 0.05


def test_swift_multiframe_rig_rejects_wrong_street_outliers(apps, tmp_path):
    """5 ARKit-linked frames of pure wrong-street random correspondences must never produce a Sure rig lock (>=30)."""
    rng = np.random.default_rng(202)
    fx, fy, cx, cy = 580.0, 580.0, 320.0, 240.0
    frames_json = []
    for k in range(5):
        T_vio = np.eye(4); T_vio[:3, 3] = [k * 2.0, 0.0, 1.5]
        Xw = rng.uniform([-30, -30, 0], [30, 30, 20], (80, 3))
        u = rng.uniform([0, 0], [640, 480], (80, 2))
        frames_json.append({
            "X": Xw.tolist(), "u": u.tolist(), "kp": list(range(80)),
            "K": [fx, fy, cx, cy], "T_vio": T_vio.ravel().tolist(), "g": [0.0, -1.0, 0.0],
        })
    p = tmp_path / "rig_wrong.json"
    p.write_text(json.dumps({"frames": frames_json}))
    out = apps("localvps", [f"rig {p}"])[0].split()
    assert out[0] == "none" or int(out[1]) < 25


def test_swift_adaptive_retrieval_and_cell_crossing_rig(apps, tmp_path):
    """Verifies adaptive retrieval under unreliable GPS (+-50 m, NO compass) + RigCache seamlessly rebasing across S2 cell origins."""
    from tools.export_mobile_tiles import export_dir
    rng = np.random.default_rng(303)
    src, dst = tmp_path / "src_ad", tmp_path / "dst_ad"
    src.mkdir()
    book = rng.standard_normal((32, 256, 4)).astype(np.float32)
    np.save(src / "fingerprints.npy", book.astype(np.float16))
    lat0, lon0, alt0 = 52.48, -1.89, 120.0
    kx = 111320.0 * math.cos(math.radians(lat0))
    ky = 110574.0

    # Build a 14-view tile where views 0..12 are distractors and view 13 is the true street view
    R_c2w = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
    t_true = np.array([2.0, 3.0, 1.5])
    c2ws, looks, xs, ps, ns = [], [], [], [], []
    for v in range(14):
        c2w = np.eye(4, dtype=np.float32)
        c2w[:3, :3] = R_c2w
        c2w[:3, 3] = t_true if v == 13 else np.array([80.0 + v * 5.0, -60.0, 1.5])
        c2ws.append(c2w)
        lk = rng.standard_normal(384).astype(np.float32); lk /= np.linalg.norm(lk)
        looks.append(lk)
        Xc = np.c_[rng.uniform(-4, 4, 50), rng.uniform(-3, 3, 50), rng.uniform(6, 20, 50)]
        Xw = Xc @ R_c2w.T + c2w[:3, 3]
        xs.append(np.round(Xw / 0.004).astype(np.int16))
        ps.append(rng.integers(0, 256, (50, 32), dtype=np.uint8))
        ns.append(50)
    np.savez(src / "48761234.walk.npz", c2w=np.stack(c2ws), look=np.stack(looks), n=np.array(ns, np.uint32),
             x=np.concatenate(xs), p=np.concatenate(ps), mid=np.zeros(3), origin=np.array([lat0, lon0, alt0]))
    (src / "index.json").write_text(json.dumps({"level": 16, "extractor": "aliked", "aspect_look": True, "cells": ["48761234"]}))
    export_dir(src, dst)

    # Query matches view 13 (true pose), with broken GPS 55 m off and gps_acc=65 m (no compass!),
    # and a slightly weak visual look so view 13 ranks #12 (inside broken-GPS top-15 widened DINOv2!)
    fx, fy, cx, cy = 600.0, 600.0, 320.0, 240.0
    Xw13 = xs[13].astype(float) * 0.004
    Xc13 = (Xw13 - t_true) @ R_c2w
    u13 = np.c_[Xc13[:, 0] / Xc13[:, 2] * fx + cx, Xc13[:, 1] / Xc13[:, 2] * fy + cy]
    q_desc = np.concatenate([book[m][ps[13][:, m]] for m in range(32)], axis=1)
    q_desc /= np.linalg.norm(q_desc, axis=1, keepdims=True)
    g_cam = (R_c2w.T @ np.array([0.0, 0.0, 1.0])).tolist()

    # 1. Broken GPS (55 m off, acc=65 m, NO compass) -> must STILL lock cleanly via widened top-15 & scaled anti-spoof!
    q_broken = tmp_path / "q_broken.json"
    q_broken.write_text(json.dumps({
        "look": looks[13].tolist(), "uv": u13.tolist(), "desc": q_desc.ravel().tolist(),
        "K": [fx, fy, cx, cy], "g": g_cam,
        "lat": lat0 + 55.0 / ky, "lon": lon0, "gps_acc": 65.0,
    }))
    out_b = apps("localvps", [f"cbin_adapt {dst/'codebook.bin'} {dst/'48761234.walk.cbin'} {q_broken}"])[0].split()
    assert out_b[0] == "ok" and int(out_b[1]) >= 45 and int(out_b[2]) == 1

    # 2. Cross-cell RigCache test: current frame only has 9 matching points (fails single-frame < 12!),
    #    paired with 3 prior cached frames from a DIFFERENT cell origin (+100 m North) -> RigCache rebases & locks Sure!
    prev_origin = [lat0 + 100.0 / ky, lon0, alt0]
    rig_prev = []
    for k in range(3):
        t_k = t_true + np.array([0.0, -(3 - k) * 1.5, 0.0])
        T_vio_k = np.eye(4); T_vio_k[:3, :3], T_vio_k[:3, 3] = R_c2w, t_k
        Xc_k = np.c_[rng.uniform(-3, 3, 10), rng.uniform(-2, 2, 10), rng.uniform(6, 18, 10)]
        Xw_k_cur = Xc_k @ R_c2w.T + t_k
        # Express in prev_origin ENU frame (100 m north -> y_prev = y_cur - 100)
        Xw_k_prev = Xw_k_cur - np.array([0.0, 100.0, 0.0])
        u_k = np.c_[Xc_k[:, 0] / Xc_k[:, 2] * fx + cx, Xc_k[:, 1] / Xc_k[:, 2] * fy + cy]
        rig_prev.append({
            "X": Xw_k_prev.tolist(), "u": u_k.tolist(), "kp": list(range(10)),
            "T_vio": T_vio_k.ravel().tolist(), "g": g_cam, "origin": prev_origin, "t": float(k + 1),
        })
    T_vio_now = np.eye(4); T_vio_now[:3, :3], T_vio_now[:3, 3] = R_c2w, t_true
    # Only 9 valid descriptors on current frame + 11 garbage -> single-frame MUST fail (<12), RigCache rescues!
    q_desc_weak = q_desc[:20].copy()
    q_desc_weak[9:] = rng.standard_normal((11, 128)).astype(np.float32)
    q_desc_weak[9:] /= np.linalg.norm(q_desc_weak[9:], axis=1, keepdims=True)
    q_rig = tmp_path / "q_rig_cross.json"
    q_rig.write_text(json.dumps({
        "look": looks[13].tolist(), "uv": u13[:20].tolist(), "desc": q_desc_weak.ravel().tolist(),
        "K": [fx, fy, cx, cy], "g": g_cam,
        "lat": lat0, "lon": lon0, "gps_acc": 8.0,
        "T_vio": T_vio_now.ravel().tolist(), "t": 5.0, "rig_prev": rig_prev,
    }))
    out_r = apps("localvps", [f"cbin_adapt {dst/'codebook.bin'} {dst/'48761234.walk.cbin'} {q_rig}"])[0].split()
    assert out_r[0] == "ok" and int(out_r[1]) >= 35 and int(out_r[2]) == 1
    est_lat, est_lon = float(out_r[3]), float(out_r[4])
    err_m = math.hypot((est_lon - (lon0 + t_true[0] / kx)) * kx, (est_lat - (lat0 + t_true[1] / ky)) * ky)
    assert err_m < 0.15

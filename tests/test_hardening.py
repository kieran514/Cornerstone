"""Regression tests for edge-case hardening: Huber DEM fusion on bridges, dynamic PF histogram bounds,
mixed-camera S2 Area intrinsics, LRU Area cache eviction, antimeridian/polar S2 queries, zero-corner cells,
sky/bonnet-masked LoopMap chaining, and aspect-preserving DINOv2 resizing."""
import json
import numpy as np
import pytest
import torch
import schemas as sc
from vps import s2


def test_demfuse_cauchy_resists_bridge_drop():
    from demfuse import fuse
    n = 300
    ds = np.full(n - 1, 2.0)
    true_z = np.linspace(0.0, 6.0, n)
    dz = np.diff(true_z)
    h = true_z + 50.0
    # Simulate a 60 m river bridge where bare-earth DTM drops by 12 m
    h[110:140] -= 12.0
    z_l2 = fuse(dz, ds, h, sd=0.3, corr=5.0, robust=None)
    z_rob = fuse(dz, ds, h, sd=0.3, corr=5.0, robust=3.0)
    z_l2 += np.median(h - z_l2)
    z_rob += np.median(h - z_rob)
    err_l2 = np.max(np.abs(z_l2[110:140] - (true_z[110:140] + 50.0)))
    err_rob = np.max(np.abs(z_rob[110:140] - (true_z[110:140] + 50.0)))
    assert err_rob < 0.5 and err_rob < err_l2 / 10, f"L2 err={err_l2:.2f} m, Cauchy err={err_rob:.2f} m"


def test_navpf_dynamic_histogram_avoids_wall_peak():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for navpf3.Tracker.estimate")
    import navpf3 as nf
    t = nf.Tracker.__new__(nf.Tracker)
    rng = np.random.default_rng(0)
    # Cloud centered at (+250 m, -220 m): well outside the old fixed [-160, 160] m box
    n = 20_000
    px = rng.normal(250.0, 2.0, n)
    py = rng.normal(-220.0, 2.0, n)
    yaw = rng.normal(45.0, 1.0, n) % 360
    logs = np.zeros(n)
    p = torch.tensor(np.vstack([px, py, yaw, logs]), dtype=torch.float32, device="cuda")
    w = torch.full((n,), 1.0 / n, dtype=torch.float32, device="cuda")
    xy, est_yaw, _, share = t.estimate(p, w)
    assert abs(xy[0] - 250.0) < 1.0 and abs(xy[1] + 220.0) < 1.0
    assert abs((est_yaw - 45.0 + 180) % 360 - 180) < 2.0
    assert share > 0.60


def test_s2_around_antimeridian_and_high_latitude():
    cells_anti = s2.around(0.0, 179.9999, 60.0, 16)
    assert len(cells_anti) >= 2
    # Verify circular mean longitudes span both sides of +/-180
    lons = [np.degrees(np.arctan2(np.mean(np.sin(np.radians([p[1] for p in s2.corners(c)]))), np.mean(np.cos(np.radians([p[1] for p in s2.corners(c)]))))) for c in cells_anti]
    assert any(lo > 179.0 for lo in lons) and any(lo < -179.0 for lo in lons)
    cells_polar = s2.around(89.9, 10.0, 60.0, 16)
    assert len(cells_polar) >= 1


def test_zero_corner_view_allowed_in_mapcell(tmp_path):
    c = dict(
        x=np.zeros((5, 3), np.int16),
        d=np.zeros((5, 256), np.int8),
        r=np.zeros(5, np.uint8),
        n=np.array([5, 0], np.int32),
        c2w=np.tile(np.eye(4, dtype=np.float32), (2, 1, 1)),
        look=np.zeros((2, 384), np.float16),
        K=np.diag([400.0, 400.0, 1.0]).astype(np.float32),
        wh=np.array([1280, 720], np.int32),
        mid=np.zeros(3, np.float32),
        origin=np.array([50.0, 0.5, 100.0], np.float32),
    )
    f = tmp_path / "cell.npz"
    np.savez(f, **c)
    loaded = sc.MapCell.load(f)
    assert list(loaded.n) == [5, 0]


def test_mixed_camera_area_preserves_per_view_intrinsics_and_lru(tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for Area/Tiles")
    from vps.tiles import Area, Tiles
    c1_id = s2.cell(50.0, 0.5, 16)
    c2_id = s2.cell(50.002, 0.5, 16)
    t1, t2 = s2.token(c1_id), s2.token(c2_id)
    assert t1 != t2

    def write_cell(path, lat, lon, K, wh):
        np.savez(
            path,
            x=np.array([[0, 0, 2500]], np.int16),  # z = 10 m
            d=np.ones((1, 256), np.int8),
            r=np.array([100], np.uint8),
            n=np.array([1], np.int32),
            c2w=np.eye(4, dtype=np.float32)[None],
            look=np.ones((1, 384), np.float16),
            K=np.asarray(K, np.float32),
            wh=np.asarray(wh, np.int32),
            mid=np.zeros(3, np.float32),
            origin=np.array([lat, lon, 100.0], np.float32),
        )

    K_dash = np.array([[900, 0, 640], [0, 900, 360], [0, 0, 1]], float)
    K_phone = np.array([[1500, 0, 480], [0, 1500, 640], [0, 0, 1]], float)
    f1, f2 = tmp_path / f"{t1}.npz", tmp_path / f"{t2}.npz"
    write_cell(f1, 50.0, 0.5, K_dash, (1280, 720))
    write_cell(f2, 50.002, 0.5, K_phone, (960, 1280))
    area = Area([f1, f2], eyes=None)
    assert area.Ks.shape == (2, 3, 3) and area.whs.shape == (2, 2)
    assert np.allclose(area.Ks[0], K_dash) and np.allclose(area.Ks[1], K_phone)
    assert tuple(area.whs[0]) == (1280, 720) and tuple(area.whs[1]) == (960, 1280)
    # Reproject view 1's own corner (straight ahead at z=10 m) -> must hit view 1's principal point (480, 640), NOT view 0's (640, 360)
    u, ok = area.drawn(np.array([1]), ref=1, wide=1)
    assert ok[0] and np.allclose(u[0], [480.0, 640.0], atol=1.0)

    # Verify bounded LRU cache eviction in Tiles
    (tmp_path / "index.json").write_text(json.dumps(dict(kind="corners in S2 cells", level=16, cells=sorted([t1, t2]))))
    tiles = Tiles.__new__(Tiles)
    tiles.dir = tmp_path
    tiles.I = dict(level=16, cells=[t1, t2])
    tiles.have = {t1, t2}
    tiles.eyes = None
    tiles.kept = __import__("collections").OrderedDict()
    tiles.max_areas = 1
    tiles.sturdy = None
    a1 = tiles.area(50.0, 0.5, 5.0)
    a2 = tiles.area(50.002, 0.5, 5.0)
    assert a1 is not None and a2 is not None and len(tiles.kept) == 1


def test_loopmap_chain_ignores_corrupted_bonnet_and_sky_depth(tmp_path):
    from loopmap_chain import chain
    from scipy.spatial.transform import Rotation
    # Two overlapping chunks with true depth scale ratio 2.0, but bottom 15% (bonnet) & top 10% (sky) corrupted by 10x
    k0 = np.arange(0, 40, 4)
    k1 = np.arange(20, 60, 4)
    eye = np.tile(np.eye(4, dtype=np.float32), (10, 1, 1))
    d0 = np.full((10, 100, 100), 10.0, np.float32)
    d1 = np.full((10, 100, 100), 5.0, np.float32)
    # Corrupt sky (rows 0..14) and bonnet (rows 80..99) in chunk 1
    d1[:, :15, :] = 50.0
    d1[:, 80:, :] = 0.5
    np.savez(tmp_path / "chunk_000.npz", frames=k0, poses=eye, depth=d0, size=[100, 100])
    np.savez(tmp_path / "chunk_001.npz", frames=k1, poses=eye, depth=d1, size=[100, 100])
    out = tmp_path / "motion.npz"
    chain("bonnet", tmp_path, out)
    m = np.load(out)
    # Chunk 1 scale should be exactly 2.0 despite sky/bonnet corruption
    assert np.isclose(m["scale"][-1], 2.0, rtol=1e-4)


def test_resize_for_dino_preserves_aspect_and_patch14():
    # Import helper directly without loading SuperPoint/LightGlue
    import ast
    from pathlib import Path
    src = Path("./vps/nearby.py").read_text(encoding="utf-8")
    mod = ast.parse(src)
    fn_src = ast.get_source_segment(src, next(n for n in mod.body if isinstance(n, ast.FunctionDef) and n.name == "resize_for_dino"))
    ns = {"cv2": __import__("cv2")}
    exec(fn_src, ns)
    resize_for_dino = ns["resize_for_dino"]
    for h, w in [(720, 1280), (1440, 1920), (1920, 1080), (1080, 1920), (2048, 2448), (375, 1242)]:
        out = resize_for_dino(np.zeros((h, w, 3), np.uint8), long_side=392)
        nh, nw = out.shape[:2]
        assert nh % 14 == 0 and nw % 14 == 0 and max(nh, nw) == 392
        orig_ar, new_ar = w / h, nw / nh
        assert abs(orig_ar - new_ar) / orig_ar < 0.12


def test_commercial_and_research_schemas(tmp_path):
    import json
    import schemas as sc
    # Legacy index.json (without extractor / aspect_look) still validates as research default
    legacy = sc.MapIndex.model_validate_json(json.dumps(dict(kind="corners in S2 cells", level=16, cells=["4870b5c7"])))
    assert legacy.extractor == "superpoint" and legacy.aspect_look is False
    # Commercial index.json validates cleanly
    comm = sc.MapIndex.model_validate_json(json.dumps(dict(kind="corners in S2 cells", level=16, cells=["4870b5c7"], extractor="aliked", aspect_look=True)))
    assert comm.extractor == "aliked" and comm.aspect_look is True
    # MapCell accepts both 128-d ALIKED and 256-d SuperPoint descriptors + PQ-16/32
    K = np.array([[500.0, 0, 320.0], [0, 500.0, 240.0], [0, 0, 1.0]], np.float32)
    cell_al = sc.MapCell(
        x=np.zeros((4, 3), np.int16), d=np.ones((4, 128), np.int8), r=np.ones(4, np.uint8),
        n=np.array([4], np.int32), c2w=np.eye(4, dtype=np.float32)[None], look=np.zeros((1, 384), np.float32),
        K=K, wh=np.array([640, 480], np.int32), mid=np.zeros(3, np.float32), origin=np.array([52.5, -1.9, 100.0], np.float32),
        extractor="aliked",
    )
    assert cell_al.d.shape == (4, 128)
    # Settings accepts both legacy and commercial stack keys
    s_leg = sc.Settings(video="/tmp/a.mp4", start=0.0, seconds=None, live=False)
    assert s_leg.stack == "research" and s_leg.recon == "loopmap" and s_leg.ground == "orienternet"
    s_com = sc.Settings(video="/tmp/a.mp4", start=0.0, seconds=None, live=False, stack="commercial", recon="mapanything", ground="geom")
    assert s_com.recon == "mapanything" and s_com.ground == "geom"


def test_recording_warns_on_mid_recording_orientation_flip(tmp_path):
    import json
    import schemas as sc
    d = tmp_path / "street-2026-12-27-12-00-00"
    d.mkdir()
    (d / "video.mov").write_bytes(b"0" * 5000)
    (d / "info.json").write_text(json.dumps(dict(version=1, width=1920, height=1440, sideways=False, seconds=6.0, metres=5.0)))
    (d / "gps.csv").write_text("t,lat,lon,alt,accuracy,vertical_accuracy,speed,course\n0,52.5,-1.9,100,5,-1,-1,-1\n")
    # First 100 frames landscape (identity q=[0,0,0,1]), next 100 frames rotated 90 deg around z (q=[0,0,sin(45),cos(45)])
    lines = ["t,x,y,z,qx,qy,qz,qw,fx,fy,good"]
    s45 = float(np.sin(np.pi / 4))
    for i in range(200):
        qz, qw = (0.0, 1.0) if i < 100 else (s45, s45)
        lines.append(f"{i/30:.4f},{i*0.03:.4f},0,0,0,0,{qz:.6f},{qw:.6f},1500,1500,1")
    (d / "frames.csv").write_text("\n".join(lines) + "\n")
    bad, warn = sc.recording(d)
    assert bad == [] and any("orientation changed" in w for w in warn)


def test_parse_up_and_run_video_stack_flags(monkeypatch, tmp_path):
    import json
    from vps.phone_server import _parse_up
    v = _parse_up(json.dumps({"up": [0.0, -1.0, 0.0]}))
    assert v is not None and np.allclose(v, [0.0, -1.0, 0.0])
    assert _parse_up(json.dumps({"up": [0.0, 0.0, 0.0]})) is None
    assert _parse_up("not-json") is None
    vid = tmp_path / "demo.mp4"
    vid.write_bytes(b"0")
    import run_video
    monkeypatch.setattr("sys.argv", ["run_video.py", "--video", str(vid), "--stack", "commercial"])
    a = run_video.arguments()
    assert a.stack == "commercial" and a.recon == "mapanything" and a.ground == "autocompass"
    monkeypatch.setattr("sys.argv", ["run_video.py", "--video", str(vid), "--stack", "research", "--recon", "mapanything"])
    a2 = run_video.arguments()
    assert a2.stack == "research" and a2.recon == "mapanything" and a2.ground == "orienternet"


def test_tiles_privacy_zones_and_same_dir_dedup(tmp_path):
    import json
    from vps import tiles

    lat0, lon0 = 51.5000, -0.1000
    kx, ky = tiles.scales(lat0)
    o = {"lat0": lat0, "lon0": lon0, "alt0": 50.0, "kx": kx, "ky": ky}

    # 21 cameras spaced 10 m East (0..200 m), all facing East (+X -> c2w[:, 0, 2]=1, c2w[:, 1, 2]=0)
    N = 21
    C = np.tile(np.eye(4, dtype=np.float64), (N, 1, 1))
    C[:, 0, 2] = 1.0; C[:, 1, 2] = 0.0; C[:, 2, 2] = 0.0
    C[:, 0, 3] = np.arange(N) * 10.0

    # 1. Privacy zone centered at x=0 (radius 45 m -> drops x=0,10,20,30,40 = 5 views) + trim_ends_m=25 (drops x=0,10,20 and 180,190,200)
    zpath = tmp_path / "zones.json"
    zpath.write_text(json.dumps([{"lat": lat0, "lon": lon0, "radius_m": 45.0, "jitter_m": 0.0}]))
    zones = tiles.load_privacy_zones(zpath)
    keep, st = tiles.filter_views_privacy_and_dedup(C, o, tmp_path / "map", privacy_zones=zones, trim_ends_m=25.0)
    assert st["dropped_trim"] == 6 and st["dropped_privacy"] == 2 and st["kept"] == 13
    assert not keep[0] and not keep[4] and keep[5] and not keep[18]

    # 2. Same-direction dedup drops East-facing views within 12 m of existing East-facing cell, but KEEPS West-facing opposite pass!
    mdir = tmp_path / "map"
    mdir.mkdir()
    np.savez(mdir / "cell0.walk.npz", c2w=C[:10].astype(np.float32), origin=np.array([lat0, lon0, 50.0]), mid=np.zeros(3))
    keep_same, st_same = tiles.filter_views_privacy_and_dedup(C, o, mdir, drive="d01", dedup_m=12.0, dedup_deg=45.0)
    assert st_same["dropped_dedup"] == 11 and keep_same[11]  # 0..100 m covered (x=100 is 10 m from x=90)
    C_rev = C.copy()
    C_rev[:, 0, 2] = -1.0  # facing West (180 deg opposite!)
    keep_rev, st_rev = tiles.filter_views_privacy_and_dedup(C_rev, o, mdir, drive="rev", dedup_m=12.0, dedup_deg=45.0)
    assert st_rev["dropped_dedup"] == 0 and keep_rev.all()

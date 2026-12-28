"""The pipeline's hand-overs: each stage's files checked with the pydantic models, damage refused, and a made-up walk taken from LoopMap windows to track.csv by the real code (all but the networks)."""
import json
import numpy as np, pytest
from scipy.spatial.transform import Rotation
import schemas as sc
from conftest import ROOT


def level_cameras(xy, yaw, h=0.0):
    """Camera poses z forward, x right, y down in LoopMap-like axes for a route in metres east, north."""
    P = np.tile(np.eye(4), (len(xy), 1, 1)); P[:, :3, :3] = Rotation.from_euler("y", yaw).as_matrix(); P[:, 0, 3], P[:, 2, 3], P[:, 1, 3] = xy[:, 0], xy[:, 1], -h; return P


@pytest.fixture(scope="module")
def walk():  # 80 s at 10 photos a second with a bend
    n = 800; yaw = np.interp(np.arange(n), [0, 300, 400, n], [0, 0, 1.2, 1.2]); xy = np.cumsum(0.13 * np.c_[np.sin(yaw), np.cos(yaw)], 0); return xy, yaw, 0.02 * np.cumsum(np.full(n, 0.13))


@pytest.fixture(scope="module")
def windows(walk, tmp_path_factory):
    """LoopMap windows of 50 keyframes, half overlapping, each with its own unit, origin and direction."""
    d = tmp_path_factory.mktemp("w"); C = level_cameras(*walk); r = np.random.default_rng(0); key = np.arange(0, 800, 4); K = np.array([[420.0, 0, 256], [0, 420, 144], [0, 0, 1]], np.float32)
    for i, a in enumerate(range(0, len(key) - 25, 25)):
        k = key[a : a + 50]; unit = 10 * np.exp(-0.05 * i); W = np.linalg.inv(C[k[0]]) @ C[k]; W[:, :3, 3] /= unit; D = np.full((len(k), 72, 128), 8.0 / unit) * (1 + 0.2 * np.sin(np.arange(128) / 9)); np.savez(d / f"chunk_{i:03d}.npz", frames=k, poses=W.astype(np.float32), depth=D.astype(np.float32), K=np.repeat(K[None], len(k), 0), size=[288, 512])
    return d


def test_windows_to_track(walk, windows, tmp_path):
    from demfuse import fuse
    from loopmap_chain import chain
    from maploc.utils.geo import Projection
    from phone_recording import rescale, stretch
    import scenelib
    xy, yaw, h = walk; r = np.random.default_rng(1); [sc.Chunk.load(f) for f in sorted(windows.glob("*.npz"))]; chain("test", windows, tmp_path / "motion.npz"); m = sc.Motion.load(tmp_path / "motion.npz"); P = m.poses; n = len(P); assert n == 797
    V = np.c_[xy[:n, 0], h[:n], -xy[:n, 1]] @ Rotation.from_euler("y", 2.0).as_matrix().T + r.normal(0, 0.003, (n, 3)); f = stretch(P[:, :3, 3], V, np.ones(n, bool)); Q = rescale(P, f)
    length = np.linalg.norm(np.diff(Q[:, :3, 3], axis=0), axis=1).sum(); assert abs(length / (0.13 * (n - 1)) - 1) < 0.02  # metres now
    L, _ = scenelib.level(Q, m.keyframes); path, turn = scenelib.plan(L); at = np.arange(0, n, 20); got, heading, scale = scenelib.attach(path, turn, at, xy[at] + r.normal(0, 0.3, (len(at), 2))); assert np.median(np.hypot(*(got - xy[:n]).T)) < 0.4 and np.median(abs((heading - np.degrees(yaw[:n]) + 180) % 360 - 180)) < 2
    z = fuse(np.diff(h[:n]), np.full(n - 1, 0.13), 100 + h[:n], sd=0.3, corr=5.0) + 100; geo = Projection(50.0, 0.5).unproject(got); T = "seconds,lat,lon,height_m,heading_deg,confidence\n" + "".join(f"{i / 10:.2f},{a:.7f},{b:.7f},{q:.2f},{y:.1f},1.00\n" for i, ((a, b), q, y) in enumerate(zip(geo, z, heading))); assert sc.track(T) == []


# ---- each model: good data passes, each kind of damage is refused
def eye(n): return np.tile(np.eye(4), (n, 1, 1))
def chunk(**c): return dict(frames=np.arange(0, 20, 4), poses=eye(5), depth=np.ones((5, 72, 128), np.float32), K=np.tile(np.diag([400.0, 400, 1]), (5, 1, 1)), size=np.array([288, 512])) | c
def motion(**c): return dict(poses=eye(20), keyframes=np.arange(0, 20, 4), chunk=np.array([0, 0, 0, 1, 1]), scale=np.ones(5)) | c
def whole(**c): return dict(frame=np.arange(5), c2w=eye(5), K=np.diag([400.0, 400, 1]), stretch=np.ones(5)) | c
def cell(**c): return dict(x=np.zeros((8, 3), np.int16), d=np.zeros((8, 256), np.int8), r=np.zeros(8, np.uint8), n=np.array([5, 3]), c2w=eye(2), look=np.zeros((2, 384), np.float16), K=np.diag([400.0, 400, 1]), wh=np.array([1280, 720]), mid=np.zeros(3), origin=np.array([50.0, 0.5, 100])) | c
def nan(a): a = a.astype(float); a.flat[3] = np.nan; return a
def turned(n): a = eye(n); a[1, 0, 0] = 2; return a
def mirrored(n): a = eye(n); a[1, 0, 0] = -1; return a


@pytest.mark.parametrize("model,good", [(sc.Chunk, chunk), (sc.Motion, motion), (sc.Whole, whole), (sc.MapCell, cell)])
def test_good_files(model, good, tmp_path): np.savez(tmp_path / "a.npz", **good()); model.load(tmp_path / "a.npz")


@pytest.mark.parametrize("model,good,bad,said", [
    (sc.Chunk, chunk, dict(frames=np.array([0, 4, 4, 8, 12])), "rise"), (sc.Chunk, chunk, dict(frames=np.arange(4)), "entries"), (sc.Chunk, chunk, dict(depth=np.zeros((5, 72, 128))), "above zero"), (sc.Chunk, chunk, dict(depth=nan(np.ones((5, 72, 128)))), "nan"), (sc.Chunk, chunk, dict(poses=turned(5)), "rotation"), (sc.Chunk, chunk, dict(poses=mirrored(5)), "rotation"), (sc.Chunk, chunk, dict(K=np.zeros((5, 3, 3))), "camera matrix"),
    (sc.Motion, motion, dict(keyframes=np.arange(0, 100, 20)), "past the last"), (sc.Motion, motion, dict(chunk=np.array([1, 0, 0, 1, 1])), "order"), (sc.Motion, motion, dict(scale=np.array([1, 1, -1.0, 1, 1])), "above zero"), (sc.Motion, motion, dict(poses=eye(20)[:, :3]), "shape"), (sc.Motion, motion, dict(poses=nan(eye(20))), "nan"),
    (sc.Whole, whole, dict(c2w=eye(4)), "entries"), (sc.Whole, whole, dict(stretch=np.zeros(5)), "above zero"), (sc.Whole, whole, dict(frame=np.arange(5.0)), "type"),
    (sc.MapCell, cell, dict(n=np.array([5, 4])), "entries"), (sc.MapCell, cell, dict(d=np.zeros((8, 128), np.int8)), "shape"), (sc.MapCell, cell, dict(d=np.zeros((8, 256), np.float32)), "type"), (sc.MapCell, cell, dict(origin=np.array([500.0, 0, 0])), "latitude"), (sc.MapCell, cell, dict(photo=np.zeros(3)), "Extra")])  # a map holds no photos
def test_damaged_files_are_refused(model, good, bad, said, tmp_path):
    np.savez(tmp_path / "a.npz", **good(**bad))
    with pytest.raises(ValueError, match=said): model.load(tmp_path / "a.npz")


@pytest.mark.parametrize("drop", ["poses", "keyframes", "scale"])
def test_missing_parts_are_named(drop, tmp_path):
    d = motion(); del d[drop]; np.savez(tmp_path / "a.npz", **d)
    with pytest.raises(ValueError, match=f"{drop}: Field required"): sc.Motion.load(tmp_path / "a.npz")


HEAD = "seconds,lat,lon,height_m,heading_deg,confidence\n"
@pytest.mark.parametrize("text,ok", [("0,50,0,100,90,1\n0.1,50,0,100,90,1\n", True), ("0,50,0,100,90,1\n0,50,0,100,90,1\n", False), ("0,50,0,nan,90,1\n", False), ("0,95,0,100,90,1\n", False), ("0,50,0,100,90,1.5\n", False), ("0,50,0,100,90,1\n0.1,50", False)])
def test_track(text, ok): assert (sc.track(HEAD + text) == []) == ok


def test_a_map_folder(tmp_path):
    from vps import s2
    t = s2.token(s2.cell(50, 0.5, 16)); np.savez(tmp_path / f"{t}.npz", **cell()); I = dict(kind="corners in S2 cells", level=16, cells=[t]); (tmp_path / "index.json").write_text(json.dumps(I)); assert sc.street_map(tmp_path) == []
    np.savez(tmp_path / f"{t}.npz", **cell(origin=np.array([51.0, 0.5, 100]))); assert "another cell" in sc.street_map(tmp_path)[0]; (tmp_path / "index.json").write_text(json.dumps(I | dict(cells=["../x"]))); assert "index.json" in sc.street_map(tmp_path)[0]; (tmp_path / "index.json").write_text(json.dumps(I | dict(cells=[t, "abc"]))); assert "differ" in sc.street_map(tmp_path)[0]


@pytest.mark.parametrize("d", [dict(video="a", start=0, seconds=None, live=False), dict(video="a", start=1.5, seconds=20, live=True)])
def test_settings(d): sc.Settings.model_validate_json(json.dumps(d))


REAL = [p for p in (ROOT / "out/birmingham_auto", ROOT / "out/birmingham_auto/vps_s2") if p.exists()]
@pytest.mark.skipif(not REAL, reason="the real walk is not on this computer")
def test_the_real_walk_and_its_map():
    for p in REAL: assert [b for b in (sc.street_map(p) if (p / "index.json").exists() else sc.result(p)) if "refining tore" not in b] == []  # a known stretched piece: README


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_a_tear_is_found(axis):
    n = 300; L = eye(n); L[:, 2, 3] = np.arange(n) * 0.05; C = eye(n); C[:, 2, 3] = np.arange(n) * 0.5 * np.linspace(1, 1.05, n); m = sc.Motion(**motion(poses=L, keyframes=np.arange(5), chunk=np.zeros(5, int))); W = lambda c: sc.Whole(**whole(frame=np.arange(n), c2w=c, stretch=np.ones(n)))
    assert sc.torn(W(C), m) == []; C[151:, axis, 3] += 0.6; bad = sc.torn(W(C), m); assert len(bad) == 1 and "photos 150 to 151" in bad[0] and "0.60 m" in bad[0]

import json, sys
from pathlib import Path
import numpy as np, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from phone_recording import Recording, rescale, stretch


def walk(n=6000, seed=0):
    r = np.random.default_rng(seed); yaw = np.cumsum(r.normal(0, 0.02, n)); v = np.full(n, 0.13); v[2000:2150] = 0  # 1.3 m/s, a 15 s stop
    return np.cumsum(np.c_[np.sin(yaw) * v, 0 * v, np.cos(yaw) * v], 0)


def test_drifting_unit_is_undone():
    V = walk(); unit = 10 * np.exp(np.linspace(0, -0.3, len(V))); P = np.tile(np.eye(4), (len(V), 1, 1)); P[:, :3, 3] = np.r_[V[:1], V[:1] + np.cumsum(np.diff(V, axis=0) / unit[:-1, None], 0)]
    noisy = V + np.random.default_rng(1).normal(0, 0.005, V.shape); noisy[3000:] += [4, 0, 1]; good = np.ones(len(V), bool); good[4000:4200] = False; noisy[4000:4200] = 0  # a jump, and 20 s without tracking
    f = stretch(P[:, :3, 3], noisy, good); assert np.percentile(abs(np.log(f / unit)), 99) < 0.02
    Q = rescale(P, f)[:, :3, 3]; assert np.linalg.norm(Q[-1] - Q[0] - V[-1] + V[0]) < 0.02 * 780


def test_lost_tracking_is_refused(): V = walk(500); assert stretch(V, V, np.zeros(500, bool)) is None


def test_recording_is_read(tmp_path):
    from conftest import make_recording
    d = make_recording(tmp_path / "street-2026-01-02-10-00-00", sideways=False); (d / "gps.csv").write_text("t,lat,lon,alt,accuracy,vertical_accuracy,speed,course\n-3,50,1,0,30,1,1,1\n1,50.1,1.1,0,5,1,1,1\n2,50.2,1.2,0,-1,1,1,1\n")
    with (d / "frames.csv").open("a") as f: f.write("10.0,0.1")  # cut off by a crash
    r = Recording(d); assert abs(r.fov - 65.2) < 0.1 and r.start()[0] == 50.1 and len(r.gps) == 2; P, ok = r.at(np.array([0.5, 1.0, 19.0])); assert np.allclose(P[:2, 0], [0.65, 1.3], atol=1e-3) and ok.tolist() == [True, True, False]


def test_a_broken_recording_is_refused(tmp_path):
    from conftest import make_recording
    d = make_recording(tmp_path / "street-2026-01-02-10-00-00"); (d / "info.json").unlink()
    with pytest.raises(SystemExit, match="info.json is missing"): Recording(d)

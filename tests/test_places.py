"""S2 cells, GPS tracks and heights: the small parts between a recording and the map."""
import types
import numpy as np, pytest
import run_video as rv
from demfuse import fuse
from vps import s2


@pytest.mark.parametrize("t,lat,lon", [(0x47A1CBD595522B39, 49.703498679, 11.770681595), (0x46525318B63BE0F9, 55.685376759, 12.588490937), (0x52B30B71698E729D, 45.486546517, -93.449700022), (0x46ED8886CFADDA85, 58.299984854, 23.049300056)])
def test_same_cells_as_googles_library(t, lat, lon): assert s2.token(s2.cell(lat, lon, 16)) == s2.token((t >> 28 | 1) << 28 & ~((1 << 28) - 1)) and s2.number(s2.token(t)) == t


@pytest.mark.parametrize("lat,lon", [(0, 0), (52, -2), (-33.9, 151.2), (64, -150), (1e-6, 179.9), (-10, 0), (0, 33), (89, 10)])
def test_a_place_is_inside_its_cell(lat, lon):
    c = s2.cell(lat, lon, 16); m = np.mean(s2.corners(c), 0); assert s2.level(c) == 16 and s2.cell(*m, 16) == c and s2.number(s2.token(c)) == c and abs(m[0] - lat) < 0.002


def test_the_cells_around_cover_the_circle():
    A = set(s2.around(52, -2, 60, 16)); k = 111320 * np.cos(np.radians(52)); assert all(s2.cell(52 + 60 * np.sin(a) / 111320, -2 + 60 * np.cos(a) / k, 16) in A for a in np.linspace(0, 6.28, 90)) and len(A) <= 9 and s2.cell(52, -2, 16) in A


GPX = '<gpx xmlns="http://www.topografix.com/GPX/1/1"><trk><trkseg>%s</trkseg></trk></gpx>'
def test_gpx(tmp_path): f = tmp_path / "a.gpx"; f.write_text(GPX % "".join(f'<trkpt lat="{50 + i / 1000}" lon="1"/>' for i in range(3))); assert rv.read_gpx(f) == [[(50.0, 1.0), (50.001, 1.0), (50.002, 1.0)]] or rv.read_gpx(f)[0][1] == [50.001, 1.0]
def test_empty_gpx(tmp_path):
    f = tmp_path / "a.gpx"; f.write_text(GPX % "")
    with pytest.raises(SystemExit): rv.read_gpx(f)


def test_gpx_times_count_from_the_video(tmp_path, monkeypatch):
    f = tmp_path / "a.gpx"; f.write_text(GPX % "".join(f'<trkpt lat="50" lon="1"><time>2026-01-02T10:00:{i:02d}Z</time></trkpt>' for i in range(20))); monkeypatch.setattr(rv.subprocess, "run", lambda *a, **k: types.SimpleNamespace(stdout="2026-01-02T10:00:05.000000Z\n")); T = rv.timed_gps(f, "v.mov", 2, 0.5); assert [t[0] for t in T[:2]] == [-6.5, -5.5]
    f.write_text(GPX % '<trkpt lat="50" lon="1"/>')
    with pytest.raises(SystemExit): rv.timed_gps(f, "v.mov", 0, 0)


@pytest.mark.parametrize("argv", [["--video", "missing.mp4"], [], ["--recording", ".", "--video", "x"]])
def test_wrong_arguments_stop_at_once(argv, monkeypatch):
    monkeypatch.setattr(rv.sys, "argv", ["run_video.py", *argv])
    with pytest.raises(SystemExit): rv.arguments()


def test_a_recording_sets_everything(tmp_path, monkeypatch):
    from conftest import make_recording
    d = make_recording(tmp_path / "street-2026-01-02-10-00-00"); monkeypatch.setattr(rv.sys, "argv", ["run_video.py", "--recording", str(d)]); a = rv.arguments(); assert a.video == d / "video.mov" and a.name == d.name and (a.lat, a.lon) == (50, 0) and a.radius == 10 and abs(a.fov - 51.3) < 0.1


def test_heights_keep_the_shape_and_take_the_level():
    n = 600; ds = np.full(n - 1, 1.0); true = 5 * np.sin(np.arange(n) / 90); r = np.random.default_rng(0); z = fuse(np.diff(true) + 0.02, ds, 80 + true + r.normal(0, 0.15, n), sd=0.3, corr=5.0); assert np.std(z - true) < 0.3  # movement alone climbs 12 m by mistake

"""Streets made from open photos are placed by every photo's GPS, and refused when they still end up somewhere else."""
import csv
import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
import gps_track

LINE = [(52.5 + i * 7 / 111195, -1.9) for i in range(60)]  # 7 m north per photo


def track(path, points, fps, drop_first=0):
    """What run_video.py writes: ten rows a second, optionally sliced from `drop_first`."""
    n = 10 // fps
    with path.open("w", newline="") as f:
        w = csv.writer(f); w.writerow(["seconds", "lat", "lon"])
        for i, (la, lo) in enumerate(p for p in points for _ in range(n)):
            if i >= drop_first:
                w.writerow([f"{i / 10:.2f}", la, lo])
    return path


def _make_tile(path, east_m=0.0, zs=(0.0, 0.2, 0.4)):
    c = np.tile(np.eye(4, dtype="<f4"), (len(zs), 1, 1))
    c[:, 0, 3] = east_m
    c[:, 1, 3] = [i * 15.0 for i in range(len(zs))]
    c[:, 2, 3] = list(zs)
    raw = struct.pack("<4s5I6dfI", b"CS2B", 1, len(zs), 0, 128, 32, 52.5, -1.9, 0, 0, 0, 0, 0.004, 384).ljust(96, b"\0") + c.tobytes()
    path.write_bytes(raw)


@pytest.mark.parametrize("fps", [1, 2, 5])
def test_good_street_passes(tmp_path, fps):
    assert "length 1.00" in gps_track.check(track(tmp_path / "t.csv", LINE, fps), LINE, fps)


def test_leading_stationary_frames_do_not_falsely_refuse(tmp_path):
    """run_video.py slices track.csv from [first:] when leading frames are stationary; timestamps must still align."""
    assert "length 1.00" in gps_track.check(track(tmp_path / "t.csv", LINE, 1, drop_first=30), LINE, 1)


def test_truncated_track_is_refused(tmp_path):
    with pytest.raises(ValueError, match="covers only"):
        gps_track.check(track(tmp_path / "t.csv", LINE, 1, drop_first=400), LINE, 1)


@pytest.mark.parametrize("name,bad", [
    ("a third of the real length", [(52.5 + i * 2.3 / 111195, -1.9) for i in range(60)]),
    ("20 m to one side", [(la, lo + 20 / 67700) for la, lo in LINE]),
    ("the wrong way at a junction", LINE[:30] + [(LINE[30][0], -1.9 + i * 7 / 67700) for i in range(30)])])
def test_misplaced_street_is_refused(tmp_path, name, bad):
    with pytest.raises(ValueError, match="refused"): gps_track.check(track(tmp_path / "t.csv", bad, 1), LINE, 1)


def test_check_tiles_catches_post_ba_drift_and_z_jumps(tmp_path):
    good = tmp_path / "good"; good.mkdir()
    _make_tile(good / "4870a4abd.mly_a_g0.cbin", east_m=1.0, zs=(0.0, 0.3, 0.6))
    assert "1 tiles" in gps_track.check_tiles(good, LINE)

    drifted = tmp_path / "drifted"; drifted.mkdir()
    _make_tile(drifted / "4870a4abd.mly_a_g0.cbin", east_m=25.0, zs=(0.0, 0.3, 0.6))
    with pytest.raises(ValueError, match="tiles refused"):
        gps_track.check_tiles(drifted, LINE)

    jumpy = tmp_path / "jumpy"; jumpy.mkdir()
    _make_tile(jumpy / "4870a4abd.mly_a_g0.cbin", east_m=0.5, zs=(0.0, 22.0, 0.5))
    with pytest.raises(ValueError, match="tiles refused"):
        gps_track.check_tiles(jumpy, LINE)


def test_gpx_and_video_share_one_clock(tmp_path, monkeypatch):
    run_video = pytest.importorskip("run_video")
    gps_track.write(LINE, 2, tmp_path / "t.gpx")
    made = gps_track.FFMPEG[1].split("=")[1]
    monkeypatch.setattr(run_video.subprocess, "run", lambda *a, **k: type("R", (), {"stdout": made})())
    got = run_video.timed_gps(tmp_path / "t.gpx", "v.mp4", 0, 0)
    assert [round(t, 3) for t, _, _ in got] == [i / 2 for i in range(60)] and got[7][1:] == pytest.approx(LINE[7], abs=1e-7)


def test_can_salvage_accepts_partial_drift_only(tmp_path):
    # 55 clean frames + 5 drifted frames (35 m east): check() refuses, can_salvage() allows per-tile salvage
    partial = LINE[:55] + [(la, lo + 35 / 67700) for la, lo in LINE[55:]]
    t = track(tmp_path / "partial.csv", partial, 1)
    with pytest.raises(ValueError, match="refused"):
        gps_track.check(t, LINE, 1)
    assert gps_track.can_salvage(t, LINE, 1) is True

    # Bad scale or globally offset must NOT be salvaged
    bad_scale = [(52.5 + i * 2.3 / 111195, -1.9) for i in range(60)]
    assert gps_track.can_salvage(track(tmp_path / "scale.csv", bad_scale, 1), LINE, 1) is False
    bad_offset = [(la, lo + 20 / 67700) for la, lo in LINE]
    assert gps_track.can_salvage(track(tmp_path / "off.csv", bad_offset, 1), LINE, 1) is False


def test_salvage_tiles_keeps_clean_and_drops_bad(tmp_path):
    mix = tmp_path / "mix"; mix.mkdir()
    _make_tile(mix / "4870a4abd.mly_a_g0.cbin", east_m=1.0, zs=(0.0, 0.3, 0.6))
    _make_tile(mix / "4870a4abf.mly_a_g0.cbin", east_m=25.0, zs=(0.0, 0.3, 0.6))
    _make_tile(mix / "4870a4ac1.mly_a_g0.cbin", east_m=1.0, zs=(0.0, 22.0, 0.5))
    msg = gps_track.salvage_tiles(mix, LINE)
    assert "salvaged 1/3 clean tiles" in msg
    assert [p.name for p in sorted(mix.glob("*.cbin"))] == ["4870a4abd.mly_a_g0.cbin"]
    assert "1 tiles" in gps_track.check_tiles(mix, LINE)

    # All-bad folder must still raise
    all_bad = tmp_path / "bad"; all_bad.mkdir()
    _make_tile(all_bad / "4870a4abf.mly_a_g0.cbin", east_m=25.0, zs=(0.0, 0.3, 0.6))
    with pytest.raises(ValueError, match="tiles refused after salvage"):
        gps_track.salvage_tiles(all_bad, LINE)


def test_batch_notebook_uses_it():
    cells = json.loads((ROOT / "notebooks/Cornerstone_Mapillary_Batch_Colab.ipynb").read_text())["cells"]
    code = "".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    assert '"--gps"' in code and '"--gps-same-clock"' in code and "*gps_track.FFMPEG" in code
    assert code.index("gps_track.check(") < code.index("vps/whole_walk.py")  # refused before anything is packed or pushed
    assert code.index("tools/export_mobile_tiles.py") < code.index("gps_track.salvage_tiles(") < code.index("gps_track.check_tiles(") < code.index('"add", "community_tiles/"')  # salvage + final .cbin gate before commit/push

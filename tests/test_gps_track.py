"""Streets made from open photos are placed by every photo's GPS, and refused when they still end up somewhere else."""
import csv
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
import gps_track

LINE = [(52.5 + i * 7 / 111195, -1.9) for i in range(60)]  # 7 m north per photo


def track(path, points, fps):
    """What run_video.py writes: ten rows a second."""
    n = 10 // fps
    with path.open("w", newline="") as f:
        w = csv.writer(f); w.writerow(["seconds", "lat", "lon"])
        for i, (la, lo) in enumerate(p for p in points for _ in range(n)): w.writerow([i / 10, la, lo])
    return path


@pytest.mark.parametrize("fps", [1, 2, 5])
def test_good_street_passes(tmp_path, fps):
    assert "length 1.00" in gps_track.check(track(tmp_path / "t.csv", LINE, fps), LINE, fps)


@pytest.mark.parametrize("name,bad", [
    ("a third of the real length", [(52.5 + i * 2.3 / 111195, -1.9) for i in range(60)]),
    ("20 m to one side", [(la, lo + 20 / 67700) for la, lo in LINE]),
    ("the wrong way at a junction", LINE[:30] + [(LINE[30][0], -1.9 + i * 7 / 67700) for i in range(30)])])
def test_misplaced_street_is_refused(tmp_path, name, bad):
    with pytest.raises(ValueError, match="refused"): gps_track.check(track(tmp_path / "t.csv", bad, 1), LINE, 1)


def test_gpx_and_video_share_one_clock(tmp_path, monkeypatch):
    run_video = pytest.importorskip("run_video")
    gps_track.write(LINE, 2, tmp_path / "t.gpx")
    made = gps_track.FFMPEG[1].split("=")[1]
    monkeypatch.setattr(run_video.subprocess, "run", lambda *a, **k: type("R", (), {"stdout": made})())
    got = run_video.timed_gps(tmp_path / "t.gpx", "v.mp4", 0, 0)
    assert [round(t, 3) for t, _, _ in got] == [i / 2 for i in range(60)] and got[7][1:] == pytest.approx(LINE[7], abs=1e-7)


def test_batch_notebook_uses_it():
    cells = json.loads((ROOT / "notebooks/Cornerstone_Mapillary_Batch_Colab.ipynb").read_text())["cells"]
    code = "".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    assert '"--gps"' in code and '"--gps-same-clock"' in code and "*gps_track.FFMPEG" in code
    assert code.index("gps_track.check(") < code.index("vps/whole_walk.py")  # refused before anything is packed or pushed

"""Recordings sent from the app: pieces, a broken connection, wrong offsets and names."""
import http.client
import numpy as np, pytest
from conftest import ask, make_recording
P = "/recordings/street-2026-01-02-10-00-00/"
put = lambda port, f, b, at: ask(port, "PUT", P + f, b, {"X-Offset": str(at)})


def test_pieces_and_a_broken_upload(serve):
    port, home = serve(); data = np.random.default_rng(0).bytes(3_000_000); assert ask(port, "GET", P + "video.mov") == (200, dict(size=0)); assert put(port, "video.mov", data[:1_000_000], 0) == (200, dict(size=1_000_000))
    c = http.client.HTTPConnection("127.0.0.1", port); c.putrequest("PUT", P + "video.mov"); c.putheader("X-Offset", "1000000"); c.putheader("Content-Length", "1000000"); c.endheaders(); c.send(data[1_000_000:1_400_000]); c.close()  # breaks off half way
    assert ask(port, "GET", P + "video.mov")[1]["size"] == 1_000_000; assert put(port, "video.mov", data[1_000_000:], 1_000_000)[1]["size"] == 3_000_000; assert (home / "recordings/street-2026-01-02-10-00-00/video.mov").read_bytes() == data


@pytest.mark.parametrize("at", [0, 5, 11, 10**9])
def test_only_the_next_piece_is_taken(serve, at): port, home = serve(); put(port, "gps.csv", b"0123456789", 0); assert put(port, "gps.csv", b"x", at) == (409, dict(error="other offset expected", size=10)); assert (home / "recordings/street-2026-01-02-10-00-00/gps.csv").read_bytes() == b"0123456789"


@pytest.mark.parametrize("p", ["/recordings/../x/video.mov", P + "../../a", P + "run.sh", P + "video.mov/", "/recordings/other/video.mov", "/recordings/street-2026/video.mov", "/health", "/"])
def test_other_names_are_refused(serve, p): port, home = serve(); assert ask(port, "PUT", p, b"x", {"X-Offset": "0"})[0] == 400 and not (home / "recordings").exists()


@pytest.mark.parametrize("h", [{}, {"X-Offset": "-1"}, {"X-Offset": "a"}, {"X-Offset": "0", "Content-Length": "0"}, {"X-Offset": "0", "Content-Length": "999999999"}])
def test_bad_pieces_are_refused(serve, h): port, home = serve(); c = http.client.HTTPConnection("127.0.0.1", port, timeout=5); c.request("PUT", P + "gps.csv", b"" if "Content-Length" in h else b"x", h); assert c.getresponse().status == 400 and not (home / "recordings").exists()


def test_a_full_disk_is_said(serve, ps, monkeypatch): port, home = serve(); monkeypatch.setattr(ps.shutil, "disk_usage", lambda p: type("D", (), dict(free=1e9))); assert put(port, "gps.csv", b"x", 0) == (507, dict(error="the PC's disk is nearly full", size=0))


def test_a_whole_recording_arrives_and_is_checked(serve, tmp_path, capfd):
    port, home = serve(); d = make_recording(tmp_path / "phone/street-2026-01-02-10-00-00")
    for f in ("video.mov", "frames.csv", "gps.csv", "info.json"): assert put(port, f, (d / f).read_bytes(), 0)[0] == 200
    for f in d.iterdir(): assert (home / "recordings" / d.name / f.name).read_bytes() == f.read_bytes()
    assert ask(port, "GET", "/health")[0] == 200; out = capfd.readouterr().out; assert f"recording {d.name}: fine" in out

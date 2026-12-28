import sys, types
from pathlib import Path
import pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]


@pytest.fixture(scope="session")
def ps():
    """vps/phone_server.py without the matcher, the map or a GPU."""
    kept = {k: sys.modules.pop(k, None) for k in ("vps.tiles", "vps.phone_server")}; tiles = types.ModuleType("vps.tiles"); tiles.SURE, tiles.Tiles = 20, None; sys.modules["vps.tiles"] = tiles
    from vps import phone_server
    for k, m in kept.items():
        if m: sys.modules[k] = m
        else: sys.modules.pop(k, None)
    return phone_server


@pytest.fixture
def serve(ps, tmp_path, monkeypatch):
    """serve(map) -> port, folder: the real server on a free port."""
    import threading
    from http.server import ThreadingHTTPServer
    open_ = []

    def go(S=types.SimpleNamespace(have=[1])):
        monkeypatch.setattr(ps, "KEEP", tmp_path, raising=False); monkeypatch.setattr(ps, "S", S, raising=False); ps.sessions.clear(); s = ThreadingHTTPServer(("127.0.0.1", 0), ps.Handler); threading.Thread(target=s.serve_forever, kwargs=dict(poll_interval=0.02), daemon=True).start(); open_.append(s); return s.server_address[1], tmp_path

    yield go
    for s in open_: s.shutdown(); s.server_close()


def ask(port, method, path, body=None, headers=None):
    import http.client, json
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10); c.request(method, path, body, headers or {}); r = c.getresponse(); b = r.read(); return r.status, json.loads(b) if r.headers.get("Content-Type") == "application/json" else b


def make_recording(folder, seconds=10, **info):
    """A small, correct recording: a straight walk at 1.3 m/s."""
    import json
    folder.mkdir(parents=True); n = seconds * 30; (folder / "video.mov").write_bytes(b"0" * 5000)
    (folder / "frames.csv").write_text("t,x,y,z,qx,qy,qz,qw,fx,fy,good\n" + "".join(f"{i / 30:.4f},{1.3 * i / 30:.4f},0,0,0,0,0,1,1500,1500,1\n" for i in range(n)))
    (folder / "gps.csv").write_text("t,lat,lon,alt,accuracy,vertical_accuracy,speed,course\n" + "".join(f"{i},50.0,{i * 1.8e-5:.8f},100,5,8,1.3,90\n" for i in range(seconds)))
    (folder / "info.json").write_text(json.dumps(dict(version=1, width=1920, height=1440, sideways=True, seconds=seconds, metres=1.3 * seconds, start=1.8e9) | info)); return folder

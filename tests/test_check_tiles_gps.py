import json
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
import check_tiles_gps as C
from fetch_open_streets import kartaview_photos


def tile(east):
    """Three cameras going north, `east` metres to the side of the line."""
    c = np.tile(np.eye(4, dtype="<f4"), (3, 1, 1)); c[:, 0, 3] = east; c[:, 1, 3] = [0, 20, 40]
    return struct.pack("<4s5I6dfI", b"CS2B", 1, 3, 0, 128, 32, 52.5, -1.9, 0, 0, 0, 0, 0.004, 384).ljust(96, b"\0") + c.tobytes()


def test_offset_from_the_source_line():
    line = [(52.5 + i * 10 / 110574, -1.9) for i in range(-2, 8)]
    assert C.off_line(C.cameras(tile(0)), line).max() < 0.1
    assert np.allclose(C.off_line(C.cameras(tile(30)), line), 30, atol=0.2)


def test_mapillary_source_and_token_never_in_an_address():
    seen = []

    def ask(url, token=None):
        seen.append((url, token))
        if "image_ids?" in url: return json.dumps({"data": [{"id": "2"}, {"id": "1"}]})
        if "images?" in url: return json.dumps({"data": [{"id": "2", "captured_at": 9, "geometry": {"coordinates": [-1.8, 52.6]}}, {"id": "1", "captured_at": 5, "computed_geometry": {"coordinates": [-1.9, 52.5]}, "geometry": {"coordinates": [0, 0]}}]})
        return json.dumps({"sequence": "abc"})
    links = C.credits("| `*.mly_x_s0.cbin` | me (Mapillary) | 1 May 2020 | [Mapillary `abc`](https://www.mapillary.com/app/?pKey=1) |\n")
    assert C.source_track(links["mly_x_s0"], "SECRET", ask) == [(52.5, -1.9), (52.6, -1.8)]
    assert all("SECRET" not in u and t == "SECRET" for u, t in seen)


def test_every_live_open_tile_has_a_credit():
    links = C.credits((ROOT / "community_tiles/README.md").read_text())
    tags = {p.name.split(".")[1] for p in (ROOT / "community_tiles").rglob("*.cbin")}
    assert not {t for t in tags if t.startswith(("mly_", "pmx_", "kv_"))} - set(links)


def test_kartaview_reads_every_page():
    pages = {1: [{"id": 1}], 2: [{"id": 2}]}
    ask = lambda u: {"result": {"data": pages[int(u.split("page=")[1].split("&")[0])], "hasMoreData": "page=1&" in u}}
    assert [p["id"] for p in kartaview_photos("7", ask)] == [1, 2]

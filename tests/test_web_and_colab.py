"""Sanity, privacy, and syntax tests for Web Explorer, Colab notebook, and CONTRIBUTING.md."""
from __future__ import annotations

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_contributing_has_no_upstream_cla():
    txt = (ROOT / "CONTRIBUTING.md").read_text()
    assert "Facebook" not in txt
    assert "code.facebook.com" not in txt
    assert "OrienterNet" not in txt
    assert "Cornerstone_Map_Colab.ipynb" in txt
    assert '"min_lat"' in txt and '"max_lat"' in txt


def test_colab_notebook_valid_and_clean():
    for rel in ("notebooks/Cornerstone_Map_Colab.ipynb", "notebooks/Cornerstone_Mapillary_Batch_Colab.ipynb"):
        nb_path = ROOT / rel
        raw = nb_path.read_text()
        assert "/home/kieran" not in raw
        assert "/media/kieran" not in raw
        assert "MLY|" not in raw
        nb = json.loads(raw)
        assert nb["nbformat"] == 4
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        assert len(code_cells) >= 3
        for c in code_cells:
            ast.parse("".join(c["source"]))


def test_web_explorer_real_data_and_privacy():
    html = (ROOT / "web/index.html").read_text()
    data_raw = (ROOT / "web/data/explorer_data.json").read_text()
    for blob in (html, data_raw):
        assert "/home/kieran" not in blob
        assert "/media/kieran" not in blob
        assert "MLY|" not in blob
    data = json.loads(data_raw)
    assert data["summary"]["cells"] >= 70
    assert len(data["pioneers"]) >= 1
    assert len(data["cloud"]["points"]) >= 1000
    assert len(data["proofs"]) == 3
    for pr in data["proofs"]:
        assert pr["inliers"] >= 50
        assert len(pr["lines"]) >= 20


def test_lidar_429_falls_back_gracefully(tmp_path: Path):
    import sys
    import numpy as np
    sys.path.insert(0, str(ROOT / "tools"))
    import lidar

    def fake_429(_url, _path):
        raise SystemExit("environment.data.gov.uk answered 429")

    out = lidar.heights([52.5531], [-1.8274], tmp_path, fetch=fake_429)
    assert out.shape == (1,) and np.isnan(out[0])


def _live_map(expr: str, data) -> object:
    """Runs web/live-map.js in Node: `expr` sees its functions, and the test's data as `data`."""
    import shutil
    import subprocess
    import pytest
    if not shutil.which("node"):
        pytest.skip("needs Node")
    js = f"const f = require('fs'); const run = new Function('data', f.readFileSync({json.dumps(str(ROOT / 'web/live-map.js'))}, 'utf8') + ';return {expr}'); console.log(JSON.stringify(run(JSON.parse(f.readFileSync(0)))))"
    return json.loads(subprocess.run(["node", "-e", js], input=json.dumps(data), capture_output=True, text=True, check=True).stdout)


def test_website_squares_are_where_python_puts_them():
    import random
    import sys
    sys.path.insert(0, str(ROOT))
    from vps import s2
    rnd = random.Random(1)
    tokens = sorted({p.name.split(".")[0] for p in (ROOT / "community_tiles").rglob("*.cbin")})
    tokens += [s2.token(s2.cell(rnd.uniform(-89, 89), rnd.uniform(-179, 179), 16)) for _ in range(3000)]
    tokens += [s2.token(s2.cell(rnd.uniform(-89, 89), rnd.uniform(-179, 179), n)) for n in range(31) for _ in range(30)]
    for tok, got in zip(tokens, _live_map("data.map(s2Corners)", tokens), strict=True):
        for (lat, lon), (y, x) in zip(s2.corners(s2.number(tok)), got, strict=True):
            assert abs(lat - y) < 1e-9 and abs((lon - x + 180) % 360 - 180) < 1e-9, tok
    assert _live_map("data.map(s2Corners)", ["", "0", "zz", "<img>", 5, None, "f" * 16, "4870a4abd4870a4abd"]) == [None] * 8


def test_website_reads_the_live_list():
    raw = {
        "cells": ["4870a4abd", "4870a4ab9", "<script>", "4870a4abd"],
        "files": {"4870a4abd": ["4870a4abd.mly_a.cbin"], "4870a4ab9": ["4870a4ab9.d02.cbin", "4870a4ab9.kv_1.cbin"]},
        "total_views": 7, "total_points": 700, "total_mb": 0,
    }
    people = {"pioneers": [{"handle": "@a", "cells": 2, "km": 0.32, "points": 5}]}
    before = _live_map("readIndex(data)", raw)
    assert [c["token"] for c in before["cells"]] == ["4870a4abd", "4870a4ab9"] and not before["counted"]
    assert before["cells"][0]["views"] is None and before["mb"] == (96 * 3 + 1604 * 7 + 38 * 700) / 1e6
    # contributors.json counts only some tiles until the index has stats: one contributor gets the map's total, several get none
    assert _live_map("readPioneers(data[1], readIndex(data[0]))", [raw, people])[0]["points"] == 700
    two = {"pioneers": people["pioneers"] * 2}
    assert _live_map("readPioneers(data[1], readIndex(data[0]))", [raw, two])[0]["points"] is None

    stats = {f: {"views": 2, "points": 200, "bytes": 1024, "by": "@a"} for names in raw["files"].values() for f in names}
    after = _live_map("readIndex(data)", raw | {"tile_stats": stats})
    assert after["counted"] and after["cells"][1] | {"files": 0} == {"token": "4870a4ab9", "files": 0, "views": 4, "points": 400, "kb": 2, "pioneers": ["@a"]}
    assert _live_map("readPioneers(data[1], readIndex(data[0]))", [raw | {"tile_stats": stats}, people])[0]["points"] == 5
    assert _live_map("data.map(readIndex)", [None, {}, {"cells": []}, {"cells": "x"}]) == [None] * 4
    names = ["4870a4abd.mly_x.cbin", "4870a4abd.pmx_x.cbin", "4870a4abd.kv_x.cbin", "4870a4abd.d02.cbin"]
    assert _live_map("data.map(tileSource)", names) == ["Mapillary", "Panoramax", "KartaView", "Own recording"]


def test_website_says_only_what_is_true():
    data = json.loads((ROOT / "web/data/explorer_data.json").read_text())
    pages = (ROOT / "web/index.html").read_text(), (ROOT / "web/ios-preview.html").read_text()
    proofs = json.dumps([{k: v for k, v in p.items() if "img" not in k} for p in data["proofs"]])
    for stale in ("Held-out", "99.5%", "97.9%", "83.3%", "0/96"):
        assert stale not in proofs and stale not in (ROOT / "tools/build_web_explorer_data.py").read_text()
    assert all("Not measured for this pair" in p["measured_err_label"] for p in data["proofs"])
    for stale in ("79-cell", "79 live", "12 Swift files", "70/70", "Xcode-WithModels", "±6 cm", "±4 cm"):
        assert stale not in pages[1]
    for page in pages:
        assert "OpenStreetMap contributors" in page and "live-map.js" in page
        assert "leaflet.js" not in page  # live-map.js loads it, so a page without it still works
    assert '<input type="checkbox" />' in pages[1]  # sharing is off until the person says yes
    # The saved copy's totals are the sum of its squares
    s, cells = data["summary"], data["cells"]
    assert s["cells"] == len(cells) and s["tiles"] == sum(len(c["files"]) for c in cells)
    for k in ("views", "points"):
        assert s[k] == sum(c[k] for c in cells) == sum(p[k] for p in data["pioneers"])
    assert abs(s["mb"] - sum(c["kb"] for c in cells) * 1024 / 1e6) < 0.05

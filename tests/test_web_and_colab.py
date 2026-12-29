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

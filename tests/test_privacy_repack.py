"""Adding a private place and packing again must also remove the tiles made before (vps/tiles.py, tools/export_mobile_tiles.py)."""
import json, sys
from pathlib import Path
import numpy as np, pytest
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT), str(ROOT / "tools")]


def test_forget_removes_only_the_same_drive(tmp_path):
    pytest.importorskip("cv2"); pytest.importorskip("torch"); from vps.tiles import forget
    for n in ("aa.npz", "aa.me_1.npz", "bb.me_1.npz", "aa.me_10.npz", "pq_book.npy"): (tmp_path / n).write_bytes(b"x")
    assert forget(tmp_path, "me_1") == 2 and {f.name for f in tmp_path.iterdir()} == {"aa.npz", "aa.me_10.npz", "pq_book.npy"}
    assert forget(tmp_path) == 1 and {f.name for f in tmp_path.iterdir()} == {"aa.me_10.npz", "pq_book.npy"}


def test_export_removes_tiles_that_are_gone(tmp_path):
    pytest.importorskip("cv2"); pytest.importorskip("torch"); from export_mobile_tiles import export_dir; from vps.tiles import BOOK
    src, dst = tmp_path / "src", tmp_path / "dst"; src.mkdir(); dst.mkdir(); np.save(src / BOOK, np.zeros((32, 256, 4), "f4")); (src / "index.json").write_text(json.dumps(dict(level=16)))
    np.savez(src / "aa.me_1.npz", c2w=np.eye(4)[None], look=np.ones((1, 384)), n=[1], x=np.zeros((1, 3), "i2"), p=np.zeros((1, 32), "u1"), origin=[52.0, -1.0, 0.0], mid=np.zeros(3))
    for n in ("home.me_1.cbin", "aa.me_2.cbin"): (dst / n).write_bytes(b"x")
    export_dir(src, dst); assert {f.name for f in dst.glob("*.cbin")} == {"aa.me_1.cbin", "aa.me_2.cbin"}


@pytest.mark.parametrize("bad", [dict(min_lon=-1.89, max_lon=-1.895), dict(min_lat=52.5, max_lat=52.4), dict(max_lat=float("nan"))])
def test_a_box_that_hides_nothing_is_refused(tmp_path, bad):
    pytest.importorskip("cv2"); pytest.importorskip("torch"); from vps.tiles import load_privacy_zones
    box = dict(kind="box", min_lat=52.4, max_lat=52.41, min_lon=-1.9, max_lon=-1.89); p = tmp_path / "z.json"; p.write_text(json.dumps([box])); assert len(load_privacy_zones(p)) == 1
    p.write_text(json.dumps([{**box, **bad}]))
    with pytest.raises(ValueError, match="hide nothing"): load_privacy_zones(p)

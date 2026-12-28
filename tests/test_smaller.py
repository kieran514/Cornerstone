"""The shrunken corner map: compression keeps likeness, merging never joins two corners of one photo or two that look different."""
import numpy as np
from vps import smaller


def test_a_fingerprint_made_of_known_examples_survives():
    B = np.random.default_rng(0).normal(size=(4, 256, 64)).astype(np.float32); pick = np.random.default_rng(1).integers(0, 256, (10, 4))
    d = np.concatenate([B[i][pick[:, i]] for i in range(4)], 1); assert np.allclose(smaller.squeeze(d, B / np.linalg.norm(d, axis=1).mean()), smaller.unit(d), atol=0.05)


def test_only_lookalikes_from_different_photos_are_merged():
    a, b = np.eye(256)[0] * 100, np.eye(256)[1] * 100
    x = np.array([[0, 0, 0], [0.1, 0, 0], [0.1, 0, 0], [0.1, 0, 0], [9, 0, 0]], float); d = np.array([a, a, b, a, a]); photo = np.array([0, 1, 1, 0, 2]); r = np.array([9, 5, 5, 4, 5])
    rep = smaller.same(x, d, r, photo, 0.25); assert rep[1] == 0 and rep[2] == 2 and rep[4] == 4 and rep[3] != 0


def test_stored_codes_read_back_as_the_squeezed_fingerprint():
    from vps.smaller import codes, squeeze, unit
    r = np.random.default_rng(0); B = r.normal(0, 0.06, (32, 256, 8)).astype(np.float32); d = r.integers(-128, 128, (50, 256)).astype(np.int8); c = codes(d, B); assert c.shape == (50, 32) and c.dtype == np.uint8
    assert np.allclose(unit(np.concatenate([B[i][c[:, i]] for i in range(32)], 1)), squeeze(d, B))


def test_a_cell_holds_fingerprints_once_at_either_size(tmp_path):
    import pytest
    pytest.importorskip("pydantic"); from tools import schemas
    from vps.smaller import codes, squeeze
    r = np.random.default_rng(1); B = r.normal(0, 0.06, (32, 256, 8)).astype(np.float32); d = r.integers(-127, 128, (8, 256)).astype(np.int8); eye = np.eye(4)[None].repeat(2, 0).astype(np.float32)
    z = dict(x=np.zeros((8, 3), np.int16), r=np.zeros(8, np.uint8), n=np.array([4, 4]), c2w=eye, look=np.zeros((2, 384), np.float16), K=np.array([[900.0, 0, 640], [0, 900, 360], [0, 0, 1]]), wh=np.array([1280, 720]), mid=np.zeros(3), origin=np.array([50.0, -1.0, 100.0]))
    def put(**k): f = tmp_path / "a.npz"; np.savez(f, **z, **k); return f
    assert schemas.MapCell.load(put(d=d)).p is None and schemas.MapCell.load(put(p=codes(d, B))).d is None
    for bad in (dict(), dict(d=d, p=codes(d, B)), dict(p=codes(d, B)[:5]), dict(p=codes(d, B)[:, :16])):
        with pytest.raises(ValueError): schemas.MapCell.load(put(**bad))


def test_shrinking_a_folder_keeps_everything_else_and_can_be_repeated(tmp_path):
    import pytest
    pytest.importorskip("cv2"); tiles = pytest.importorskip("vps.tiles")
    from vps.smaller import squeeze, unit
    r = np.random.default_rng(2); B = r.normal(0, 0.06, (32, 256, 8)).astype(np.float32); d = r.integers(-127, 128, (30, 256)).astype(np.int8); x = r.integers(-99, 99, (30, 3)); np.savez(tmp_path / "c.npz", x=x, d=d)
    assert tiles.shrink(tmp_path, B) == 1 and tiles.shrink(tmp_path, B) == 0; z = dict(np.load(tmp_path / "c.npz")); assert (z["x"] == x).all() and "d" not in z and z["p"].shape == (30, 32)
    assert ((unit(tiles.fingerprints(z, tmp_path)) * squeeze(d, B.astype(np.float16).astype(np.float32))).sum(1) > 0.9999).all()

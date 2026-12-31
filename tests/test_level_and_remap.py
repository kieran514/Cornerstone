"""Refined streets stay upright (tools/splat/local_ba.py), and the batch notebook can map a taken-down street again."""
import ast
import json
import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
UPRIGHT = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])  # faces north


def about(axis, deg):
    x, y, z = np.asarray(axis, float) / np.linalg.norm(axis)
    v = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    a = np.radians(deg)
    return np.eye(3) + np.sin(a) * v + (1 - np.cos(a)) * v @ v


def level(first, c2w, world):
    tree = ast.parse((ROOT / "tools/splat/local_ba.py").read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "level")
    space = dict(np=np, first=first, w2c=np.linalg.inv(c2w), world=[w.copy() for w in world])
    exec(compile(ast.Module(body=[node], type_ignores=[]), "local_ba.py", "exec"), space)
    space["level"]()
    return np.linalg.inv(space["w2c"]), space["world"]


def street(n=60):
    c = np.tile(np.eye(4), (n, 1, 1))
    c[:, :3, :3] = UPRIGHT
    c[:, 1, 3] = 5.0 * np.arange(n)
    pts = [c[i, :3, 3] + np.random.default_rng(i).uniform([-10, 5, -2], [10, 30, 8], (20, 3)) for i in range(n)]
    return c, pts


@pytest.mark.parametrize("deg", [24, 48, 120])
def test_a_street_rolled_about_its_own_line_comes_back_upright(deg):
    good, pts = street()
    G = about([0, 1, 0], deg)  # the street runs north through the origin, so no camera moves: the GPS checks cannot see this
    bad = good.copy(); bad[:, :3, :3] = G @ good[:, :3, :3]
    assert np.allclose(bad[:, :3, 3], good[:, :3, 3])
    c2w, world = level(good, bad, [p @ G.T for p in pts])
    assert np.allclose(c2w, good, atol=1e-6)
    assert all(np.allclose(a, b, atol=1e-6) for a, b in zip(world, pts))  # its points come along


def test_levelling_keeps_what_refinement_found_and_leaves_a_good_street_alone():
    good, pts = street()
    fine = good.copy()
    for i in range(len(fine)):
        fine[i, :3, :3] = about([0, 0, 1], 3 * np.sin(i)) @ good[i, :3, :3]  # better headings: no tilt
    c2w, world = level(good, fine, pts)
    assert np.allclose(c2w, fine, atol=1e-6) and all(np.allclose(a, b, atol=1e-6) for a, b in zip(world, pts))
    G = about([0, 1, 0], 40)
    c2w, _ = level(good, np.concatenate([np.concatenate([G @ fine[:, :3, :3], fine[:, :3, 3:]], 2), fine[:, 3:]], 1), pts)
    assert np.allclose(c2w, fine, atol=1e-6)  # turned back as one, the headings still there


def source():
    cells = json.loads((ROOT / "notebooks/Cornerstone_Mapillary_Batch_Colab.ipynb").read_text())["cells"]
    return "".join(next(c["source"] for c in cells if "Run Unattended" in "".join(c["source"])))


def test_no_function_of_the_notebook_is_overwritten():
    """`step = 0.014` in the Mapillary search once replaced step(), which runs every script: with a Mapillary token no street could be mapped."""
    tree = ast.parse(source())
    functions = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    inside = {id(x) for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) for x in ast.walk(n)}
    set_later = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) and id(n) not in inside}
    assert "step" in functions and not functions & set_later


def test_a_taken_down_street_gets_a_name_that_was_never_live():
    code = source()
    part = code[code.index("def tag_of("):code.index("# Ground and streets already live")]
    space = dict(TAKEN_DOWN={"4870a4a99.mly_a_g0.cbin", "4870a4a9b.mly_b_g1.cbin", "4870a4a9b.mly_b_g1r2.cbin", "4870a4a9b.cbin"})
    exec(part, space)
    assert [space["fresh_tag"](t) for t in ("mly_a_g0", "mly_b_g1", "mly_c_g0")] == ["mly_a_g0r2", "mly_b_g1r3", "mly_c_g0"]
    from tools.verify_cbin import TOKEN_RE
    assert TOKEN_RE.match("4870a4a9b.mly_b_g1r3.cbin")
    assert len(re.findall(r"fresh_tag\(", code)) == 5  # its definition, and every place that names a street


def test_mending_a_tear_beside_tilted_cameras_does_not_send_the_street_into_the_air():
    """Mly ewqaq4sn, 2026-12-31: the last cameras pointed up, the torn steps were laid along them, and the street climbed 27 m."""
    pytest.importorskip("scipy")
    import os
    import scipy.sparse
    import scipy.sparse.linalg

    good, pts = street()
    bad = good.copy()
    bad[40:44, :3, :3] = about([1, 0, 0], 40) @ good[40:44, :3, :3]  # these look up into the sky
    bad[42:, 0, 3] += 12  # and the route tears here
    tree = ast.parse((ROOT / "tools/splat/local_ba.py").read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "heal")
    space = dict(np=np, os=os, scipy=scipy, first=good, w2c=np.linalg.inv(bad), start=good[:, :3, 3].copy(), names=[str(i) for i in range(60)], world=pts, lift=lambda: pts)
    exec(compile(ast.Module(body=[node], type_ignores=[]), "local_ba.py", "exec"), space)
    space["heal"]()
    after = np.linalg.inv(space["w2c"])
    assert np.abs(after[:, 2, 3]).max() < 0.5
    assert np.linalg.norm(np.diff(after[:, :3, 3], axis=0), axis=1).max() < 6

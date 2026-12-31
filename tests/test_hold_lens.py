"""Refinement must not change the lens of a street map: on a straight street almost any lens fits, and phones were then placed 4 to 43 m wrong."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent


def test_the_batch_notebook_and_the_guides_hold_the_lens():
    cells = json.loads((ROOT / "notebooks/Cornerstone_Mapillary_Batch_Colab.ipynb").read_text())["cells"]
    calls = [line for c in cells for line in c["source"] if "vps/whole_walk.py" in line]
    for guide in ("README.md", "CONTRIBUTING.md"):
        calls += [line for line in (ROOT / guide).read_text().splitlines() if "python vps/whole_walk.py" in line]
    assert len(calls) >= 3 and all("--hold-lens" in line for line in calls)


@pytest.mark.parametrize("hold", [True, False])
def test_hold_lens_gives_refinement_the_lens_of_the_first_map(tmp_path, hold):
    """whole_walk.py for real, on a stand-in for the scene and with a stand-in for refinement that notes the lens it was told to keep."""
    ba = tmp_path / "ba"
    ba.write_text(f"#!/bin/sh\nprintf '%s' \"$FOCAL\" > {tmp_path}/focal\nexit 3\n")
    ba.chmod(0o755)
    run = f"""
import sys, types, runpy, numpy as np, cv2
sys.path[:0] = [{str(ROOT / "tools")!r}, {str(ROOT)!r}]
import vps.build_map as b
cv2.imwrite({str(tmp_path / "a.png")!r}, np.zeros((60, 100, 3), np.uint8))
K = np.array([[40., 0, 25], [0, 40, 15], [0, 0, 1]])
from pathlib import Path
f = dict(frame=0, path=Path({str(tmp_path / "a.png")!r}), K_small=K, depth_img_hw=(30, 50), depth=np.ones((30, 50), np.float32), R_c2w=np.eye(3), t_c2w=np.zeros(3))
b.load_scene_frames = lambda scene: ([f], {{}})
import vps.refine as r
r.pose = lambda f: np.eye(4)
sys.argv = ["whole_walk.py", {str(tmp_path)!r}, {str(tmp_path / "whole.npz")!r}, "--no-check"] + {["--hold-lens"] if hold else []!r}
runpy.run_path({str(ROOT / "vps/whole_walk.py")!r}, run_name="__main__")
"""
    env = {k: v for k, v in os.environ.items() if k != "FOCAL"}
    out = subprocess.run([sys.executable, "-c", run], env={**env, "BA_PYTHON": str(ba)}, capture_output=True, text=True)
    assert (tmp_path / "focal").exists(), out.stderr[-1500:]
    told = (tmp_path / "focal").read_text()
    assert np.isclose(float(told), 80) if hold else told == ""  # 40 pixels on the half-size map


def test_fov_flag_freezes_exact_focal_length_for_360_crops(tmp_path):
    """For 360° equirectangular pinhole crops (90° HFOV), --fov 90 must override MapAnything's estimate with exact W / 2."""
    ba = tmp_path / "ba"
    ba.write_text(f"#!/bin/sh\nprintf '%s' \"$FOCAL\" > {tmp_path}/focal\nexit 3\n")
    ba.chmod(0o755)
    run = f"""
import sys, runpy, numpy as np, cv2
sys.path[:0] = [{str(ROOT / "tools")!r}, {str(ROOT)!r}]
import vps.build_map as b
cv2.imwrite({str(tmp_path / "a.png")!r}, np.zeros((60, 100, 3), np.uint8))
K = np.array([[40., 0, 25], [0, 40, 15], [0, 0, 1]])
from pathlib import Path
f = dict(frame=0, path=Path({str(tmp_path / "a.png")!r}), K_small=K, depth_img_hw=(30, 50), depth=np.ones((30, 50), np.float32), R_c2w=np.eye(3), t_c2w=np.zeros(3))
b.load_scene_frames = lambda scene: ([f], {{}})
import vps.refine as r
r.pose = lambda f: np.eye(4)
sys.argv = ["whole_walk.py", {str(tmp_path)!r}, {str(tmp_path / "whole.npz")!r}, "--no-check", "--hold-lens", "--fov", "90"]
runpy.run_path({str(ROOT / "vps/whole_walk.py")!r}, run_name="__main__")
"""
    env = {k: v for k, v in os.environ.items() if k != "FOCAL"}
    subprocess.run([sys.executable, "-c", run], env={**env, "BA_PYTHON": str(ba)}, capture_output=True, text=True)
    assert np.isclose(float((tmp_path / "focal").read_text()), 50.0)  # exact W/2 = 100/2 for 90° HFOV, NOT MapAnything's 80 px!


def test_local_ba_syntax_and_tilt_heal():
    """Verify tools/splat/local_ba.py compiles cleanly and its gravity-tilt heal snaps back rolled cameras without touching upright ones."""
    import ast

    src = (ROOT / "tools/splat/local_ba.py").read_text()
    tree = ast.parse(src)
    heal_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "heal")
    # Build minimal namespace to execute heal() directly without needing pycolmap
    import scipy.sparse, scipy.sparse.linalg

    r0 = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    first = np.tile(np.eye(4), (5, 1, 1))
    first[:, :3, :3] = r0
    first[:, 1, 3] = np.arange(5) * 5.0
    c2w = first.copy()
    # Camera 2 gets a slight 4° nudge (must stay untouched); camera 3 rolls 90° sideways (must snap back!)
    for idx, deg in ((2, 4.0), (3, 90.0)):
        a = np.radians(deg)
        c2w[idx, :3, :3] = r0 @ np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    ns = dict(
        np=np, os=os, scipy=scipy,
        first=first, w2c=np.linalg.inv(c2w), start=first[:, :3, 3].copy(),
        names=[f"{i}.jpg" for i in range(5)],
        world=[np.zeros((2, 3)) for _ in range(5)],
        lift=lambda: [np.ones((2, 3)) * i for i in range(5)],
    )
    exec(compile(ast.Module(body=[heal_node], type_ignores=[]), "local_ba.py", "exec"), ns)
    fixed = ns["heal"](max_tilt_deg=15.0)
    assert fixed == 1
    out_c2w = np.linalg.inv(ns["w2c"])
    # Camera 2 (4° nudge) kept its refined rotation; camera 3 (90° roll) snapped back to initial upright r0!
    assert np.allclose(out_c2w[2, :3, :3], c2w[2, :3, :3], atol=1e-6)
    assert np.allclose(out_c2w[3, :3, :3], r0, atol=1e-6)
    assert np.allclose(ns["world"][3], 3.0) and np.allclose(ns["world"][2], 0.0)

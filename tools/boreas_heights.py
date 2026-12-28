"""Heights on Boreas from finished runs: LoopMap's own, the free DEM alone, and both joined (demfuse.py, unchanged).
Vertical error in meters over every meter of the drive; only the first height is given.  boreas_heights.py DRIVE"""
import os
from pathlib import Path
import sys
import run_video as rv
sys.path[:0] = [str(rv.ROOT / "tools"), str(rv.ROOT)]
import numpy as np
from demfuse import fuse
import scenelib
from maploc.utils.geo import Projection

R = os.path.join(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2])), "boreas/")
seq = sys.argv[1]
lm, gt = np.load(f"{R}runs/{seq}/motion.npz"), np.load(f"{R}gt/{seq}.npz")
L, up = scenelib.level(lm["poses"], lm["keyframes"])
projection = Projection(*gt["ll"][0])
for tag in ("causal", "smoothed"):
    rows = []
    for s in range(3):
        z = np.load(f"{R}runs/{seq}/{tag}_{s}.npz"); i = int(z["frame"][0])
        path, turn = scenelib.plan(L)
        xy, yaw, scale = scenelib.attach(path, turn, z["frame"], np.c_[z["x"], z["y"]])
        dz = ((np.diff(lm["poses"][:, :3, 3], axis=0) * up[:-1]).sum(1) * scale[:-1])[i:]
        ds = np.linalg.norm(np.diff(xy, axis=0), axis=1)[i:]
        h, true = rv.heights(projection, xy[i:], rv.ROOT / "cache"), gt["z"][i:] - gt["z"][i]
        far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(gt["enu"][i:, :2], axis=0), axis=1))]
        at = np.unique(np.searchsorted(far, np.arange(0, far[-1], 1.0)))
        rows.append([np.sqrt(np.mean((q - true)[at] ** 2)) for q in (np.zeros(len(true)), np.r_[0, np.cumsum(dz)], h - h[0], fuse(dz, ds, h))])
    print(tag, "vertical RMSE, runs averaged: flat %.2f, LoopMap %.2f, DEM alone %.2f, joined %.2f m" % tuple(np.mean(rows, 0)), np.round(rows, 2).tolist())

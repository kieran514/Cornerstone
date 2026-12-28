"""How well two passes of the same road agree, for camera paths of the Boreas turn-around (frames 20 to 540).
Fit each path to the truth with one similarity, then compare the offset between passes with the true one."""
import os
from pathlib import Path
import sys, numpy as np
from scipy.spatial import cKDTree
gt = np.load(os.path.join(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2])), "boreas/gt/boreas-2021-08-05-13-34.npz"))
def score(fr, C, label):
    g = gt["enu"][fr]; a, b = g - g.mean(0), C - C.mean(0); U, s, V = np.linalg.svd(a.T @ b); S = np.array([1, 1, np.sign(np.linalg.det(U @ V))])
    e = (s * S).sum() / (b**2).sum() * b @ (U * S @ V).T - a
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(g, axis=0), axis=1))]; t = cKDTree(g[:, :2]); m, v = [], []
    for i in range(len(fr)):
        n = [j for j in t.query_ball_point(g[i, :2], 5) if arc[j] - arc[i] > 40]
        if n:
            j = min(n, key=lambda j: np.linalg.norm(g[j] - g[i])); m.append(np.linalg.norm((e[j] - e[i])[:2])); v.append(abs(e[j] - e[i])[2])
    print(f"{label:34} path error {np.sqrt((e[:, :2]**2).sum(1).mean()):.2f} m | passes apart: average {np.mean(m):.2f} m, most {np.max(m):.2f} m, in height {np.mean(v):.2f} m ({len(m)} places)")
if __name__ == "__main__":
    lm = np.load(os.path.join(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2])), "boreas/runs/boreas-2021-08-05-13-34/motion.npz"))
    fr = np.arange(20, 541, 4); score(fr, lm["poses"][fr, :3, 3], "Viewer's LoopMap (windows of 50)")
    for f in sys.argv[1:]:
        z = np.load(f); score(np.array([int(str(n)[:6]) for n in z["names"]]), np.linalg.inv(z["w2c"])[:, :3, 3], f.split("/")[-1])

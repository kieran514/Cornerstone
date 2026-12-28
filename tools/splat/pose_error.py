"""Camera path error against LaMAria's ground truth, after a similarity alignment. pose_error.py POSES.npz..."""
import os
from pathlib import Path
import sys, numpy as np
gt = np.load(os.path.join(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[3])), "lamaria/gt/R_11_5cp.npz"))["enu"]
for f in sys.argv[1:]:
    z = np.load(f); T = z["w2c"]; g = gt[[int(str(s)[:6]) for s in z["names"]]]
    C = -np.einsum("nji,nj->ni", T[:, :3, :3], T[:, :3, 3])
    a, b = g - g.mean(0), C - C.mean(0); U, s, V = np.linalg.svd(a.T @ b); D = np.array([1, 1, np.sign(np.linalg.det(U @ V))])
    e = np.linalg.norm(a - (s * D).sum() / (b**2).sum() * b @ (U * D @ V).T, axis=1)
    print(f"{f.split('/')[-1]:16} path RMSE {100 * np.sqrt((e**2).mean()):.1f} cm, max {100 * e.max():.1f} cm, focal {z['K'].reshape(-1, 3, 3)[0, 0, 0]:.1f}, {len(z['xyz'])} points")

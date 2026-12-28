"""Path error and gap between the two passes of the turn-around, for Boreas camera paths. sample_score.py FILES...
Also with the reference moved by 0.041 s, the lag between video and positions found once on the 131-photo loop."""
import os
from pathlib import Path
import sys, numpy as np
from scipy.spatial import cKDTree
gt = np.load(os.path.join(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[3])), "boreas/gt/boreas-2021-08-05-13-34.npz"))
t = gt["t"].astype(float); t = (t - t[0]) / 1e6 if t[-1] - t[0] > 1e6 else t - t[0]
v = np.gradient(gt["enu"], axis=0) / np.gradient(t)[:, None]


def fit(a, C):
    A, B = a - a.mean(0), C - C.mean(0); U, s, V = np.linalg.svd(A.T @ B); S = np.array([1, 1, np.sign(np.linalg.det(U @ V))])
    return (s * S).sum() / (B**2).sum() * B @ (U * S @ V).T - A


for f in sys.argv[1:]:
    try:
        z = np.load(f)
    except FileNotFoundError:
        print(f"{f.split('/')[-1]:26} missing"); continue
    fr = np.array([int(str(n)[:6]) for n in z["names"]]); C = np.linalg.inv(z["w2c"])[:, :3, 3]; res = []
    g = gt["enu"][fr]; arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(g, axis=0), axis=1))]
    loop = np.flatnonzero((fr >= 20) & (fr <= 540)); tree = cKDTree(g[loop, :2]); pairs = []
    for i in loop:
        c = [j for j in loop[tree.query_ball_point(g[i, :2], 5)] if arc[j] - arc[i] > 40]
        if c:
            pairs.append((i, min(c, key=lambda j: np.linalg.norm(g[j] - g[i]))))
    for lag in (0, -0.041):
        ref = gt["enu"][fr] + lag * v[fr]; e = fit(ref, C)
        el = fit(ref[loop], C[loop]); at = {k: i for i, k in enumerate(loop)}
        gap = [np.linalg.norm((el[at[j]] - el[at[i]])[:2]) for i, j in pairs]
        res += [np.sqrt((e**2).sum(1).mean()), np.linalg.norm(e, axis=1).max(), np.mean(gap) if gap else np.nan]
    print(f"{'/'.join(f.split('/')[-2:]):26} error {res[0]:.2f} m, max {res[1]:.2f}, gap {res[2]:.2f} | lag removed: error {res[3]:.2f}, max {res[4]:.2f}, gap {res[5]:.2f} m | focal {z['K'].reshape(-1, 3, 3)[0, 0, 0]:.0f}")

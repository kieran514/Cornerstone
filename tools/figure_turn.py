"""Paper figure: the Boreas turn-around from above, both passes in different colours: COLMAP, joined windows, one pass. CPU."""
import os
from pathlib import Path
import numpy as np, cv2, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"], "pdf.fonttype": 42})
B = os.path.join(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2])), "boreas/"); g = np.load(B + "gt/boreas-2021-08-05-13-34.npz"); enu = g["enu"]; t = g["t"].astype(float); t = (t - t[0]) / 1e6 if t[-1] - t[0] > 1e6 else t - t[0]; vel = np.gradient(enu, axis=0) / np.gradient(t)[:, None]
fig, axs = plt.subplots(3, 1, figsize=(3.4, 2.72), dpi=300); first = None; GAP = {"COLMAP": "5.37", "Joined LoopMap windows": "0.45", "One LoopMap pass": "0.10"}  # tools/splat/sample_score.py, reference clock lag removed
for a, (f, name) in zip(axs, (("bench/300/colmap.npz", "COLMAP"), ("bench/300/init.npz", "Joined LoopMap windows"), ("sampled/300_light.npz", "One LoopMap pass"))):
    z = np.load(B + f); fr = np.array([int(str(n)[:6]) for n in z["names"]]); C = np.linalg.inv(z["w2c"])[:, :3, 3]; G = enu[fr] - .041 * vel[fr]; L = np.flatnonzero((fr >= 20) & (fr <= 540)); A, X = G[L], C[L]; ma, mx = A.mean(0), X.mean(0); U, s, V = np.linalg.svd((A - ma).T @ (X - mx)); S = np.array([1, 1, np.sign(np.linalg.det(U @ V))]); k = (s * S).sum() / ((X - mx) ** 2).sum(); P = k * (X - mx) @ (U * S @ V).T
    if first is None: q = A - ma; first = np.linalg.svd(q[:, :2] - q[:, :2].mean(0))[2]
    R = first * [[1], [1]]; p, q = P[:, :2] @ R.T, (A - ma)[:, :2] @ R.T; e = np.linalg.norm(P - (A - ma), axis=1); print(name, "rms %.2f max %.2f" % (np.sqrt((e**2).mean()), e.max()), q.min(0).round(), q.max(0).round())
    a.plot(*q.T, color="#59b37a", lw=3.2, alpha=.5, solid_capstyle="round"); a.plot(*p.T, color="#18181B", lw=.8); a.set_aspect("equal"); a.set_xlim(-98, 93); a.set_ylim(-23.5, 26); a.set_xticks([]); a.set_yticks([]); a.text(.012, .93, f"{name}: the two passes end up {GAP[name]} m apart", transform=a.transAxes, size=6, va="top", bbox=dict(fc="w", ec="none", pad=1, alpha=.85)); [x.set_color("#c8ccd2") for x in a.spines.values()]
fig.subplots_adjust(.006, .006, .994, .994, 0, .05); fig.savefig("out/figs/fig_turn.pdf"); fig.savefig("out/figs/fig_turn.png", dpi=250)

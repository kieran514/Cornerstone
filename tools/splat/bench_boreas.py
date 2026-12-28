"""Photos for the scaling test: 1,000 of the Boreas drive, evenly spaced along the road, and nested subsets.
bench_boreas.py make | score POSES.npz..."""
import os
import sys
from pathlib import Path
import numpy as np
B = (Path(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[3]))) / "boreas"); D = "boreas-2021-08-05-13-34"
gt = np.load(B / "gt" / f"{D}.npz")
if sys.argv[1] == "make":
    a = np.r_[0, np.cumsum(np.linalg.norm(np.diff(gt["enu"], axis=0), axis=1))]
    i = np.unique(np.searchsorted(a, np.linspace(0, a[-1], 1001)))[:1000]
    print(len(i), "photos, spacing median %.2f m" % np.median(np.diff(a[i])))
    for n in (100, 300, 1000):
        d = B / f"bench/{n}/images"; d.mkdir(parents=True, exist_ok=True)
        for k in i[:n]:
            f = d / f"{k:06}.jpg"
            if not f.exists(): f.symlink_to(B / "photos" / D / f.name)
else:
    for f in sys.argv[2:]:
        z = np.load(f); g = gt["enu"][[int(str(s)[:6]) for s in z["names"]]]; C = np.linalg.inv(z["w2c"])[:, :3, 3]
        a, b = g - g.mean(0), C - C.mean(0); U, s, V = np.linalg.svd(a.T @ b); S = np.array([1, 1, np.sign(np.linalg.det(U @ V))])
        e = np.linalg.norm(a - (s * S).sum() / (b**2).sum() * b @ (U * S @ V).T, axis=1)
        length = np.linalg.norm(np.diff(g, axis=0), axis=1).sum()
        print(f"{'/'.join(f.split('/')[-2:]):24} {len(g)} photos, {length:.0f} m: error RMSE {np.sqrt((e**2).mean()):.2f} m, max {e.max():.2f} m, focal {z['K'].reshape(-1,3,3)[0,0,0]:.0f} (true {gt['focal']*1024:.0f})")

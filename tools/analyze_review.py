"""Label confidence, and systematic offsets between KITTI and OSM."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
OUT = ROOT / "experiments/selfteach"
L, C = np.load(OUT / "labels256.npz"), np.load(OUT / "confidence256.npz")
print("LABEL CONFIDENCE: % of labels within 1 / 3 / 5 m, by most confident fraction kept")
for name in ("single", "fused"):
    e = np.linalg.norm(L[name][:, :2] - L["gt"][:, :2], axis=1)
    for k, measure in enumerate(("margin to 2nd peak", "entropy")):
        order = np.argsort(-C[name][:, k])
        cols = []
        for keep in (1.0, 0.75, 0.5, 0.25):
            x = e[order[: int(keep * len(e))]]
            cols.append(f"{keep:.0%}: " + "/".join(f"{100 * np.mean(x < t):.1f}" for t in (1, 3, 5)))
        print(f"  {name:6s} {measure:18s}", "  ".join(cols))
lines = (ROOT / "datasets/kitti/test2_files.txt").read_text().split("\n")
drives = np.array([l.split("/")[1] for l in lines if l])
z = np.load(OUT / "eval_original_0.npz")
print("OFFSET of the original model, predictions within 5 m and 10 deg: median east, north, right, forward (m), yaw (deg)")
for split, sel in (("train", None), ("test", np.flatnonzero(drives != "2011_10_03_drive_0027_sync")[::4])):
    p, g = z[f"pred_{split}"], z[f"gt_{split}"]
    d, a = p[:, :2] - g[:, :2], np.deg2rad(g[:, 2])  # yaw is clockwise from north
    fwd, right = np.c_[np.sin(a), np.cos(a)], np.c_[np.cos(a), -np.sin(a)]
    dy = (p[:, 2] - g[:, 2] + 180) % 360 - 180
    X = np.c_[d, (d * right).sum(1), (d * fwd).sum(1), dy]
    ok = (np.linalg.norm(d, axis=1) < 5) & (np.abs(dy) < 10)
    groups = np.full(len(p), "0027 (training)") if sel is None else drives[sel]
    for n in np.unique(groups):
        m = ok & (groups == n)
        if m.sum() >= 10:
            r = 100 * np.mean(np.linalg.norm(d[groups == n], axis=1) < 3)
            print(f"  {n:28s} n={m.sum():3d}/{(groups == n).sum():3d}", np.round(np.median(X[m], 0), 2), f"recall@3m {r:.0f}%")

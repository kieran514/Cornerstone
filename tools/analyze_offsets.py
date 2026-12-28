"""Is there a constant shift between KITTI and OSM on each drive? Estimate it on one half
of the blocks of a drive, apply it to the other half, and see if the recall improves."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
OUT = ROOT / "experiments/selfteach"
lines = (ROOT / "datasets/kitti/test2_files.txt").read_text().split("\n")
drives = np.array([l.split("/")[1] for l in lines if l])
drives = drives[drives != "2011_10_03_drive_0027_sync"][::4]
rng = np.random.RandomState(0)
for arm in ("original_0", "fused2_1", "gt2_0", "gt2_1"):
    z = np.load(OUT / f"eval_{arm}.npz")
    if "pred_test" not in z:
        continue
    d = z["pred_test"][:, :2] - z["gt_test"][:, :2]
    dy = np.abs((z["pred_test"][:, 2] - z["gt_test"][:, 2] + 180) % 360 - 180)
    ok = (np.linalg.norm(d, axis=1) < 5) & (dy < 10)
    print(arm)
    before, after = [], []
    for n in np.unique(drives):
        i = np.flatnonzero(drives == n)
        half = np.arange(len(i)) >= len(i) // 2
        fixed = np.linalg.norm(d[i], axis=1)
        est = []
        for h in (half, ~half):
            fit = i[h][ok[i[h]]]
            shift = np.median(d[fit], 0) if len(fit) >= 5 else np.zeros(2)
            est.append(np.round(shift, 1).tolist())
            fixed[~h] = np.linalg.norm(d[i[~h]] - shift, axis=1)
        before.append(np.linalg.norm(d[i], axis=1)); after.append(fixed)
        r = lambda e: "/".join(f"{100 * np.mean(e < t):.0f}" for t in (1, 3, 5))
        print(f"  {n[:21]} n={len(i):3d} shift east,north 2nd half {est[0]} 1st half {est[1]}  recall {r(before[-1])} -> {r(fixed)}")
    r = lambda e: "/".join(f"{100 * np.mean(np.concatenate(e) < t):.1f}" for t in (1, 3, 5))
    print("  all:", r(before), "->", r(after))

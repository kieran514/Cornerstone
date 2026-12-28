"""Lateral and longitudinal changes on new streets with block-bootstrap intervals. CPU only."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
OUT = ROOT / "experiments/selfteach"
lines = [l for l in (ROOT / "datasets/kitti/test2_files.txt").read_text().split("\n") if l]
keep = [l for l in lines if "2011_10_03_drive_0027" not in l][::4]
drive = np.array([l.split("/")[1][:21] for l in keep])
frame = np.array([int(Path(l.split()[0]).stem) for l in keep])
T = np.array([1, 3, 5])


def load(arm):
    files = sorted(OUT.glob(f"eval_{arm}_[0-9].npz"))
    return np.mean([np.load(f)["test"][:, :, None] < T for f in files], 0)


ok = {a: load(a) for a in ("original", "rel", "fused2", "gt2", "fused2_unf", "gt2_unf")}
assert len(ok["original"]) == len(drive)
_, inv = np.unique([f"{d}/{f // 100}" for d, f in zip(drive, frame)], return_inverse=True)
n, rng = inv.max() + 1, np.random.RandomState(0)
c = np.stack([np.bincount(rng.randint(0, n, n), minlength=n) for _ in range(4000)])
size = np.bincount(inv)
print("blocks", n)
for a, b in (("fused2_unf", "original"), ("gt2_unf", "original"), ("fused2_unf", "fused2"), ("gt2_unf", "gt2"), ("fused2_unf", "gt2_unf"), ("fused2", "rel")):
    print(f"{a} - {b}")
    for q, name in ((1, "lat"), (2, "lon"), (3, "head")):
        row = []
        for t in range(3):
            d = (ok[a] - ok[b])[:, q, t]
            lo, hi = np.percentile(100 * (c @ np.bincount(inv, d)) / (c @ size), [2.5, 97.5])
            row.append(f"@{T[t]} {100 * d.mean():+.1f} [{lo:+.1f},{hi:+.1f}]")
        print(f"   {name:5s}", "  ".join(row))
print("lateral / heading @1 by drive: original -> fused2_unf")
for d in np.unique(drive):
    m = drive == d
    print("  ", d, m.sum(), *(f"{w} {100 * ok['original'][m, q, 0].mean():.0f}->{100 * ok['fused2_unf'][m, q, 0].mean():.0f}" for q, w in ((1, "lat"), (2, "lon"), (3, "head"))))

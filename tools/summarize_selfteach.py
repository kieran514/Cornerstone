"""Results of tools/selfteach.py, averaged over the seeds available for each arm.

95% intervals: bootstrap over blocks of ~10 s of driving. They ignore the training seeds.
"""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
OUT = ROOT / "experiments/selfteach"
DRIVE = "2011_10_03_drive_0027_sync"
lines = (ROOT / "datasets/kitti/test2_files.txt").read_text().split("\n")
frames = [l.split()[0].split("/")[1:] for l in lines if l]
drives = np.array([d for d, _ in frames])
index = np.array([int(Path(n).stem) for _, n in frames])
labels = np.load(OUT / "labels.npz")["gt"]
arms = ("original", "single", "fused", "gt", "rel", "fused2", "gt2", "fused2_unf", "gt2_unf")
runs = {a: [np.load(f) for f in sorted(OUT.glob(f"eval_{a}_[0-9].npz"))] for a in arms}
runs = {a: r for a, r in runs.items() if r}
# the frames of the test split, and position along the drive for the training one
blocks = {
    "test": [f"{drives[i]}/{index[i] // 100}" for i in np.flatnonzero(drives != DRIVE)[::4]],
    "train": (np.arange(len(labels))[::3] // 24).tolist(),  # keyframes 3 m apart
}
for split, name in (("train", "TRAINING STREET"), ("test", "NEW STREETS")):
    _, inv = np.unique(blocks[split], return_inverse=True)
    n, size = inv.max() + 1, np.bincount(inv)
    rng = np.random.RandomState(0)
    counts = np.stack([np.bincount(rng.randint(0, n, n), minlength=n) for _ in range(4000)])

    def ci(d):
        q = 100 * (counts @ np.bincount(inv, d)) / (counts @ size)
        return "%+5.1f [%+5.1f,%+5.1f]" % (100 * d.mean(), *np.percentile(q, [2.5, 97.5]))

    ok = {
        a: np.mean([(r[split][:, :, None] < np.array([1, 3, 5])) for r in rs], 0)
        for a, rs in runs.items()
    }
    print(f"\n{name}: {len(inv)} frames. Recall within 1/3/5 (m or deg)")
    for a, x in ok.items():
        assert len(x) == len(inv)
        m = 100 * x.mean(0)
        cols = [f"{w} " + "/".join(f"{v:4.1f}" for v in m[c]) for c, w in enumerate(("2D", "lat", "lon", "head"))]
        print(f"{a:10s} seeds={len(runs[a])} ", "  ".join(cols))
    for a, b in (("fused2", "rel"), ("fused2", "gt2"), ("fused2", "original"), ("gt2", "original"), ("gt2_unf", "gt2"), ("fused2_unf", "fused2"), ("gt2_unf", "original"), ("fused2_unf", "original")):
        if a in ok and b in ok:
            d = ok[a] - ok[b]
            print(f"{a}-{b}:", " | ".join(f"{w}@{t} {ci(d[:, c, i])}" for c, w in ((0, "2D"), (3, "head")) for i, t in enumerate((1, 3, 5))))

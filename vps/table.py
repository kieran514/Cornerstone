"""One line per method over all streets: python vps/table.py NAME... (results of patches.py, nearby.py, joint.py); only the photos every NAME has."""
import sys, numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
import json
from vps.kitti_revisit import OUT, errors
names, blocks = sys.argv[1:], [b["name"] for b in json.loads((OUT / "blocks.json").read_text())]; R = {n: [] for n in names}
for b in blocks:
    if not all((OUT / b / f"{n}.npz").exists() for n in names): continue
    both = set.intersection(*[set(map(str, np.load(OUT / b / f"{n}.npz")["names"])) for n in names])
    for n in names:
        e, ms = errors(b, n); ms = np.broadcast_to(ms, len(e)) if np.size(ms) == 1 else ms; ok = [str(q) in both for q in np.load(OUT / b / f"{n}.npz")["names"]]; R[n].append(np.c_[e, ms][ok])
for n in names:
    x = np.concatenate(R[n]); q = x[:, 3]; print(f"{n:22} {len(x):4} photos {len(R[n])} streets | {np.median(q)*100:4.0f} cm {np.median(x[:, 1]):.2f} deg | within .1/.25/.5/1 m " + "/".join(f"{100*np.mean((q<d)&(x[:,1]<5)):.0f}" for d in (.1, .25, .5, 1)) + f" | lost {100*np.mean(x[:,0]>5):.0f}% | {np.median(x[:, 4]):.0f} ms")

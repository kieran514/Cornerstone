"""Overlapping windows of photos for LoopMap, and joining them into one model."""
import os, sys, tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent.parent))
from loopmap_chain import chain
WINDOW, SHARED = int(os.environ.get("PHOTOS", 100)), 20


def windows(n):
    if n <= WINDOW:
        return [(0, n)]
    first = list(range(0, n - WINDOW, WINDOW - SHARED)) + [n - WINDOW]
    return [(a, a + WINDOW) for a in first]


def join(parts):
    """Camera-to-world and depth of every photo on one scale, from [(first photo, c2w, depth)]."""
    if len(parts) == 1:
        return parts[0][1], parts[0][2]
    with tempfile.TemporaryDirectory() as d:
        for i, (a, c2w, depth) in enumerate(parts):
            np.savez(f"{d}/chunk_{i:03}.npz", frames=np.arange(a, a + len(c2w)), poses=c2w, depth=depth)
        chain("photos", Path(d), f"{d}/joined.npz")
        z = np.load(f"{d}/joined.npz")
        assert (z["keyframes"] == np.arange(len(z["poses"]))).all()
        return z["poses"], np.stack([parts[c][2][i - parts[c][0]] * s for i, (c, s) in enumerate(zip(z["chunk"], z["scale"]))])

"""Join the chunks of LoopMap into one trajectory per drive, up to scale. No KITTI poses.

Rotation and translation: least squares over the shared cameras. Scale: ratio of the depth of
the shared photos, which is precise and works when standing still. It was wrong by 3x at two
joins of a walk (LaMAria R-11), so a similarity fitted to the shared camera centres overrules it
if they differ by more than 5% (KITTI: at most 3%), the cameras move, and both paths have the same shape.
Cameras alone drift more than depth on KITTI. LoopMap has no meters, so the rule has none.
python tools/loopmap_chain.py DRIVE...   ->  experiments/selfteach/loopmap_DRIVE.npz
"""
import os
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).parent.parent
SRC = (Path(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2]))) / "loopmap/out")


DIFFER, MISFIT, EXTENT = 0.05, 0.1, 0.1  # log scale; of the size of the overlap's path; of the median depth


def similarity(G, B):
    """Scale from B to G, and what is left over relative to the size of G (Umeyama)."""
    g, b = G - G.mean(0), B - B.mean(0)
    U, S, V = np.linalg.svd(g.T @ b)
    D = np.array([1, 1, np.sign(np.linalg.det(U @ V))])
    s = (S * D).sum() / max((b**2).sum(), 1e-12)
    return s, np.sqrt(((g - s * b @ (U * D @ V).T) ** 2).sum() / max((g**2).sum(), 1e-12))


def chain(drive, src=None, out_file=None, metric=False):
    parts = [dict(np.load(f)) for f in sorted((src or SRC / drive).glob("chunk_*.npz"))]
    frames, poses = list(parts[0]["frames"]), [p for p in parts[0]["poses"]]
    checks, used, s_total = [], [], 1.0
    origin = [(0, 1.0)] * len(frames)  # chunk and scale of each keyframe
    for c, (a, b) in enumerate(zip(parts, parts[1:]), 1):
        shared = np.intersect1d(a["frames"], b["frames"])
        ia, ib = np.searchsorted(a["frames"], shared), np.searchsorted(b["frames"], shared)
        if metric:
            # MapAnything-Apache chunks are already metric SE(3): avoid cumulative depth-ratio scale collapse at stops!
            s, overrule = 1.0, False
            used.append(False)
        else:
            # Mask top 15% (sky) and bottom 20% (car bonnet/hood/near pavement) before taking depth scale ratio
            dh = a["depth"].shape[1]
            y0, y1 = int(0.15 * dh), max(int(0.80 * dh), int(0.15 * dh) + 1)
            da, db = np.maximum(a["depth"][ia, y0:y1], 1e-6), np.maximum(b["depth"][ib, y0:y1], 1e-6)
            ratio = np.median(np.log(da / db).reshape(len(shared), -1), 1)
            by_depth = np.exp(np.median(ratio))
            centres = a["poses"][ia][:, :3, 3]
            by_camera, misfit = similarity(centres, b["poses"][ib][:, :3, 3])
            extent = 2 * np.sqrt(((centres - centres.mean(0)) ** 2).sum(1).mean()) / np.median(a["depth"][ia])
            moving = misfit < MISFIT and extent > EXTENT
            overrule = moving and abs(np.log(by_camera / by_depth)) > DIFFER
            s = (by_camera if overrule else by_depth) * s_total  # scale of chunk b in the global frame
            used.append(overrule)
            if abs(np.log(by_camera / by_depth)) > DIFFER:
                print(f"   join {c}: camera scale / depth scale {by_camera / by_depth:.2f}, misfit {misfit:.2f}, using {'cameras' if overrule else 'depth'}")
        G = np.array([poses[frames.index(f)] for f in shared])
        B = b["poses"][ib]
        R = Rotation.from_matrix(G[:, :3, :3] @ B[:, :3, :3].transpose(0, 2, 1)).mean().as_matrix()
        t = np.median(G[:, :3, 3] - s * B[:, :3, 3] @ R.T, 0)
        fit = np.linalg.norm(G[:, :3, 3] - s * B[:, :3, 3] @ R.T - t, axis=1)
        step = lambda P: np.linalg.norm(np.diff(P[:, :3, 3], axis=0), axis=1).sum()
        checks.append((s / (step(G) / step(B)), np.max(fit) / step(G)))
        # keep the first half of the overlap from a, the second from b
        cut = shared[len(shared) // 2]
        keep = [i for i, f in enumerate(frames) if f < cut]
        frames, poses, origin = [frames[i] for i in keep], [poses[i] for i in keep], [origin[i] for i in keep]
        for f, P in zip(b["frames"], b["poses"]):
            if f >= cut:
                M = np.eye(4)
                M[:3, :3], M[:3, 3] = R @ P[:3, :3], s * R @ P[:3, 3] + t
                frames.append(f)
                poses.append(M)
                origin.append((c, s))
        s_total = s
    frames, P = np.array(frames), np.array(poses)
    assert (np.diff(frames) > 0).all()
    every = np.arange(frames[-1] + 1)
    out = np.tile(np.eye(4), (len(every), 1, 1))
    U, _, V = np.linalg.svd(P[:, :3, :3])
    out[:, :3, :3] = Slerp(frames, Rotation.from_matrix(U @ V))(every).as_matrix()
    for k in range(3):
        out[:, k, 3] = np.interp(every, frames, P[:, k, 3])
    np.savez(out_file or ROOT / f"experiments/selfteach/loopmap_{drive}.npz", poses=out, keyframes=frames, chunk=[o[0] for o in origin], scale=[o[1] for o in origin])
    checks = np.array(checks).reshape(-1, 2) if checks else np.array([[1.0, 0.0]])  # a single chunk
    print(f"{drive}: {len(parts)} chunks, {len(every)} frames; {sum(used)} of {len(used)} joins by the cameras; worst misfit {100 * checks[:, 1].max():.1f}% of the overlap")


if __name__ == "__main__":
    for d in sys.argv[1:]:
        chain(d)

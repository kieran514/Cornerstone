"""Wayspots turned the right way up (stored sideways, sky on the left): photos, camera directions, intrinsics and LoopMap depth, all together.
upright.py make            -> public/wayspots_up/SCENE/{map,query}/{rgb,poses,calibration} (train, test: the same folders)
upright.py score NAME...   ACE's registered poses in wayspots_up/ace_out -> share within 10 cm and 5 degrees"""
import os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2, numpy as np
V = (Path(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2]))) / "vps_ace/public"); A, B = V / "wayspots", V / "wayspots_up"
TURN = np.array([[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])  # old camera axes -> new: right = old up, down = old right


def one(s):
    for old, new in (("train", "map"), ("test", "query")):
        F, P, K = [sorted((A / s / old / k).iterdir()) for k in ("rgb", "poses", "calibration")]; assert len(F) == len(P) == len(K)
        for k in ("rgb", "poses", "calibration"): (B / s / new / k).mkdir(parents=True, exist_ok=True)
        for f, p, k in zip(F, P, K):
            n = f.stem[-5:]; c = np.loadtxt(k); assert c.ndim == 0; cv2.imwrite(str(B / s / new / "rgb" / f"{n}.jpg"), cv2.rotate(cv2.imread(str(f)), cv2.ROTATE_90_CLOCKWISE), [1, 97]); np.savetxt(B / s / new / "poses" / f"{n}.txt", np.loadtxt(p) @ TURN.T); (B / s / new / "calibration" / f"{n}.txt").write_text(repr(float(c)))
        if not (B / s / old).exists(): os.symlink(new, B / s / old)
    z = dict(np.load(A / s / "corner_map/depth.npz")); z["depth"] = np.rot90(z["depth"], -1, (1, 2)).copy(); (B / s / "corner_map").mkdir(exist_ok=True); np.savez(B / s / "corner_map/depth.npz", **z)
    # check: the same 3D points must land on the same picture content in both versions
    from vps.public import split
    _, P, K, (w, h) = split(A / s, "train"); _, Q, J, (W, H) = split(B / s, "train"); assert (W, H) == (h, w); X = P[7][:3, :3] @ (np.random.default_rng(0).uniform(-1, 1, (3, 500)) * [[1], [1], [.2]] + [[0], [0], [3]]) + P[7][:3, 3:]; pr = lambda T, K: (lambda c: (K @ (c / c[2]))[:2])(T[:3, :3].T @ (X - T[:3, 3:])); u, v = pr(P[7], K[7]), pr(Q[7], J[7])
    return f"{s}: {len(P)} photos, {W} x {H}, largest projection difference {np.abs(np.stack([h - u[1], u[0]]) - v).max():.1e} px"


def score(names):
    for name in names:
        R = []
        for S in sorted(B.glob("wayspots_*")) if "side" not in name else [A / f"wayspots_{s}" for s in ("bears", "squarebench")]:
            f = B / "ace_out" / f"{name}-{S.name}_registered_poses.txt"
            if not f.exists(): continue
            got = {Path(l.split()[0]).stem[-5:]: np.array(l.split()[1:], float) for l in f.read_text().splitlines()}; e = []
            for p in sorted((S / "test/poses").iterdir()):
                T = np.loadtxt(p); r = got.get(p.stem[-5:])
                if r is None: e.append((999, 180)); continue
                w, x, y, z = r[:4] / np.linalg.norm(r[:4]); M = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]); c = -M.T @ r[4:7]
                e.append((np.linalg.norm(c - T[:3, 3]), np.degrees(np.arccos(np.clip((np.trace(M.T.T @ T[:3, :3]) - 1) / 2, -1, 1)))))
            t, a = np.array(e).T; R.append(100 * np.mean((t < .1) & (a < 5))); print(f"{name:9}{S.name:22}{len(t):4} photos | within 10 cm 5 deg {R[-1]:5.1f}% | {100*np.median(t):.1f} cm {np.median(a):.2f} deg")
        if R: print(f"{name} mean of {len(R)}: {np.mean(R):.1f}%")


if __name__ == "__main__":
    sys.path[:0] = [str(Path(__file__).resolve().parent.parent)]
    if sys.argv[1] == "make":
        with ProcessPoolExecutor(3) as e: print(*e.map(one, sorted(p.name for p in A.glob("wayspots_*") if p.is_dir())), sep="\n")
    else: score(sys.argv[2:])

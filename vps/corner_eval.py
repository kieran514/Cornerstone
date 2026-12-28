"""The saved corner map (corner_map.py) on every benchmark, one pass and nine passes, with the number of corners that agree: the fallback rule is
applied afterwards, so every threshold is judged on the same answers.   lightglue environment, except table
corner_eval.py kitti BLOCK... | boreas SCENE... | ways SCENE...      -> experiments/selfteach/corner/{SET}_{NAME}.npz
corner_eval.py table"""
import json, os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
import cv2, numpy as np
V, TO = (Path(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2]))) / "vps_ace"), ROOT / "experiments/selfteach/corner"; STEPS = int(os.environ.get("STEP", 0)); NONE = np.full((4, 4), np.nan)


def ask(m, eyes, jobs):
    """jobs: (condition, file, K, true pose, allowed photos or None)"""
    import torch
    out = {k: [] for k in ("cond", "photo", "one", "nine", "n1", "n9", "true", "ms1", "ms9")}
    for cond, file, K, T, allowed in jobs:
        im = cv2.imread(str(file)); torch.cuda.synchronize(); s = time.time(); g = eyes.points(im); J = m.nearest(im, allowed); A, a = m.one(g, J, K) if J else (None, 0); t1 = time.time() - s; s = time.time(); B, b = m.nine(g, J, K) if J else (None, 0); t9 = time.time() - s
        for k, v in zip(out, (cond, str(file), NONE if A is None else A, NONE if B is None else B, a, b, T, 1000 * t1, 1000 * t9)): out[k].append(v)
    return out


def main(kind, names):
    import torch
    from vps.corner_map import build, CornerMap, Detector
    from vps.nearby import Eyes, lifted
    from vps.public import split
    torch.set_grad_enabled(False); eyes, det = Eyes(), Detector(); TO.mkdir(parents=True, exist_ok=True)
    for name in names:
        s = time.time(); f = TO / f"map_{kind}_{name}.npz"
        if kind == "kitti":
            D = V / "revisit" / name; t, z = np.load(D / "truth.npz"), np.load(D / "map.npz"); M = [D / "map/rgb" / str(n) for n in t["map_names"]]; F = [eyes.points(cv2.imread(str(p)))["keypoints"][0].cpu().numpy() for p in M]; X = lifted(D, F); s = time.time(); I = build(eyes, det, M, z["c2w"], z["K"], lambda n, p: X[n], f); far = np.linalg.norm(t["map"][I][None, :, :3, 3] - t["query"][:, None, :3, 3], axis=2); every = np.linalg.norm(t["map"][None, :, :3, 3] - t["query"][:, None, :3, 3], axis=2).min(1)
            jobs = [(c, D / "query/rgb" / str(t["query_names"][q]), z["K"], t["query"][q], far[q] > 10 if c == "far" else None) for q in range(0, len(t["query_names"]), 2) if every[q] < 5 for c in ("easy", "far")]
            jobs += [(c, D / "hard" / c / str(t["query_names"][q]), z["K"], t["query"][q], None) for q in range(0, len(t["query_names"]), 4) if every[q] < 5 for c in ("dark", "blur", "hidden")]
        else:
            S = V / "public" / name if kind == "boreas" else V / "public/wayspots_up" / name; z = np.load(S / "corner_map/depth.npz"); M, P, K, (w, h) = split(S, "train"); I = z["index"]

            def points(n, p):
                d = z_depth[n]; H, W = d.shape; q = d[(p[:, 1] * H / h).astype(int).clip(0, H - 1), (p[:, 0] * W / w).astype(int).clip(0, W - 1)]; i = I[n]; x = (np.c_[p, np.ones(len(p))] @ np.linalg.inv(K[i]).T * q[:, None]) @ P[i][:3, :3].T + P[i][:3, 3]; x[~((q > (1 if kind == "boreas" else 0)) & (q < 60))] = np.nan; return x
            z_depth = z["depth"]; build(eyes, det, [M[i] for i in I], P[I], np.median([K[i] for i in I], 0), points, f, photos=None if kind == "boreas" else 50); jobs = []
            for c in ("clear", "rain", "snow", "night", "nightlit") if kind == "boreas" else ("ways",):
                q, T, J, _ = split(S, f"test_{c}" if kind == "boreas" else "test"); jobs += [(c, q[n], J[n], T[n], None) for n in range(0, len(q), 1 if kind == "boreas" else 3)]
        built = time.time() - s; m = CornerMap(f, eyes); out = ask(m, eyes, jobs[:: STEPS or 1]); np.savez(TO / f"{kind}_{name}{'_time' if STEPS else ''}.npz", mb=f.stat().st_size / 1e6, built=built, **out); print(kind, name, len(jobs), "photos, map %.2f MB," % (f.stat().st_size / 1e6), "corners built in %.0f s" % built, flush=True)


def table(limits=(0, 15, 20, 25, 30, 40, 60, 999)):
    from vps.kitti_revisit import fit, mean_rot
    R = {}
    for f in sorted(TO.glob("*_*.npz")):
        kind, name = f.stem.split("_", 1)
        if kind == "map" or name.endswith("_time"): continue
        z = np.load(f); D = V / "revisit" / name
        if kind == "kitti": t = np.load(D / "truth.npz"); M = np.load(D / "map.npz")["c2w"]; B = fit(M, t["map"])[1]

        def err(E, G):
            if not np.isfinite(E).all(): return 999, 180, np.full(3, np.nan)
            if kind != "kitti": return np.linalg.norm(E[:3, 3] - G[:3, 3]), np.degrees(np.arccos(np.clip((np.trace(E[:3, :3].T @ G[:3, :3]) - 1) / 2, -1, 1))), E[:3, 3] - G[:3, 3]
            near = np.linalg.norm(t["map"][:, :3, 3] - G[:3, 3], axis=1); near = near < max(10, np.sort(near)[8]); g, m = t["map"][near], M[near]; Q = mean_rot(g[:, :3, :3] @ B.T @ m[:, :3, :3].transpose(0, 2, 1)); p = Q @ (E[:3, 3] - m[:, :3, 3].mean(0)) + g[:, :3, 3].mean(0); return np.linalg.norm(p - G[:3, 3]), np.degrees(np.arccos(np.clip((np.trace((Q @ E[:3, :3] @ B).T @ G[:3, :3]) - 1) / 2, -1, 1))), p - G[:3, 3]
        e = {k: [err(E, G) for E, G in zip(z[k], z["true"])] for k in ("one", "nine")}
        for c in dict.fromkeys(z["cond"]):
            i = np.flatnonzero(z["cond"] == c)
            for lim in limits:
                use9 = (z["n1"][i] < lim) & (z["n9"][i] > 0); x = [e["nine" if u else "one"][j] for u, j in zip(use9, i)]; d = np.array([a[2] for a in x]); a = np.array([(q[0], q[1]) for q in x]); near = a[:, 0] < 5; o = np.median(d[near], 0) if kind == "kitti" and near.any() else 0
                R.setdefault((kind, str(c)), {}).setdefault(lim, []).append(np.c_[a, np.nan_to_num(np.linalg.norm(d - o, axis=1), nan=999), z["n1"][i] < lim])
    for (kind, c), by in R.items():
        print(f"== {kind} {c}: {sum(map(len, by[limits[0]]))} photos, {len(by[limits[0]])} scenes")
        for lim, x in by.items():
            v = np.concatenate(x); q = v[:, 2]; print(f"  nine passes below {lim:3} | {100*np.median(q):6.0f} cm {np.median(v[:,1]):6.2f} deg | within .25/.5/1 m " + "/".join(f"{100*np.mean(q<d):.0f}" for d in (.25, .5, 1)) + f" | lost {100*np.mean(v[:,0]>5):3.0f}% | nine passes used on {100*v[:,3].mean():3.0f}%" + (f" | 10 cm 5 deg, mean of scenes {np.mean([100*np.mean((a[:,0]<.1)&(a[:,1]<5)) for a in x]):.1f}%" if kind == "ways" else ""))


if __name__ == "__main__": table() if sys.argv[1] == "table" else main(sys.argv[1], sys.argv[2:])

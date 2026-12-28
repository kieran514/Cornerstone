"""Does the map know when it doesn't know? Photos of OTHER streets (true position over 150 m from every mapped camera, same dataset and camera) are asked
against each saved map, as if the rough GPS had picked the wrong place. The right reply is "not found".
refuse.py kitti|boreas PART PARTS     lightglue environment      -> experiments/selfteach/refuse/{SET}_{PART}.npz
refuse.py table                       with the photos of the RIGHT street from corner_eval.py: what each least number of agreeing corners would do"""
import os
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
import cv2, numpy as np
V, C, TO = (Path(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2]))) / "vps_ace"), ROOT / "experiments/selfteach/corner", ROOT / "experiments/selfteach/refuse"


def questions(kind):
    """(street, condition, photo, true position)"""
    r = []
    for f in sorted(C.glob(f"{kind}_*.npz")):
        if f.stem.endswith("_time"): continue
        z = np.load(f); r += [(f.stem.split("_", 1)[1], str(c), str(p), T[:3, 3]) for c, p, T in zip(z["cond"], z["photo"], z["true"]) if c != "far"]
    return r


def run(kind, part, parts):
    import torch
    from vps.corner_map import CornerMap, ENOUGH
    from vps.nearby import Eyes
    from vps.public import split
    torch.set_grad_enabled(False); eyes, Q, rng, out, s = Eyes(), questions(kind), np.random.default_rng(0), [], time.time(); names = sorted({q[0] for q in Q}); TO.mkdir(exist_ok=True); each = 40 if kind == "kitti" else 80
    for name in names:
        m = CornerMap(C / f"map_{kind}_{name}.npz", eyes); D = V / "revisit" / name; P = np.load(D / "truth.npz")["map"][:, :3, 3] if kind == "kitti" else split(V / "public" / name, "train")[1][:, :3, 3]
        far = [q for q in Q if name[:4] == q[0][:4] and np.linalg.norm(P - q[3], axis=1).min() > 150] if kind == "kitti" else [q for q in Q if q[0] != name and np.linalg.norm(P - q[3], axis=1).min() > 150]
        pick = [far[i] for i in rng.choice(len(far), min(each, len(far)), replace=False)] if far else []
        for street, cond, photo, _ in pick[part::parts]: T, n, k = m.locate(cv2.imread(photo), m.K); out.append((name, street, cond, photo, n if T is not None else 0, k))
        print(name, len(far), "photos of other places,", len(pick[part::parts]), "asked, most agreeing", max([o[4] for o in out if o[0] == name], default=0), f"{time.time()-s:.0f} s", flush=True)
    np.savez(TO / f"{kind}_{part}.npz", **{k: np.array(v) for k, v in zip(("map", "street", "cond", "photo", "n", "passes"), zip(*out))})


def table():
    from vps.corner_map import ENOUGH
    from vps.kitti_revisit import fit, mean_rot
    for kind in ("kitti", "boreas"):
        W = [np.load(f) for f in sorted(TO.glob(f"{kind}_*.npz"))]; n = np.concatenate([w["n"] for w in W]); wc = np.concatenate([w["cond"] for w in W]); right = {}
        for f in sorted(C.glob(f"{kind}_*.npz")):
            if f.stem.endswith("_time"): continue
            z = np.load(f); use9 = (z["n1"] < ENOUGH) & (z["n9"] > 0); T = np.where(use9[:, None, None], z["nine"], z["one"]); k = np.where(use9, z["n9"], z["n1"])
            if kind == "kitti": t = np.load(V / "revisit" / f.stem.split("_", 1)[1] / "truth.npz")["map"]; M = np.load(V / "revisit" / f.stem.split("_", 1)[1] / "map.npz")["c2w"]; B = fit(M, t)[1]

            def off(a, G):  # as corner_eval.py: KITTI's maps are in our own route's coordinates, compared through the mapped cameras nearby
                if kind != "kitti" or not np.isfinite(a).all(): return np.linalg.norm(a[:3, 3] - G[:3, 3])
                near = np.linalg.norm(t[:, :3, 3] - G[:3, 3], axis=1); near = near < max(10, np.sort(near)[8]); g, m = t[near], M[near]; return np.linalg.norm(mean_rot(g[:, :3, :3] @ B.T @ m[:, :3, :3].transpose(0, 2, 1)) @ (a[:3, 3] - m[:, :3, 3].mean(0)) + g[:, :3, 3].mean(0) - G[:3, 3])
            for c, a, G, q in zip(z["cond"], T, z["true"], k): e = off(a, G); right.setdefault(str(c), []).append((q if np.isfinite(e) else 0, e if np.isfinite(e) else 999))
        print(f"== {kind}: {len(n)} photos of the wrong street; agreeing corners median {np.median(n):.0f}, 99% {np.percentile(n,99):.0f}, most {n.max()}  by condition", {str(c): int(n[wc == c].max()) for c in np.unique(wc)})
        for least in (12, 15, 20, 25, 30, 40):
            print(f"  answer from {least:2} corners | wrong street answered {100*np.mean(n>=least):5.1f}% |", " ".join(f"{c}: found {100*np.mean((v[:,0]>=least)&(v[:,1]<5)):.0f}% wrong {100*np.mean((v[:,0]>=least)&(v[:,1]>=5)):.0f}%" for c, v in ((c, np.array(v)) for c, v in right.items())))


if __name__ == "__main__": table() if sys.argv[1] == "table" else run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))

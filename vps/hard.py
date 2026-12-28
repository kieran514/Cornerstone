"""The same difficult second-visit photos for ACE / ACE-G and for the corner map. Every 4th photo within 5 m of the mapped stretch.
python vps/hard.py photos              writes BLOCK/hard/{CONDITION}/*.jpg
python vps/hard.py corners BLOCK...    in the lightglue environment -> hard_{CONDITION}_{nine,ninesep}
python vps/hard.py ace NAME BLOCK...   in the ACE environment (NAME ace, acegq, acegfull) -> hard_{CONDITION}_{NAME}
dark: patches.darken; blur: 21 pixels sideways, like a turn at night; tilt: phone rolled 30 degrees; hidden: a grey van over the middle half;
small: a third of the resolution, blown back up; gps: a clear photo, but the rough position is 60 m off (only matters to the corner map)."""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
import cv2, json, numpy as np
from vps.kitti_revisit import OUT, result
CONDITIONS, ROLL = ("clear", "dark", "blur", "tilt", "hidden", "small", "gps"), 30.0


def picks(b):
    t = np.load(OUT / b / "truth.npz"); return t, [q for q in range(0, len(t["query_names"]), 4) if np.linalg.norm(t["map"][:, :3, 3] - t["query"][q, :3, 3], axis=1).min() < 5]


def spoil(im, c, q):
    h, w = im.shape[:2]
    if c == "dark":
        x = (im / 255.0) ** 2.5 * 0.4 * np.array([0.82, 0.96, 1.12]); return ((x + np.random.default_rng(q).normal(0, 0.02, x.shape)).clip(0, 1) * 255).astype(np.uint8)
    if c == "blur": return cv2.blur(im, (21, 1))
    if c == "tilt": return cv2.warpAffine(im, cv2.getRotationMatrix2D((w / 2, h / 2), ROLL, 1), (w, h))
    if c == "hidden": im = im.copy(); im[int(h * .15):, w // 4 : 3 * w // 4] = 120; return im
    if c == "small": return cv2.resize(cv2.resize(im, None, fx=1 / 3, fy=1 / 3, interpolation=cv2.INTER_AREA), (w, h))
    return im


def level(T):
    """Undo the roll: the pose the camera would have had for the upright photo."""
    a = np.radians(ROLL); Z = np.eye(4); Z[:2, :2] = [[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]; return T @ Z  # tilted pixel = Z * upright pixel


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "photos":
        for b in json.loads((OUT / "blocks.json").read_text()):
            t, Q = picks(b["name"])
            for c in CONDITIONS:
                d = OUT / b["name"] / "hard" / c; d.mkdir(parents=True, exist_ok=True)
                for q in Q: n = str(t["query_names"][q]); cv2.imwrite(str(d / n), spoil(cv2.imread(str(OUT / b["name"] / "query/rgb" / n)), c, q), [1, 95])
    if what == "corners":
        import torch
        from vps.nearby import Eyes, pose
        from vps.patches import Map
        torch.set_grad_enabled(False); eyes = Eyes()
        for b in sys.argv[2:]:
            m = Map(OUT / b, eyes); t, Q = picks(b); C = m.C[:, :2, 3]; along = np.linalg.svd(C - C.mean(0))[2][0]
            for c in CONDITIONS:
                P, S, T = [], [], []; rng = np.random.default_rng(int(b[-4:]))
                for q in Q:
                    im = cv2.imread(str(OUT / b / "hard" / c / str(t["query_names"][q]))); s = time.time(); g = eyes.points(im); kp = g["keypoints"][0].cpu().numpy(); look = (m.L @ eyes.look(im)).cpu().numpy(); here = t["query"][q, :2, 3] + rng.normal(0, 7, 2)
                    if c == "gps": here = here + 60 * along * (1 if (C.mean(0) - here) @ along > 0 else -1)
                    far = np.linalg.norm(C - here, axis=1); near = np.flatnonzero(far < 25); near = near if len(near) > 8 else np.sort(np.argsort(far)[:20]); ref = near[look[near].argmax()]; I = np.unique(np.r_[ref, near[np.linspace(0, len(near) - 1, 10).round().astype(int)[1:-1]]])
                    e, x = m.choose(I, ref, "rep", 1024, rng); M = eyes.match(g, e) if len(kp) > 1 else np.zeros((0, 2), int); p = pose(kp[M[:, 0]].astype(float), x[M[:, 1]].astype(float), m.K); T.append(1000 * (time.time() - s))
                    A = [(eyes.match(g, m.G[i]), m.X[i]) for i in I] if len(kp) > 1 else []; u = np.concatenate([kp[a[:, 0]] for a, _ in A]); x = np.concatenate([x[a[:, 1]] for a, x in A]); ok = np.isfinite(x).all(1); r = pose(u[ok].astype(float), x[ok].astype(float), m.K)
                    P.append(level(p) if c == "tilt" and p is not None else p); S.append(level(r) if c == "tilt" and r is not None else r)
                N = [str(t["query_names"][q]) for q in Q]; result(b, f"hard_{c}_nine", N, P, T, dict(mb=0, build=0)); result(b, f"hard_{c}_ninesep", N, S, T, dict(mb=0, build=0))
            print(b, len(Q), flush=True)
    if what == "ace":
        import os, shutil, tempfile
        from vps.ace_map import Localiser
        name = sys.argv[2]; tmp = Path(tempfile.mkdtemp()); B = []
        for i, b in enumerate(sys.argv[3:]):
            files = [k for k in ("head", "map") if (OUT / f"ace_out/{name}-{b}_{k}.pt").exists()]; [os.symlink(OUT / f"ace_out/{name}-{b}_{k}.pt", tmp / f"block_{i:03d}_{k}.pt") for k in files]; B.append(dict(id=i, files=files, center=np.load(OUT / b / "map.npz")["center"].tolist()))
        (tmp / "index.json").write_text(json.dumps(dict(blocks=B, origin={}))); L = Localiser(tmp)
        for i, b in enumerate(sys.argv[3:]):
            t, Q = picks(b); K = np.load(OUT / b / "map.npz")["K"]; W = cv2.imread(str(next((OUT / b / "hard/clear").glob("*.jpg")))).shape[1]; fov = float(np.degrees(2 * np.arctan(W / 2 / K[0, 0])))
            for c in CONDITIONS:
                P, T = [], []
                for q in Q: s = time.time(); _, _, p = L.locate(OUT / b / "hard" / c / str(t["query_names"][q]), [B[i]], fov); T.append(1000 * (time.time() - s)); P.append(level(p) if c == "tilt" and p is not None else p)
                result(b, f"hard_{c}_{name}", [str(t["query_names"][q]) for q in Q], P, T, dict(mb=0, build=0))
            print("DONEBLOCK", b, len(Q), flush=True)

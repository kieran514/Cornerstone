"""The precise step of the VPS: a small map of 3D points with SIFT descriptors per street block, and matching a new photo to it.
Points are seen in 3+ photos and triangulated with the BA-refined cameras (vps/refine.py), so passing cars drop out. No photos are
stored, but descriptors are: unlike the network's map, they can partly be turned back into images.

python vps/match_map.py build SCENE BA OUT [BLOCK...]          writes OUT/points_XXX.npz and OUT/points.json
python vps/match_map.py gap SCENE BA BLOCK...                  test: map without a 5 s stretch, photos from that stretch
python vps/match_map.py locate OUT PHOTO LAT LON [FOV]         LAT LON rough (30 m), FOV horizontal degrees
Env: GAP half the hidden stretch in keyframes (6 = 5 s); APART folder of refine.py run with the same GAP: the map's cameras never saw the hidden photos.
POINTS most points kept per block (18000 = 2.4 MB)."""
import json, math, os, sys, time
from pathlib import Path
import cv2, numpy as np, torch
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
import scenelib
from vps.build_map import apply_refined, load_scene_frames, pose_errors, scale_K, split_into_blocks
DEV = "cuda" if torch.cuda.is_available() else "cpu"
KEEP, REACH, NEAR = int(os.environ.get("POINTS", 18000)), (1, 2, 4), 45.0
cv2.setNumThreads(4)


def features(bgr, n=4000, sky=True):
    k, d = cv2.SIFT_create(n, contrastThreshold=0.02).detectAndCompute(bgr, None)
    if d is None: return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)
    p, d = np.float32([q.pt for q in k]), np.sqrt(d / np.maximum(d.sum(1, keepdims=True), 1e-6))  # RootSIFT: unit length
    if sky:
        m = ~scenelib.sky_mask(bgr)[p[:, 1].astype(int), p[:, 0].astype(int)]; p, d = p[m], d[m]
    return p, d


def two_best(a, b):
    s = torch.as_tensor(a, device=DEV) @ torch.as_tensor(b, device=DEV).T
    v, i = s.topk(2, 1); return v, i, s.argmax(0)


def pairs(a, b, ratio=0.8):
    if min(len(a), len(b)) < 2: return np.zeros((0, 2), int)
    v, i, back = two_best(a, b); d = (2 - 2 * v).clamp(min=0).sqrt(); me = torch.arange(len(a), device=DEV)
    ok = (d[:, 0] < ratio * d[:, 1]) & (back[i[:, 0]] == me)
    return torch.stack([me[ok], i[ok, 0]], 1).cpu().numpy()


def matrix(f, K): return K @ np.c_[f["R_c2w"].T, -f["R_c2w"].T @ f["t_c2w"]]


def build(frames, keep=KEEP, seen=False):
    """frames in walking order, with R_c2w, t_c2w and K at photo size -> xyz, descriptor (uint8); seen=True: xyz, and which
    photo saw which point at which pixel (every point kept), to train a network on."""
    F = [features(cv2.imread(str(f["path"]))) for f in frames]; M = np.stack([matrix(f, f["K"]) for f in frames])
    start = np.r_[0, np.cumsum([len(p) for p, _ in F])]; up = np.arange(start[-1])
    def root(x):
        while up[x] != x: up[x] = up[up[x]]; x = up[x]
        return x
    for i in range(len(F)):
        for o in REACH:
            j = i + o
            if j >= len(F): continue
            for a, b in pairs(F[i][1], F[j][1]):
                a, b = root(start[i] + a), root(start[j] + b)
                if a != b: up[max(a, b)] = min(a, b)
    r = np.array([root(x) for x in range(start[-1])]); P, D = np.concatenate([p for p, _ in F]), np.concatenate([d for _, d in F])
    view = np.repeat(np.arange(len(F)), np.diff(start)); order = np.argsort(r, kind="stable"); _, at, n = np.unique(r[order], return_index=True, return_counts=True)
    C = np.stack([f["t_c2w"] for f in frames]); X, E, N, O = [], [], [], []
    for s, k in zip(at, n):
        if k < 3: continue
        q = order[s : s + k]; v = view[q]
        if len(np.unique(v)) < 3: continue
        for _ in range(2):  # triangulate, drop the views that disagree, once more
            m, p = M[v], P[q]; A = np.concatenate([p[:, :1] * m[:, 2] - m[:, 0], p[:, 1:] * m[:, 2] - m[:, 1]])
            A = A / np.linalg.norm(A, axis=1, keepdims=True); x = np.linalg.svd(A)[2][-1]
            if abs(x[3]) < 1e-9: break
            x = x / x[3]; c = m @ x; e = np.linalg.norm(c[:, :2] / c[:, 2:] - p, axis=1); good = (e < 3) & (c[:, 2] > 0.5)
            if good.sum() < 3 or good.all(): break
            q, v = q[good], v[good]
        if abs(x[3]) < 1e-9 or not good.all() or len(np.unique(v)) < 3: continue
        ray = x[:3] - C[v]; ray /= np.linalg.norm(ray, axis=1, keepdims=True)
        if (ray @ ray.T).min() > math.cos(math.radians(1.5)): continue  # depth not pinned down
        d = D[q].mean(0); X.append(x[:3]); E.append(d / np.linalg.norm(d)); N.append(len(np.unique(v))); O.append(np.c_[v, np.full(len(v), len(X) - 1), P[q]])
    X, E, N = np.float32(X), np.array(E), np.array(N)
    if seen: return X, np.concatenate(O)
    if len(X) > keep:  # longest-seen first, shared evenly between 5 m squares
        order = np.argsort(-N, kind="stable"); cell = np.floor(X[:, :2] / 5).astype(int) @ [100003, 1]; seen, rank = {}, np.zeros(len(X), int)
        for o in order: rank[o] = seen.get(cell[o], 0); seen[cell[o]] = rank[o] + 1
        s = np.sort(np.lexsort((-N, rank))[:keep]); X, E = X[s], E[s]
    return X, np.round(E * 255).clip(0, 255).astype(np.uint8)


def locate(bgr, K, X, E, near=None):
    """Camera pose from one photo; near = rough position (E, N), used only to leave out points over NEAR m away."""
    if near is not None: m = np.linalg.norm(X[:, :2] - near, axis=1) < NEAR; X, E = X[m], E[m]
    p, d = features(bgr, sky=False)
    if len(X) < 50 or len(p) < 50: return None
    E = E.astype(np.float32); E /= np.linalg.norm(E, axis=1, keepdims=True)
    s = torch.as_tensor(d, device=DEV) @ torch.as_tensor(E, device=DEV).T; v, i = s.topk(6, 1); Y = torch.as_tensor(X, device=DEV)[i]
    v = v.masked_fill((Y - Y[:, :1]).norm(dim=2) < 0.5, -1); v[:, 0] = s.max(1).values  # copies of the same point are no rivals
    a = (2 - 2 * v).clamp(min=0).sqrt(); ok = (a[:, 0] < 0.85 * a[:, 1:].min(1).values).cpu().numpy(); i = i[:, 0].cpu().numpy()
    if ok.sum() < 8: return None
    x, u = X[i[ok]].astype(float), p[ok].astype(float)
    good, r, t, inl = cv2.solvePnPRansac(x, u, K, None, iterationsCount=5000, reprojectionError=4.0, confidence=0.9999, flags=cv2.SOLVEPNP_AP3P)
    if not good or inl is None or len(inl) < 12: return None  # fewer is chance
    inl = inl[:, 0]; r, t = cv2.solvePnPRefineLM(x[inl], u[inl], K, None, r, t); R = cv2.Rodrigues(r)[0].T
    return R, (-R @ t).ravel(), len(inl)


def block(frames, idx, ba, b):
    fr = apply_refined([frames[i] for i in idx], Path(ba) / f"block_{b:03d}.npz"); hw = cv2.imread(str(fr[0]["path"])).shape[:2]
    for f in fr: f["K"] = scale_K(f["K_small"], f["depth_img_hw"], hw)
    return fr


def apart(fr, gap, folder, b):
    """Map photos with cameras refined without the hidden ones, laid over the full refinement by the 24 cameras nearest the gap."""
    keep = [i for i in range(len(fr)) if i not in gap]; z = np.load(Path(folder) / f"block_{b:03d}.npz"); assert z["frame"].tolist() == [fr[i]["frame"] for i in keep]
    side = np.argsort([min(abs(i - gap[0]), abs(i - gap[-1])) for i in keep])[:24]; T = z["c2w"]
    u, _, v = np.linalg.svd(sum(fr[keep[n]]["R_c2w"] @ T[n, :3, :3].T for n in side)); R = u @ np.diag([1, 1, np.linalg.det(u @ v)]) @ v
    t = np.mean([fr[keep[n]]["t_c2w"] - R @ T[n, :3, 3] for n in side], 0); left = [np.linalg.norm(fr[keep[n]]["t_c2w"] - R @ T[n, :3, 3] - t) for n in side]
    print(f"block {b}: the two refinements differ by {np.median(left) * 100:.0f} cm (at most {max(left) * 100:.0f}) beside the gap, after lining them up", flush=True)
    return [dict(fr[i], R_c2w=R @ T[n, :3, :3], t_c2w=R @ T[n, :3, 3] + t, K=z["K"]) for n, i in enumerate(keep)]


def report(name, e, ms):
    e = np.array(e); t, r = e.T; g = t[t < 900]
    print(f"{name:34} {len(t):3} photos | median {np.median(t) * 100:5.0f} cm, {np.median(r):.2f} deg | within 0.1/0.25/0.5/1 m " + "/".join(f"{100 * np.mean((t < d) & (r < 5)):.0f}" for d in (.1, .25, .5, 1)) + f"% | no answer {100 * np.mean(t > 900):.0f}%, wrong by over 3 m {100 * np.mean((t > 3) & (t < 900)):.0f}% | {np.median(ms):.0f} ms", flush=True)


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "locate":
        out = Path(sys.argv[2]); index = json.loads((out / "points.json").read_text()); o = index["origin"]; lat, lon = map(float, sys.argv[4:6]); fov = float(sys.argv[6]) if len(sys.argv) > 6 else 63.0
        here = np.array([(lon - o["lon0"]) * o["kx"], (lat - o["lat0"]) * o["ky"]]); bgr = cv2.imread(sys.argv[3]); H, W = bgr.shape[:2]; f = W / 2 / math.tan(math.radians(fov) / 2)
        z = [np.load(out / b["file"]) for b in index["blocks"] if (np.array(b["low"]) - 30 < here).all() and (here < np.array(b["high"]) + 30).all()]
        q = max((q for q in (locate(bgr, np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]]), a["xyz"].astype(np.float32) + a["center"], a["desc"], here) for a in z) if q), key=lambda q: q[2], default=None)
        if q is None: sys.exit("no answer: too few points agree")
        from vps.localize import enu_pose_to_geo
        print(json.dumps(dict(enu_pose_to_geo(q[0], q[1], o), points_agreeing=q[2]))); sys.exit()
    scene, ba = sys.argv[2:4]; frames, origin = load_scene_frames(Path(scene)); blocks = split_into_blocks(frames)
    if what == "build":
        out = Path(sys.argv[4]); out.mkdir(parents=True, exist_ok=True); index = dict(origin=origin, blocks=[])
        for b in map(int, sys.argv[5:]) if len(sys.argv) > 5 else range(len(blocks)):
            t = time.time(); fr = block(frames, blocks[b], ba, b); X, E = build(fr); c = X.mean(0); C = np.stack([f["t_c2w"][:2] for f in fr]); name = f"points_{b:03d}.npz"
            np.savez(out / name, xyz=(X - c).astype(np.float32), desc=E, center=c); index["blocks"].append(dict(file=name, low=C.min(0).tolist(), high=C.max(0).tolist()))
            print(f"block {b}: {len(X)} points, {(out / name).stat().st_size / 1e6:.2f} MB, {time.time() - t:.0f} s", flush=True)
        (out / "points.json").write_text(json.dumps(index)); sys.exit()
    from vps.model import augment_bgr
    import random
    rng, every = np.random.RandomState(0), {}
    for b in map(int, sys.argv[4:]):
        fr = block(frames, blocks[b], ba, b); mid = len(fr) // 2; g = int(os.environ.get('GAP', 6)); gap = range(mid - g, mid + g + 1); t = time.time(); X, E = build(apart(fr, gap, os.environ['APART'], b) if 'APART' in os.environ else [f for i, f in enumerate(fr) if i not in gap]); t = time.time() - t
        random.seed(0); np.random.seed(0); res = {"clear": [], "clear, whole block searched": [], "darkened/rain (imitation)": []}; ms = {k: [] for k in res}
        for i in gap:
            f = fr[i]; bgr = cv2.imread(str(f["path"])); a = rng.uniform(0, 2 * np.pi); near = f["t_c2w"][:2] + 15 * np.array([math.cos(a), math.sin(a)])
            for k in res:
                im = augment_bgr(bgr, strong=True) if k[0] == "d" else bgr; s = time.time(); q = locate(im, f["K"], X, E, None if "whole" in k else near); ms[k].append(1000 * (time.time() - s))
                res[k].append(pose_errors(q[0], q[1], f["R_c2w"], f["t_c2w"]) if q else (999, 180))
        print(f"block {b}: {len(X)} points, {len(X) * 134 / 1e6:.1f} MB, built in {t:.0f} s", flush=True)
        for k in res: report("  " + k, res[k], ms[k]); every.setdefault(k, ([], [])); every[k][0].extend(res[k]); every[k][1].extend(ms[k])
    for k, (e, m) in every.items(): report("ALL " + k, e, m)

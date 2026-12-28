"""VPS baseline that keeps the photos: rough GPS picks N mapped photos, the new photo is matched to them, PnP-RANSAC gives its pose.
SuperPoint + LightGlue (SuperPoint's weights are for non-commercial research). Needs an environment with lightglue.
python vps/nearby.py BLOCK...      KITTI streets of kitti_revisit.py; writes near_{PICK}{N}_{POINTS}.npz for its score command
PICK   gps: photos spread evenly over those within 25 m of the rough position; look: the most similar of them (DINOv2)
POINTS depth: a mapped corner's 3D point from LoopMap's depth (nothing to build); tri: triangulated from 3+ mapped photos with the BA cameras
thin5/10/20: the map keeps one photo every 5/10/20 m only, all within reach are used. TRI=1 also tests tri. Size = features + 3D, 266 bytes a corner.
The rough position is the true one plus noise of 7 m (standard deviation) east and north."""
import os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
import cv2, numpy as np, torch
from lightglue import LightGlue, SuperPoint
from mapping_env import dinov2_small
from vps import match_map
from vps.kitti_revisit import OUT, result
REACH, MOST, COUNTS, TRI = 25.0, 20, (1, 3, 9, 20), "TRI" in os.environ
cv2.setNumThreads(2); torch.set_grad_enabled(False)


def resize_for_dino(im, long_side=392):
    """Aspect-preserving resize aligned to ViT patch size 14 (avoids squashing 4:3/16:9/portrait photos to KITTI 3.33:1)."""
    h, w = im.shape[:2]
    scale = long_side / max(h, w)
    nw = max(14, int(round(w * scale / 14)) * 14)
    nh = max(14, int(round(h * scale / 14)) * 14)
    return cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)


class Eyes:
    def __init__(self, preserve_aspect=None, extractor="superpoint"):
        self.extractor = extractor
        if extractor == "aliked":
            from lightglue import ALIKED
            self.sp = ALIKED(max_num_keypoints=2048).eval().cuda()
            self.lg = LightGlue(features="aliked").eval().cuda()
        elif extractor == "superpoint":
            self.sp = SuperPoint(max_num_keypoints=2048).eval().cuda()
            self.lg = LightGlue(features="superpoint").eval().cuda()
        else:
            raise ValueError(f"unknown extractor {extractor!r}; expected 'superpoint' or 'aliked'")
        self.dino = dinov2_small().eval().cuda()
        self.preserve_aspect = (os.environ.get("CORNERSTONE_ASPECT_LOOK", "0") == "1") if preserve_aspect is None else bool(preserve_aspect)

    def points(self, im):
        x = torch.from_numpy(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float().cuda() / 255
        if self.extractor == "aliked":
            return self.sp.extract(x)
        return self.sp.extract(x, resize=None)

    def look(self, im, preserve_aspect=None):
        keep_ar = self.preserve_aspect if preserve_aspect is None else bool(preserve_aspect)
        resized = resize_for_dino(im) if keep_ar else cv2.resize(im, (560, 168))
        x = torch.from_numpy(resized[..., ::-1].copy()).permute(2, 0, 1).float().cuda() / 255
        m, s = torch.tensor([0.485, 0.456, 0.406]).cuda()[:, None, None], torch.tensor([0.229, 0.224, 0.225]).cuda()[:, None, None]; f = self.dino(((x - m) / s)[None])[0]; return f / f.norm()

    def match(self, a, b): return self.lg({"image0": a, "image1": b})["matches"][0].cpu().numpy()


def lifted(D, F):
    """Each mapped corner in 3D: LoopMap's depth, in metres of the map, scaled per photo to the BA points."""
    b, i, m = np.load(D / "ba.npz"), np.load(D / "init.npz"), np.load(D / "map.npz"); K, s = m["K"], float(m["scale"]); w = cv2.imread(str(next((D / "map/rgb").glob("*.jpg")))).shape; out = []
    x = b["xyz"][np.random.default_rng(0).choice(len(b["xyz"]), min(30000, len(b["xyz"])), replace=False)]
    for n, f in enumerate(F):
        d = i["depth"][n].astype(np.float32); H, W = d.shape; at = lambda p: d[(p[:, 1] * H / w[0]).astype(int).clip(0, H - 1), (p[:, 0] * W / w[1]).astype(int).clip(0, W - 1)]
        c = x @ b["w2c"][n][:3, :3].T + b["w2c"][n][:3, 3]; u = c @ b["K"][n].T; u = u[:, :2] / u[:, 2:]; ok = (c[:, 2] > 1) & (u > 0).all(1) & (u[:, 0] < w[1]) & (u[:, 1] < w[0]); r = c[ok, 2] / np.maximum(at(u[ok]), 1e-6); r = np.median(r[abs(np.log(np.maximum(r, 1e-6))) < 0.25])
        z = at(f) * r * s; T = m["c2w"][n]; X = (np.c_[f, np.ones(len(f))] @ np.linalg.inv(K).T * z[:, None]) @ T[:3, :3].T + T[:3, 3]; X[(z > 60) | (z < 1)] = np.nan; out.append(X)
    return out


def triangulated(D, F, G, eyes, names):
    m = np.load(D / "map.npz"); K = m["K"]; files = iter([(f, np.arange(len(f))[:, None]) for f in F]); keep = match_map.features, match_map.pairs; todo = iter([(i, i + o) for i in range(len(F)) for o in match_map.REACH if i + o < len(F)])
    match_map.features = lambda im: (lambda f: (f[0].astype(np.float64), np.ones((len(f[0]), 1))))(next(files)); match_map.pairs = lambda a, b: (lambda q: eyes.match(G[q[0]], G[q[1]]))(next(todo))
    X, O = match_map.build([dict(path=D / "map/rgb" / n, R_c2w=T[:3, :3], t_c2w=T[:3, 3], K=K) for n, T in zip(names, m["c2w"])], seen=True); match_map.features, match_map.pairs = keep
    out = [np.full((len(f), 3), np.nan) for f in F]
    for v in range(len(F)):
        o = O[O[:, 0] == v]; at = {tuple(p): k for k, p in enumerate(F[v].astype(np.float64))}
        for q in o: out[v][at[(q[2], q[3])]] = X[int(q[1])]
    return out


def pose(u, x, K):
    if len(u) < 12: return None
    ok, r, t, inl = cv2.solvePnPRansac(x, u, K, None, iterationsCount=5000, reprojectionError=4.0, confidence=0.9999, flags=cv2.SOLVEPNP_AP3P)
    if not ok or inl is None or len(inl) < 12: return None
    inl = inl[:, 0]; r, t = cv2.solvePnPRefineLM(x[inl], u[inl], K, None, r, t); T = np.eye(4); T[:3, :3] = cv2.Rodrigues(r)[0].T; T[:3, 3] = (-T[:3, :3] @ t).ravel(); return T


def main(names):
    eyes = Eyes()
    for b in names:
        D = OUT / b; t, m = np.load(D / "truth.npz"), np.load(D / "map.npz"); K, C = m["K"], m["c2w"][:, :3, 3]; M = [str(n) for n in t["map_names"]]; s = time.time()
        G, L = [], []
        for n in M: im = cv2.imread(str(D / "map/rgb" / n)); G.append(eyes.points(im)); L.append(eyes.look(im))
        F = [g["keypoints"][0].cpu().numpy() for g in G]; L = torch.stack(L); t_feat = time.time() - s; s = time.time(); X = {"depth": lifted(D, F)}; t_depth = time.time() - s; s = time.time()
        if TRI: X["tri"] = triangulated(D, F, G, eyes, M)
        t_tri = time.time() - s; walked = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C[:, :2], axis=0), axis=1))]
        thin = {g: np.unique(np.searchsorted(walked, np.arange(g / 2, walked[-1], g))) for g in (5, 10, 20)}
        rng = np.random.default_rng(int(b[-4:])); P, T = {}, {}
        for q, n in enumerate(t["query_names"]):
            im = cv2.imread(str(D / "query/rgb" / str(n))); torch.cuda.synchronize(); s = time.time(); g = eyes.points(im); kp = g["keypoints"][0].cpu().numpy(); base = time.time() - s
            s = time.time(); look = (L @ eyes.look(im)).cpu().numpy(); t_look = time.time() - s
            near = np.linalg.norm(C[:, :2] - t["query"][q, :2, 3] - rng.normal(0, 7, 2), axis=1); near = np.flatnonzero(near < max(REACH, np.sort(near)[MOST])); W = {}
            jobs = [(p, N) for p in ("gps", "look") for N in COUNTS] + [("thin", g) for g in thin]
            for pick, N in jobs:
                    order = near[np.argsort(-look[near])]; cost = 0
                    I = order[:N] if pick == "look" else np.intersect1d(near, thin[N]) if pick == "thin" else near[np.linspace(0, len(near) - 1, N + 2).round().astype(int)[1:-1]]; I = np.unique(I)
                    if len(I) == 0: I = near[:1] * 0 + thin[N][abs(walked[thin[N]] - walked[order[0]]).argmin()]
                    for i in I:
                        if i not in W: s = time.time(); W[i] = (eyes.match(g, G[i]), time.time() - s)
                        cost += W[i][1]
                    for kind in X:
                        s = time.time(); u = np.concatenate([kp[W[i][0][:, 0]] for i in I]); x = np.concatenate([X[kind][i][W[i][0][:, 1]] for i in I]); ok = np.isfinite(x).all(1); p = pose(u[ok].astype(float), x[ok].astype(float), K)
                        k = f"near_{pick}{N}_{kind}"; P.setdefault(k, []).append(p); T.setdefault(k, []).append(1000 * (base + cost + time.time() - s + (t_look if pick == "look" else 0)))
        kp_mb = sum((np.isfinite(X["depth"][i]).all(1)).sum() for i in range(len(F))) * (256 * 1 + 6 + 4) / 1e6; jpg = sum(f.stat().st_size for f in (D / "map/rgb").glob("*.jpg")) / 1e6
        for k in P: result(b, k, t["query_names"], P[k], T[k], dict(mb=kp_mb * (len(thin[int(k[9:].split("_")[0])]) / len(M) if "thin" in k else 1), build=t_feat + (t_tri if k.endswith("tri") else t_depth)))
        print(f"{b}: {len(M)} mapped photos {jpg:.0f} MB, their features {kp_mb:.0f} MB | features {t_feat:.0f} s, depth {t_depth:.0f} s, triangulation {t_tri:.0f} s | corners with 3D: " + ", ".join(f"{k} {np.mean([np.isfinite(x[:, 0]).mean() for x in v]):.2f}" for k, v in X.items()), flush=True)


if __name__ == "__main__": main(sys.argv[1:])

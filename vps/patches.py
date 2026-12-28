"""How many patches (corners) of the 9 nearby photos are needed, and which? All chosen corners are drawn into the view of the most similar
mapped photo by their 3D points and matched to the new photo in ONE LightGlue pass, instead of one pass per mapped photo.
python vps/patches.py BLOCK...     every STEP-th (2) second-visit photo within 5 m of the mapped stretch; writes pt_*.npz for kitti_revisit.py score
NAME: pt_{CONDITION}_{N photos}{CHOICE}{K corners}; CONDITION easy; dark (imitation: gamma, tint, noise); far (no mapped photo within 10 m of
the new one may be used); fardark. CHOICE rand; best (detector score); rep (seen again in the neighbouring mapped photos, spread over the
view); sep = the old way, all corners, one pass per photo. No CHOICE looks at the answer."""
import os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
import cv2, numpy as np, torch
from vps.kitti_revisit import OUT, result
from vps.nearby import Eyes, lifted, pose
TAG = os.environ.get("TAG", "pt")  # another name keeps the main results
STEP, KS, CONDITIONS = int(os.environ.get("STEP", 2)), (128, 256, 512, 1024, 2048), os.environ.get("CONDITIONS", "easy dark far fardark").split()


def darken(im, rng):
    x = (im / 255.0) ** 2.5 * 0.4 * np.array([0.82, 0.96, 1.12]); return ((x + rng.normal(0, 0.02, x.shape)).clip(0, 1) * 255).astype(np.uint8)


def repeats(F, E, X, C, K, wh):
    """For every corner: in how many of 8 neighbouring photos (3 to 12 before and after) is there a similar corner within 3 pixels of where it should be."""
    out = []; Kt = torch.tensor(K, device="cuda", dtype=torch.float32); f = [torch.tensor(a, device="cuda", dtype=torch.float32) for a in F]; w2c = torch.tensor(np.linalg.inv(C), device="cuda", dtype=torch.float32)
    for i in range(len(F)):
        x = torch.tensor(X[i], device="cuda", dtype=torch.float32); n = torch.zeros(len(x), device="cuda")
        for o in (-12, -9, -6, -3, 3, 6, 9, 12):
            j = i + o
            if not 0 <= j < len(F): continue
            c = x @ w2c[j][:3, :3].T + w2c[j][:3, 3]; u = c @ Kt.T; u = u[:, :2] / u[:, 2:]; near = torch.cdist(torch.nan_to_num(u, 1e6), f[j]) < 3; n += ((E[i] @ E[j].T > 0.8) & near).any(1) & (c[:, 2] > 0.1)
        out.append(n.cpu().numpy())
    return out


class Map:
    def __init__(self, D, eyes):
        t, m = np.load(D / "truth.npz"), np.load(D / "map.npz"); self.t, self.K, self.C, self.eyes = t, m["K"], m["c2w"], eyes; self.G, L = [], []
        for n in t["map_names"]: im = cv2.imread(str(D / "map/rgb" / str(n))); self.G.append(eyes.points(im)); L.append(eyes.look(im))
        self.wh = im.shape[1], im.shape[0]; self.L = torch.stack(L); self.F = [g["keypoints"][0].cpu().numpy() for g in self.G]; self.X = lifted(D, self.F); self.S = [g["keypoint_scores"][0].cpu().numpy() for g in self.G]
        self.R = repeats(self.F, [g["descriptors"][0] for g in self.G], self.X, self.C, self.K, self.wh)

    def choose(self, I, ref, how, k, rng):
        """k corners of photos I, drawn into the view of photo ref: pixels there, descriptors, 3D."""
        x = np.concatenate([self.X[i] for i in I]); w = np.linalg.inv(self.C[ref]); c = x @ w[:3, :3].T + w[:3, 3]; u = c @ self.K.T; u = u[:, :2] / np.where(abs(u[:, 2:]) > 1e-6, u[:, 2:], 1); W, H = self.wh
        ok = np.flatnonzero(np.isfinite(x).all(1) & (c[:, 2] > getattr(self, "near_limit", 1.0)) & (u[:, 0] > -W / 8) & (u[:, 0] < W * 9 / 8) & (u[:, 1] > -H / 4) & (u[:, 1] < H * 5 / 4))
        if len(ok) > k:
            if how == "rand": ok = rng.choice(ok, k, replace=False)
            else:
                s = np.concatenate([self.S[i] for i in I])[ok]
                if how == "best": ok = ok[np.argsort(-s)[:k]]
                else:  # the most repeated first, shared evenly between cells of the view
                    s = s + np.concatenate([self.R[i] for i in I])[ok]; o = np.argsort(-s); cell = (np.floor(u[ok[o]] / 40) @ [1000, 1]).astype(int); by = np.argsort(cell, kind="stable"); at = np.r_[0, np.flatnonzero(np.diff(cell[by])) + 1]; rank = np.empty(len(o), int); rank[by] = np.arange(len(o)) - np.repeat(at, np.diff(np.r_[at, len(o)])); ok = ok[o[np.argsort(rank, kind="stable")[:k]]]
        d = torch.cat([self.G[i]["descriptors"][0] for i in I])[torch.as_tensor(ok, device="cuda")]
        return dict(keypoints=torch.tensor(u[ok], device="cuda", dtype=torch.float32)[None], descriptors=d[None], image_size=self.G[ref]["image_size"]), x[ok]


def main(names):
    eyes = Eyes()
    for b in names:
        D = OUT / b; m = Map(D, eyes); t = m.t; P, T, Q = {}, {}, {}; rng = np.random.default_rng(int(b[-4:])); s0 = time.time()
        for q, n in enumerate(t["query_names"]):
            shift = rng.normal(0, 7, 2); true = np.linalg.norm(t["map"][:, :3, 3] - t["query"][q, :3, 3], axis=1)
            if q % STEP or true.min() > 5: continue
            clear = cv2.imread(str(D / "query/rgb" / str(n)))
            for cond in CONDITIONS:
                im = darken(clear, np.random.default_rng(q)) if "dark" in cond else clear; torch.cuda.synchronize(); s = time.time(); g = eyes.points(im); kp = g["keypoints"][0].cpu().numpy(); look = (m.L @ eyes.look(im)).cpu().numpy(); base = time.time() - s
                far = np.linalg.norm(m.C[:, :2, 3] - t["query"][q, :2, 3] - shift, axis=1); usable = true > 10 if "far" in cond else true > -1; near = np.flatnonzero(usable & (far < 25)); near = near if len(near) > 8 else np.flatnonzero(usable)[np.argsort(far[usable])[:20]]; near = np.sort(near)
                ref = near[look[near].argmax()]; nine = np.unique(np.r_[ref, near[np.linspace(0, len(near) - 1, 10).round().astype(int)[1:-1]]]); jobs = [(N, h, k) for N in (1, 9) for h in ("rand", "best", "rep") for k in KS] + [(1, "sep", 0), (9, "sep", 0)]
                for N, h, k in jobs:
                    I = nine if N == 9 else np.array([ref]); s = time.time()
                    if h == "sep": M = [(eyes.match(g, m.G[i]), m.X[i]) for i in I]
                    else: e, x = m.choose(I, ref, h, k, rng); M = [(eyes.match(g, e), x)]
                    u = np.concatenate([kp[a[:, 0]] for a, _ in M]); x = np.concatenate([x[a[:, 1]] for a, x in M]); ok = np.isfinite(x).all(1); p = pose(u[ok].astype(float), x[ok].astype(float), m.K); key = f"{TAG}_{cond}_{N}{h}{k or ''}"
                    P.setdefault(key, []).append(p); T.setdefault(key, []).append(1000 * (base + time.time() - s)); Q.setdefault(key, []).append(str(n))
        for k in P: result(b, k, Q[k], P[k], T[k], dict(mb=0, build=0))
        print(f"{b}: {len(Q[k])} photos, {time.time() - s0:.0f} s", flush=True)


if __name__ == "__main__": main(sys.argv[1:])

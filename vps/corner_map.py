"""Compact street map: a few corners per photo as 3D points with short descriptors, and the mapped cameras. No photos, and no corners on the people
or vehicles a detector finds. It is not "private": a descriptor and a 3D point still say something about the place.

corner_map.py pack SCENE WORK OUT BA   run_video.py output, the blocks of ace_map.py export, refine.py's cameras -> OUT/block_XXX.npz, index.json
corner_map.py locate OUT PHOTO... --lat --lon [--fov 63] [--blocks 3]

build(): one photo every EVERY metres, KEEP corners each: those seen again in neighbouring photos first, spread over the view.
Stored per corner: 3D as 3 x int16 (4 mm steps), 256 x int8, 1 byte of rank = 263 bytes; per photo a pose and a 384-number summary.
locate(): the 9 most similar photos; first ONE LightGlue pass with 1,024 of their corners drawn into the best photo's view (fast); if fewer than
ENOUGH corners agree with the pose, nine separate passes. SuperPoint's weights are for non-commercial research."""
import argparse, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
import cv2, numpy as np, torch
EVERY, KEEP, NEAR, POOL, ENOUGH, STEP = 5.0, 256, 9, 1024, 40, 0.004
HIDE = {1: "person", 2: "bicycle", 3: "car", 4: "motorcycle", 6: "bus", 8: "truck"}


class Detector:
    def __init__(self):
        from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
        self.net = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.COCO_V1, min_size=600, max_size=2000).eval().cuda()

    def hidden(self, im, p):
        r = self.net([torch.from_numpy(im[..., ::-1].copy()).permute(2, 0, 1).float().cuda() / 255])[0]; h = np.zeros(len(p), bool)
        for b, l, s in zip(r["boxes"].cpu().numpy(), r["labels"].cpu().numpy(), r["scores"].cpu().numpy()):
            if l in HIDE and s > 0.3: h |= (p[:, 0] > b[0] - 5) & (p[:, 0] < b[2] + 5) & (p[:, 1] > b[1] - 5) & (p[:, 1] < b[3] + 5)
        return h


def spread(u, score, k, cell=40):
    """The k best, shared evenly between cells of the view."""
    o = np.argsort(-score, kind="stable"); c = (np.floor(u[o] / cell) @ [1000, 1]).astype(int); by = np.argsort(c, kind="stable"); at = np.r_[0, np.flatnonzero(np.diff(c[by])) + 1]; rank = np.empty(len(o), int); rank[by] = np.arange(len(o)) - np.repeat(at, np.diff(np.r_[at, len(o)])); return o[np.argsort(rank, kind="stable")[:k]]


def build(eyes, detector, images, c2w, K, points, out, every=EVERY, keep=KEEP, photos=None):
    """images: list of files; c2w in metres; points(n, pixels) -> 3D (nan where unknown). photos: exact number of photos instead of a spacing."""
    from vps.patches import repeats
    c2w, K = np.asarray(c2w, float), np.asarray(K, float); F, E, S, X, L = [], [], [], [], []
    for n, f in enumerate(images):
        im = cv2.imread(str(f)); g = eyes.points(im); p = g["keypoints"][0].cpu().numpy(); F.append(p); E.append(g["descriptors"][0]); S.append(g["keypoint_scores"][0].cpu().numpy()); X.append(points(n, p)); L.append(eyes.look(im).cpu().numpy())
    wh = im.shape[1], im.shape[0]; R = repeats(F, E, X, c2w, K, wh); walked = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c2w[:, :2, 3], axis=0), axis=1))]
    I = np.unique(np.linspace(0, len(images) - 1, photos).round().astype(int)) if photos else np.unique(np.searchsorted(walked, np.arange(every / 2, max(walked[-1], every), every)).clip(0, len(images) - 1)); mid = c2w[:, :3, 3].mean(0); x, d, r, n = [], [], [], []
    for i in I:
        ok = np.isfinite(X[i][:, 0]) & (np.abs(X[i] - mid) < 32767 * STEP).all(1)
        if detector is not None: ok &= ~detector.hidden(cv2.imread(str(images[i])), F[i])
        ok = np.flatnonzero(ok); s = (S[i] + R[i])[ok]; k = ok[spread(F[i][ok], s, keep)] if len(ok) > keep else ok
        x.append(np.round((X[i][k] - mid) / STEP).astype(np.int16) if len(k) else np.zeros((0, 3), np.int16))
        d.append(np.round(E[i][torch.as_tensor(k).cuda()].cpu().numpy() * 400).clip(-127, 127).astype(np.int8) if len(k) else np.zeros((0, E[i].shape[1]), np.int8))
        r.append(((S[i] + R[i])[k] * 28).clip(0, 255).astype(np.uint8) if len(k) else np.zeros((0,), np.uint8)); n.append(len(k))
    np.savez(out, x=np.concatenate(x), d=np.concatenate(d), r=np.concatenate(r), n=np.array(n, np.int32), c2w=(c2w[I] - np.pad(mid[:, None], ((0, 1), (3, 0)))).astype(np.float32), look=np.stack([L[i] for i in I]).astype(np.float16), K=K, wh=wh, mid=mid); return I


class CornerMap:
    def __init__(self, file, eyes):
        z = np.load(file); self.eyes = eyes; self.K, self.wh, self.mid = z["K"], tuple(int(v) for v in z["wh"]), z["mid"]; self.C = z["c2w"].astype(float); self.X = z["x"].astype(float) * STEP; d = torch.tensor(z["d"], device="cuda").float(); self.D = d / d.norm(dim=1, keepdim=True).clamp(min=1); self.r = z["r"].astype(float); self.at = np.r_[0, np.cumsum(z["n"])]; self.L = torch.tensor(z["look"], device="cuda").float(); self.W = np.linalg.inv(self.C); self.photo = np.repeat(np.arange(len(self.C)), z["n"]); self.size = torch.tensor([self.wh], device="cuda").float(); self.Ks = None; self.whs = None

    def _cam(self, ref):
        K = self.Ks[ref] if self.Ks is not None else self.K
        wh = tuple(int(v) for v in self.whs[ref]) if self.whs is not None else self.wh
        return K, wh

    def drawn(self, rows, ref, wide):
        K, (W, H) = self._cam(ref)
        c = self.X[rows] @ self.W[ref][:3, :3].T + self.W[ref][:3, 3]; u = c @ K.T; u = u[:, :2] / np.where(abs(u[:, 2:]) > 1e-6, u[:, 2:], 1); return u, (c[:, 2] > 0.1) & (u[:, 0] > -W / 8 * wide) & (u[:, 0] < W * (1 + wide / 8)) & (u[:, 1] > -H / 4 * wide) & (u[:, 1] < H * (1 + wide / 4))

    def match(self, g, rows, ref, pool=None):
        u, ok = self.drawn(rows, ref, 1); rows, u = rows[ok], u[ok]
        if pool and len(rows) > pool: k = spread(u, self.r[rows], pool); rows, u = rows[k], u[k]
        if len(rows) < 8 or g["keypoints"].shape[1] < 8: return np.zeros((0, 2), int)
        _, wh = self._cam(ref)
        size = torch.tensor([wh], device="cuda").float() if self.whs is not None else self.size
        m = self.eyes.match(g, dict(keypoints=torch.tensor(u, device="cuda", dtype=torch.float32)[None], descriptors=self.D[torch.as_tensor(rows, device="cuda")][None], image_size=size)); return np.c_[m[:, 0], rows[m[:, 1]]]

    def solve(self, g, M, K, dist=None, g_cam=None):
        """Pose in the map's coordinates and the number of corners that agree with it.
        When g_cam (unit world-up vector in the camera's OpenCV RDF frame) is given and dist is None,
        uses closed-form 2-point gravity-constrained upright PnP (600 iters) with AP3P fallback."""
        if len(M) < 12: return None, 0
        u, x = g["keypoints"][0].cpu().numpy()[M[:, 0]].astype(float), self.X[M[:, 1]]
        if g_cam is not None and dist is None:
            from vps.commercial_eval import solve_upright_pnp_ransac
            T_up, inl_mask = solve_upright_pnp_ransac(x, u, K, g_cam, tries=600, px=4.0)
            if T_up is not None and inl_mask is not None and int(inl_mask.sum()) >= 12:
                inl = np.flatnonzero(inl_mask)
                T_up = T_up.copy(); T_up[:3, 3] += self.mid
                self.agreed = getattr(self, "agreed", [])[-9:] + [(T_up, x[inl] + self.mid)]
                return T_up, len(np.unique(M[inl, 0]))
        ok, r, t, inl = cv2.solvePnPRansac(x, u, K, dist, iterationsCount=5000, reprojectionError=4.0, confidence=0.9999, flags=cv2.SOLVEPNP_AP3P)
        if not ok or inl is None or len(inl) < 12: return None, 0
        inl = inl[:, 0]; r, t = cv2.solvePnPRefineLM(x[inl], u[inl], K, dist, r, t); T = np.eye(4); T[:3, :3] = cv2.Rodrigues(r)[0].T; T[:3, 3] = (-T[:3, :3] @ t).ravel() + self.mid; self.agreed = getattr(self, "agreed", [])[-9:] + [(T, x[inl] + self.mid)]; return T, len(np.unique(M[inl, 0]))

    def nearest(self, im, allowed=None):
        s = (self.L @ self.eyes.look(im)).cpu().numpy(); s = s if allowed is None else np.where(allowed, s, -9); o = np.argsort(-s)[:NEAR]; return [int(i) for i in o if s[i] > -9]

    def one(self, g, J, K, g_cam=None): return self.solve(g, self.match(g, np.flatnonzero(np.isin(self.photo, J)), J[0], POOL), K, g_cam=g_cam)

    def nine(self, g, J, K, g_cam=None): return self.solve(g, np.concatenate([self.match(g, np.arange(self.at[i], self.at[i + 1]), i) for i in J]), K, g_cam=g_cam)

    def locate(self, im, K, allowed=None, enough=ENOUGH, g=None, g_cam=None, q_xy=None, sure_min=20):
        """(pose or None, corners that agree, passes used)"""
        g = g or self.eyes.points(im); J = self.nearest(im, allowed)
        if not J: return None, 0, 0
        T, n = self.one(g, J, K, g_cam=g_cam)
        if n >= enough: return T, n, 1
        T9, n9 = self.nine(g, J, K, g_cam=g_cam)
        best_T, best_n, passes = (T9, n9, 9) if (T9 is not None and n9 >= n) else (T, n, 9)
        # Spatial-nearby cross-device fallback: if DINOv2 top-9 failed (e.g. distant same-device views crowded out
        # nearby cross-device dashcam views), try the 12 geographically closest views within 35 m of rough GPS.
        if best_n < sure_min and q_xy is not None and len(self.C) > NEAR:
            dist = np.linalg.norm(self.C[:, :2, 3] - np.asarray(q_xy, float), axis=1)
            mask = (dist < 35.0) & (np.asarray(allowed, bool) if allowed is not None else True)
            near = np.flatnonzero(mask)
            if len(near):
                J_near = [int(i) for i in near[np.argsort(dist[near])[:12]]]
                if any(i not in J for i in J_near):
                    Ts, ns = self.nine(g, J_near, K, g_cam=g_cam)
                    passes += len(J_near)
                    if Ts is not None and ns > best_n:
                        best_T, best_n = Ts, ns
        return best_T, best_n, passes


def pack(scene, work, out, ba):
    from vps.build_map import load_scene_frames
    from vps.nearby import Eyes
    I = json.loads((work / "index.json").read_text()); frames, _ = load_scene_frames(scene); by = {f["frame"]: f for f in frames}; ba = Path(ba); out.mkdir(parents=True, exist_ok=True); eyes, det = Eyes(), Detector(); kept = []
    for b in I["blocks"]:
        D = work / f"block_{b['id']:03d}/map"; files = sorted((D / "rgb").iterdir()); T = np.stack([np.loadtxt(D / "poses" / f"{f.stem}.txt") for f in files]); K = np.loadtxt(D / "calibration" / f"{files[0].stem}.txt"); z = np.load(ba / f"block_{b['id']:03d}.npz"); row = {int(n): k for k, n in enumerate(z["frame"])}; k = [row[int(f.stem)] for f in files]; c = z["c2w"][k][:, :3, 3]
        size = np.linalg.norm(T[:, :3, 3] - T[:, :3, 3].mean(0)) / np.linalg.norm(c - c.mean(0)); stretch = z["stretch"][k] * size; H, W = cv2.imread(str(files[0])).shape[:2]

        def points(n, p):
            d = by[int(files[n].stem)]["depth"]; h, w = d.shape; q = d[(p[:, 1] * h / H).astype(int).clip(0, h - 1), (p[:, 0] * w / W).astype(int).clip(0, w - 1)] * stretch[n]; x = (np.c_[p, np.ones(len(p))] @ np.linalg.inv(K).T * q[:, None]) @ T[n][:3, :3].T + T[n][:3, 3]; x[~((q > 1) & (q < 60))] = np.nan; return x
        s = time.time(); n = build(eyes, det, files, T, K, points, out / f"block_{b['id']:03d}.npz"); kept.append(b); print(f"block {b['id']}: {len(files)} photos, {len(n)} kept, {(out / ('block_%03d.npz' % b['id'])).stat().st_size/1e6:.2f} MB, {time.time()-s:.0f} s", flush=True)
    (out / "index.json").write_text(json.dumps(dict(origin=I["origin"], kind="corners", blocks=kept))); print(len(kept), "blocks,", round(sum(f.stat().st_size for f in out.iterdir()) / 1e6, 1), "MB, file types", sorted({f.suffix for f in out.iterdir()}))


class Street:
    """All blocks of a packed map: rough GPS picks a few, the pose most corners agree with wins."""
    def __init__(self, folder):
        from vps.nearby import Eyes
        self.I = json.loads((Path(folder) / "index.json").read_text()); self.eyes = Eyes(); self.B = {b["id"]: CornerMap(Path(folder) / f"block_{b['id']:03d}.npz", self.eyes) for b in self.I["blocks"]}

    def near(self, lat, lon, n):
        o = self.I["origin"]; p = np.array([(lon - o["lon0"]) * o["kx"], (lat - o["lat0"]) * o["ky"]]); return sorted(self.I["blocks"], key=lambda b: np.linalg.norm(np.array(b["path"]) - p, axis=1).min())[:n]

    def locate(self, im, blocks, fov):
        """Blocks are searched as one map: one pass in each, the best is kept; nine passes only if none has enough. (corners, block, pose east-north-up, passes)"""
        h, w = im.shape[:2]; f = w / 2 / np.tan(np.radians(fov / 2)); K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]]); g = self.eyes.points(im); best = (0, None, None, 9); J = {b["id"]: self.B[b["id"]].nearest(im) for b in blocks}
        for way in ("one", "nine"):
            for b in blocks:
                T, n = getattr(self.B[b["id"]], way)(g, J[b["id"]], K)
                if n > best[0]: T = T.copy(); T[:3, 3] += b["center"]; best = (n, b["id"], T, 1 if way == "one" else 9)
            if best[0] >= ENOUGH: break
        return best


if __name__ == "__main__":
    torch.set_grad_enabled(False); a = sys.argv[1:]
    if a[0] == "pack": pack(*map(Path, a[1:5]))
    if a[0] == "locate":
        p = argparse.ArgumentParser(); p.add_argument("map"); p.add_argument("photos", nargs="+"); p.add_argument("--lat", type=float, required=True); p.add_argument("--lon", type=float, required=True); p.add_argument("--fov", type=float, default=63.0); p.add_argument("--blocks", type=int, default=3); q = p.parse_args(a[1:]); S = Street(q.map); o = S.I["origin"]
        for f in q.photos:
            t = time.time(); n, b, T, k = S.locate(cv2.imread(f), S.near(q.lat, q.lon, q.blocks), q.fov); ms = 1000 * (time.time() - t)
            print(f"{Path(f).name}: " + ("not found" if T is None else f"{o['lat0'] + T[1,3]/o['ky']:.7f}, {o['lon0'] + T[0,3]/o['kx']:.7f}, {o['alt0'] + T[2,3]:.1f} m, facing {np.degrees(np.arctan2(T[0,2], T[1,2])) % 360:.0f} deg | block {b}, {n} corners agree") + f", {ms:.0f} ms", flush=True)

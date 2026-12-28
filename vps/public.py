"""The corner map on the test sets ACE was published on (ACE's own folder layout: train|test / rgb, poses, calibration; poses camera to world in metres).
As for ACE, the mapped photos' positions are given, so no street map and no BA here. No rough GPS either: the nearby photos are the most similar ones.
public.py depth SCENE_DIR...    in the LoopMap environment: LoopMap depth for up to MOST mapped photos, in metres -> SCENE_DIR/corner_map/depth.npz
public.py run SCENE_DIR...      in the lightglue environment: new photos -> SCENE_DIR/corner_map/poses.npz and the scores"""
import os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
import cv2, numpy as np
MOST, WINDOW, STEP = int(os.environ.get("MOST", 300)), 50, int(os.environ.get("STEP", 1)); TURN = int(os.environ.get("TURN", 0))


def split(S, kind):
    f = sorted((S / kind / "rgb").iterdir()); A, B = [sorted((S / kind / d).iterdir()) for d in ("poses", "calibration")]; assert len(f) == len(A) == len(B); P = np.stack([np.loadtxt(p) for p in A]); k = [np.loadtxt(p) for p in B];  # paired by order, as ACE does
    ok = np.isfinite(P).all((1, 2)); f, P, k = [a for a, o in zip(f, ok) if o], P[ok], [a for a, o in zip(k, ok) if o]
    h, w = cv2.imread(str(f[0])).shape[:2]; K = [a if a.ndim == 2 else np.array([[float(a), 0, w / 2], [0, float(a), h / 2], [0, 0, 1]]) for a in k]; return f, P, K, (w, h)


def subset(n): return np.unique(np.linspace(0, n - 1, min(n, MOST)).round().astype(int))


def depth(S):
    import torch
    from loopmap import load_images
    from dmap.matcher.backends import loopmap as backend
    global net
    if "net" not in globals(): net = backend.LoopMap(os.path.join(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2])), "splat/weights/loopmap.safetensors"), numerics=("lean",)); assert net.fused
    f, P, K, (w, h) = split(S, "train"); I = subset(len(f)); side = int(round(16 * (676 * max(w, h) / min(w, h)) ** 0.5 / 16) * 16); D, left = [], []; s = time.time()
    for a in np.array_split(np.arange(len(I)), max(1, round(len(I) / WINDOW))):
        F = [f[I[i]] for i in a]
        if TURN:  # stored sideways, sky on the left: upright for LoopMap only (depth and camera positions don't change)
            U = S / "corner_map/upright"; U.mkdir(parents=True, exist_ok=True); [cv2.imwrite(str(U / x.name), cv2.rotate(cv2.imread(str(x)), cv2.ROTATE_90_CLOCKWISE), [cv2.IMWRITE_JPEG_QUALITY, 97]) for x in F]; F = [U / x.name for x in F]
        _, g = net.run(load_images(F, long_side=side)); c = g.world_from_cam.float().cpu().numpy()[:, :3, 3].astype(float); p = P[I[a], :3, 3]; c0, p0 = c - c.mean(0), p - p.mean(0)
        u, d, v = np.linalg.svd(p0.T @ c0); R = u @ np.diag([1, 1, np.linalg.det(u @ v)]) @ v; k = (p0 * (c0 @ R.T)).sum() / (c0**2).sum(); left.append(np.median(np.linalg.norm(k * c0 @ R.T - p0, axis=1))); z = k * g.depth.float().cpu().numpy().reshape(len(a), *g.depth.shape[-2:]); D.append(np.rot90(z, 1, (1, 2)).copy() if TURN else z)
    (S / "corner_map").mkdir(exist_ok=True); np.savez(S / "corner_map/depth.npz", index=I, depth=np.concatenate(D).astype(np.float32), seconds=time.time() - s); print(S.name, len(f), "mapped photos,", len(I), f"used, LoopMap {time.time()-s:.0f} s, cameras differ by {100*np.median(left):.1f} cm (worst window {100*max(left):.1f})", flush=True)


def part(m, i):
    import torch
    ok = torch.from_numpy(np.flatnonzero(np.isfinite(m.X[i][:, 0]))).cuda(); g = m.G[i]; n = g["keypoints"].shape[1]; return {k: v[:, ok] if torch.is_tensor(v) and v.dim() > 1 and v.shape[1] == n else v for k, v in g.items()}


def fewer(m, i, k):  # the k most repeated corners of photo i, spread over the view (as in private.py)
    x = m.X[i].copy(); ok = np.flatnonzero(np.isfinite(x[:, 0]))
    if len(ok) <= k: return x
    s = (m.S[i] + m.R[i])[ok]; o = np.argsort(-s); cell = (np.floor(m.F[i][ok[o]] / 40) @ [1000, 1]).astype(int); seen, rank = {}, np.empty(len(o), int)
    for n, c in enumerate(cell): rank[n] = seen[c] = seen.get(c, -1) + 1
    x[np.setdiff1d(ok, ok[o[np.argsort(rank, kind="stable")[:k]]])] = np.nan; return x


def run(S, eyes):
    import torch
    from vps.nearby import pose
    from vps.patches import Map, repeats
    z = np.load(S / "corner_map/depth.npz"); f, P, K, wh = split(S, "train"); I = z["index"]; m = Map.__new__(Map); m.eyes, m.C, m.wh, m.K = eyes, P[I], wh, np.median([K[i] for i in I], 0); m.G, L, m.F, m.X, m.S = [], [], [], [], []; s = time.time()
    for n, i in enumerate(I):
        im = cv2.imread(str(f[i])); g = eyes.points(im); m.G.append(g); L.append(eyes.look(im)); p = g["keypoints"][0].cpu().numpy(); d = z["depth"][n]; H, W = d.shape; q = d[(p[:, 1] * H / wh[1]).astype(int).clip(0, H - 1), (p[:, 0] * W / wh[0]).astype(int).clip(0, W - 1)]
        x = (np.c_[p, np.ones(len(p))] @ np.linalg.inv(K[i]).T * q[:, None]) @ P[i][:3, :3].T + P[i][:3, 3]; x[~(q > 0)] = np.nan; m.F.append(p); m.X.append(x); m.S.append(g["keypoint_scores"][0].cpu().numpy())
    m.L = torch.stack(L); m.near_limit = 0.1; m.R = repeats(m.F, [g["descriptors"][0] for g in m.G], m.X, m.C, m.K, wh); made = time.time() - s
    keep, small = np.unique(np.linspace(0, len(I) - 1, 50).round().astype(int)), {}  # "small": chosen once, 50 photos with 256 corners each (3.4 MB, about ACE's size)
    for i in keep: small[i] = fewer(m, i, 256)
    f, T, K, _ = split(S, "test"); out = {"nine": [], "ninesep": [], "one": [], "small": [], "smallsep": []}; ms = {k: [] for k in out}; rng = np.random.default_rng(0); full = m.X; use = list(range(0, len(f), STEP))
    for n in use:
        im = cv2.imread(str(f[n])); torch.cuda.synchronize(); s = time.time(); g = eyes.points(im); kp = g["keypoints"][0].cpu().numpy(); look = (m.L @ eyes.look(im)).cpu().numpy(); order, near = np.argsort(-look), []
        for i in order:  # the 9 most similar, not neighbours in time
            if all(abs(i - j) >= 3 for j in near): near.append(i)
            if len(near) == 9: break
        nears = [i for i in order if i in small][:9]
        base = time.time() - s
        for k in out:
            s = time.time(); J = near[:1] if k == "one" else nears if k.startswith("small") else near; m.X = small if k.startswith("small") else full
            if k.endswith("sep"): M = [(eyes.match(g, part(m, i)), m.X[i][np.isfinite(m.X[i][:, 0])]) for i in J]
            else: e, x = m.choose(np.array(J), J[0], "rep", 1024, rng); M = [(eyes.match(g, e), x)]
            u = np.concatenate([kp[a[:, 0]] for a, _ in M]); x = np.concatenate([x[a[:, 1]] for a, x in M]); ok = np.isfinite(x).all(1); out[k].append(pose(u[ok].astype(float), x[ok].astype(float), K[n])); ms[k].append(1000 * (base + time.time() - s))
    np.savez(S / "corner_map/poses.npz", **{k: np.stack([p if p is not None else np.full((4, 4), np.nan) for p in v]) for k, v in out.items()}, truth=T[use]); mb = sum(np.isfinite(x[:, 0]).sum() for x in full) * 266 / 1e6
    for k, v in out.items():
        e = np.array([(np.linalg.norm(p[:3, 3] - T[n][:3, 3]), np.degrees(np.arccos(np.clip((np.trace(p[:3, :3].T @ T[n][:3, :3]) - 1) / 2, -1, 1)))) if p is not None else (999, 180) for n, p in zip(use, v)]); t, r = e.T
        print(f"{S.name:24} {k:8} {len(t):4} photos | {np.median(t)*100:6.1f} cm {np.median(r):5.2f} deg | within 10 cm 5 deg {100*np.mean((t<.1)&(r<5)):5.1f}%, 10 cm 10 deg {100*np.mean((t<.1)&(r<10)):5.1f}%, 50 cm {100*np.mean((t<.5)&(r<10)):5.1f}% | no answer {100*np.mean(t>900):.0f}% | {np.median(ms[k]):.0f} ms | corners built in {made:.0f} s, LoopMap {float(z['seconds']):.0f} s, all corners {mb:.0f} MB", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "depth": [depth(Path(a)) for a in sys.argv[2:]]
    else:
        import torch; torch.set_grad_enabled(False)
        from vps.nearby import Eyes
        eyes = Eyes(); [run(Path(a), eyes) for a in sys.argv[2:]]

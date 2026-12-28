"""Ways to make matching sturdier without touching the saved map, on Boreas. Choose on streets 900 and 2200, confirm on 4700 and 6000.
base    as corner_map.py: one pass, nine if fewer than 40 corners agree
low     LightGlue may also return pairs it is less sure of (0.02 instead of 0.1); RANSAC sorts them out
lit     corners from the photo as filmed AND a brightened copy (99th percentile to white, gamma 0.45, local contrast)
guided  with a first pose, every corner of the nine views is drawn into the photo and paired again with the nearest-looking corner within 12 pixels
more    20 views instead of 9
three   the photo with the two before it (about 20 m of driving), one pose for all: the motion between them is the true one with 1% and 0.2 degrees of error added,
        standing in for odometry, which any phone or car has
Agreeing corners are counted by place in the photo (3 pixel cells), so a corner found in both copies counts once.
robust.py SCENE [wrong]      lightglue environment -> experiments/selfteach/robust/{SCENE}[_wrong].npz     wrong: photos of the other streets, right reply "not found"
robust.py table"""
import os
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
import cv2, numpy as np
TO, V, ALL = ROOT / "experiments/selfteach/robust", (Path(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2]))) / "vps_ace/public"), ("boreas_900", "boreas_2200", "boreas_4700", "boreas_6000")
WAYS = ("base", "lit", "more", "guided", "lit+more", "lit+more+guided", "three+base", "three+lit+more")


def brighten(im):
    x = im.astype(np.float32) / max(np.percentile(im, 99), 1); l = cv2.cvtColor((255 * np.clip(x, 0, 1) ** 0.45).astype(np.uint8), cv2.COLOR_BGR2LAB); l[..., 0] = cv2.createCLAHE(2.0, (8, 8)).apply(l[..., 0]); return cv2.cvtColor(l, cv2.COLOR_LAB2BGR)


def guided(m, g, T, J, K, reach=12.0, alike=0.6):
    """Pairs near where the pose puts each corner, best-looking both ways."""
    import torch
    rows = np.flatnonzero(np.isin(m.photo, J)); c = (m.X[rows] + m.mid - T[:3, 3]) @ T[:3, :3]; u = c @ K.T; u = u[:, :2] / np.where(abs(u[:, 2:]) > 1e-6, u[:, 2:], 1); ok = (c[:, 2] > 0.5) & (u > -reach).all(1) & (u[:, 0] < m.wh[0] + reach) & (u[:, 1] < m.wh[1] + reach); rows, u = rows[ok], u[ok]
    if len(rows) < 12: return np.zeros((0, 2), int)
    p = g["keypoints"][0]; s = g["descriptors"][0] @ m.D[torch.as_tensor(rows, device="cuda")].T; s[torch.cdist(p, torch.tensor(u, device="cuda", dtype=p.dtype)) > reach] = -1; v, a = s.max(1); b = s.max(0).indices; k = torch.nonzero((v > alike) & (b[a] == torch.arange(len(a), device="cuda")))[:, 0]; return np.c_[k.cpu().numpy(), rows[a[k].cpu().numpy()]]


def places(u): return len(np.unique(np.floor(u / 3).astype(int), axis=0))


def solve(m, g, M, K, g_cam=None):
    T, _ = m.solve(g, M, K, g_cam=g_cam)
    if T is None: return None, 0
    u, x = g["keypoints"][0].cpu().numpy()[M[:, 0]], m.X[M[:, 1]] + m.mid; n = places(u[agree(T, u, x, K, 4)]); return (T, n) if n >= 12 else (None, 0)


def agree(T, u, x, K, px):
    c = (x - T[:3, 3]) @ T[:3, :3]; q = c @ K.T; return (c[:, 2] > 0.1) & (np.linalg.norm(q[:, :2] / np.where(abs(q[:, 2:]) > 1e-6, q[:, 2:], 1) - u, axis=1) < px)


def together(P, R, tries=1500, px=6.0, seed=0):
    """One pose from several photos. P: per photo (pixels, 3D points, K); R: each photo's camera in the last camera's frame. Pose of the last camera, corners that agree."""
    from scipy.optimize import least_squares
    n = np.array([len(p[0]) for p in P]); rng = np.random.default_rng(seed)
    if n.sum() < 12 or n.max() < 4: return None, 0
    R1 = [np.linalg.inv(r) for r in R]; W = np.where(n >= 4, n, 0) / n[n >= 4].sum(); H = []
    for f in rng.choice(len(P), tries, p=W):
        u, x, K = P[f]; i = rng.choice(len(u), 3, replace=False); k, rv, tv = cv2.solveP3P(x[i], u[i], K, None, cv2.SOLVEPNP_AP3P)
        for a, b in zip(rv, tv): A = cv2.Rodrigues(a)[0].T; T = np.eye(4); T[:3, :3], T[:3, 3] = A, (-A @ b).ravel(); H.append(T @ R1[f])
    if not H: return None, 0
    H = np.stack(H); H = H[np.isfinite(H).all((1, 2))]; votes = np.zeros(len(H))
    for (u, x, K), r in zip(P, R):
        if not len(u): continue
        T = H @ r; c = np.einsum("hnj,hjk->hnk", x[None] - T[:, None, :3, 3], T[:, :3, :3]); z = np.where(c[..., 2] > 0.1, c[..., 2], np.nan); e = np.hypot(c[..., 0] / z * K[0, 0] + K[0, 2] - u[:, 0], c[..., 1] / z * K[1, 1] + K[1, 2] - u[:, 1]); votes += (e < px).sum(1)
    T = H[votes.argmax()]

    def move(v): D = np.eye(4); D[:3, :3] = cv2.Rodrigues(v[:3])[0]; D[:3, 3] = v[3:]; return T @ D
    for _ in range(3):
        I = [agree(T @ r, u, x, K, px) if len(u) else np.zeros(0, bool) for (u, x, K), r in zip(P, R)]
        if sum(i.sum() for i in I) < 12: return None, 0

        def cost(v):
            e = []
            for (u, x, K), r, i in zip(P, R, I): A = move(v) @ r; c = (x[i] - A[:3, 3]) @ A[:3, :3]; q = c @ K.T; e.append((q[:, :2] / np.maximum(q[:, 2:], 0.1) - u[i]).ravel())
            return np.concatenate(e)
        T = move(least_squares(cost, np.zeros(6), loss="soft_l1", f_scale=2).x)
    k = sum(places(u[agree(T @ r, u, x, K, px)]) for (u, x, K), r in zip(P, R) if len(u)); return (T, k) if k >= 12 else (None, 0)


def motion(A, B, rng):
    """Camera A in B's frame, with odometry's kind of error."""
    D = np.linalg.inv(B) @ A; D[:3, 3] *= 1 + rng.normal(0, 0.01); E = np.eye(4); E[:3, :3] = cv2.Rodrigues(np.radians(rng.normal(0, 0.2, 3)))[0]; return E @ D


class Sturdy:
    """CornerMap.locate with the extras switched on by name."""
    def __init__(self, eyes): self.eyes, self.usual = eyes, eyes.lg.conf.filter_threshold

    def locate(self, m, im, K, way, seen, g_cam=None):
        from vps.corner_map import ENOUGH
        import torch
        if "g" not in seen: seen["g"] = self.eyes.points(im); seen["J"] = m.nearest(im)
        g = seen["g"]
        if "lit" in way:
            if "both" not in seen:
                seen["b"] = self.eyes.points(brighten(im)); seen["both"] = True
            sets = [g, seen["b"]]
        else: sets = [g]
        J = seen["J"]
        if "more" in way: s = (m.L @ self.eyes.look(im)).cpu().numpy(); J = [int(i) for i in np.argsort(-s)[:20]]
        self.eyes.lg.conf.filter_threshold = 0.02 if "low" in way else self.usual; joined = dict(keypoints=torch.cat([q["keypoints"] for q in sets], 1), descriptors=torch.cat([q["descriptors"] for q in sets], 1)); first = np.r_[0, np.cumsum([q["keypoints"].shape[1] for q in sets])]
        def pairs(f): return np.concatenate([f(q) + [a, 0] for q, a in zip(sets, first)])
        M = pairs(lambda q: m.match(q, np.flatnonzero(np.isin(m.photo, J)), J[0], 1024)); T, n = solve(m, joined, M, K, g_cam=g_cam); k = 1
        if n < ENOUGH: M = pairs(lambda q: np.concatenate([m.match(q, np.arange(m.at[i], m.at[i + 1]), i) for i in J])); T9, n9 = solve(m, joined, M, K, g_cam=g_cam); T, n, k = (T9, n9, 9) if T9 is not None else (T, n, 9)
        if "guided" in way and T is not None and n < 100:
            M2 = np.unique(np.concatenate([M, guided(m, joined, T, J, K)]), axis=0); T2, n2 = solve(m, joined, M2, K, g_cam=g_cam)
            if n2 > n: T, n, M = T2, n2, M2
        self.eyes.lg.conf.filter_threshold = self.usual; self.pairs = (joined["keypoints"][0].cpu().numpy()[M[:, 0]].astype(float), m.X[M[:, 1]] + m.mid, K) if len(M) else (np.zeros((0, 2)), np.zeros((0, 3)), K); return T, n, k


def run(scene, wrong):
    import torch
    from vps.corner_map import CornerMap
    from vps.nearby import Eyes
    from vps.public import split
    torch.set_grad_enabled(False); eyes = Eyes(); S = Sturdy(eyes); m = CornerMap(ROOT / f"experiments/selfteach/corner/map_boreas_{scene}.npz", eyes); jobs = []
    for s in [x for x in ALL if x != scene] if wrong else [scene]:
        for c in ("clear", "rain", "snow", "night"): f, T, K, _ = split(V / s, f"test_{c}"); jobs += [(c, f[n], K[n], T[n], n % 6 == 2 or not wrong) for n in range(len(f)) if n % 6 < 3 or not wrong]
    out = {k: [] for k in ("cond", "way", "n", "err", "ms")}; rng = np.random.default_rng(0); before = []
    for j, (c, f, K, G, asked) in enumerate(jobs):
        im = cv2.imread(str(f)); seen, P = {}, {}
        for w in WAYS:
            torch.cuda.synchronize(); t = time.time()
            if w[:5] == "three":
                B = [(b[2][w[6:]], motion(b[1], G, rng)) for b in before if b[0] == (c, f.parent)][-2:]; T, n = together([b[0] for b in B] + [P[w[6:]]], [b[1] for b in B] + [np.eye(4)])
            else: T, n, _ = S.locate(m, im, K, w, seen); P[w] = S.pairs
            if asked:
                for k, v in zip(out, (c, w, n if T is not None else 0, 999 if T is None else np.linalg.norm(T[:3, 3] - G[:3, 3]), 1000 * (time.time() - t))): out[k].append(v)
        before.append(((c, f.parent), G, P))
    TO.mkdir(exist_ok=True); np.savez(TO / f"{scene}{'_wrong' if wrong else ''}.npz", **out); print(scene, len(jobs), "photos", flush=True)


def table():
    for title, S in (("CHOOSE (900, 2200)", ALL[:2]), ("CONFIRM (4700, 6000)", ALL[2:])):
        Z = [np.load(TO / f"{s}.npz") for s in S if (TO / f"{s}.npz").exists()]; W = [np.load(TO / f"{s}_wrong.npz") for s in S if (TO / f"{s}_wrong.npz").exists()]
        if not Z: continue
        cat = lambda Q, k: np.concatenate([z[k] for z in Q]); print("==", title, "| lost% / within 25 cm% / median cm, agreeing corners")
        for w in WAYS:
            r = []
            for c in ("clear", "rain", "snow", "night"): i = (cat(Z, "way") == w) & (cat(Z, "cond") == c); e, n = cat(Z, "err")[i], cat(Z, "n")[i]; r.append(f"{c} {100*np.mean(e>5):3.0f}/{100*np.mean(e<.25):3.0f}/{100*min(np.median(e),9.99):4.0f} ({np.median(n):3.0f})")
            i = cat(Z, "way") == w; bad = f" | wrong and sure {np.sum((cat(Z,'err')[i]>5)&(cat(Z,'n')[i]>=20))}/{i.sum()}"
            if W: q = cat(W, "way") == w; bad += f" | other street: {np.mean(cat(W,'n')[q]>=12)*100:.0f}% answered, most {cat(W,'n')[q].max()} corners" if q.any() else ""
            print(f"  {w:15s}", " | ".join(r), bad)


if __name__ == "__main__": table() if sys.argv[1] == "table" else run(sys.argv[1], len(sys.argv) > 2)

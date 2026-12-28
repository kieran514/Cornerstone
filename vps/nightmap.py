"""Can a map filmed by day learn the night? The day mapping photos are relit as if at night, with LoopMap's depth, and their corners go into the map.
dark    everything dimmer, nothing else
walk    no headlights: black sky, a little sky glow, and street lamps 6 m up on alternate sides every 30 m of road (made up: we don't know where the real ones are)
car     black sky, a little glow, and low-beam headlights that fade with distance
All get the camera noise and blur of a dark photo. Exposure is matched to the real night photos of streets 900 and 2200 only.
nightmap.py look                 OpenCV only: real and fake night side by side -> scratch picture
nightmap.py make STREET          lightglue environment: maps day, {KIND}_add (day corners + as many night corners) and {KIND}_pick (day corners only, preferring those also found in the fake night)
nightmap.py ask STREET           every map on the photos of its own street, and on night, rain, snow and clear photos of the others
nightmap.py table"""
import sys, time; from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
import cv2, numpy as np
from vps.public import split
from vps.robust import V, brighten
TO, STREETS, KINDS = ROOT / "experiments/selfteach/nightmap", ("900", "2200", "4700", "6000"), ("dark", "walk", "car"); MAPS = ("day", *(f"{k}_{h}" for k in KINDS for h in ("add", "pick")))
LEVEL = 0.0056  # mean linear brightness of the real night photos of streets 900 and 2200 (median)


def lamps(P):
    """Made-up street lamps along the mapped road, in the map's coordinates."""
    at = P[:, :3, 3]; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(at, axis=0), axis=1))]; out = []
    for n, d in enumerate(np.arange(-30, s[-1] + 90, 30)): i = int(np.clip(np.searchsorted(s, d), 0, len(s) - 1)); R = P[i, :3, :3]; out.append(at[i] + R[:, 2] * (d - s[i]) + R[:, 0] * (6 if n % 2 else -6) - R[:, 1] * 4.5)
    return np.array(out)


def night(im, depth, K, T, kind, L, rng, level=None):
    h, w = im.shape[:2]; z = cv2.resize(depth.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR); x = (im.astype(np.float32) / 255) ** 2.2
    if kind != "dark":
        g = cv2.GaussianBlur(x.mean(2), (0, 0), w / 25); flat = x / np.maximum(g, 0.02)[..., None] ** 0.6; flat /= np.percentile(flat, 99); v, u = np.mgrid[0:h, 0:w].astype(np.float32); a, b = (u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1]
        bright = (x.min(2) > 0.18) | ((x[..., 0] > 1.15 * x[..., 2]) & (x[..., 0] > 0.12)); up = b < -0.03; _, lab = cv2.connectedComponents((bright & up).astype(np.uint8)); top = np.unique(lab[: h // 12]); sky = cv2.GaussianBlur((np.isin(lab, top[top > 0]) | (z > 90) & up).astype(np.float32), (0, 0), 2); sky = np.clip(cv2.dilate(sky, np.ones((9, 9))) * 1.5, 0, 1); light = np.full((h, w), 0.0012, np.float32)
        if kind == "car": beam = np.exp(-(a / 0.45) ** 2) * (0.06 + 0.94 / (1 + np.exp(-(b - 0.0) / 0.02))); light += beam / np.maximum(z, 4) ** 1.6 * 0.5
        else:
            X = np.stack([a * z, b * z, z], -1) @ T[:3, :3].T.astype(np.float32) + T[:3, 3].astype(np.float32)
            for q in L[np.argsort(np.linalg.norm(L - T[:3, 3], axis=1))[:6]]: light += 0.35 / np.maximum(((X - q.astype(np.float32)) ** 2).sum(-1), 9)
        x = flat * (light * (1 - sky) + 0.00002 * sky)[..., None]
    x *= (level or LEVEL) / x.mean(); x = cv2.GaussianBlur(x, (0, 0), 1.2); x = np.clip(x, 0, 1); x += rng.normal(0, 1, x.shape) * np.sqrt(x * 0.00002 + 0.0004**2); return (255 * np.clip(x, 0, 1) ** (1 / 2.2)).round().astype(np.uint8)


def street(s):
    S = V / f"boreas_{s}"; z = np.load(S / "corner_map/depth.npz"); f, P, K, wh = split(S, "train"); I = z["index"]; return [f[i] for i in I], P[I], np.median([K[i] for i in I], 0), wh, z["depth"]


class Relit:
    """Stands in for the matcher's eyes and the detector while corner_map.build() runs: reads the day photo, returns corners of its night version."""
    def __init__(self, eyes, det, fake, pick): self.eyes, self.det, self.fake, self.pick = eyes, det, fake, pick

    def points(self, im):
        g = self.eyes.points(self.fake[im[::40, ::40].tobytes()])
        if not self.pick: return g
        import torch
        d = self.eyes.points(im); near = torch.cdist(d["keypoints"][0], g["keypoints"][0]).min(1).values < 2.5; d["keypoint_scores"] = d["keypoint_scores"] + 4.0 * near[None]; return d  # as good as being seen again in 4 of 8 neighbours

    def look(self, im): return self.eyes.look(im if self.pick else self.fake[im[::40, ::40].tobytes()])
    def match(self, a, b): return self.eyes.match(a, b)
    def hidden(self, im, p): return self.det.hidden(im, p)


def make(s):
    import torch
    from vps.corner_map import Detector, build
    from vps.nearby import Eyes
    torch.set_grad_enabled(False); eyes, det = Eyes(), Detector(); f, P, K, (w, h), D = street(s); L, TO_ = lamps(P), TO; TO_.mkdir(exist_ok=True); day = [cv2.imread(str(q)) for q in f]

    def points(n, p):
        d = D[n]; H, W = d.shape; q = d[(p[:, 1] * H / h).astype(int).clip(0, H - 1), (p[:, 0] * W / w).astype(int).clip(0, W - 1)]; x = (np.c_[p, np.ones(len(p))] @ np.linalg.inv(K).T * q[:, None]) @ P[n][:3, :3].T + P[n][:3, 3]; x[~((q > 1) & (q < 60))] = np.nan; return x
    build(eyes, det, f, P, K, points, TO / f"{s}_day.npz"); a = dict(np.load(TO / f"{s}_day.npz"))
    for k in KINDS:
        rng = np.random.default_rng(0); fake = {im[::40, ::40].tobytes(): brighten(night(im, d, K, T, k, L, rng)) for im, d, T in zip(day, D, P)}; assert len(fake) == len(day)
        e = Relit(eyes, det, fake, True); build(e, e, f, P, K, points, TO / f"{s}_{k}_pick.npz"); e = Relit(eyes, det, fake, False); tmp = TO / f"{s}_{k}_only.npz"; build(e, e, f, P, K, points, tmp); b = np.load(tmp)
        assert np.allclose(a["mid"], b["mid"]); np.savez(TO / f"{s}_{k}_add.npz", **{q: np.concatenate([a[q], b[q]]) if q in ("x", "d", "r", "n", "c2w", "look") else a[q] for q in a})
        same = np.load(TO / f"{s}_{k}_pick.npz")["x"]; print(s, k, "corners a photo: day %.0f, fake night %.0f | day corners replaced by picking: %.0f%%" % (a["n"].mean(), b["n"].mean(), 100 * np.mean(~np.isin(same @ [1, 70000, 4900000000], a["x"].astype(np.int64) @ [1, 70000, 4900000000]))), flush=True)


def ask(s):
    import torch
    from vps.corner_map import CornerMap
    from vps.nearby import Eyes
    from vps.robust import Sturdy
    torch.set_grad_enabled(False); eyes = Eyes(); S = Sturdy(eyes); M = {k: CornerMap(TO / f"{s}_{k}.npz", eyes) for k in MAPS}; out = {k: [] for k in ("map", "street", "cond", "n", "err")}
    for q in STREETS:
        for c in ("clear", "rain", "snow", "night"):
            f, T, K, _ = split(V / f"boreas_{q}", f"test_{c}")
            for i in range(0, len(f), 1 if q == s else 4):
                im = cv2.imread(str(f[i])); seen = {}
                for k, m in M.items():
                    if "g" in seen: seen["J"] = m.nearest(im)
                    P, n = both(S, m, im, K[i], seen) if k.endswith("_add") else S.locate(m, im, K[i], "lit+more", seen)[:2]
                    for a, v in zip(out, (k, q, c, n if P is not None else 0, 999 if P is None else np.linalg.norm(P[:3, 3] - T[i][:3, 3]))): out[a].append(v)
        print(s, "asked", q, flush=True)
    np.savez(TO / f"asked_{s}.npz", **out)


def both(S, m, im, K, seen):
    """Sturdier matching on an _add map without the fake views pushing out the real ones: the same 20 places, day and fake-night version each searched as fully as the day map alone."""
    import torch
    from vps.corner_map import ENOUGH
    from vps.robust import solve
    N = len(m.C) // 2; g, b = seen["g"], seen["b"]; j = dict(keypoints=torch.cat([g["keypoints"], b["keypoints"]], 1), descriptors=torch.cat([g["descriptors"], b["descriptors"]], 1)); first = (0, g["keypoints"].shape[1])
    s = (m.L @ S.eyes.look(im)).cpu().numpy(); J = np.argsort(-np.maximum(s[:N], s[N:]))[:20]; pairs = lambda f: np.concatenate([f(q) + [a, 0] for q, a in zip((g, b), first)])
    M = np.concatenate([pairs(lambda q: m.match(q, np.flatnonzero(np.isin(m.photo, J + o)), int(J[0] + o), 1024)) for o in (0, N)]); T, n = solve(m, j, M, K)
    if n < ENOUGH:
        M = pairs(lambda q: np.concatenate([m.match(q, np.arange(m.at[i], m.at[i + 1]), int(i)) for i in np.r_[J, J + N]])); T9, n9 = solve(m, j, M, K)
        if T9 is not None: T, n = T9, n9
    return T, n


def table():
    for title, maps in (("TUNING STREETS 900, 2200", STREETS[:2]), ("TEST STREETS 4700, 6000", STREETS[2:]), ("ALL FOUR", STREETS)):
        Z = [(s, np.load(TO / f"asked_{s}.npz")) for s in maps]; g = lambda k, own: np.concatenate([z[k][(z["street"] == s) == own] for s, z in Z]); print("==", title)
        for k in MAPS:
            i, x = g("map", True) == k, g("n", False)[g("map", False) == k]; c, e, n = g("cond", True)[i], g("err", True)[i], g("n", True)[i]; mb = np.mean([(TO / f"{s}_{k}.npz").stat().st_size for s in maps]) / 1e6
            print(f"  {k:9s} {mb:.1f} MB |", " | ".join(f"{q}: lost {100*np.mean(e[c==q]>5):3.0f}% sure {100*np.mean((e[c==q]<5)&(n[c==q]>=20)):3.0f}% <25cm {100*np.mean(e[c==q]<.25):3.0f}% ({np.median(n[c==q]):3.0f})" for q in ("clear", "rain", "snow", "night")), f"| sure but wrong {np.sum((e>5)&(n>=20))} | wrong street: {np.sum(x>=20)} of {len(x)} sure, most {x.max()}")


if __name__ == "__main__" and sys.argv[1] == "look":
    rows = []; lin = lambda im: (im.astype(float) / 255) ** 2.2; m = []
    for s in STREETS[:2]:
        q = split(V / f"boreas_{s}", "test_night"); m += [lin(cv2.imread(str(f))).mean() for f in q[0]]; f, P, K, _, D = street(s); L = lamps(P); rng = np.random.default_rng(0)
        for n in (3, 8):
            i = int(np.linalg.norm(P[:, :3, 3] - q[1][n][:3, 3], axis=1).argmin()); a = cv2.imread(str(f[i])); r = cv2.imread(str(q[0][n])); row = [a, r, *[night(a, D[i], K, P[i], k, L, rng) for k in KINDS]]; rows += [np.hstack([cv2.resize(x, None, fx=.38, fy=.38, interpolation=3) for x in row]), np.hstack([cv2.resize(x if j == 0 else brighten(x), None, fx=.38, fy=.38, interpolation=3) for j, x in enumerate(row)])]
    print("real night photos, mean linear brightness: median %.4f, from %.4f to %.4f" % (np.median(m), min(m), max(m)), "| depth far value", np.percentile(D, [50, 90, 99, 100]).round(1)); cv2.imwrite("/tmp/claude-1000/s/071867100151/scratchpad/nightlook.jpg", np.vstack(rows))


if __name__ == "__main__" and sys.argv[1] in ("make", "ask"): dict(make=make, ask=ask)[sys.argv[1]](sys.argv[2])
if __name__ == "__main__" and sys.argv[1] == "table": table()

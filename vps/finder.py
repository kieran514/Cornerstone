"""SuperPoint against ALIKED as the corner finder, on the four Boreas streets (map filmed on a clear day, photos from other visits).
The maps are built the same way from the same photos; only the finder and its own LightGlue differ.
sp256   today's map          al256  ALIKED, as many corners      al500  ALIKED, as many BYTES as sp256 (its descriptors are half as long)
sp400   SuperPoint, as many bytes as `both`                      both   sp256 and al256 together, one pose from the matches of the two
finder.py make SCENE | ask SCENE [wrong] | table        lightglue environment. Waits while the phone is sending photos."""
import os
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
import cv2, numpy as np
from vps.robust import ALL, V, agree, brighten, places
TO, PHONE = ROOT / "experiments/selfteach/finder", (Path(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2]))) / "phone")
KINDS = {"sp256": [("sp", 256)], "sp400": [("sp", 400)], "al256": [("al", 256)], "al500": [("al", 500)], "both": [("sp", 256), ("al", 256)]}
WAYS, CONDS = ("base", "sturdy"), ("clear", "snow", "night")


def polite():
    """The phone page and app come first: wait while photos are arriving."""
    while PHONE.exists() and any(time.time() - d.stat().st_mtime < 60 for d in PHONE.glob("*-20*")): time.sleep(5)


def eyes():
    import torch
    from lightglue import ALIKED, LightGlue
    from vps.nearby import Eyes
    a = Eyes(); b = Eyes.__new__(Eyes); b.extractor = "native"; b.dino, b.sp, b.lg = a.dino, ALIKED(max_num_keypoints=2048, detection_threshold=0.01).eval().cuda(), LightGlue(features="aliked").eval().cuda(); return {"sp": a, "al": b}  # settings from LightGlue's README


def make(s):
    import torch
    from vps.corner_map import Detector, build
    from vps.public import split
    torch.set_grad_enabled(False); E, det = eyes(), Detector(); S = V / s; f, P, K, (w, h) = split(S, "train"); z = np.load(S / "corner_map/depth.npz"); I, D = z["index"], z["depth"]; f, P, K = [f[i] for i in I], P[I], np.median([K[i] for i in I], 0); TO.mkdir(exist_ok=True)

    def points(n, p):
        d = D[n]; H, W = d.shape; q = d[(p[:, 1] * H / h).astype(int).clip(0, H - 1), (p[:, 0] * W / w).astype(int).clip(0, W - 1)]; x = (np.c_[p, np.ones(len(p))] @ np.linalg.inv(K).T * q[:, None]) @ P[n][:3, :3].T + P[n][:3, 3]; x[~((q > 1) & (q < 60))] = np.nan; return x
    for e, k in (("sp", 256), ("sp", 400), ("al", 256), ("al", 500)):
        polite(); build(E[e], det, f, P, K, points, TO / f"{s}_{e}{k}.npz", keep=k); z = np.load(TO / f"{s}_{e}{k}.npz"); print(s, e, k, "corners a photo %.0f, descriptors %d long, %.2f%% clipped, seen again in neighbours %.0f%%, %.2f MB" % (z["n"].mean(), z["d"].shape[1], 100 * np.mean(abs(z["d"]) == 127), 100 * np.mean(z["r"] >= 28), (z["x"].nbytes + z["d"].nbytes + z["r"].nbytes) / 1e6), flush=True)


def solve(P, K):
    """P: per finder (pixels, 3D points). One pose, and the places in the photo that agree."""
    u, x = np.concatenate([p[0] for p in P]).astype(float), np.concatenate([p[1] for p in P])
    if len(u) < 12: return None, 0
    ok, r, t, i = cv2.solvePnPRansac(x, u, K, None, iterationsCount=5000, reprojectionError=4.0, confidence=0.9999, flags=cv2.SOLVEPNP_AP3P)
    if not ok or i is None or len(i) < 12: return None, 0
    i = i[:, 0]; r, t = cv2.solvePnPRefineLM(x[i], u[i], K, None, r, t); T = np.eye(4); T[:3, :3] = cv2.Rodrigues(r)[0].T; T[:3, 3] = (-T[:3, :3] @ t).ravel(); n = places(u[agree(T, u, x, K, 4)]); return (T, n) if n >= 12 else (None, 0)


def locate(kind, way, M, im, K, seen):
    """robust.py's base and lit+more, for one finder or two."""
    from vps.corner_map import ENOUGH
    def pairs(f):
        out = []
        for e, k in KINDS[kind]:
            m = M[e, k]
            for lit in ((0, 1) if way == "sturdy" else (0,)):
                if (e, lit) not in seen: seen[e, lit] = m.eyes.points(brighten(im) if lit else im)
                g = seen[e, lit]; q = f(m, g); out.append((g["keypoints"][0].cpu().numpy()[q[:, 0]], m.X[q[:, 1]] + m.mid))
        return out
    m = M[KINDS[kind][0]]
    if "look" not in seen: seen["look"] = np.argsort(-(m.L @ m.eyes.look(im)).cpu().numpy())
    J = [int(i) for i in seen["look"][:20 if way == "sturdy" else 9]]; T, n = solve(pairs(lambda m, g: m.match(g, np.flatnonzero(np.isin(m.photo, J)), J[0], 1024)), K)
    if n < ENOUGH:
        T9, n9 = solve(pairs(lambda m, g: np.concatenate([m.match(g, np.arange(m.at[i], m.at[i + 1]), i) for i in J])), K)
        if T9 is not None: T, n = T9, n9
    return T, n


def ask(s, wrong):
    import torch
    from vps.corner_map import CornerMap
    from vps.public import split
    torch.set_grad_enabled(False); E = eyes(); M = {(e, k): CornerMap(TO / f"{s}_{e}{k}.npz", E[e]) for e, k in {p for q in KINDS.values() for p in q}}; out = {k: [] for k in ("cond", "way", "photo", "n", "err", "ms", "found")}
    for q in [x for x in ALL if x != s] if wrong else [s]:
        for c in CONDS:
            f, T, K, _ = split(V / q, f"test_{c}")
            for i in range(len(f)):
                if wrong and i % 6 != 2: continue
                polite(); im = cv2.imread(str(f[i])); seen = {}
                for kind in KINDS:
                    for w in WAYS:
                        cv2.setRNGSeed(0); t = time.time(); A, n = locate(kind, w, M, im, K[i], seen); e = 999 if A is None else np.linalg.norm(A[:3, 3] - T[i][:3, 3])
                        for k, v in zip(out, (c, f"{kind} {w}", f"{q}/{i}", n, e, 1000 * (time.time() - t), len(seen[KINDS[kind][0][0], 0]["keypoints"][0]))): out[k].append(v)
            print(s, q, c, "done", flush=True)
    np.savez(TO / f"ask_{s}{'_wrong' if wrong else ''}.npz", **out)


def table():
    Z = [np.load(f) for f in sorted(TO.glob("ask_*.npz")) if "wrong" not in f.name]; W = [np.load(f) for f in sorted(TO.glob("ask_*_wrong.npz"))]; cat = lambda Q, k: np.concatenate([z[k] for z in Q]); way, cond, err, n, photo = [cat(Z, k) for k in ("way", "cond", "err", "n", "photo")]; print(len(Z), "streets,", len(set(photo)), "x", len(CONDS), "photos | lost% / within 25 cm% / within 1 m% / median cm (agreeing corners)")
    for w in WAYS:
        for k in KINDS:
            r = []
            for c in CONDS: i = (way == f"{k} {w}") & (cond == c); e = err[i]; r.append(f"{c} {100*np.mean(e>5):3.0f}/{100*np.mean(e<.25):3.0f}/{100*np.mean(e<1):3.0f}/{100*min(np.median(e),9.99):4.0f} ({np.median(n[i]):3.0f})")
            q = cat(W, "n")[cat(W, "way") == f"{k} {w}"]; lim = max(20, q.max() + 1); i = way == f"{k} {w}"; night = i & (cond == "night"); print(f"{w:7s}{k:6s}", " | ".join(r), f"| other street: {sum(q>=12)}/{len(q)} answered, most {q.max()} | night right and sure at 20: {100*np.mean((n[night]>=20)&(err[night]<5)):.0f}%, at {lim}: {100*np.mean((n[night]>=lim)&(err[night]<5)):.0f}% | wrong and sure {np.sum((n[i]>=20)&(err[i]>5))}")
    a = {k: dict(zip(photo[(way == f"{k} sturdy") & (cond == "night")], err[(way == f"{k} sturdy") & (cond == "night")] < 5)) for k in KINDS}
    for k in ("al256", "al500", "both", "sp400"): print("night, sturdy:", k, "finds", sum(a[k][p] and not a["sp256"][p] for p in a[k]), "that sp256 loses, and loses", sum(a["sp256"][p] and not a[k][p] for p in a[k]), "that it finds")


if __name__ == "__main__": {"make": lambda: make(sys.argv[2]), "ask": lambda: ask(sys.argv[2], len(sys.argv) > 3), "table": table}[sys.argv[1]]()

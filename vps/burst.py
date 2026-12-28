"""Three query photos, one position: movement between them from LoopMap (tools/burst_motion.py), which saw only those three photos.
burst.py match STREET          lightglue environment: sturdier matches of every photo of all four streets against STREET's map
burst.py solve STREET          CPU: one position per burst, four ways -> experiments/selfteach/robust/burst_{STREET}.npz
burst.py table                 the least number of agreeing corners is set on maps 900 and 2200, and tested on 4700 and 6000
true     the true movement with 1% and 0.2 degrees of error added (robust.py's test)
speed    LoopMap's movement, its length known from a speed that is off by 5% (standard deviation); the solver may correct it by up to 15%
none     LoopMap's movement, its length unknown: anything from 5 to 40 m per LoopMap unit
one      the last photo alone"""
import os, sys, time; from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
import cv2, numpy as np
from vps.robust import TO, V, agree, motion, places
STREETS, CONDS, WAYS = ("900", "2200", "4700", "6000"), ("clear", "rain", "snow", "night"), ("one", "true", "speed", "none")


def match(name):
    import torch
    from vps.corner_map import CornerMap
    from vps.nearby import Eyes
    from vps.public import split
    from vps.robust import Sturdy
    torch.set_grad_enabled(False); eyes = Eyes(); S = Sturdy(eyes); m = CornerMap(ROOT / f"experiments/selfteach/corner/map_boreas_boreas_{name}.npz", eyes); out = {}
    for s in STREETS:
        for c in CONDS:
            f, T, K, _ = split(V / f"boreas_{s}", f"test_{c}")
            for i in range(len(f)): P, n, _ = S.locate(m, cv2.imread(str(f[i])), K[i], "lit+more", {}); k = f"{s}_{c}_{i}"; u, x, _ = S.pairs; out[k + "_ux"] = np.c_[u, x].astype(np.float32); out[k + "_K"], out[k + "_G"] = K[i], T[i]; out[k + "_P"] = np.full((4, 4), np.nan) if P is None else P; out[k + "_n"] = n
        print(name, s, flush=True)
    np.savez(TO / f"pairs_{name}.npz", **out)


def at(r, s): r = r.copy(); r[:3, 3] *= s; return r


def together(P, R, scales, tries=900, px=6.0, most=250, seed=0):
    """Pose of the last camera, scale, agreeing corners. R: cameras in the last camera's frame, their distances to be multiplied by one of `scales`, then refined."""
    from scipy.optimize import least_squares
    n = np.array([len(p[0]) for p in P]); rng = np.random.default_rng(seed); scales = np.asarray(scales, float)
    if n.sum() < 12 or n.max() < 4: return None, 1, 0
    W = np.where(n >= 4, n, 0) / n[n >= 4].sum(); H, F = [], []
    for f in rng.choice(len(P), tries, p=W):
        u, x, K = P[f]; i = rng.choice(len(u), 3, replace=False)
        for a, b in zip(*cv2.solveP3P(x[i], u[i], K, None, cv2.SOLVEPNP_AP3P)[1:]): A = cv2.Rodrigues(a)[0].T; T = np.eye(4); T[:3, :3], T[:3, 3] = A, (-A @ b).ravel(); H.append(T); F.append(f)
    if not H: return None, 1, 0
    H, F = np.stack(H), np.array(F); ok = np.isfinite(H).all((1, 2)); H, F = H[ok], F[ok]; few = [(u[j], x[j], K) for (u, x, K) in P for j in [rng.permutation(len(u))[:most]]]; best = (-1, None, 1)
    for s in scales:
        L = H @ np.stack([np.linalg.inv(at(r, s)) for r in R])[F]; votes = np.zeros(len(H))
        for (u, x, K), r in zip(few, R):
            if not len(u): continue
            T = L @ at(r, s); c = np.matmul(x[None] - T[:, None, :3, 3], T[:, :3, :3]); z = np.where(c[..., 2] > .1, c[..., 2], np.nan); votes += ((c[..., 0] / z * K[0, 0] + K[0, 2] - u[:, 0]) ** 2 + (c[..., 1] / z * K[1, 1] + K[1, 2] - u[:, 1]) ** 2 < px * px).sum(1)
        if votes.max() > best[0]: best = (votes.max(), L[votes.argmax()], s)
    _, T, s = best; free = len(scales) > 1; lo, hi = np.log(scales.min() * .98), np.log(scales.max() * 1.02)

    def move(v): D = np.eye(4); D[:3, :3] = cv2.Rodrigues(v[:3])[0]; D[:3, 3] = v[3:6]; return T @ D, float(np.exp(np.clip(np.log(s) + v[6], lo, hi))) if free else s
    for _ in range(3):
        I = [agree(T @ at(r, s), u, x, K, px) if len(u) else np.zeros(0, bool) for (u, x, K), r in zip(P, R)]
        if sum(i.sum() for i in I) < 12: return None, 1, 0

        def cost(v):
            A, q = move(v); e = []
            for (u, x, K), r, i in zip(P, R, I): B = A @ at(r, q); c = (x[i] - B[:3, 3]) @ B[:3, :3]; w = c @ K.T; e.append((w[:, :2] / np.maximum(w[:, 2:], .1) - u[i]).ravel())
            return np.concatenate(e)
        T, s = move(least_squares(cost, np.zeros(6 + free), loss="soft_l1", f_scale=2).x)
    k = sum(places(u[agree(T @ at(r, s), u, x, K, px)]) for (u, x, K), r in zip(P, R) if len(u)); return (T, s, k) if k >= 12 else (None, 1, 0)


def solve(name):
    z, M, rng = np.load(TO / f"pairs_{name}.npz"), np.load(TO / "motion.npz"), np.random.default_rng(int(name)); out = {k: [] for k in ("street", "cond", "way", "n", "err", "scale", "ms")}
    for s in STREETS:
        for c in CONDS:
            for i in range(2, 12):
                ks = [f"{s}_{c}_{j}" for j in (i - 2, i - 1, i)]; P = [(z[k + "_ux"][:, :2].astype(float), z[k + "_ux"][:, 2:].astype(float), z[k + "_K"]) for k in ks]; G = [z[k + "_G"] for k in ks]; L = M[f"{s}_{c}_{i}"]; size = np.linalg.norm(G[0][:3, 3] - G[2][:3, 3]) / np.linalg.norm(L[0, :3, 3]); rough = size * np.exp(rng.normal(0, .05))
                for w in WAYS:
                    t = time.time()
                    if w == "one": T, n, q = z[ks[2] + "_P"], int(z[ks[2] + "_n"]), 1; T = T if np.isfinite(T).all() else None
                    elif w == "true": T, q, n = together(P, [motion(g, G[2], rng) for g in G[:2]] + [np.eye(4)], [1.0])
                    else: S = rough * np.exp(np.linspace(-.15, .15, 7)) if w == "speed" else np.exp(np.linspace(np.log(5), np.log(40), 29)); T, q, n = together(P, list(L), S); q = q / size
                    for k, v in zip(out, (s, c, w, n if T is not None else 0, 999 if T is None else np.linalg.norm(T[:3, 3] - G[2][:3, 3]), q, 1000 * (time.time() - t))): out[k].append(v)
    np.savez(TO / f"burst_{name}.npz", **out); print("solved", name, flush=True)


def table():
    Z = {s: np.load(TO / f"burst_{s}.npz") for s in STREETS}

    def rows(maps, right): return {k: np.concatenate([Z[m][k][(Z[m]["street"] == m) == right] for m in maps]) for k in ("cond", "way", "n", "err", "scale", "ms")}
    limit = {}
    for title, maps in (("SET THE LIMIT (maps 900, 2200)", STREETS[:2]), ("TEST (maps 4700, 6000)", STREETS[2:])):
        r, x = rows(maps, True), rows(maps, False); print("==", title)
        for w in WAYS:
            q = x["n"][x["way"] == w]
            if maps == STREETS[:2]: limit[w] = max(20, int(np.ceil((np.sort(q)[::-1][0] + 1) / 5) * 5))  # above every wrong street seen, in fives, never under 20
            l = limit[w]; print(f"  {w:6s} sure from {l} | wrong street: {np.sum(q>=l)} of {len(q)} sure, {100*np.mean(q>=12):.0f}% answered, most {q.max()} |", " | ".join(f"{c}: lost {100*np.mean(e>5):.0f}% sure {100*np.mean((e<5)&(n>=l)):.0f}% sure but wrong {np.sum((e>5)&(n>=l))} <25cm {100*np.mean(e<.25):.0f}% found at {100*np.median(e[e<5]) if (e<5).any() else 0:.0f} cm" for c in CONDS for i in [(r["way"] == w) & (r["cond"] == c)] for e, n in [(r["err"][i], r["n"][i])]), f"| {np.median(r['ms'][r['way']==w]):.0f} ms")
    r = rows(STREETS, True); i = (r["way"] == "none") & (r["err"] < 1); print("length found without any speed, against the truth: typically %.1f%% off, 90%%: %.1f%% (%d bursts placed within 1 m)" % (100 * np.median(abs(np.log(r["scale"][i]))), 100 * np.percentile(abs(np.log(r["scale"][i])), 90), i.sum()))


if __name__ == "__main__": table() if sys.argv[1] == "table" else dict(match=match, solve=solve)[sys.argv[1]](sys.argv[2])

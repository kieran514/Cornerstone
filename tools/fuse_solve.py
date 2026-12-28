"""All dashcam drives in one consistent map: a position graph over every drive at once (not bundle adjustment: corners are not moved).
Each drive keeps LoopMap's shape and the ruler's distances, which may stretch slowly; links pull drives onto each other; the map filter's routes
hold the whole to the street map, tightly across the road and loosely along it. Known end points are NOT used: they are the check.
fuse_solve.py [test]   test: hide every fourth 200 m of links and measure those. -> fused/tripNN.npz"""
from fuse_common import *
import scipy.sparse as sp
from scipy.sparse.linalg import splu
ENOUGH, HOLD = 15, 4.0  # corners per link; the filter's errors last for several photos, so each counts less


def support(d, z, y, half=5, reach=16, calm=3.0):
    """Where the street map wants each photo to be, given where the drive now is: (place, 2 x 2 information), from the saved evidence.
    A photo is judged together with its neighbours, all moved alike: on a straight road that says little along the road, at a turn it says both."""
    from scipy.ndimage import map_coordinates, uniform_filter1d
    E, g = d.evidence, d.grid; n, c, st = len(E), (len(g) - 1) / 2, g[1] - g[0]; o = np.arange(-reach, reach + 1, st); m = len(o); off = z - d.pxy; t = np.interp(wrap(y - d.pyaw), d.turns, np.arange(len(d.turns)))
    Y, X = np.meshgrid(o, o, indexing="ij"); at = [np.broadcast_to(v, (n, m, m)) for v in (np.arange(n)[:, None, None], t[:, None, None], (off[:, 1, None, None] + Y) / st + c, (off[:, 0, None, None] + X) / st + c)]
    S = uniform_filter1d(map_coordinates(E, at, order=1, cval=0.0), 2 * half + 1, axis=0, mode="constant") * (2 * half + 1) / calm; w = np.exp(S - S.max((1, 2), keepdims=True)); w /= w.sum((1, 2), keepdims=True)
    mx, my = (w * X).sum((1, 2)), (w * Y).sum((1, 2)); dx, dy = X - mx[:, None, None], Y - my[:, None, None]; C = np.stack([(w * dx * dx).sum((1, 2)), (w * dx * dy).sum((1, 2)), (w * dx * dy).sum((1, 2)), (w * dy * dy).sum((1, 2))], -1).reshape(n, 2, 2)
    return z + np.c_[mx, my], np.linalg.inv((C + np.eye(2) * 1.5**2) * (2 * half + 1))  # each photo's evidence is used by all its neighbours, so it is shared out


def graph(Ds, links, c_end=2.0, steps=45, road=None, evidence=False, loose=1.0):
    """Ds: {trip: Drive}; links: rows (trip a, node a, trip b, node b, right, forward, turn, corners). Returns {trip: (xy, yaw, stretch)}.
    road(xy): metres to the nearest road and the direction away from it; a moving car more than 12 m off is pulled back softly.
    A drive with .place and .facing starts from, and is held to, those instead of its own route.
    evidence: also use what the street map says about every photo (support). Chosen on hidden links and off-road time, 27 December 2026; loose: how far to
    distrust the drives' own routes then (4 and 50 let drives 3 and 22 leave the road).
    Tried and worse on hidden links: one stretch per drive with a tight local rest, and damped steps (they stop too early)."""
    at, n = {}, 0
    for t, d in Ds.items(): at[t] = n; n += len(d.pick)
    z = np.concatenate([getattr(d, "place", d.pxy) for d in Ds.values()]).astype(float); y = np.radians(np.concatenate([getattr(d, "facing", d.pyaw) for d in Ds.values()])); s = np.zeros(n); z0, y0 = z.copy(), y.copy(); I, Q, T = [], [], []
    for t, d in Ds.items():
        m = np.r_[0, np.cumsum(np.diff(d.path) * d.ruler[:-1])]; k = d.pick; q = (m[k[1:]] - m[k[:-1]]) * np.exp(1j * np.radians(d.turn[k[:-1]])); I.append(at[t] + np.arange(len(k) - 1)); Q.append(np.c_[q.real, q.imag]); T.append(np.radians(np.diff(d.turn[k])))
    I, Q, T = np.concatenate(I), np.concatenate(Q), np.concatenate(T); so = 0.03 + 0.02 * np.linalg.norm(Q, axis=1); st = np.radians(0.3)
    la = np.array([at[int(r[0])] + int(r[1]) for r in links], int); lb = np.array([at[int(r[2])] + int(r[3]) for r in links], int); lp = links[:, 4:6]; lt = np.radians(links[:, 6]); sl = 0.3 + 0.03 * np.linalg.norm(lp, axis=1); sy = np.radians(1.0)
    per = np.bincount(la, minlength=n) + np.bincount(lb, minlength=n) if len(la) else np.zeros(n)
    many = np.sqrt(np.maximum(1, np.maximum(per[la], per[lb]) / 2)) if len(la) else np.zeros(0); share = np.concatenate([np.interp(d.pick, d.frame, d.share) for d in Ds.values()]); hold = HOLD / np.clip(share, 0.3, 1) * (loose if evidence else 1)
    if road is not None: fast = np.concatenate([quick(d) for d in Ds.values()])
    turned = lambda a: (np.cos(a), np.sin(a)); W = 3 * n; ang = lambda a: (a + np.pi) % (2 * np.pi) - np.pi

    def relative(i, j):  # j seen from i: right, forward, and derivatives
        d = z[j] - z[i]; c, q = turned(y[i]); p = np.c_[c * d[:, 0] - q * d[:, 1], q * d[:, 0] + c * d[:, 1]]; return p, c, q
    for step in range(steps):
        c_now = max(c_end, 200 * 0.8**step); R, C, V, E, r = [], [], [], [], 0
        def add(cols, vals, e, w):
            nonlocal r
            m = len(e); rows = np.arange(r, r + m)
            for co, va in zip(cols, vals): R.append(rows); C.append(co); V.append(va * w)
            E.append(e * w); r += m
        def moved(i, j, p, c, q, target, w, stretch=None):
            for k, (a, b) in enumerate(((c, -q), (q, c))):
                dy = p[:, 1] * (-1 if k == 0 else 1) if k == 0 else p[:, 0]; add([2 * n * 0 + 3 * j, 3 * j + 1, 3 * i, 3 * i + 1, 3 * i + 2] + ([W + i] if stretch is not None else []), [a, b, -a, -b, dy] + ([-stretch[:, k]] if stretch is not None else []), p[:, k] - target[:, k], w)
        one = np.ones
        p, c, q = relative(I, I + 1); moved(I, I + 1, p, c, q, Q * (1 + s[I])[:, None], 1 / so, Q); add([3 * I + 5, 3 * I + 2], [one(len(I)), -one(len(I))], ang(y[I + 1] - y[I] - T), one(len(I)) / st); add([W + I + 1, W + I], [one(len(I)), -one(len(I))], s[I + 1] - s[I], one(len(I)) / 0.004)
        a = np.arange(n); add([W + a], [one(n)], s, one(n) / 0.25)
        d = z - z0; c, q = turned(y0); e = np.c_[c * d[:, 0] - q * d[:, 1], q * d[:, 0] + c * d[:, 1]] / (np.array([3.0, 15.0]) * hold[:, None]); w = 1 / np.sqrt(1 + (e**2).sum(1) * HOLD**2 / max(c_now, 4) ** 2)
        for k, (u, v, sg) in enumerate(((c, -q, 3.0), (q, c, 15.0))): add([3 * a, 3 * a + 1], [u, v], e[:, k] * sg * hold, w / (sg * hold))
        add([3 * a + 2], [one(n)], ang(y - y0), w / (np.radians(4) * hold))
        if evidence:
            if step % 3 == 0 or c_now == c_end: G = [support(d, z[at[t] : at[t] + len(d.pick)], np.degrees(y[at[t] : at[t] + len(d.pick)])) for t, d in Ds.items()]; want = np.concatenate([q[0] for q in G]); U = np.linalg.cholesky(np.concatenate([q[1] for q in G])).transpose(0, 2, 1); G = None
            v = np.einsum("nij,nj->ni", U, z - want)
            for k in (0, 1): add([3 * a, 3 * a + 1], [U[:, k, 0], U[:, k, 1]], v[:, k], one(n))
        if road is not None:
            far, away = road(z); e = np.where(fast, np.maximum(far - 12, 0), 0) / 5; k = np.flatnonzero(e > 0); add([3 * k, 3 * k + 1], [away[k, 0], away[k, 1]], 5 * e[k], 1 / (5 * np.sqrt(np.maximum(1, e[k]))))
        if len(la):
            p, c, q = relative(lb, la); e = np.c_[(p - lp) / sl[:, None], ang(y[la] - y[lb] - lt) / sy]; w = 1 / (1 + (e**2).sum(1) / c_now**2); g = np.sqrt(w) / many; moved(lb, la, p, c, q, lp, g / sl); add([3 * la + 2, 3 * lb + 2], [one(len(la)), -one(len(la))], ang(y[la] - y[lb] - lt), g / sy)
        J = sp.csc_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), shape=(r, 4 * n)); x = splu((J.T @ J + sp.eye(4 * n) * 1e-9).tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True)).solve(-J.T @ np.concatenate(E)); z = z + np.c_[x[0:W:3], x[1:W:3]]; y = y + x[2:W:3]; s = s + x[W:]
        if c_now == c_end and abs(x[:W]).max() < 1e-4: break
    return {t: (z[at[t] : at[t] + len(d.pick)], np.degrees(y[at[t] : at[t] + len(d.pick)]) % 360, s[at[t] : at[t] + len(d.pick)]) for t, d in Ds.items()}


def quick(d, fps=10):
    """Photos at which the car does over 10 mph."""
    v = np.linalg.norm(np.diff(d.pxy, axis=0), axis=1) / np.maximum(np.diff(d.pick) / fps, 1e-3); return np.convolve(np.pad(np.r_[v, v[-1:]], 2, mode="edge"), np.ones(5) / 5, "valid") > 4.5


def roads_pull():
    from offroad import Roads
    from scipy.spatial import cKDTree
    R = Roads(); m = np.maximum(np.ceil(np.linalg.norm(R.D, axis=1)).astype(int), 1); i = np.repeat(np.arange(len(m)), m + 1); f = np.concatenate([np.linspace(0, 1, k + 1) for k in m])[:, None]; pts = R.A[i] + f * R.D[i]; tree = cKDTree(pts)

    squares = xy_of([[float(v) for v in f.stem.split("_")[1:]] for f in (ROOT / "cache").glob("osm_*.json")]); squares = squares[np.abs(squares).max(1) < 2e4]

    def road(z): d, k = tree.query(z); return np.where(covered(z, squares), d, 0), (z - pts[k]) / np.maximum(d, 1e-6)[:, None]
    return road


def covered(z, squares, half=500, edge=60):
    """Whether the downloaded street map reaches at least `edge` metres past each place: near its edge the nearest known road means nothing."""
    from scipy.spatial import cKDTree
    return cKDTree(squares).query(z, p=np.inf)[0] < half - edge


def gaps(P, links):
    """Per link: how far A sits from where the photos put it, right and forward of B, metres."""
    o = []
    for r in links: (za, _, _), (zb, yb, _) = P[int(r[0])], P[int(r[2])]; d = za[int(r[1])] - zb[int(r[3])]; c, q = np.cos(np.radians(yb[int(r[3])])), np.sin(np.radians(yb[int(r[3])])); o.append((c * d[0] - q * d[1] - r[4], q * d[0] + c * d[1] - r[5]))
    return np.array(o).reshape(-1, 2)


def load():
    Ds, links = {}, []
    for f in sorted(M.glob("trip*/info.json")):
        if json.loads(f.read_text())["ok"]: t = int(f.parent.name[4:]); Ds[t] = Drive(t)
    for f in sorted(F.glob("links_*.npz")):
        a, b = map(int, f.stem.split("_")[1:]); q = np.load(f)
        if a in Ds and b in Ds and str(q["key"]) == f"{Ds[a].info['file']} {Ds[b].info['file']}":
            r = q["r"]; r = r[(r[:, 5] >= ENOUGH) & (np.hypot(r[:, 2], r[:, 3]) < 30) & (abs(r[:, 6]) < 2) & (abs(wrap(r[:, 4])) < 45)]; assert np.isin(r[:, 0], Ds[a].pick).all() and np.isin(r[:, 1], Ds[b].pick).all(), f"{f.name} belongs to other photos"; links += [(a, np.searchsorted(Ds[a].pick, u[0]), b, np.searchsorted(Ds[b].pick, u[1]), u[2], u[3], u[4], u[5]) for u in r]
    for t, d in Ds.items():
        f = F / f"evidence_{t:02d}.npz"
        if f.exists() and str((q := np.load(f))["key"]) == f"{d.info['file']} {len(d.pick)}": d.evidence, d.grid, d.turns = q["E"].astype(np.float32), q["grid"], q["turns"]
    return Ds, np.array(links, float).reshape(-1, 8)


def say(name, g): h = np.hypot(*g.T); print(f"   {name}: {len(g)} links, gap median {np.median(h):.2f} m, 90% {np.percentile(h,90):.1f}, over 5 m {100*np.mean(h>5):.0f}% | along the road {np.median(abs(g[:,1])):.2f}, across {np.median(abs(g[:,0])):.2f}", flush=True)


if __name__ == "__main__":
    Ds, L = load(); W = json.loads((D / "places.json").read_text()); before = {t: (d.pxy, d.pyaw, None) for t, d in Ds.items()}; road = roads_pull(); print(f"{len(Ds)} drives, {len(L)} links")
    if "test" in sys.argv:
        for turn in range(4):
            hide = np.array([int((Ds[int(r[0])].pxy[: int(r[1]) + 1][1:] - Ds[int(r[0])].pxy[: int(r[1]) + 1][:-1]).__pow__(2).sum(1).__pow__(0.5).sum() // 200) % 4 == turn for r in L]); P = graph(Ds, L[~hide], road=road, evidence=True); print(f"hidden quarter {turn+1}"); say("before", gaps(before, L[hide])); say("fused ", gaps(P, L[hide]))
    P = graph(Ds, L, road=road, evidence=True); print("all links used"); say("before", gaps(before, L)); say("fused ", gaps(P, L)); F.mkdir(exist_ok=True)
    for t, d in Ds.items():
        z, y, s = P[t]; np.savez(F / f"trip{t:02d}.npz", ll=ll_of(z), frame=d.pick, yaw=y, stretch=s, source=d.info["file"]); m = np.linalg.norm(z - d.pxy, axis=1); print(f"trip {t}: moved median {np.median(m):.1f} m, most {m.max():.0f} m; distances stretched {100*s.min():+.1f} to {100*s.max():+.1f}%")

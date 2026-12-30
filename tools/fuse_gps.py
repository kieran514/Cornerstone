"""One route from everything: LoopMap's movement, the street-map filter (navpf3), ordinary GPS, and VPS links to streets seen before.
A sparse robust least-squares over position, heading and scale of each photo kept. LoopMap's movement is smooth and never jumps, so a
GPS point, a filter position or a VPS answer that disagrees with it and with the others loses its weight (Geman-McClure, slowly tightened).
Is the filter lost? It shares LoopMap's movement, so it can be wrong for a kilometre and still look smooth. off_track() compares it with GPS
over a minute or more: GPS errors come and go, a lost filter stays off to one side.
fuse_gps.py test [TAG]     ten KITTI drives, GPS errors SIMULATED: 'normal', and 'canyon' = 60% of the route with jumps, reflections and gaps. TAG: which saved filter runs
fuse_gps.py live [TAG]     the same without looking ahead: each position uses only what came before it
fuse_gps.py merge          KITTI 00 and 05 cut into two drives, joined by real VPS answers"""
import os
from pathlib import Path
import sys; from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
S = ROOT / "experiments/selfteach"
wrap = lambda r: (r + np.pi) % (2 * np.pi) - np.pi
# set before any score: metres / radians. GPS and filter errors last for many photos, so each photo counts for less than its spread.
GPS, GPS_CUT, MAP, MAP_CUT, LINK, LINK_CUT = 4.0 * 3, 12.0, 1.5 * 3, 6.0, 0.15, 1.0
PHOTO_GPS = 3.0  # a position the photo itself carries: chosen on Mapillary drives, half the points used and the other half scored


def solve(delta, turn, join, start, gps=None, osm=None, links=None, rounds=30, x=None, cutat=None, fixed=False, dist=None, spread=GPS):
    """delta[i]: (right, forward) movement from photo i to i+1 in LoopMap units; turn[i] radians. start: x, y, yaw, log scale of photo 0.
    gps, osm: n x 2 with nan for none; osm may carry a third column, the filter's belief. dist: n-1 x 2, metres driven between photos by a speed reading and its spread, nan for none. fixed: photo 0 does not move. links: rows (i, j, right, forward, turn) seen from i, metres."""
    n = len(delta) + 1; L = np.linalg.norm(delta, axis=1)
    if x is None:
        x = np.zeros((n, 4)); x[0] = start; x[:, 3] = start[3]; x[1:, 2] = start[2] + np.cumsum(turn)
        c, s, q = np.cos(x[:-1, 2]), np.sin(x[:-1, 2]), np.exp(x[:-1, 3]); x[1:, 0] = start[0] + np.cumsum((c * delta[:, 0] + s * delta[:, 1]) * q); x[1:, 1] = start[1] + np.cumsum((-s * delta[:, 0] + c * delta[:, 1]) * q)
    i = np.arange(n - 1); soft = {}

    def loose(sig):
        if cutat is not None: sig = sig.copy(); sig[cutat] = 1e6
        return sig
    for r in range(rounds):
        R, J, W = [], [], []; at = lambda k, d: 4 * k + d

        def add(res, parts, sig, cut=None, name=None):
            w = np.broadcast_to(1.0 / np.asarray(sig), res.shape[:1]).astype(float) ** 2
            if cut is not None: mu = (cut * max(1.0, 6 * 0.75**r)) ** 2; g = (mu / ((res**2).sum(1) + mu)) ** 2; soft[name] = g; w = w * g
            row = sum(len(a) for a in R); m, d = res.shape; R.append(res.ravel()); W.append(np.repeat(np.sqrt(w), d))
            for col, val in parts: J.append((np.repeat(np.arange(m), d) * d + np.tile(np.arange(d), m) + row, np.repeat(col, d), val.ravel()))
        c, s, q = np.cos(x[:-1, 2]), np.sin(x[:-1, 2]), np.exp(x[:-1, 3]); M = np.c_[c * delta[:, 0] + s * delta[:, 1], -s * delta[:, 0] + c * delta[:, 1]] * q[:, None]; I, O = np.tile([1.0, 0], (n - 1, 1)), np.tile([0, 1.0], (n - 1, 1)); turned = np.c_[M[:, 1], -M[:, 0]]
        add(x[1:, :2] - x[:-1, :2] - M, [(at(i + 1, 0), I), (at(i + 1, 1), O), (at(i, 0), -I), (at(i, 1), -O), (at(i, 2), -turned), (at(i, 3), -M)], loose(0.03 + 0.01 * L * q))
        one = np.ones((n - 1, 1)); add(wrap(x[1:, 2] - x[:-1, 2] - turn)[:, None], [(at(i + 1, 2), one), (at(i, 2), -one)], loose(np.deg2rad(0.1) + 0.02 * np.abs(turn))); add((x[1:, 3] - x[:-1, 3])[:, None], [(at(i + 1, 3), one), (at(i, 3), -one)], loose(np.where(join, 0.05, 0.004)))
        if dist is not None:
            k = np.flatnonzero(np.isfinite(dist[:, 0]) & (L > 1e-6)); v = (L * q)[k]; add((v - dist[k, 0])[:, None], [(at(k, 3), v[:, None])], dist[k, 1], 3 * 2.0, "dist")
        for z, sig, cut, name in ((gps, spread, GPS_CUT, "gps"), (osm, MAP, MAP_CUT, "osm")):
            if z is None: continue
            k = np.flatnonzero(np.isfinite(z[:, 0])); m = len(k); sg = sig / np.sqrt(np.clip(z[k, 2], 0.05, 1)) if z.shape[1] > 2 else np.full(m, sig); add(x[k, :2] - z[k, :2], [(at(k, 0), np.tile([1.0, 0], (m, 1))), (at(k, 1), np.tile([0, 1.0], (m, 1)))], sg, cut, name)
        if links is not None and len(links):
            a, b = links[:, 0].astype(int), links[:, 1].astype(int); c, s = np.cos(x[a, 2]), np.sin(x[a, 2]); M = np.c_[c * links[:, 2] + s * links[:, 3], -s * links[:, 2] + c * links[:, 3]]; m = len(a); I, O = np.tile([1.0, 0], (m, 1)), np.tile([0, 1.0], (m, 1))
            res = x[b, :2] - x[a, :2] - M; add(res, [(at(b, 0), I), (at(b, 1), O), (at(a, 0), -I), (at(a, 1), -O), (at(a, 2), -np.c_[M[:, 1], -M[:, 0]])], LINK, LINK_CUT * 5, "links"); one = np.ones((m, 1)); add(wrap(x[b, 2] - x[a, 2] - links[:, 4])[:, None], [(at(b, 2), one), (at(a, 2), -one)], np.deg2rad(1.0), np.deg2rad(5), "linkturn")
        w = np.concatenate(W); N = len(w); A = sp.csr_matrix((np.concatenate([j[2] for j in J]) * w[np.concatenate([j[0] for j in J])], (np.concatenate([j[0] for j in J]), np.concatenate([j[1] for j in J]))), (N, 4 * n)); b = np.concatenate(R) * w
        H = (A.T @ A + sp.diags(np.r_[np.full(4, 1e9 if fixed else 0.0), np.zeros(4 * n - 4)] + np.tile([1e-6, 1e-6, 1e-6, 1e-2], n))).tocsc(); step = -splu(H).solve(A.T @ b).reshape(n, 4); step[:, 2] = np.clip(step[:, 2], -0.5, 0.5); step[:, 3] = np.clip(step[:, 3], -0.3, 0.3); x = x + step
        if r > 14 and np.abs(step[:, :2]).max() < 0.005: break
    return x, soft


def rough(delta, turn, gps):
    """Start: the whole movement laid on the GPS track by one robust similarity."""
    y = np.r_[0, np.cumsum(turn)]; c, s = np.cos(y[:-1]), np.sin(y[:-1]); p = np.r_[[[0, 0]], np.cumsum(np.c_[c * delta[:, 0] + s * delta[:, 1], -s * delta[:, 0] + c * delta[:, 1]], 0)]; k = np.flatnonzero(np.isfinite(gps[:, 0])); a, b = p[k] @ [1, 1j], gps[k] @ [1, 1j]; w = np.ones(len(k))
    for _ in range(20): u, v = (w * a).sum() / w.sum(), (w * b).sum() / w.sum(); m = (w * np.conj(a - u) * (b - v)).sum() / (w * abs(a - u) ** 2).sum(); w = 1 / np.maximum(abs(m * (a - u) + v - b), 1)
    o = v - m * u; return np.array([o.real, o.imag, -np.angle(m), np.log(abs(m))])


def off_track(osm, gps, t, before=40.0, after=40.0, least=10.0):
    """For each photo, whether the filter sits steadily away from GPS: the median shift between them over the window is more than 8 m plus
    twice its uncertainty (GPS errors counted as new only every 10 s). t in seconds."""
    k = np.flatnonzero(np.isfinite(gps[:, 0]) & np.isfinite(osm[:, 0])); D = gps[k, :2] - osm[k, :2]; out = np.zeros(len(t), bool)
    for i in range(len(t)):
        w = (t[k] >= t[i] - before) & (t[k] <= t[i] + after)
        if w.sum() < least: continue
        m = np.median(D[w], 0); q = t[k][w]; half = q > np.median(q); grow = (np.median(D[w][half], 0) - np.median(D[w][~half], 0)) / max(np.median(q[half]) - np.median(q[~half]), 1) if half.any() else 0 * m; sd = 1.48 * np.median(np.linalg.norm(D[w] - m - (q - np.median(q))[:, None] * grow, axis=1))  # a drift is not noise
        out[i] = np.hypot(*m) > 8 + 2 * sd / np.sqrt(max(1, np.ptp(t[k][w]) / 10))
    return out


def live(delta, turn, join, t, gps, osm, W=120, every=1, dist=None):
    """Position at each photo from the last W photos only; the filter's own output must be the causal one."""
    lost = off_track(osm, gps, t, before=60, after=0); n = len(t); out = np.full((n, 2), np.nan); x = None
    first = min(max(10, int(np.searchsorted(t, t[0] + 20))), n - 1)
    for e in range(first, n, every):
        a = max(0, e + 1 - W); q = slice(a, e + 1); m = slice(a, e); g = gps[q]; o = osm[q].copy(); bad = lost[q] | ((t[q] > t[e] - 60) if lost[e] else False); o[bad] = np.nan
        if np.isfinite(g[:, 0]).sum() > 5: z, _ = solve(delta[m], turn[m], join[m], rough(delta[m], turn[m], g), gps=g, rounds=16, dist=None if dist is None else dist[m])
        elif x is None: continue
        else: z = np.concatenate([x, x[-1:]])[-(e + 1 - a):]
        z, _ = solve(delta[m], turn[m], join[m], None, gps=g, osm=o, rounds=16, x=z, dist=None if dist is None else dist[m]); x = z; out[e] = z[-1, :2]
    return out, lost


def fuse(delta, turn, join, gps, osm=None, links=None, t=None, dist=None, spread=GPS):
    if osm is not None and t is not None: osm = osm.copy(); osm[off_track(osm, gps, t)] = np.nan
    x, soft = solve(delta, turn, join, rough(delta, turn, gps), gps=gps, dist=dist, spread=spread)
    return (x, soft) if osm is None and links is None else solve(delta, turn, join, None, gps=gps, osm=osm, links=links, x=x, dist=dist, spread=spread)


def fake_gps(xy, t, kind, seed):
    """SIMULATED phone GPS, once a second. normal: 3 m per axis that wanders over a minute, + 1 m of jitter (typically 4 m off).
    canyon: 60% of the route also gets a reflection error, typically 15 m and up to 60 m, redrawn every 5 to 20 s, and 25% of its points missing."""
    g = np.random.default_rng(seed); n = len(t); out = np.full((n, 2), np.nan); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]; k = np.unique(np.searchsorted(t, np.arange(t[0], t[-1], 1.0))); b = g.normal(0, 3, 2); a = np.exp(-1 / 60); bad, until, m = np.zeros(len(k), bool), -1, np.zeros(2); d = 0
    while d < s[-1]: L = g.uniform(100, 400); bad |= (g.random() < 0.6) & (s[k] >= d) & (s[k] < d + L); d += L
    for q, i in enumerate(k):
        b = a * b + g.normal(0, 3 * np.sqrt(1 - a * a), 2); e = b + g.normal(0, 1, 2)
        if kind == "canyon" and bad[q]:
            if t[i] > until: th = g.uniform(0, 2 * np.pi); m = min(g.exponential(20), 60) * np.array([np.cos(th), np.sin(th)]); until = t[i] + g.uniform(5, 20)
            e = e + m
            if g.random() < 0.25: continue
        out[i] = xy[i] + e
    return out


def drive(d, seed, tag="bothsm", every=None):
    from navigate import planar
    z = np.load(S / f"navpf_{d}_loopmap_{tag}_{seed}.npz"); P = np.load(S / f"loopmap_{d}.npz"); fr = z["frame"]; fr = np.unique(np.r_[fr, every]) if every is not None else fr
    M = [planar(P["poses"], a, b) for a, b in zip(fr[:-1], fr[1:])]; delta = np.array([m[0] for m in M]).reshape(-1, 2); turn = np.deg2rad([wrap_deg(float(m[1])) for m in M]); c = P["chunk"][(np.searchsorted(P["keyframes"], fr, "right") - 1).clip(0)]
    osm = np.full((len(fr), 3), np.nan); osm[np.searchsorted(fr, z["frame"])] = np.c_[z["x"], z["y"], z["share"]]; return fr, delta, turn, c[1:] != c[:-1], osm, z["gt"]


def with_track(P, chunk, z, when, points, search=30.0, fps=10.0, spread=GPS):
    """A real drive: P camera poses at `fps`, chunk per photo, z the smoothed filter (frame, x, y, share), GPS `points` (metres) at `when` seconds after photo 0.
    The phone's and the logger's clocks differ: the shift whose GPS track fits the camera's movement and the street-map route best is used. -> z with x, y replaced, a report"""
    from navigate import planar
    fr = z["frame"]; M = [planar(P, a, b) for a, b in zip(fr[:-1], fr[1:])]; delta = np.array([m[0] for m in M]).reshape(-1, 2); turn = np.deg2rad([wrap_deg(float(m[1])) for m in M]); join = np.diff(chunk[fr]) != 0; t = fr / fps

    def at(late):  # GPS at the photos kept, no further than 1.5 s from a real point
        k = np.searchsorted(when, t - late).clip(1, len(when) - 1); near = np.minimum(abs(when[k] - t + late), abs(when[k - 1] - t + late)) < 1.5; G = np.c_[np.interp(t - late, when, points[:, 0]), np.interp(t - late, when, points[:, 1])]; G[~near] = np.nan; return G

    def misfit(late):
        G = at(late); k = np.flatnonzero(np.isfinite(G[:, 0]))
        if len(k) < max(10, 0.3 * len(fr)): return 1e9
        s = rough(delta, turn, G); y = s[2] + np.r_[0, np.cumsum(turn)]; c, q = np.cos(y[:-1]), np.sin(y[:-1]); p = s[:2] + np.r_[[[0, 0]], np.cumsum(np.c_[c * delta[:, 0] + q * delta[:, 1], -q * delta[:, 0] + c * delta[:, 1]], 0) * np.exp(s[3])]; return np.median(np.linalg.norm(p[k] - G[k], axis=1)) + min(np.median(np.hypot(z["x"][k] - G[k, 0], z["y"][k] - G[k, 1])), 15)  # a straight road has no shape to compare: there the street-map route decides, unless it is far off
    tries = np.arange(-search, search + 0.1, 0.5); cost = np.array([misfit(q) for q in tries])
    if cost.min() > 1e8: return z, "the GPS track does not cover the video: not used"
    late = tries[cost.argmin()]; G = at(late); osm = np.c_[z["x"], z["y"], z["share"]]; lost = off_track(osm, G, t); x, soft = fuse(delta, turn, join, G, osm, t=t, spread=spread); out = dict(z); moved = np.hypot(x[:, 0] - z["x"], x[:, 1] - z["y"]); out["x"], out["y"] = x[:, 0], x[:, 1]; out["share"] = np.where(lost, 0.3, z["share"])
    return out, f"GPS clock shifted by {late:+.1f} s; street-map filter off track for {100 * lost.mean():.0f}% of the photos; route moved {np.median(moved):.1f} m, at most {moved.max():.0f} m"


wrap_deg = lambda r: (r + 180) % 360 - 180
NAMES = dict(zip(("0027", "s01", "s02", "s04", "0018", "0020", "s07", "s08", "0033", "s10"), ("00", "01", "02", "04", "05", "06", "07", "08", "09", "10")))


def one(job):
    d, seed, tag, now = job; fr, delta, turn, join, osm, gt = drive(d, seed, tag); xy = gt[fr, :2]; err = {"map filter": np.linalg.norm(osm[:, :2] - xy, axis=1)}
    for kind in ("normal", "canyon"):
        g = fake_gps(gt[:, :2], np.arange(len(gt)) / 10, kind, seed); G = np.full((len(fr), 2), np.nan)
        for i in np.flatnonzero(np.isfinite(g[:, 0])): k = np.abs(fr - i).argmin(); G[k] = g[i] + (xy[k] - gt[i, :2])  # moved to the nearest photo kept
        ok = np.isfinite(G[:, 0]); err[f"{kind}: GPS"] = np.linalg.norm(G - xy, axis=1)[ok]; t = fr / 10; bad = err["map filter"] > 15; fine = err["map filter"] < 5
        if now:
            q, lost = live(delta, turn, join, t, G, osm, every=6); k = np.isfinite(q[:, 0]); err[f"{kind}: fused, live"] = np.linalg.norm(q - xy, axis=1)[k]
        else:
            lost = off_track(osm, G, t); err[f"{kind}: GPS + movement"] = np.linalg.norm(fuse(delta, turn, join, G)[0][:, :2] - xy, axis=1); err[f"{kind}: all three, no alarm"] = np.linalg.norm(fuse(delta, turn, join, G, osm)[0][:, :2] - xy, axis=1); err[f"{kind}: all three + alarm"] = np.linalg.norm(fuse(delta, turn, join, G, osm, t=t)[0][:, :2] - xy, axis=1)
        err[f"_{kind}"] = np.array([(lost & bad).sum(), bad.sum(), (lost & fine).sum(), fine.sum()])
    return d, seed, err


if __name__ == "__main__" and sys.argv[1] in ("test", "live"):
    from multiprocessing import Pool; import time
    t = time.time(); tag = sys.argv[2] if len(sys.argv) > 2 else ('both' if sys.argv[1] == 'live' else 'bothsm'); jobs = [(d, s, tag, sys.argv[1] == 'live') for d in NAMES for s in range(3)]
    with Pool(8) as p: R = p.map(one, jobs, chunksize=1)
    keys = [k for k in R[0][2] if k[0] != '_']; print(sys.argv[1], tag, "| typical (median) / worst 5% error in metres, mean of 3 seeds. GPS errors are simulated"); print("KITTI".ljust(34), *[NAMES[d].rjust(9) for d in NAMES], "     mean", "within 3 m", "beyond 10 m")
    for k in keys: E = {d: [r[2][k] for r in R if r[0] == d] for d in NAMES}; A = [[np.mean([np.median(e) for e in E[d]]), np.mean([np.percentile(e, 95) for e in E[d]])] for d in NAMES]; print(k.ljust(34), *["%4.1f/%4.1f" % tuple(a) for a in A], "%4.1f/%4.1f" % tuple(np.mean(A, 0)), "%8.0f%% %8.0f%%" % tuple(100 * np.mean([[np.mean(e < 3), np.mean(e > 10)] for d in NAMES for e in E[d]], 0)))
    for kind in ("normal", "canyon"): a = sum(r[2][f"_{kind}"] for r in R); print(f"alarm, {kind} GPS: raised on {100*a[0]/max(a[1],1):.0f}% of {a[1]} photos where the filter was over 15 m off, and on {100*a[2]/a[3]:.1f}% of {a[3]} where it was within 5 m")
    print("%.0f s" % (time.time() - t))


def merge_one(job):
    """Two drives of the same streets: first and second pass, each with its own GPS errors and filter; then one solve with VPS links between them."""
    import json; from scipy.interpolate import interp1d
    from navigate import planar
    d, cut, seed, kind = job; V = (Path(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2]))) / "vps_ace/revisit"); head = lambda T: np.arctan2(T[..., 0, 2], T[..., 1, 2]); L = []
    for b in json.load(open(V / "blocks.json")):
        if b["drive"] != d or b["query"][0] < cut or b["map"][1] >= cut: continue
        t, m = np.load(V / b["name"] / "truth.npz"), np.load(V / b["name"] / "map.npz")["c2w"]; z = np.load(S / f"corner/kitti_{b['name']}.npz"); names = np.array([int(str(n)[:-4]) for n in t["map_names"]])
        for c, f, A, n in zip(z["cond"], z["photo"], z["one"], z["n1"]):
            if c != "easy" or not np.isfinite(A).all() or n < 20: continue
            j = np.linalg.norm(m[:, :2, 3] - A[:2, 3], axis=1).argmin(); D, y = A[:2, 3] - m[j, :2, 3], head(m[j]); L.append((names[j], int(Path(str(f)).stem), D[0] * np.cos(y) - D[1] * np.sin(y), D[0] * np.sin(y) + D[1] * np.cos(y), wrap(head(A) - y)))
    L = np.array(sorted(L, key=lambda q: q[1])); use = np.zeros(len(L), bool); use[::3] = True  # two of three links are kept back to measure the seam
    fr, delta, turn, join, osm, gt = drive(d, seed, "bothsm", np.r_[cut - 1, cut, L[:, 0], L[:, 1]].astype(int)); at = lambda f: np.searchsorted(fr, f); xy = gt[fr, :2]; t = fr / 10; c = at(cut); parts = (slice(0, c), slice(c, len(fr))); G = np.full((len(fr), 2), np.nan)
    for h, q in enumerate(parts):
        a, b = fr[q][0], fr[q][-1] + 1; g = fake_gps(gt[a:b, :2], np.arange(a, b) / 10, kind, 100 * seed + h)
        for i in np.flatnonzero(np.isfinite(g[:, 0])): k = q.start + np.abs(fr[q] - (a + i)).argmin(); G[k] = g[i] + xy[k] - gt[a + i, :2]
    links = np.c_[at(L[:, 0]), at(L[:, 1]), L[:, 2:]]; I = [(q, slice(q.start, q.stop - 1)) for q in parts]; res = {}

    def seam(x, k): a, b = links[k, 0].astype(int), links[k, 1].astype(int); co, si = np.cos(x[a, 2]), np.sin(x[a, 2]); return np.linalg.norm(x[b, :2] - x[a, :2] - np.c_[co * links[k, 2] + si * links[k, 3], -si * links[k, 2] + co * links[k, 3]], axis=1)
    for name, o in (("GPS + movement", None), ("+ street map", osm)):
        X = np.concatenate([fuse(delta[m], turn[m], join[m], G[q], None if o is None else o[q], t=t[q])[0] for q, m in I]); dl, tn, jn = delta.copy(), turn.copy(), join.copy(); e = np.linalg.norm(X[:, :2] - xy, axis=1); res[name + ", apart"] = (np.median(seam(X, ~use)), np.percentile(seam(X, ~use), 95), np.median(e), np.percentile(e, 95))
        oo = None if o is None else o.copy()
        if oo is not None:
            for q, _ in I: w = off_track(o[q], G[q], t[q]); oo[np.arange(q.start, q.stop)[w]] = np.nan
        x, _ = solve(dl, tn, jn, None, gps=G, osm=oo, links=links[use], x=X, cutat=c - 1); e = np.linalg.norm(x[:, :2] - xy, axis=1); res[name + ", merged with VPS"] = (np.median(seam(x, ~use)), np.percentile(seam(x, ~use), 95), np.median(e), np.percentile(e, 95))
    return d, kind, len(L), res


if __name__ == "__main__" and sys.argv[1] == "merge":
    from multiprocessing import Pool
    jobs = [(d, c, s, k) for d, c in (("0027", 2900), ("0018", 1250)) for s in range(3) for k in ("normal", "canyon")]
    with Pool(8) as p: R = p.map(merge_one, jobs, chunksize=1)
    print("seam: how far the two drives disagree at VPS answers kept out of the solve. place: against the truth. typical / worst 5%, metres, mean of 3 seeds")
    for d in ("0027", "0018"):
        for k in ("normal", "canyon"):
            Q = [r for r in R if r[0] == d and r[1] == k]
            for n in Q[0][3]: print(f"KITTI {NAMES[d]} {k:7s} {n:34s} ({Q[0][2]} answers) seam %5.2f /%5.2f   place %4.1f /%4.1f" % tuple(np.mean([r[3][n] for r in Q], 0)))

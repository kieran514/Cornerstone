"""Why the Birmingham walk missed a turn: the filter again with other seeds, looser scale, or LoopMap's distances corrected
by the camera's height above the ground, which stays about the same on a walk or drive. walk_test.py RUN... (name:sigma:seed:height); height 0 LoopMap only, 1 height only, 2 the map chooses (navpf3)
Scored at two junctions read from the video: Hawthorn/Hillcrest Road at 847 s, Beardmore/Greenhill Road at 1132 s."""
import sys, json, time, glob
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import numpy as np, torch
import run_video as rv, scenelib, navpf3 as nf
from maploc.utils.geo import Projection
W = ROOT / "out/birmingham/work"
lm = np.load(W / "motion.npz"); P0, keys = lm["poses"], lm["keyframes"]
files = sorted((W / "photos").glob("*.jpg")); L, up = scenelib.level(P0, keys)
parts = [np.load(f) for f in sorted((W / "chunks").glob("chunk_*.npz"))]
focal = float(np.median(np.concatenate([p["K"][:, 0, 0] for p in parts])) / parts[0]["size"][1])


def camera_height():
    """Height above the ground just ahead, in LoopMap's units, per photo; smoothed over ~20 s with medians."""
    h = []
    for k, c, s in zip(keys, lm["chunk"], lm["scale"]):
        p = parts[c]; j = np.searchsorted(p["frames"], k); d = p["depth"][j].astype(float) * s; K = p["K"][j]
        v, u = np.mgrid[: d.shape[0], : d.shape[1]] * 4 + 2
        X = np.stack([(u - K[0, 2]) / K[0, 0] * d, (v - K[1, 2]) / K[1, 1] * d, d], -1) @ (L[k, :3, :3].T @ P0[k, :3, :3]).T
        h.append(np.median(X[..., 1][(v > 0.78 * v.max()) & (abs(u - K[0, 2]) < 0.44 * K[0, 2])]))
    h = np.array(h); med = np.array([np.median(h[max(0, i - 25): i + 26]) for i in range(len(h))])
    return np.interp(np.arange(len(P0)), keys, med)


def corrected():
    h = camera_height(); P = P0.copy()
    P[1:, :3, 3] = P0[0, :3, 3] + np.cumsum(np.diff(P0[:, :3, 3], axis=0) * (np.median(h[:600]) / h[:-1])[:, None], 0)
    return P


projection = Projection(*map(float, open("out/birmingham_start.txt").read().split())); at = lambda x, y: np.array([x, y], float)
nf.SPEED, nf.PRIOR = rv.SPEEDS["walk"], 20
nav = nf.Tracker(rv.Photos(files, focal, L, P0, rv.LazyMap(projection, ROOT / "cache")), L)
for run in sys.argv[1:]:
    name, sigma, seed, use = run.split(":"); P = corrected() if use == "1" else P0
    nav.P = L.copy(); nav.P[:, :3, 3] = P[:, :3, 3]
    nav.step = np.linalg.norm(np.diff(P[:, :3, 3], axis=0), axis=1); nav.arc = np.r_[0, np.cumsum(nav.step)]
    nav.height = scenelib.height_scale(P0, L, keys, lm['chunk'], lm['scale'], parts) if use == '2' else None; nav.sigma = nav.join = float(sigma); nav.chunks = None
    moving = np.flatnonzero(nav.step > 0.1 * np.percentile(nav.step, 90))[:61]; nav.start_frame = lambda: (int(moving[0]), moving)
    t = time.time(); z = nav.track(np.zeros(2), None, False, seed=int(seed), **json.loads(nf.CONFIG.read_text())); q = nav.smoothed
    np.savez(W / f"test_{name}_{seed}.npz", P=nav.P, **{f"c_{k}": v for k, v in z.items()}, **{f"s_{k}": v for k, v in q.items()})
    J = [(847, at(-15, 357)), (1132, at(-80, -10))]; e = []
    for r in (z, q):
        e += [np.hypot(np.interp(s * 10, r["frame"], r["x"]) - j[0], np.interp(s * 10, r["frame"], r["y"]) - j[1]) for s, j in J]
    print(f"{name:14} sigma {sigma} seed {seed}: from the junctions, live {e[0]:.0f} and {e[1]:.0f} m, smoothed {e[2]:.0f} and {e[3]:.0f} m | unsure {100*np.mean(z['share']<.5):.0f}% | scale 5 min {np.interp(3000,q['frame'],q['scale']):.1f}, 12 min {np.interp(7200,q['frame'],q['scale']):.1f}, 18 min {np.interp(10800,q['frame'],q['scale']):.1f} m/unit | {time.time()-t:.0f} s", flush=True)

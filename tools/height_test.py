"""The height correction (scenelib.height_scale, found on the Birmingham walk) on data it was not made on. Filter settings unchanged.
height_test.py ruler ITEM...   no filter: how steady is LoopMap's scale against the truth, before and after
height_test.py run ITEM...     the filter, 3 seeds, start +-2 m, heading unknown, as in the frozen runs
height_test.py both ITEM...    the filter carries both rulers and the map chooses (navpf3); seeds in SEEDS
height_test.py choose ITEM...  as both, with the start that follows every direction first (navpf4)
height_test.py same ITEM       check: navpf3 without a height equals navpf2, first 60 photos
ITEM: loopmap:DRIVE or live:DRIVE (KITTI), or walk:SEQ (LaMAria), boreas:SEQ"""
import json, os, sys, time
from pathlib import Path
import run_video as rv
sys.path[:0] = [str(rv.ROOT / "tools"), str(rv.ROOT)]
import numpy as np
import scenelib
BASE = Path(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2]))); KITTI = BASE / "loopmap/out"


def stretch(P, L, lm, parts, half):
    f = scenelib.height_scale(P, L, lm["keyframes"], lm["chunk"], lm["scale"], parts, half)
    Q = P.copy(); Q[1:, :3, 3] = P[0, :3, 3] + np.cumsum(np.diff(P[:, :3, 3], axis=0) * f[:-1, None], 0)
    return Q, f


def item(name):
    kind, d = name.split(":")
    if kind in ("loopmap", "live"):
        from navpf import load, ALL, LONG
        lm = np.load(rv.ROOT / f"experiments/selfteach/loopmap_{d}{'live' if kind == 'live' else ''}.npz")
        load_parts = lambda q: [dict(np.load(f)) for f in sorted((KITTI / q).glob("chunk_*.npz"))]
        parts = load_parts(d + ("live" if kind == "live" else ""))
        if kind == "live":  # its windows were saved without the lens; use the full mode's
            K = np.median(np.concatenate([p["K"] for p in load_parts(d)]), 0)
            for p in parts: p["K"] = np.repeat(K[None], len(p["frames"]), 0)
        _, _, xy, yaw, _, _ = load({**ALL, **LONG}[d]); truth = np.c_[xy, yaw]; P = lm["poses"]
    else:
        root = BASE / ("lamaria" if kind == "walk" else "boreas"); work = root / "runs" / d
        m = work / "motion.npz"
        lm = np.load(m if m.exists() else root / "diagnosis" / d / "motion_partial.npz")  # R-12 was stopped early
        parts = [np.load(f) for f in sorted((work / "chunks").glob("chunk_*.npz"))]
        gt = np.load(root / "gt" / f"{d}.npz"); P = lm["poses"]
        from maploc.utils.geo import Projection
        truth = np.c_[Projection(*gt["ll"][0]).project(gt["ll"]), gt["yaw"]][: len(P)]
    assert len(P) == len(truth)
    L, _ = scenelib.level(P, lm["keyframes"])
    half = round(25 * 4 / np.median(np.diff(lm["keyframes"])))  # the same ~20 s
    Q, f = stretch(P, L, lm, parts, half)
    return kind, d, lm, P, L, Q, f, truth


def ruler(name):
    kind, d, lm, P, L, Q, f, truth = item(name)
    arc = lambda X: np.r_[0, np.cumsum(np.linalg.norm(np.diff(X[::5], axis=0), axis=1))]
    t = arc(truth[:, :2]); i = np.unique(np.searchsorted(t, np.arange(0, t[-1], 50))); out = []
    for X in (P, Q):
        a = arc(X[:, :3, 3]); r = np.diff(t[i]) / np.diff(a[i]); r /= np.median(r); out.append((np.std(np.log(r)), r.max() / r.min()))
    print(f"{name:32} {t[-1]:5.0f} m | metres per unit over 50 m stretches, spread: LoopMap {100*out[0][0]:4.1f}%, with height {100*out[1][0]:4.1f}% | largest/smallest {out[0][1]:.2f} -> {out[1][1]:.2f} | correction {f.min():.2f}-{f.max():.2f}", flush=True)


def run(name, both=False, same=False, choose=False):
    import navpf2 as nf2, navpf3 as nf3
    nf = nf3 if both or same else nf2
    tag0 = 'choose' if choose else 'both' if both else 'height'
    from navigate import evaluate, show
    from maploc.utils.geo import Projection
    kind, d, lm, P, L, Q, f, truth = item(name); cfg = json.loads((nf.LOG / "navpf2_config.json").read_text()); T = json.loads(nf.CONFIG.read_text())
    nf.PRIOR = 2
    import torch; torch.cuda.set_per_process_memory_fraction(float(os.environ.get('SHARE', 0.38)))  # two at a time; frees the cache instead of growing
    chunks = lm["chunk"][(np.searchsorted(lm["keyframes"], np.arange(len(P)), "right") - 1).clip(0)]
    if kind in ("loopmap", "live"):
        D = nf.Drive(d); D.poses[kind] = P if both or same else Q; nav = D.nav
        file = lambda tag, s: nf.OUT / f"navpf_{d}_{kind}_{tag0}{'sm' if tag == 'smoothed' else ''}_{s}.npz"
        go = lambda s: D.run(kind, "noisy", s, **T)[0]
    else:
        root = BASE / ("lamaria" if kind == "walk" else "boreas"); gt = np.load(root / "gt" / f"{d}.npz"); nf.SPEED = (0.5, 40)
        files = sorted((root / "photos" / d).glob("*.jpg"))[: len(P)]; M = L.copy(); M[:, :3, 3] = (P if both or same else Q)[:, :3, 3]
        nav = nf.Tracker(rv.Photos(files, float(gt["focal"]) if "focal" in gt else 0.5, L, P, rv.LazyMap(Projection(*gt["ll"][0]), rv.ROOT / "cache")), M)
        moving = np.flatnonzero(nav.step > 0.1 * np.percentile(nav.step, 90))[:61]; nav.start_frame = lambda: (int(moving[0]), moving)
        out = root / "runs" / d / tag0; out.mkdir(exist_ok=True); file = lambda tag, s: out / f"{tag}_{s}.npz"
        go = lambda s: nav.track(truth[moving[0], :2] + np.random.RandomState(s).uniform(-1, 1, 2) * 2, None, False, seed=s, **T)
    nav.sigma, nav.join, nav.chunks = cfg["sigma"], cfg["join"], chunks
    if both:
        nav.height = f
    if choose:
        from navpf4 import choosing
        nav.__class__ = choosing(type(nav))
    if same:
        moving = np.flatnonzero(nav.step > 0.1 * np.percentile(nav.step, 90))[:61] if kind in ("loopmap", "live") else moving
        nav.start_frame = lambda: (int(moving[0]), moving)
        a = [nf3.Tracker.track(nav, truth[moving[0], :2], None, False, seed=0, limit=60, **T), nav.smoothed]
        old = nf2.Tracker(nav.data, nav.P); old.sigma, old.join, old.chunks, old.keep, old.start_frame = nav.sigma, nav.join, chunks, nav.keep, nav.start_frame
        nf2.SPEED, nf2.PRIOR = nf3.SPEED, nf3.PRIOR
        b = [old.track(truth[moving[0], :2], None, False, seed=0, limit=60, **T), old.smoothed]
        print(f"SAME {name}:", {k: float(abs(x[k] - y[k]).max()) for x, y in zip(a, b) for k in ("x", "yaw", "scale")}, flush=True)
        return
    for s in map(int, os.environ.get('SEEDS', '0,1,2').split(',')):
        if file("smoothed", s).exists(): continue
        t = time.time(); z = go(s)
        for tag, q in (("causal", z), ("smoothed", nav.smoothed)):
            print(f"{tag0.upper()} {name} seed {s} {tag}: {show(evaluate(q, nav.P, truth))} | height ruler trusted {100 * np.mean(q['ruler']) if 'ruler' in q else 100:.0f}% | {time.time() - t:.0f} s", flush=True)
            np.savez(file(tag, s), poses=nav.P, gt=truth, **q)


if __name__ == "__main__":
    for n in sys.argv[2:]:
        dict(ruler=ruler, run=run, both=lambda n: run(n, both=True), choose=lambda n: run(n, both=True, choose=True), same=lambda n: run(n, same=True))[sys.argv[1]](n)

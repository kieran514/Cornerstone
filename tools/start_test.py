"""Birmingham walk with the map-choosing filter: a start that is wrong by OFF m with a search radius of RADIUS, and what choosing costs.
start_test.py cost | OFF:RADIUS:DIRECTION(deg)... Compared with the route from the good start (out/birmingham_auto)."""
import csv, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import numpy as np, torch
import run_video as rv, scenelib, navpf3 as nf
from maploc.utils.geo import Projection
S = ROOT / "out/birmingham_auto"; W = S / "work"; lm = np.load(W / "motion.npz"); P, keys = lm["poses"], lm["keyframes"]
files = sorted((W / "photos").glob("*.jpg")); L, _ = scenelib.level(P, keys); parts = [np.load(f) for f in sorted((W / "chunks").glob("chunk_*.npz"))]
focal = float(np.median(np.concatenate([p["K"][:, 0, 0] for p in parts])) / parts[0]["size"][1]); proj = Projection(*map(float, open("out/birmingham_start.txt").read().split())); nf.SPEED = rv.SPEEDS["walk"]
nav = nf.Tracker(rv.Photos(files, focal, L, P, rv.LazyMap(proj, ROOT / "cache")), L); cfg = json.loads((nf.LOG / "navpf2_config.json").read_text()); nav.sigma, nav.join = cfg["sigma"], cfg["join"]
nav.chunks = lm["chunk"][(np.searchsorted(keys, np.arange(len(P)), "right") - 1).clip(0)]; t = time.time(); H = scenelib.height_scale(P, L, keys, lm["chunk"], lm["scale"], parts); th = time.time() - t
moving = np.flatnonzero(nav.step > .1 * np.percentile(nav.step, 90))[:61]; nav.start_frame = lambda: (int(moving[0]), moving); C = json.loads(nf.CONFIG.read_text())
def run(at, r, limit=None):
    nf.PRIOR = r; torch.cuda.reset_peak_memory_stats(); t = time.time(); z = nav.track(np.array(at, float), None, False, seed=0, limit=limit, **C); return z, nav.smoothed, time.time() - t, torch.cuda.max_memory_allocated() / 2**30
if sys.argv[1] == "cost":
    nav.height = None; run((0, 0), 20, 150)  # warm up: photos encoded once
    for k in range(2):
        for n, h in (("LoopMap only", None), ("map chooses", H)):
            nav.height = h; _, _, s, g = run((0, 0), 20, 150); print(f"{n}: 150 photos in {s:.1f} s, peak {g:.2f} GiB" + (f", plus {th:.1f} s once for the whole walk's heights" if h is not None else ""), flush=True)
else:
    rows = list(csv.DictReader((S / "track.csv").open())); ref = proj.project(np.array([[float(r["lat"]), float(r["lon"])] for r in rows])); f0 = len(P) - len(rows); nav.height = H
    for a in sys.argv[1:]:
        off, r, d = map(float, a.split(":")); d = np.deg2rad(d); z, q, s, g = run((off * np.sin(d), off * np.cos(d)), r)
        e = [np.hypot(*(np.c_[v["x"], v["y"]] - ref[v["frame"] - f0]).T) for v in (z, q)]; ok = e[0] < 10; j = next((i for i in range(len(ok)) if ok[i:].mean() > .97 and ok[i]), None)
        print(f"start {off:.0f} m off, searching {r:.0f} m: " + (f"locks on after {(z['frame'][j]-z['frame'][0])/10:.0f} s of video" if j is not None else "never locks on") + f" | smoothed differs from the good start by {np.median(e[1]):.1f} m typically, {np.percentile(e[1],90):.1f} m 90% | end {e[1][-1]:.0f} m | {s:.0f} s", flush=True)

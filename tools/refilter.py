"""The map step again for a mapped trip, from its saved LoopMap movement: several starts, scored by how well the street map explains the photos.
The known end is only used to report the error, never to choose. refilter.py TRIP LAT LON RADIUS [seeds] [sigma,...]
Distances stay within a factor of 1.2 of what a camera CAMERA metres above the road implies: read off trips 2 and 3, the first to end in the right place.
CALM: each photo counts a third as much, so a junction is not decided too early. Limits chosen on trip 9 alone, then fixed (26 December 2026)."""
import json, os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
import numpy as np, torch
import navpf3 as nf, scenelib, schemas
from maploc.utils.geo import Projection
from run_video import FPS, SPEEDS, LazyMap, Photos

M = (Path(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2]))) / "dashcam/maps"); t, lat, lon, radius = int(sys.argv[1]), *map(float, sys.argv[2:5])
seeds = range(int(sys.argv[5]) if len(sys.argv) > 5 else 2); sigmas = [float(s) for s in (sys.argv[6] if len(sys.argv) > 6 else "0.004").split(",")]
from local_anchors import load_anchors
END = load_anchors(M.parent); goal = END.get(json.loads((M.parent / "places.json").read_text())["trips"][str(t)][1]) if "BACK" not in os.environ and (M.parent / "places.json").exists() else None
work = M / f"trip{t:02d}/work"; lm = schemas.Motion.load(work / "motion.npz").model_dump(); P, keys = lm["poses"], lm["keyframes"]; L, up = scenelib.level(P, keys)
parts = [schemas.Chunk.load(f).model_dump() for f in sorted((work / "chunks").glob("chunk_*.npz"))]; files = sorted((work / "photos").glob("*.jpg")); focal = 0.5 / np.tan(np.deg2rad(65.2) / 2)
GOODFIT = 1.0  # routes known to be right: 1.86 to 2.99; backwards or wrong: 0.06 at most (trips 2, 3, 9, 22)
TAG = os.environ.get("TAG", ""); CAMERA, NEAR = 1.10, np.log(float(os.environ.get("NEAR", 1.2))); nf.TRUST, nf.SWITCH = 1.0, 1e-9; nf.PRIOR = radius; proj = Projection(lat, lon)


class T(nf.Tracker):
    def ratio(self, j, center, p, T, alpha):
        r = super().ratio(j, center, p, T, alpha) * ((p[3] - float(np.log(self.height[j]))).abs() < NEAR) + 1e-9
        if self.toward is not None:  # first photo only: point within 90 degrees of this
            r = torch.where(((p[2] - self.toward + 180) % 360 - 180).abs() < 90, r, 1e-9); self.toward = None
        self.r = r; return r
    def estimate(self, p, w):  # w is already weighted by the photo: undo it for the photo's own evidence
        self.ev.append(float(1 / (w / self.r).sum())); return super().estimate(p, w)


nav = T(Photos(files, focal, L, P, LazyMap(proj, ROOT / "cache")), L); nav.join = 0.001
nav.height = scenelib.height_scale(P, L, keys, lm["chunk"], lm["scale"], parts, half=max(1, round(10 * FPS / float(np.median(np.diff(keys))))), camera=CAMERA)
nav.chunks = lm["chunk"][(np.searchsorted(keys, np.arange(len(P)), "right") - 1).clip(0)]; fast = 0.1 * np.percentile(nav.step, 90); moving = np.flatnonzero(nav.step > fast)
nav.start_frame = lambda: (int(moving[0]), moving[:61]); pace = (nav.arc[moving[60]] - nav.arc[moving[0]]) / 60 * nf.HZ * nav.height[moving[0]]; nf.SPEED = (pace / 1.18, pace * 1.18)
sg, start, best = sigmas[0], int(os.environ.get("SEED", 0)), None  # a parked car facing a house may be taken as pointing the other way: the route is then backwards and fits badly
for turn, seed in ((None, start), (180, start + 1), (0, start + 2)):  # free; if the fit is poor, the opposite direction; then the same direction again
    go = time.time(); nav.toward = None if best is None else (first + turn) % 360
    nav.sigma = nav.join = sg; nav.ev = []; torch.cuda.empty_cache(); z = nav.track(np.zeros(2), None, False, seed=seed, **{**json.loads(nf.CONFIG.read_text()), "T": float(os.environ.get("CALM", 3))}); q = nav.smoothed
    fit = float(np.mean(np.log(nav.ev))); ll = proj.unproject(np.c_[q["x"], q["y"]]); d = np.hypot(np.diff(q["x"]), np.diff(q["y"])).sum()
    miss = np.hypot((ll[-1, 0] - goal[0]) * 111250, (ll[-1, 1] - goal[1]) * 67700) if goal else np.nan
    print(f"trip {t} {TAG} start {'free' if turn is None else 'opposite' if turn else 'same way'} seed {seed}: fit {fit:.3f}  sure {np.mean(z['share'] > .5):.2f}  {d/1000:.2f} km  ends {miss:.0f} m off  {time.time()-go:.0f} s", flush=True)
    if best is None: first = q["yaw"][0]
    if best is None or fit > best: best = fit; np.savez(M / f"trip{t:02d}/ruler{TAG}.npz", ll=ll, fit=fit, miss=miss, **q)
    if fit > GOODFIT: break
print(f"trip {t} {TAG} KEPT fit {best:.3f} {'ok' if best > GOODFIT else 'POOR FIT: do not trust'}", flush=True)

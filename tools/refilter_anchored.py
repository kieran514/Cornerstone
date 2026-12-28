"""The map step for a drive that crosses streets already mapped: photos the corner map placed surely (vps/seen_before.py) hold the route, OpenStreetMap carries it in between.
Starts at the first placed photo, so neither the place nor the direction has to be guessed. Rules otherwise as refilter_next.py with the road rule.
refilter_anchored.py TRIP   -> maps/tripNN/ruleranchor_0.npz. HIDE=1: every other 40 s of anchors is left out and only measured (a test; writes ruleranchortest_0.npz)"""
import json, os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
import numpy as np, torch
import navpf3 as nf, scenelib, schemas
from fuse_common import D, M, ll_of
from maploc.utils.geo import Projection
from navroads import Away, on_roads
from offroad import Roads
from run_video import FPS, LazyMap, Photos
NEAR, OFF, TURN, WRONG = np.log(1.2), 2.0, 4.0, 0.02  # distances within 1.2 of the camera-height ruler; metres and degrees an anchor may be out; chance that it is simply wrong


def pull(dx, dy, turn):
    """How much an anchor favours a guess this far from it, 1 at best."""
    return WRONG + (1 - WRONG) * torch.exp(-0.5 * ((dx**2 + dy**2) / OFF**2 + (((turn + 180) % 360 - 180) / TURN) ** 2))


class Anchored(on_roads(nf.Tracker)):
    def ratio(self, j, center, p, T, alpha):
        r = super().ratio(j, center, p, T, alpha) * ((p[3] - float(np.log(self.height[j]))).abs() < NEAR) + 1e-9; a = self.anchors.get(int(j)); self.map_only = r
        self.full = r if a is None else r * pull(p[0] + float(center[0]) - a[0], p[1] + float(center[1]) - a[1], p[2] - a[2]); return self.full

    def estimate(self, p, w):
        q = w / self.full; self.ev.append(float((q * self.map_only).sum() / q.sum())); return super().estimate(p, w)  # the street map's own say, anchors left out


if __name__ == "__main__":
    t, hide = int(sys.argv[1]), os.environ.get("HIDE") == "1"; s = np.load(D / f"seen/trip{t:02d}.npz"); r = s["r"][s["keep"]]; work = M / f"trip{t:02d}/work"; lm = schemas.Motion.load(work / "motion.npz").model_dump(); P, keys = lm["poses"], lm["keyframes"]; L, up = scenelib.level(P, keys)
    parts = [schemas.Chunk.load(f).model_dump() for f in sorted((work / "chunks").glob("chunk_*.npz"))]; files = sorted((work / "photos").glob("*.jpg")); proj = Projection(*r[0, 2:4]); xy = proj.project(r[:, 2:4]); at = np.round(r[:, 0] * FPS).astype(int)
    nf.TRUST, nf.SWITCH = 1.0, 1e-9; nav = Anchored(Photos(files, 0.5 / np.tan(np.deg2rad(65.2) / 2), L, P, LazyMap(proj, ROOT / "cache")), L); nav.join = nav.sigma = 0.004; nav.ev = []
    nav.height = scenelib.height_scale(P, L, keys, lm["chunk"], lm["scale"], parts, half=max(1, round(10 * FPS / float(np.median(np.diff(keys))))), camera=1.10)
    def segments(): q = Roads(); return tuple(proj.project(ll_of(v)) for v in (q.A, q.A + q.D))
    nav.roads, v = Away(segments), nav.step * nav.height[: len(nav.step)] * FPS; nav.speed = np.convolve(np.pad(np.resize(v, len(P)), 5, mode="edge"), np.ones(11) / 11, "valid")
    nav.chunks = lm["chunk"][(np.searchsorted(keys, np.arange(len(P)), "right") - 1).clip(0)]; hidden = (r[:, 0] - r[0, 0]) // 40 % 2 == 1 if hide else np.zeros(len(r), bool)
    moving = np.flatnonzero(nav.step > 0.1 * np.percentile(nav.step, 90)); first = at[0]; moving = moving[moving >= first][:61]; pace = (nav.arc[moving[-1]] - nav.arc[moving[0]]) / (len(moving) - 1) * nf.HZ * nav.height[moving[0]]; nf.SPEED = (pace / 1.18, pace * 1.18); nav.start_frame = lambda: (int(first), moving)
    # the filter looks at a photo every few metres, not at the anchors' own photos: carry each anchor along the car's movement to the photos around it
    path, turn = scenelib.plan(L); nav.anchors = {}
    for k, z, h, no in zip(at, xy, r[:, 5], hidden):
        for j in range(max(0, k - 10), min(len(P), k + 11)):
            if no or (j in nav.anchors and nav.anchors[j][3] <= abs(j - k)): continue
            q = (path[j] - path[k]) * nav.height[k] * np.exp(1j * np.radians(turn[k] - h)); nav.anchors[j] = (z[0] + q.real, z[1] + q.imag, (h + turn[j] - turn[k]) % 360, abs(j - k))
    go = time.time(); nav.track(xy[0], float(r[0, 5]), False, seed=0, **{**json.loads(nf.CONFIG.read_text()), "T": 3.0}); q = nav.smoothed; fit = float(np.mean(np.log(nav.ev[1:]))); route = np.c_[q["x"], q["y"]]
    e = np.hypot(*(np.c_[np.interp(at, q["frame"], q["x"]), np.interp(at, q["frame"], q["y"])] - xy).T); m = hidden if hide else np.ones(len(e), bool); m &= at <= q["frame"][-1]
    np.savez(M / f"trip{t:02d}/ruler{'anchortest' if hide else 'anchor'}_0.npz", ll=proj.unproject(route), fit=fit, miss=np.nan, **q)
    print(f"trip {t} {'hidden' if hide else 'used'} anchors: {m.sum()} of {len(r)}, off by {np.median(e[m]):.1f} m, 90% {np.percentile(e[m], 90):.1f}, worst {e[m].max():.0f} | fit {fit:.2f} | {np.linalg.norm(np.diff(route, axis=0), axis=1).sum()/1000:.2f} km from second {first/FPS:.0f} | {time.time()-go:.0f} s", flush=True)

"""100% Commercial (Apache-2.0) Dashcam OSM Geo-Grounding via Cornerstone-Compass v2 + navpf3.

Takes MapAnything-Apache 3D chunks (`chunks/chunk_*.npz`) + extracted 10 Hz photos for a dashcam trip,
chains them into `motion.npz`, grounds them onto OpenStreetMap using our Apache-2.0 Cornerstone-Compass v2
(`CompassTracker` + `navpf3`), fuses 1 m LiDAR ground heights, and writes `track.csv` + `ruler_comm.npz`
directly ready for `vps/whole_walk.py` (global BA) and `tools/fuse_maps.py`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]

from autocompass_v2 import CornerstoneCompassV2
from bench_autocompass_ground import CompassTracker
from demfuse import fuse as dem_fuse
import lidar
from loopmap_chain import chain
from maploc.utils.geo import Projection
import navpf3 as nf
from run_video import FPS, LazyMap, Photos, heights as copernicus_heights
import scenelib
import schemas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trip", type=int, required=True)
    ap.add_argument("--photos", type=Path, required=True)
    ap.add_argument("--chunks", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lat", type=float, required=True)
    ap.add_argument("--lon", type=float, required=True)
    ap.add_argument("--radius", type=float, default=25.0)
    ap.add_argument("--goal-lat", type=float, default=None)
    ap.add_argument("--goal-lon", type=float, default=None)
    ap.add_argument("--ckpt", type=Path, default=ROOT / "experiments/selfteach/autocompass_v2/best.pt")
    ap.add_argument("--camera-height", type=float, default=1.10)
    ap.add_argument("--calm", type=float, default=3.0)
    ap.add_argument("--sigma", type=float, default=0.004)
    ap.add_argument("--near", type=float, default=2.2, help="Scale tolerance around camera-height ruler (relaxed for metric MapAnything)")
    ap.add_argument("--good-fit", type=float, default=1.0)
    ap.add_argument("--fov", type=float, default=65.2)
    ap.add_argument("--force", action="store_true", help="Re-chain motion.npz in rigid metric SE(3) mode")
    args = ap.parse_args()

    out = args.out
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    for name, src in (("photos", args.photos.resolve()), ("chunks", args.chunks.resolve())):
        dst = work / name
        if not dst.exists() and not dst.is_symlink():
            dst.symlink_to(src)
    (work / "settings.json").write_text(json.dumps({"start": 0, "stack": "commercial", "recon": "mapanything", "ground": "autocompass"}))

    motion_p = work / "motion.npz"
    if args.force or not motion_p.exists():
        chain("video", work / "chunks", motion_p, metric=True)

    lm = schemas.Motion.load(motion_p).model_dump()
    P, keys = lm["poses"], lm["keyframes"]
    L, up = scenelib.level(P, keys)
    parts = [schemas.Chunk.load(f).model_dump() for f in sorted((work / "chunks").glob("chunk_*.npz"))]
    files = sorted((work / "photos").glob("*.jpg"))
    focal = 0.5 / np.tan(np.deg2rad(args.fov) / 2.0)

    ck = torch.load(args.ckpt, map_location="cuda", weights_only=False)
    compass = CornerstoneCompassV2(
        feat_dim=ck.get("feat_dim", 24),
        n_rot=ck.get("n_rot", 64),
        backbone=ck.get("backbone", "dinov2_vits14_reg"),
        load_dino=True,
    ).cuda().eval()
    compass.load_state_dict(ck["model"], strict=False)

    NEAR = float(np.log(args.near))
    nf.TRUST, nf.SWITCH, nf.PRIOR = 1.0, 1e-9, args.radius
    proj = Projection(args.lat, args.lon)

    class DashCompassTracker(CompassTracker):
        def ratio(self, j, center, p, T, alpha):
            # MapAnything is already near-metric (scale ~1.0); accept particles near either height_scale OR 1.0!
            ok_h = (p[3] - float(np.log(self.height[j]))).abs() < NEAR
            ok_m = p[3].abs() < NEAR
            r = super().ratio(j, center, p, T, alpha) * (ok_h | ok_m) + 1e-9
            if self.toward is not None:
                r = torch.where(((p[2] - self.toward + 180) % 360 - 180).abs() < 90, r, 1e-9)
                self.toward = None
            self.r = r
            return r

        def estimate(self, p, w):
            self.ev.append(float(1.0 / (w / self.r).sum()))
            return super().estimate(p, w)

    nav = DashCompassTracker(Photos(files, focal, L, P, LazyMap(proj, ROOT / "cache")), L, compass)
    nav.join = 0.001
    nav.height = scenelib.height_scale(
        P, L, keys, lm["chunk"], lm["scale"], parts,
        half=max(1, round(10 * FPS / float(np.median(np.diff(keys))))),
        camera=args.camera_height,
    )
    nav.chunks = lm["chunk"][(np.searchsorted(keys, np.arange(len(P)), "right") - 1).clip(0)]
    fast = 0.1 * np.percentile(nav.step, 90)
    moving = np.flatnonzero(nav.step > fast)
    nav.start_frame = lambda: (int(moving[0]), moving[:61])
    pace_m = (nav.arc[moving[60]] - nav.arc[moving[0]]) / 60.0 * nf.HZ
    pace_h = pace_m * nav.height[moving[0]]
    nf.SPEED = (max(1.5, min(pace_m, pace_h) / 1.5), min(35.0, max(pace_m, pace_h) * 1.5))

    pf_kw = {**json.loads(nf.CONFIG.read_text()), "T": args.calm}
    best_fit, best_q, best_z, best_ll, best_miss, first_yaw = None, None, None, None, float("nan"), 0.0
    for turn, seed in ((None, 0), (180, 1), (0, 2)):
        t0 = time.time()
        nav.toward = None if best_fit is None else (first_yaw + turn) % 360.0
        nav.sigma = nav.join = args.sigma
        nav.ev = []
        torch.cuda.empty_cache()
        z = nav.track(np.zeros(2), None, False, seed=seed, **pf_kw)
        q = nav.smoothed
        fit = float(np.mean(np.log(nav.ev)))
        ll = proj.unproject(np.c_[q["x"], q["y"]])
        dist_km = float(np.hypot(np.diff(q["x"]), np.diff(q["y"])).sum() / 1000.0)
        miss = (
            float(np.hypot((ll[-1, 0] - args.goal_lat) * 111250.0, (ll[-1, 1] - args.goal_lon) * 67700.0))
            if args.goal_lat is not None and args.goal_lon is not None
            else float("nan")
        )
        mode_s = "free" if turn is None else ("opposite" if turn else "same way")
        print(
            f"  trip {args.trip:02d} [{mode_s:8s} s={seed}]: fit={fit:.3f} sure={np.mean(z['share']>0.5):.2f} "
            f"{dist_km:.2f} km end_miss={miss:.0f} m ({time.time()-t0:.0f}s)",
            flush=True,
        )
        if best_fit is None:
            first_yaw = float(q["yaw"][0])
        if best_fit is None or fit > best_fit:
            best_fit, best_q, best_z, best_ll, best_miss = fit, q, z, ll, miss
        if fit > args.good_fit:
            break

    np.savez(out / "ruler_comm.npz", ll=best_ll, fit=best_fit, miss=best_miss, **best_q)

    # Dense per-frame track + 1 m LiDAR ground heights for whole_walk.py
    first = int(best_q["frame"][0])
    path, turn_arr = scenelib.plan(L)
    xy, yaw, scale = scenelib.attach(path, turn_arr, best_q["frame"], np.c_[best_q["x"], best_q["y"]])
    dz = np.r_[(np.diff(P[:, :3, 3], axis=0) * up[:-1]).sum(1) * scale[:-1]]
    ds = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    ll_all = proj.unproject(xy)
    cache = ROOT / "cache"
    try:
        laser = lidar.heights(ll_all[:, 0], ll_all[:, 1], cache)
        fine = np.isfinite(laser).mean() > 0.95
    except Exception:
        laser, fine = np.full(len(ll_all), np.nan), False
    if fine:
        i_ok = np.flatnonzero(np.isfinite(laser))
        h = np.interp(np.arange(len(laser)), i_ok, laser[i_ok])
    else:
        try:
            h = copernicus_heights(proj, xy, cache)
        except Exception:
            h = None
    if h is None:
        height = np.r_[0.0, np.cumsum(dz)]
    else:
        height = dem_fuse(dz, ds, h, sd=0.3, corr=5.0) if fine else dem_fuse(dz, ds, h)
        height += np.median(h - height)

    share = np.interp(np.arange(len(P)), best_z["frame"], best_z["share"])
    np.savetxt(
        out / "track.csv",
        np.c_[np.arange(len(P)) / FPS, ll_all, height, yaw, share][first:],
        delimiter=",",
        fmt="%.2f,%.7f,%.7f,%.2f,%.1f,%.2f",
        header="seconds,lat,lon,height_m,heading_deg,confidence",
        comments="",
    )
    meta = {
        "trip": args.trip,
        "fit": round(best_fit, 3),
        "ok": bool(best_fit > args.good_fit),
        "end_miss_m": None if np.isnan(best_miss) else round(best_miss, 1),
        "km": round(float(ds.sum() / 1000.0), 2),
        "frames": int(len(P) - first),
        "stack": "commercial",
    }
    (out / "info.json").write_text(json.dumps(meta, indent=2))
    print(f"trip {args.trip:02d} KEPT commercial fit={best_fit:.3f} ok={meta['ok']} ({meta['km']} km, end_miss={meta['end_miss_m']} m)", flush=True)


if __name__ == "__main__":
    main()

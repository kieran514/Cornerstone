"""Benchmark ALL untested 3D reconstruction (MapAnything-Apache vs LoopMap) and 2D map grounding
(OrienterNet vs geom_maploc vs Hybrid OrienterNet+Geom) scenarios:

  1. --recon  (run in mapanything env):
     - LaMAria walking: sequence_1_19 & R_12_10cp (100-fr & 300-fr clips, scored against Aria GT!)
     - Birmingham walk: 100-fr & 300-fr clips (scored against mended whole.npz!)
     - Dashcam trip03 : 100-fr clip (scored against mended trip03/whole.npz!)

  2. --ground (run in OrienterNet .venv):
     - LaMAria walking: sequence_1_19 & R_12_10cp (OrienterNet vs geom_maploc vs Hybrid!)
     - Boreas driving : boreas-2021-08-05-13-34 (OrienterNet vs geom_maploc vs Hybrid!)
     - KITTI 5 drives : 05, 06, 07, 09, 10 (OrienterNet vs geom_maploc vs Hybrid!)
"""
from __future__ import annotations

import os
import argparse
import gc
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]


def score_traj(c2w: np.ndarray, gt_xyz: np.ndarray, label: str, dt: float = 0.0, peak: float = 0.0):
    C = c2w[:, :3, 3].astype(np.float64)
    g = gt_xyz.astype(np.float64)
    ms, md = C.mean(0), g.mean(0)
    a, b = g - md, C - ms
    U, s, Vt = np.linalg.svd(a.T @ b)
    S = np.array([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    R = (U * S) @ Vt
    sc = float((s * S).sum() / max((b ** 2).sum(), 1e-12))
    al_sim = sc * (b @ R.T) + md
    al_se3 = (b @ R.T) + md
    e_sim = np.linalg.norm(g - al_sim, axis=1)
    e_se3 = np.linalg.norm(g - al_se3, axis=1)
    length = float(np.linalg.norm(np.diff(g, axis=0), axis=1).sum())
    print(
        f"  {label:32s} | {len(g):3d} fr ({length:5.0f}m) | Sim3 RMSE={np.sqrt((e_sim**2).mean()):5.2f}m (max {e_sim.max():5.2f}m)"
        f" | Metric RMSE={np.sqrt((e_se3**2).mean()):5.2f}m (s={sc:.3f}) | {dt:5.1f}s, {peak:.2f}GB",
        flush=True,
    )


def bench_recon():
    import torch
    from mapanything.models import MapAnything
    import mapanything_loop as ml

    t0 = time.time()
    model = (
        MapAnything.from_pretrained("facebook/map-anything-apache", local_files_only=True)
        .to(device="cuda", dtype=torch.bfloat16)
        .eval()
    )
    print(f"Loaded MapAnything-Apache (bf16) in {time.time() - t0:.1f}s\n", flush=True)

    def run_pair(name, img_paths, gt_xyz, loopmap_c2w, win=32, ov=10):
        print(f"=== RECON: {name} ===", flush=True)
        score_traj(loopmap_c2w, gt_xyz, f"{name} LoopMap (raw)", 0.0, 0.0)
        orig_hw = cv2.imread(str(img_paths[0])).shape[:2]
        for tag, fn in [
            (f"{name} MA_anch{win}_se3", lambda: ml.run_anchored_stream(model, img_paths, orig_hw, window=win, overlap=ov, post_align="se3")),
            (f"{name} MA_win{win}_sim3", lambda: ml.run_windowed_single(model, img_paths, orig_hw, window=win, overlap=ov, with_scale=True)),
        ]:
            gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            ts = time.time()
            c2w, _, _, _ = fn()
            torch.cuda.synchronize()
            score_traj(c2w, gt_xyz, tag, time.time() - ts, torch.cuda.max_memory_allocated() / 1e9)

    # 1. LaMAria walking (sequence_1_19 and R_12_10cp) with exact Aria GT
    from vps.build_map import enu_projection_scales
    if not getattr(bench_recon, "_skip_lamaria", False):
        for seq in ("R_11_5cp",):
            LROOT = (Path(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2]))) / "lamaria")
            lm_p = LROOT / "runs" / seq / "motion.npz"
            if not lm_p.exists():
                print(f"  [skip] {lm_p} not found", flush=True)
                continue
            gt = np.load(LROOT / "gt" / f"{seq}.npz")
            lm = np.load(lm_p)
            photos = sorted((LROOT / "photos" / seq).glob("*.jpg"))
            lat0, lon0 = float(gt["ll"][0, 0]), float(gt["ll"][0, 1])
            kx, ky = enu_projection_scales(lat0)
            xy = np.c_[(gt["ll"][:, 1] - lon0) * kx, (gt["ll"][:, 0] - lat0) * ky]
            gt_xyz = np.c_[xy, np.zeros(len(xy))]
            if "enu" in gt:
                gt_xyz = gt["enu"]
            elif "xyz" in gt:
                gt_xyz = gt["xyz"]
            keys = lm["keyframes"]
            for n in (100, 300):
                if len(keys) >= n:
                    sel = keys[:n]
                    run_pair(f"LaMAria_{seq}_{n}", [photos[i] for i in sel], gt_xyz[sel], lm["poses"][sel], win=32 if n == 100 else 64, ov=10 if n == 100 else 16)

    # 2. Birmingham walk (scored against mended whole.npz!)
    b_wh = np.load(ROOT / "out/birmingham_mended/whole.npz")
    b_lm = np.load(ROOT / "out/birmingham_auto/work/motion.npz")
    b_photos = sorted((ROOT / "out/birmingham_auto/work/photos").glob("*.jpg"))
    # Align whole.npz frames to LoopMap keyframes
    wh_idx = {int(f): k for k, f in enumerate(b_wh["frame"])}
    common = [int(f) for f in b_lm["keyframes"] if int(f) in wh_idx]
    for n in (100, 300):
        if len(common) >= n:
            sel = common[:n]
            gt_b = np.stack([b_wh["c2w"][wh_idx[f], :3, 3] for f in sel])
            run_pair(f"BhamWalk_{n}", [b_photos[f] for f in sel], gt_b, b_lm["poses"][sel], win=32 if n == 100 else 64, ov=10 if n == 100 else 16)

    # 3. Dashcam trip03 (100-fr clip scored against mended trip03/whole.npz!)
    d_dir = (Path(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2]))) / "dashcam/map/trip03")
    if (d_dir / "whole.npz").exists() and (d_dir / "work/motion.npz").exists():
        d_wh = np.load(d_dir / "whole.npz")
        d_lm = np.load(d_dir / "work/motion.npz")
        d_photos = sorted((d_dir / "work/photos").glob("*.jpg"))
        d_idx = {int(f): k for k, f in enumerate(d_wh["frame"])}
        d_com = [int(f) for f in d_lm["keyframes"] if int(f) in d_idx][:100]
        if len(d_com) >= 80:
            gt_d = np.stack([d_wh["c2w"][d_idx[f], :3, 3] for f in d_com])
            run_pair(f"Dashcam_t03_{len(d_com)}", [d_photos[f] for f in d_com], gt_d, d_lm["poses"][d_com], win=32, ov=10)


def bench_ground():
    import torch
    import run_video as rv
    import navpf3 as nf
    import navpf4
    import scenelib
    import geom_maploc as gm
    from maploc.utils.geo import Projection
    from navigate import evaluate, show
    from scale_long import ALL, LONG, load

    cfg = json.loads((nf.LOG / "navpf2_config.json").read_text())
    pf_base = json.loads(nf.CONFIG.read_text())

    def eval_one(tag, data, L, P, keys, lm_chunk, lm_scale, parts, truth, speed_range, modes=("orienternet", "geom", "hybrid")):
        print(f"\n=== GROUND: {tag} ===", flush=True)
        bev_pts = gm.extract_bev_points(P, L, keys, lm_chunk, lm_scale, parts)
        chunks_per_frame = lm_chunk[(np.searchsorted(keys, np.arange(len(P)), "right") - 1).clip(0)]
        h_scale = scenelib.height_scale(P, L, keys, lm_chunk, lm_scale, parts, half=max(1, round(10 * nf.HZ / float(np.median(np.diff(keys))))))

        for mode in modes:
            nf.SPEED = speed_range
            nf.PRIOR = 2.0
            if mode == "orienternet":
                nav = nf.Tracker(data, L)
            elif mode == "geom":
                navpf4.GOOD = 0.7
                nav = navpf4.choosing(gm.GeomTracker)(data, L, bev_pts, keys)
            else:
                nav = gm.HybridTracker(data, L, bev_pts, keys, geom_weight=0.35)
            nav.sigma, nav.join = cfg["sigma"], cfg["join"]
            nav.chunks = chunks_per_frame
            nav.height = h_scale
            moving = np.flatnonzero(nav.step > 0.1 * np.percentile(nav.step, 90))[:61]
            nav.start_frame = lambda m=moving: (int(m[0]), m)
            at = truth[moving[0], :2] + np.random.RandomState(0).uniform(-1, 1, 2) * nf.PRIOR
            kw = dict(pf_base)
            t0 = time.time()
            if mode == "geom":
                kw["T"] = 1.5
            try:
                z = nav.track(at, None, False, seed=0, **kw)
                dt = time.time() - t0
                ml = evaluate(z, L, truth)
                ms = evaluate(nav.smoothed, L, truth)
                print(f"  {mode:12s} | live: {show(ml)} | smooth: {show(ms)} | {dt:.1f}s", flush=True)
            except Exception as exc:
                print(f"  {mode:12s} | FAILED/DRIFTED OFF CACHED TILE ({type(exc).__name__}: {str(exc)[:80]})", flush=True)
            del nav; torch.cuda.empty_cache()

    # 1. LaMAria walking (sequence_1_19, R_11_5cp)
    if not getattr(bench_ground, "_skip_lamaria", False):
        for seq in ("sequence_1_19", "R_11_5cp"):
            LROOT = (Path(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2]))) / "lamaria")
            work = LROOT / "runs" / seq
            if not (work / "motion.npz").exists():
                print(f"  [skip] {work / 'motion.npz'} not found", flush=True)
                continue
            lm = np.load(work / "motion.npz")
            gt = np.load(LROOT / "gt" / f"{seq}.npz")
            parts = [dict(np.load(f)) for f in sorted((work / "chunks").glob("chunk_*.npz"))]
            P, keys = lm["poses"], lm["keyframes"]
            files = sorted((LROOT / "photos" / seq).glob("*.jpg"))
            L, _ = scenelib.level(P, keys)
            proj = Projection(*gt["ll"][0])
            truth = np.c_[proj.project(gt["ll"]), gt["yaw"]]
            focal = float(gt["focal"]) if "focal" in gt else 0.5
            data = rv.Photos(files, focal, L, P, rv.LazyMap(proj, ROOT / "cache"))
            eval_one(f"LaMAria_{seq}", data, L, P, keys, lm["chunk"], lm["scale"], parts, truth, (0.3, 3.5))

    # 2. Boreas driving (boreas-2021-08-05-13-34)
    BROOT = (Path(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2]))) / "boreas")
    bseq = "boreas-2021-08-05-13-34"
    bwork = BROOT / "runs" / bseq
    if (bwork / "motion.npz").exists():
        lm = np.load(bwork / "motion.npz")
        gt = np.load(BROOT / "gt" / f"{bseq}.npz")
        parts = [dict(np.load(f)) for f in sorted((bwork / "chunks").glob("chunk_*.npz"))]
        P, keys = lm["poses"], lm["keyframes"]
        files = sorted((BROOT / "photos" / bseq).glob("*.jpg"))
        L, _ = scenelib.level(P, keys)
        proj = Projection(*gt["ll"][0])
        truth = np.c_[proj.project(gt["ll"]), gt["yaw"]]
        focal = float(gt["focal"]) if "focal" in gt else 0.59
        data = rv.Photos(files, focal, L, P, rv.LazyMap(proj, ROOT / "cache"))
        b_modes = ("geom", "hybrid") if getattr(bench_ground, "_skip_lamaria", False) else ("orienternet", "geom", "hybrid")
        eval_one(f"Boreas_{bseq}", data, L, P, keys, lm["chunk"], lm["scale"], parts, truth, (2.0, 40.0), modes=b_modes)

    # 3. KITTI 5 drives (compare OrienterNet vs Hybrid; geom already logged in geom_maploc.log!)
    for name in ("s07", "0020", "0018", "0033", "s10"):
        data, _, xy, yaw, _, _ = load({**ALL, **LONG}[name])
        truth = np.c_[xy, yaw]
        lm = np.load(gm.OUT / f"loopmap_{name}.npz")
        P, keys = lm["poses"], lm["keyframes"]
        parts = [dict(np.load(f)) for f in sorted((gm.CHUNKS_ROOT / name).glob("chunk_*.npz"))]
        L, _ = scenelib.level(P, keys)
        eval_one(f"KITTI_{name}", data, L, P, keys, lm["chunk"], lm["scale"], parts, truth, (2.0, 40.0), modes=("orienternet", "hybrid"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["recon", "ground"], required=True)
    ap.add_argument("--skip-lamaria", action="store_true")
    args = ap.parse_args()
    if args.mode == "recon":
        bench_recon()
    else:
        bench_ground._skip_lamaria = args.skip_lamaria
        bench_ground()

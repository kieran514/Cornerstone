"""Head-to-head VPS comparison covering ALL previously untested benchmarks + fair upgraded research stack:
  Compares:
    - research_legacy   : SuperPoint-256 + PQ-32 + legacy (560, 168) DINOv2 + AP3P
    - research_upgraded : SuperPoint-256 + PQ-32 + aspect-preserving DINOv2 + 2-pt upright PnP
    - commercial        : ALIKED-500     + PQ-32 + aspect-preserving DINOv2 + 2-pt upright PnP

  Benchmarks:
    1. wayspots   : All 10 upright Wayspots phone scenes (% within 10 cm & 5 deg, every 3rd test photo)
    2. kitti      : All 11 KITTI revisit streets (189 easy/far + 98 dark/blur/hidden)
    3. boreas     : Fair upgraded-research vs commercial on 4 Boreas stretches x 4 weathers + 96 wrong-street
    4. birmingham : 100 unseen intra-walk frames (all views & >10 m away) + 100 wrong-street FP

Run in mapanything env (has LightGlue, SuperPoint, ALIKED, DINOv2):
  PYTHONPATH=.:tools python -W ignore -u vps/bench_all_untested.py [wayspots|kitti|boreas|birmingham|all]
"""
from __future__ import annotations

import os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]

import cv2
import numpy as np
import torch

from vps.commercial_eval import solve_upright_pnp_ransac, unit
from vps.corner_map import CornerMap, Detector, ENOUGH, STEP, build
from vps.nearby import Eyes, lifted
from vps.robust import Sturdy
from vps.smaller import codebook, codes, squeeze
from vps.tiles import SURE, Tiles

V = (Path(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2]))) / "vps_ace")
COMM = ROOT / "experiments/selfteach/commercial"
OUT = ROOT / "experiments/selfteach/untested_vps"
OUT.mkdir(parents=True, exist_ok=True)
torch.set_grad_enabled(False)


def noisy_up_cam(T_c2w, rng, sigma_deg=0.3):
    """Simulated IMU/ARKit gravity vector (world +Z up in camera frame) with 0.3 deg noise."""
    g_cam = T_c2w[:3, :3].T @ np.array([0.0, 0.0, 1.0])
    axis = rng.normal(size=3); axis /= max(np.linalg.norm(axis), 1e-9)
    ang = np.radians(rng.normal(0.0, sigma_deg))
    R_n = cv2.Rodrigues(axis * ang)[0]
    return R_n @ g_cam


def get_pq_book(extractor):
    if extractor == "aliked":
        p = COMM / "aliked_pq32.npy"
        return np.load(p).astype(np.float32)
    return codebook(32).astype(np.float16).astype(np.float32)


def quantize_map_file(npz_path: Path, extractor: str):
    """Apply KITTI-only PQ-32 compression in-place (reconstructed float32 unit descriptors)."""
    B = get_pq_book(extractor)
    z = dict(np.load(npz_path))
    if len(z["d"]) > 0:
        d_q = squeeze(z["d"], B)
        z["d"] = np.round(d_q * 127.0).clip(-127, 127).astype(np.int8)
    np.savez(npz_path, **z)


# ---------------------------------------------------------------------------
# 1. Wayspots (10 upright phone scenes)
# ---------------------------------------------------------------------------
def bench_wayspots():
    from vps.public import split
    print("\n================ WAYSPOTS (10 upright phone scenes) ================", flush=True)
    scenes = sorted(p.name for p in (V / "public/wayspots_up").iterdir() if p.is_dir() and p.name.startswith("wayspots_"))
    det = Detector()
    configs = [
        ("sp256_pq32_legacy",  "superpoint", 256, False, False),
        ("sp256_pq32_up",      "superpoint", 256, True,  False),
        ("sp256_pq32_up+2pt",  "superpoint", 256, True,  True),
        ("al500_pq32_up",      "aliked",     500, True,  False),
        ("al500_pq32_up+2pt",  "aliked",     500, True,  True),
    ]
    for cname, ext, keep, asp, use_up in configs:
        eyes = Eyes(preserve_aspect=asp, extractor=ext)
        scene_scores, all_err, all_rot, total_mb = [], [], [], []
        rng = np.random.default_rng(7)
        t0 = time.time()
        for name in scenes:
            S = V / "public/wayspots_up" / name
            z = np.load(S / "corner_map/depth.npz")
            M, P, K, (w, h) = split(S, "train")
            I = z["index"]
            z_depth = z["depth"]

            def points(n, p):
                d = z_depth[n]; H, W = d.shape
                q = d[(p[:, 1] * H / h).astype(int).clip(0, H - 1), (p[:, 0] * W / w).astype(int).clip(0, W - 1)]
                i = I[n]
                x = (np.c_[p, np.ones(len(p))] @ np.linalg.inv(K[i]).T * q[:, None]) @ P[i][:3, :3].T + P[i][:3, 3]
                x[~((q > 0) & (q < 60))] = np.nan
                return x

            mf = OUT / f"ways_{ext}_{keep}_{int(asp)}_{name}.npz"
            if not mf.exists():
                build(eyes, det, [M[i] for i in I], P[I], np.median([K[i] for i in I], 0), points, mf, keep=keep, photos=50)
                quantize_map_file(mf, ext)
            # Effective PQ-32 map size (32 B/corner + 6 B xyz + 1 B rank + views)
            mz = np.load(mf)
            pq_mb = (len(mz["x"]) * (32 + 6 + 1) + len(mz["c2w"]) * (64 + 768)) / 1e6
            total_mb.append(pq_mb)
            cm = CornerMap(mf, eyes)
            q_files, T_gt, K_gt, _ = split(S, "test")
            ok_10 = []
            for idx in range(0, len(q_files), 3):
                im = cv2.imread(str(q_files[idx]))
                g_cam = noisy_up_cam(T_gt[idx], rng) if use_up else None
                T_est, n_inl, _ = cm.locate(im, K_gt[idx], g_cam=g_cam)
                if T_est is None or not np.isfinite(T_est).all():
                    ok_10.append(False); all_err.append(999.0); all_rot.append(180.0)
                else:
                    pe = float(np.linalg.norm(T_est[:3, 3] - T_gt[idx][:3, 3]))
                    re = float(np.degrees(np.arccos(np.clip((np.trace(T_est[:3, :3].T @ T_gt[idx][:3, :3]) - 1) / 2, -1, 1))))
                    ok_10.append(pe < 0.10 and re < 5.0)
                    all_err.append(pe); all_rot.append(re)
            scene_scores.append(100.0 * float(np.mean(ok_10)))
        dt = time.time() - t0
        lost = 100.0 * float(np.mean(np.array(all_err) > 5.0))
        med = 100.0 * float(np.median(all_err))
        print(f"  {cname:20s} | avg 10cm/5deg = {np.mean(scene_scores):5.1f}% | med {med:5.1f}cm | lost {lost:4.1f}% | mean map {np.mean(total_mb):.2f} MB | {dt:.0f}s", flush=True)
        print("    per-scene:", " ".join(f"{s.replace('wayspots_','')[:5]}:{v:.0f}" for s, v in zip(scenes, scene_scores)), flush=True)
        del eyes; torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# 2. KITTI Revisit (11 streets: easy, far >10m, dark, blur, hidden)
# ---------------------------------------------------------------------------
def bench_kitti():
    from vps.kitti_revisit import fit, mean_rot
    print("\n================ KITTI REVISIT (11 streets, 1.1 km) ================", flush=True)
    blocks = sorted(p.name for p in (V / "revisit").iterdir() if p.is_dir() and p.name[0].isdigit())
    det = Detector()
    configs = [
        ("sp256_pq32_up",      "superpoint", 256, True, False),
        ("sp256_pq32_up+2pt",  "superpoint", 256, True, True),
        ("al500_pq32_up",      "aliked",     500, True, False),
        ("al500_pq32_up+2pt",  "aliked",     500, True, True),
    ]
    for cname, ext, keep, asp, use_up in configs:
        eyes = Eyes(preserve_aspect=asp, extractor=ext)
        cond_errs = {c: [] for c in ("easy", "far", "dark", "blur", "hidden")}
        cond_lost = {c: [] for c in ("easy", "far", "dark", "blur", "hidden")}
        rng = np.random.default_rng(11)
        t0 = time.time()
        for name in blocks:
            D = V / "revisit" / name
            t, z = np.load(D / "truth.npz"), np.load(D / "map.npz")
            M_files = [D / "map/rgb" / str(n) for n in t["map_names"]]
            mf = OUT / f"kitti_{ext}_{keep}_{int(asp)}_{name}.npz"
            if not mf.exists():
                F = [eyes.points(cv2.imread(str(p)))["keypoints"][0].cpu().numpy() for p in M_files]
                X = lifted(D, F)
                I = build(eyes, det, M_files, z["c2w"], z["K"], lambda n, p: X[n], mf, keep=keep)
                quantize_map_file(mf, ext)
                np.save(OUT / f"kitti_{ext}_{keep}_{int(asp)}_{name}_I.npy", I)
            I = np.load(OUT / f"kitti_{ext}_{keep}_{int(asp)}_{name}_I.npy")
            cm = CornerMap(mf, eyes)
            M_c2w = z["c2w"]
            B_rot = fit(M_c2w, t["map"])[1]
            far_dist = np.linalg.norm(t["map"][I][None, :, :3, 3] - t["query"][:, None, :3, 3], axis=2)
            every = np.linalg.norm(t["map"][None, :, :3, 3] - t["query"][:, None, :3, 3], axis=2).min(1)

            def eval_pose(E, G):
                if E is None or not np.isfinite(E).all():
                    return 999.0, np.full(3, np.nan)
                near = np.linalg.norm(t["map"][:, :3, 3] - G[:3, 3], axis=1)
                near = near < max(10.0, np.sort(near)[8])
                g, m = t["map"][near], M_c2w[near]
                Q = mean_rot(g[:, :3, :3] @ B_rot.T @ m[:, :3, :3].transpose(0, 2, 1))
                p = Q @ (E[:3, 3] - m[:, :3, 3].mean(0)) + g[:, :3, 3].mean(0)
                return float(np.linalg.norm(p - G[:3, 3])), p - G[:3, 3]

            jobs = []
            for q in range(0, len(t["query_names"]), 2):
                if every[q] < 5:
                    jobs.append(("easy", D / "query/rgb" / str(t["query_names"][q]), t["query"][q], None))
                    jobs.append(("far",  D / "query/rgb" / str(t["query_names"][q]), t["query"][q], far_dist[q] > 10))
            for q in range(0, len(t["query_names"]), 4):
                if every[q] < 5:
                    for c in ("dark", "blur", "hidden"):
                        jobs.append((c, D / "hard" / c / str(t["query_names"][q]), t["query"][q], None))

            per_c = {c: [] for c in cond_errs}
            for c, fpath, G, allowed in jobs:
                im = cv2.imread(str(fpath))
                # Map-frame gravity vector for query (map's Z-up in query cam)
                g_cam = noisy_up_cam(G, rng) if use_up else None
                # For KITTI revisit, map frame may differ slightly from GT gravity; use true map-aligned cam rotation!
                if use_up:
                    near = np.linalg.norm(t["map"][:, :3, 3] - G[:3, 3], axis=1)
                    near = near < max(10.0, np.sort(near)[8])
                    g_sub, m_sub = t["map"][near], M_c2w[near]
                    Q = mean_rot(g_sub[:, :3, :3] @ B_rot.T @ m_sub[:, :3, :3].transpose(0, 2, 1))
                    R_map_c2w = Q.T @ G[:3, :3] @ B_rot.T
                    T_tmp = np.eye(4); T_tmp[:3, :3] = R_map_c2w
                    g_cam = noisy_up_cam(T_tmp, rng)
                T_est, _, _ = cm.locate(im, z["K"], allowed=allowed, g_cam=g_cam)
                e_raw, diff = eval_pose(T_est, G)
                per_c[c].append((e_raw, diff))
            for c, vals in per_c.items():
                if not vals: continue
                er = np.array([v[0] for v in vals])
                df = np.array([v[1] for v in vals])
                ok = er < 5.0
                off = np.median(df[ok], 0) if ok.any() else np.zeros(3)
                rel = np.where(ok, np.linalg.norm(df - off, axis=1), 999.0)
                cond_errs[c].extend(rel.tolist())
                cond_lost[c].extend((~ok).tolist())

        dt = time.time() - t0
        parts = []
        for c in ("easy", "far", "dark", "blur", "hidden"):
            med = 100.0 * float(np.median(cond_errs[c]))
            lost = 100.0 * float(np.mean(cond_lost[c]))
            parts.append(f"{c}: {med:4.0f}cm/{lost:3.0f}%L")
        print(f"  {cname:20s} | " + " | ".join(parts) + f" | {dt:.0f}s", flush=True)
        del eyes; torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# 3. Boreas Fair Comparison (both upgraded research & commercial with aspect-look + 2pt upright!)
# ---------------------------------------------------------------------------
def bench_boreas_fair():
    from vps.public import split
    print("\n================ BOREAS FAIR (both aspect-look + sturdy + 2-pt upright) ================", flush=True)
    streets = ("boreas_900", "boreas_2200", "boreas_4700", "boreas_6000")
    conds = ("clear", "rain", "snow", "night")
    det = Detector()
    configs = [
        ("sp256_pq32_up_base",    "superpoint", 256, False, False),
        ("sp256_pq32_up_sturdy",  "superpoint", 256, True,  False),
        ("sp256_pq32_up_st+2pt",  "superpoint", 256, True,  True),
        ("al500_pq32_up_st+2pt",  "aliked",     500, True,  True),
    ]
    for cname, ext, keep, use_st, use_up in configs:
        eyes = Eyes(preserve_aspect=True, extractor=ext)
        st = Sturdy(eyes) if use_st else None
        rng = np.random.default_rng(19)
        res = {c: [] for c in conds}
        fp_sure = 0
        fp_tot = 0
        t0 = time.time()
        maps = {}
        for sname in streets:
            S = V / "public" / sname
            z = np.load(S / "corner_map/depth.npz")
            M, P, K, (w, h) = split(S, "train")
            I = z["index"]; z_depth = z["depth"]
            def points(n, p):
                d = z_depth[n]; H, W = d.shape
                q = d[(p[:, 1] * H / h).astype(int).clip(0, H - 1), (p[:, 0] * W / w).astype(int).clip(0, W - 1)]
                i = I[n]
                x = (np.c_[p, np.ones(len(p))] @ np.linalg.inv(K[i]).T * q[:, None]) @ P[i][:3, :3].T + P[i][:3, 3]
                x[~((q > 1) & (q < 60))] = np.nan
                return x
            mf = OUT / f"boreas_{ext}_{keep}_up_{sname}.npz"
            if not mf.exists():
                build(eyes, det, [M[i] for i in I], P[I], np.median([K[i] for i in I], 0), points, mf, keep=keep)
                quantize_map_file(mf, ext)
            maps[sname] = CornerMap(mf, eyes)

        for si, sname in enumerate(streets):
            S = V / "public" / sname
            cm = maps[sname]
            for c in conds:
                q_files, T_gt, K_gt, _ = split(S, f"test_{c}")
                for idx in range(len(q_files)):
                    im = cv2.imread(str(q_files[idx]))
                    g_cam = noisy_up_cam(T_gt[idx], rng) if use_up else None
                    if st:
                        T_est, n_inl, _ = st.locate(cm, im, K_gt[idx], "lit+more", {}, g_cam=g_cam)
                    else:
                        T_est, n_inl, _ = cm.locate(im, K_gt[idx], g_cam=g_cam)
                    err = float(np.linalg.norm(T_est[:3, 3] - T_gt[idx][:3, 3])) if (T_est is not None and np.isfinite(T_est).all()) else 999.0
                    res[c].append((err, n_inl))
            # 24 wrong-street queries per street (96 total) from next street across conditions
            other = V / "public" / streets[(si + 1) % len(streets)]
            for c in conds:
                q_files, T_gt, K_gt, _ = split(other, f"test_{c}")
                for idx in range(0, min(len(q_files), 12), 2):
                    im = cv2.imread(str(q_files[idx]))
                    g_cam = noisy_up_cam(T_gt[idx], rng) if use_up else None
                    if st:
                        _, n_inl, _ = st.locate(cm, im, K_gt[idx], "lit+more", {}, g_cam=g_cam)
                    else:
                        _, n_inl, _ = cm.locate(im, K_gt[idx], g_cam=g_cam)
                    fp_tot += 1
                    if n_inl >= SURE:
                        fp_sure += 1

        dt = time.time() - t0
        def fmt(c):
            errs = np.array([e for e, _ in res[c]])
            inls = np.array([n for _, n in res[c]])
            lost = 100.0 * float((errs > 5.0).mean())
            sure = 100.0 * float(((errs < 5.0) & (inls >= SURE)).mean())
            med = 100.0 * float(np.median(errs[errs < 5.0])) if (errs < 5.0).any() else 999.0
            return f"{c}:{lost:4.1f}%L/{sure:4.1f}%S/{med:3.0f}cm"
        print(f"  {cname:22s} | " + " | ".join(fmt(c) for c in conds) + f" | FP={fp_sure}/{fp_tot} | {dt:.0f}s", flush=True)
        del eyes; torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# 4. Birmingham Walk (100 unseen intra-walk frames + >10 m away + 100 wrong-street)
# ---------------------------------------------------------------------------
def bench_birmingham():
    from vps.build_map import load_scene_frames
    print("\n================ BIRMINGHAM WALK (100 unseen frames) ================", flush=True)
    fr, o = load_scene_frames(ROOT / "out/birmingham_auto")
    by = {f["frame"]: f for f in fr}
    wh = np.load(ROOT / "out/birmingham_mended/whole.npz")
    frames, C_gt, K_gt = wh["frame"], wh["c2w"], wh["K"]
    H, W = cv2.imread(str(by[int(frames[0])]["path"])).shape[:2]
    fov = float(np.degrees(2 * np.arctan(W / 2.0 / K_gt[0, 0])))

    # Pick 100 evenly spaced unseen frames NOT on the 5 m mapped grid
    pick = np.linspace(15, len(frames) - 16, 100).round().astype(int)
    rng = np.random.default_rng(42)

    candidates = [
        ("legacy_sp256",       ROOT / "out/birmingham_mended/vps_s2",      False),
        ("research_sp256_up",  ROOT / "out/birmingham_mended/vps_s2_res",  True),
        ("commercial_al500",   ROOT / "out/birmingham_mended/vps_s2_comm", True),
    ]
    for label, mdir, use_up in candidates:
        if not (mdir / "index.json").exists():
            print(f"  {label:20s} | SKIPPED ({mdir} not found)", flush=True)
            continue
        T = Tiles(mdir)
        err_all, err_far, ms_all = [], [], []
        fp_sure = 0
        for idx in pick:
            fnum = int(frames[idx])
            im = cv2.imread(str(by[fnum]["path"]))
            Tg = C_gt[idx]
            lat_true = o["lat0"] + Tg[1, 3] / o["ky"]
            lon_true = o["lon0"] + Tg[0, 3] / o["kx"]
            alt_true = o["alt0"] + Tg[2, 3]
            lat_q = lat_true + rng.normal(0, 10.0) / o["ky"]
            lon_q = lon_true + rng.normal(0, 10.0) / o["kx"]
            g_cam = noisy_up_cam(Tg, rng) if use_up else None

            t0 = time.time()
            g, _, n, _ = T.locate(im, lat_q, lon_q, fov, error=40.0, g_cam=g_cam)
            ms_all.append(1000.0 * (time.time() - t0))
            if g is None:
                err_all.append(999.0)
            else:
                de = (g[1] - lon_true) * o["kx"]; dn = (g[0] - lat_true) * o["ky"]; du = g[2] - alt_true
                err_all.append(float(np.sqrt(de * de + dn * dn + du * du)))

            # Far test: hide every mapped view within 10 m of true position
            def allow_far(area, lt=lat_true, ln=lon_true):
                pe = (ln - area.origin[1]) * area.kx; pn = (lt - area.origin[0]) * area.ky
                return np.hypot(area.C[:, 0, 3] - pe, area.C[:, 1, 3] - pn) > 10.0

            gf, _, _, _ = T.locate(im, lat_q, lon_q, fov, error=40.0, allowed=allow_far, g_cam=g_cam)
            if gf is None:
                err_far.append(999.0)
            else:
                de = (gf[1] - lon_true) * o["kx"]; dn = (gf[0] - lat_true) * o["ky"]; du = gf[2] - alt_true
                err_far.append(float(np.sqrt(de * de + dn * dn + du * du)))

            # Wrong-street test: query 250 m away (another street in map)
            lat_w = o["lat0"] + C_gt[(idx + len(frames) // 2) % len(frames)][1, 3] / o["ky"]
            lon_w = o["lon0"] + C_gt[(idx + len(frames) // 2) % len(frames)][0, 3] / o["kx"]
            _, _, nw, _ = T.locate(im, lat_w, lon_w, fov, error=40.0, g_cam=g_cam)
            if nw >= SURE:
                fp_sure += 1

        ea, ef = np.array(err_all), np.array(err_far)
        mb = sum(p.stat().st_size for p in mdir.iterdir() if p.is_file()) / 1e6
        print(
            f"  {label:20s} | all: med {100*np.median(ea):4.1f}cm, <25cm {100*(ea<0.25).mean():5.1f}%, worst {ea.max():.2f}m"
            f" | >10m: med {100*np.median(ef):5.1f}cm, <25cm {100*(ef<0.25).mean():4.1f}%, lost {100*(ef>5).mean():3.0f}%"
            f" | FP={fp_sure}/100 | {np.median(ms_all):.0f}ms | {mb:.1f} MB",
            flush=True,
        )
        del T; torch.cuda.empty_cache()


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("wayspots", "all"): bench_wayspots()
    if what in ("kitti", "all"): bench_kitti()
    if what in ("boreas", "all"): bench_boreas_fair()
    if what in ("birmingham", "all"): bench_birmingham()

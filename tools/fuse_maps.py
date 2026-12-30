"""Confidence-Anchored Multi-Session 3D Map Fusion via Submap Normal-Filtered Point-to-Plane ICP + Anisotropic PGO.

Fuses an incoming mapped session (e.g. an opposite-direction walk or a dashcam trip) onto a
highest-confidence metric anchor map (e.g. ARKit VIO + globally BA'd walk) without suffering from:
  - straight-street sliding (solved via the 6x6 point-to-plane Hessian J^T W J in global PGO),
  - non-rigid intra-trip drift (solved via 40 m local submaps smoothly coupled by odometry edges),
  - cars / foliage / opposite-wall outliers (solved via near-range filtering, PCA normal agreement,
    and IRLS Cauchy/Huber weighting).

Usage:
  python tools/fuse_maps.py ANCHOR_SCENE ANCHOR_WHOLE TARGET_SCENE TARGET_WHOLE OUT_WHOLE [--submap-m 40]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
import schemas
from vps.build_map import enu_projection_scales, load_scene_frames


def extract_static_cloud(
    scene_dir: Path,
    whole_npz: Path,
    ref_origin: Tuple[float, float, float],
    keyframe_m: float = 3.0,
    pix_stride: int = 10,
    min_d: float = 1.8,
    max_d: float = 22.0,
    voxel_m: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict]:
    """Build a near-range static 3D point cloud + PCA surface normals in ref_origin's ENU frame.

    Returns (pts (N,3), normals (N,3), frame_idx_of_pt (N,), cam_c2w_in_ref (F,4,4), meta).
    """
    fr, o = load_scene_frames(scene_dir)
    by = {f["frame"]: f for f in fr}
    z = schemas.Whole.load(whole_npz).model_dump()
    K = z["K"].astype(np.float64)
    C = z["c2w"].astype(np.float64)
    S = z["stretch"].astype(np.float64)
    frames = [by[int(n)] for n in z["frame"]]

    # Shift from scene's ENU origin into ref_origin's ENU frame
    kx, ky = enu_projection_scales(ref_origin[0])
    shift = np.array([
        (o["lon0"] - ref_origin[1]) * kx,
        (o["lat0"] - ref_origin[0]) * ky,
        o["alt0"] - ref_origin[2],
    ], dtype=np.float64)
    C_ref = C.copy()
    C_ref[:, :3, 3] += shift

    # Sample keyframes every keyframe_m metres
    walked = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(C_ref[:, :2, 3], axis=0), axis=1))]
    kf_idx = np.unique(np.searchsorted(walked, np.arange(0.0, max(walked[-1], 0.1), keyframe_m)).clip(0, len(C_ref) - 1))

    H, W = cv2.imread(str(frames[0]["path"])).shape[:2]
    Ki = np.linalg.inv(K)

    pts_list = []
    fidx_list = []
    for fi in kf_idx:
        dmap = frames[fi]["depth"]
        dh, dw = dmap.shape
        # Grid in original image coordinates, skipping top 20% (sky) and bottom 10% (hood/feet)
        ys = np.arange(int(H * 0.20), int(H * 0.90), pix_stride)
        xs = np.arange(int(W * 0.05), int(W * 0.95), pix_stride)
        gx, gy = np.meshgrid(xs, ys)
        u = gx.ravel().astype(np.float64)
        v = gy.ravel().astype(np.float64)
        dv = dmap[(v * dh / H).astype(int).clip(0, dh - 1), (u * dw / W).astype(int).clip(0, dw - 1)] * S[fi]
        ok = np.isfinite(dv) & (dv > min_d) & (dv < max_d)
        if not ok.any():
            continue
        u, v, dv = u[ok], v[ok], dv[ok]
        rays = np.c_[u, v, np.ones(len(u))] @ Ki.T
        pc = rays * dv[:, None]
        pw = pc @ C_ref[fi, :3, :3].T + C_ref[fi, :3, 3]
        # Height filter relative to camera: keep structures from -2.2 m (ground) to +10 m (roofs)
        dz = pw[:, 2] - C_ref[fi, 2, 3]
        ok_z = (dz > -2.2) & (dz < 10.0)
        if ok_z.any():
            pts_list.append(pw[ok_z])
            fidx_list.append(np.full(int(ok_z.sum()), int(fi), dtype=np.int32))

    pts = np.concatenate(pts_list, axis=0)
    fidx = np.concatenate(fidx_list, axis=0)

    # Voxel downsample for uniform spatial density & fast normal estimation
    vox = np.floor(pts / voxel_m).astype(np.int64)
    _, uniq = np.unique(vox, axis=0, return_index=True)
    pts = pts[uniq]
    fidx = fidx[uniq]

    # Estimate PCA surface normals (12-NN) and orient roughly toward viewing camera
    tree = cKDTree(pts)
    _, nn = tree.query(pts, k=min(12, len(pts)), workers=-1)
    neigh = pts[nn]  # (N, k, 3)
    mu = neigh.mean(axis=1, keepdims=True)
    diff = neigh - mu
    cov = np.einsum("nki,nkj->nij", diff, diff) / max(1, neigh.shape[1] - 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    normals = eigvecs[:, :, 0]  # smallest eigenvector
    # Keep only planar/semi-planar static points (reject isotropic foliage/clutter where lambda0/sum > 0.18!)
    planarity = eigvals[:, 0] / np.maximum(eigvals.sum(axis=1), 1e-9)
    planar_mask = planarity < 0.16
    pts = pts[planar_mask]
    normals = normals[planar_mask]
    fidx = fidx[planar_mask]

    # Orient normals toward observing camera
    cam_pos = C_ref[fidx, :3, 3]
    flip = np.sum(normals * (cam_pos - pts), axis=1) < 0
    normals[flip] *= -1.0
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)

    meta = {"shift_to_ref": shift, "origin": o, "walked": walked, "n_frames": len(C_ref)}
    return pts, normals, fidx, C_ref, meta


def point_to_plane_icp(
    src_pts: np.ndarray,
    src_nrm: np.ndarray,
    dst_pts: np.ndarray,
    dst_nrm: np.ndarray,
    dst_tree: cKDTree,
    max_corr_dist: float = 3.5,
    iters: int = 12,
    huber_m: float = 0.40,
    min_normal_dot: float = 0.72,
    allow_double_sided: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Robust IRLS Point-to-Plane ICP with normal filtering.

    Returns (T_4x4 mapping src->dst, H_6x6 anisotropic information matrix J^T W J, stats).
    State ordering of H_6x6 is [rx, ry, rz, tx, ty, tz] centered on src centroid.
    """
    center = src_pts.mean(axis=0)
    P0 = src_pts - center
    T = np.eye(4, dtype=np.float64)  # operates on centered coords: q ~= R @ P0 + t + center
    H_final = np.zeros((6, 6), dtype=np.float64)
    inliers_n = 0
    med_p2pl = float("nan")
    med_p2pt = float("nan")

    for it in range(iters):
        R, t = T[:3, :3], T[:3, 3]
        Pw = P0 @ R.T + t + center
        Nw = src_nrm @ R.T
        dists, idx = dst_tree.query(Pw, workers=-1)
        # Tighten radius smoothly over iterations
        rad = max_corr_dist if it < 3 else min(max_corr_dist, 2.0)
        ndot = np.sum(Nw * dst_nrm[idx], axis=1)
        ok_n = (np.abs(ndot) >= min_normal_dot) if allow_double_sided else (ndot >= min_normal_dot)
        mask = (dists < rad) & ok_n
        inliers_n = int(mask.sum())
        if inliers_n < 80:
            return np.eye(4), np.zeros((6, 6)), {"ok": False, "inliers": inliers_n}

        p = Pw[mask] - center  # current transformed points around center
        q = dst_pts[idx[mask]] - center
        n = dst_nrm[idx[mask]]
        r = np.sum(n * (p - q), axis=1)  # signed point-to-plane residual

        # Cauchy / Tukey-like robust IRLS weight (strong outlier rejection for moved cars/hedges)
        w = 1.0 / (1.0 + (r / huber_m) ** 2)
        # Jacobian of n^T (exp([dw]x) p + dt - q) wrt [dw(3), dt(3)]:
        # d/dw = (p x n)^T, d/dt = n^T
        pxn = np.cross(p, n)
        J = np.hstack([pxn, n])  # (M, 6)
        Jw = J * w[:, None]
        H = Jw.T @ J
        g = Jw.T @ r

        # Damped Gauss-Newton step
        damp = np.diag([2.0, 2.0, 2.0, 0.5, 0.5, 0.5])
        step = -np.linalg.solve(H + damp, g)
        dR = Rotation.from_rotvec(step[:3]).as_matrix()
        dt = step[3:6]
        # Update T: p_new = dR @ (R @ P0 + t) + dt
        T[:3, :3] = dR @ R
        T[:3, 3] = dR @ t + dt
        H_final = H
        med_p2pl = float(np.median(np.abs(r)))
        med_p2pt = float(np.median(dists[mask]))
        if np.linalg.norm(step[:3]) < 1e-4 and np.linalg.norm(step[3:]) < 1e-3:
            break

    # Convert centered T to world-frame T_world: x_dst = R @ (x_src - c) + t + c = R @ x_src + (t + c - R @ c)
    T_world = np.eye(4, dtype=np.float64)
    T_world[:3, :3] = T[:3, :3]
    T_world[:3, 3] = T[:3, 3] + center - T[:3, :3] @ center

    # Normalize H_final by point count -> effective information matrix for PGO
    # Scale so well-constrained directions have sigma ~ 0.15 m, poorly constrained (e.g. corridor axis) stay loose!
    eff_info = H_final / max(1.0, float(inliers_n)) * 40.0
    # Compute translational eigenvalues to report corridor observability
    eig_t = np.linalg.eigvalsh(H_final[3:, 3:]) / max(1.0, float(inliers_n))
    return T_world, eff_info, {
        "ok": True,
        "inliers": inliers_n,
        "inlier_frac": round(inliers_n / max(1, len(src_pts)), 3),
        "med_p2pl_cm": round(100.0 * med_p2pl, 1),
        "med_p2pt_cm": round(100.0 * med_p2pt, 1),
        "center": center,
        "eig_t_min_max": [round(float(eig_t[0]), 3), round(float(eig_t[2]), 3)],
    }


def coarse_submap_bev_shift(
    src_pts: np.ndarray,
    src_nrm: np.ndarray,
    anc_pts: np.ndarray,
    anc_nrm: np.ndarray,
    search_m: float = 16.0,
    res: float = 0.5,
) -> tuple[np.ndarray, float]:
    """2D BEV vertical-wall FFT cross-correlation over +-`search_m` to recover large along/cross-street drift before ICP.

    Returns (shift_xy (2,) in metres to add to src_pts[:, :2], peak-to-median SNR).
    """
    ws = src_pts[np.abs(src_nrm[:, 2]) < 0.5, :2]
    if len(ws) < 40:
        return np.zeros(2, dtype=np.float64), 0.0
    pad = search_m + 20.0
    lo_xy, hi_xy = ws.min(0) - pad, ws.max(0) + pad
    in_box = (
        (np.abs(anc_nrm[:, 2]) < 0.5)
        & (anc_pts[:, 0] >= lo_xy[0]) & (anc_pts[:, 0] <= hi_xy[0])
        & (anc_pts[:, 1] >= lo_xy[1]) & (anc_pts[:, 1] <= hi_xy[1])
    )
    wa = anc_pts[in_box, :2]
    if len(wa) < 40:
        return np.zeros(2, dtype=np.float64), 0.0

    W = 1 << max(6, int(np.ceil((hi_xy[0] - lo_xy[0]) / res)) - 1).bit_length()
    H = 1 << max(6, int(np.ceil((hi_xy[1] - lo_xy[1]) / res)) - 1).bit_length()

    def raster(xy: np.ndarray) -> np.ndarray:
        g = np.zeros((H, W), dtype=np.float32)
        ix = np.clip(((xy[:, 0] - lo_xy[0]) / res).astype(int), 0, W - 1)
        iy = np.clip(((xy[:, 1] - lo_xy[1]) / res).astype(int), 0, H - 1)
        np.add.at(g, (iy, ix), 1.0)
        return np.minimum(g, 4.0)

    ga, gb = raster(wa), raster(ws)
    corr = np.fft.irfft2(np.fft.rfft2(ga) * np.conj(np.fft.rfft2(gb)), s=(H, W))
    r = int(round(search_m / res))
    ys = np.arange(-r, r + 1) % H
    xs = np.arange(-r, r + 1) % W
    patch = corr[np.ix_(ys, xs)]
    # Circular mask of radius `search_m`
    gy, gx = np.ogrid[-r : r + 1, -r : r + 1]
    valid = (gx * gx + gy * gy) <= r * r
    vals = np.where(valid, patch, -1.0)
    flat_idx = int(np.argmax(vals))
    py, px = divmod(flat_idx, vals.shape[1])
    peak = float(vals[py, px])
    med = float(np.median(patch[valid])) if valid.any() else 0.0
    snr = peak / max(med, 1.0)
    dx, dy = (px - r) * res, (py - r) * res
    return np.array([dx, dy], dtype=np.float64), snr


def fuse_target_to_anchor(
    anchor_scene: Path,
    anchor_whole: Path,
    target_scene: Path,
    target_whole: Path,
    out_whole: Path,
    submap_m: float = 40.0,
    max_corr_dist: float = 4.0,
    coarse_search_m: float = 16.0,
) -> Dict:
    t0 = time.time()
    _, o_anc = load_scene_frames(anchor_scene)
    ref_origin = (o_anc["lat0"], o_anc["lon0"], o_anc["alt0"])

    print(f"[Fuse] Extracting planar static anchor cloud from {anchor_scene.name}...", flush=True)
    anc_pts, anc_nrm, _, anc_C, anc_meta = extract_static_cloud(anchor_scene, anchor_whole, ref_origin)
    print(f"  Anchor: {len(anc_pts):,} static planar pts ({len(anc_C)} frames, {anc_meta['walked'][-1]:.0f} m)", flush=True)

    print(f"[Fuse] Extracting planar static target cloud from {target_scene.name}...", flush=True)
    tgt_pts, tgt_nrm, tgt_fidx, tgt_C, tgt_meta = extract_static_cloud(target_scene, target_whole, ref_origin)
    print(f"  Target: {len(tgt_pts):,} static planar pts ({len(tgt_C)} frames, {tgt_meta['walked'][-1]:.0f} m)", flush=True)

    anc_tree = cKDTree(anc_pts)

    # Measure BEFORE alignment surface error on overlap points (<4m)
    d_before, idx_b = anc_tree.query(tgt_pts, workers=-1)
    ov_b = (d_before < max_corr_dist) & (np.abs(np.sum(tgt_nrm * anc_nrm[idx_b], axis=1)) > 0.72)
    p2pl_before = np.abs(np.sum(anc_nrm[idx_b[ov_b]] * (tgt_pts[ov_b] - anc_pts[idx_b[ov_b]]), axis=1))
    before_stats = {
        "overlap_pts": int(ov_b.sum()),
        "med_p2pt_cm": round(100.0 * float(np.median(d_before[ov_b])), 1) if ov_b.any() else None,
        "p90_p2pt_cm": round(100.0 * float(np.percentile(d_before[ov_b], 90)), 1) if ov_b.any() else None,
        "med_p2pl_cm": round(100.0 * float(np.median(p2pl_before)), 1) if ov_b.any() else None,
        "p90_p2pl_cm": round(100.0 * float(np.percentile(p2pl_before, 90)), 1) if ov_b.any() else None,
    }
    print(f"  BEFORE fusion ({before_stats['overlap_pts']:,} overlap pts): med_p2pl={before_stats['med_p2pl_cm']} cm (p90 {before_stats['p90_p2pl_cm']} cm), med_p2pt={before_stats['med_p2pt_cm']} cm", flush=True)

    # Partition target trajectory into stiff submap_m segments
    walked = tgt_meta["walked"]
    total_m = float(walked[-1])
    n_sub = max(1, int(round(total_m / submap_m)))
    edges_m = np.linspace(0.0, total_m + 1e-6, n_sub + 1)
    sub_frame_ranges = []
    for k in range(n_sub):
        fs = np.flatnonzero((walked >= edges_m[k]) & (walked < edges_m[k + 1]))
        if len(fs):
            sub_frame_ranges.append((int(fs[0]), int(fs[-1]) + 1))
    M = len(sub_frame_ranges)

    # Run Coarse BEV wall alignment (if needed) + Point-to-Plane ICP per submap against the anchor cloud
    sub_icp = []  # (m, T_icp, L_info (6x6 sqrt), center (3,), stats)
    sub_centers = []
    max_shift_m = max(5.0, coarse_search_m + 4.0) if coarse_search_m > 0 else 5.0
    for m, (s, e) in enumerate(sub_frame_ranges):
        p_mask = (tgt_fidx >= s) & (tgt_fidx < e)
        sc = tgt_C[s:e, :3, 3].mean(axis=0)
        sub_centers.append(sc)
        if p_mask.sum() < 120:
            continue
        sp, sn = tgt_pts[p_mask], tgt_nrm[p_mask]
        T_m, info_m, st = point_to_plane_icp(
            sp, sn, anc_pts, anc_nrm, anc_tree,
            max_corr_dist=max_corr_dist, iters=12, huber_m=0.40,
        )
        # If local ICP had weak overlap or large residual, run coarse 2D BEV wall FFT over +-coarse_search_m first!
        if coarse_search_m > 0 and (not st.get("ok") or st["inliers"] < 400 or st.get("med_p2pl_cm", 999.0) > 25.0):
            shift_xy, snr = coarse_submap_bev_shift(sp, sn, anc_pts, anc_nrm, search_m=coarse_search_m)
            if snr >= 2.2 and np.linalg.norm(shift_xy) > 0.4:
                T_c = np.eye(4, dtype=np.float64)
                T_c[:2, 3] = shift_xy
                sp_shifted = sp + np.array([shift_xy[0], shift_xy[1], 0.0])
                T_r, info_r, st_r = point_to_plane_icp(
                    sp_shifted, sn, anc_pts, anc_nrm, anc_tree,
                    max_corr_dist=max_corr_dist, iters=12, huber_m=0.40,
                )
                # A far shift must fit more of the walls, not only fit fewer of them more closely: similar house fronts repeat
                if st_r.get("ok") and (not st.get("ok") or (st_r["inliers"] > st["inliers"] * 1.15 and st_r["med_p2pl_cm"] <= st.get("med_p2pl_cm", 999.0) * 1.1)):
                    T_m = T_r @ T_c
                    info_m = info_r
                    st = {**st_r, "center": st_r["center"] - np.array([shift_xy[0], shift_xy[1], 0.0])}
        # Reject implausible large jumps or rotations as non-overlapping/ambiguous
        dt_norm = float(np.linalg.norm(T_m[:3, 3] + T_m[:3, :3] @ st.get("center", sc) - st.get("center", sc))) if st.get("ok") else 999.0
        ang_deg = float(np.degrees(np.linalg.norm(Rotation.from_matrix(T_m[:3, :3]).as_rotvec()))) if st.get("ok") else 999.0
        if st.get("ok") and dt_norm < max_shift_m and ang_deg < 12.0 and st["inliers"] >= 150:
            # Square-root information factor L via eigendecomposition (handles anisotropic corridor directions!)
            ev, V = np.linalg.eigh(0.5 * (info_m + info_m.T))
            L_info = V @ np.diag(np.sqrt(np.maximum(ev, 0.0))) @ V.T
            sub_icp.append((m, T_m, L_info, st["center"], st))
            if m % 5 == 0 or m == M - 1:
                print(f"    Submap {m+1:2d}/{M}: inl={st['inliers']:4d} p2pl={st['med_p2pl_cm']:4.1f}cm shift={dt_norm:.2f}m rot={ang_deg:.2f}° eig_t={st['eig_t_min_max']}", flush=True)

    print(f"  Accepted {len(sub_icp)}/{M} submap anisotropic ICP factors", flush=True)

    # Global Pose Graph Optimization over per-submap 6-DoF SE(3) corrections (centered at sub_centers[m])
    # Each submap m has correction (rv_m, dt_m) applied around sub_centers[m]: x' = R_m (x - c_m) + dt_m + c_m
    x0 = np.zeros(6 * M, dtype=np.float64)
    # Warm-start from accepted ICP transforms
    for m, T_m, _, c_m, _ in sub_icp:
        x0[6 * m : 6 * m + 3] = Rotation.from_matrix(T_m[:3, :3]).as_rotvec()
        x0[6 * m + 3 : 6 * m + 6] = T_m[:3, :3] @ c_m + T_m[:3, 3] - c_m

    # Precompute boundary points between consecutive submaps (m, m+1)
    boundaries = []
    for m in range(M - 1):
        b_idx = sub_frame_ranges[m][1] - 1
        boundaries.append((m, m + 1, tgt_C[b_idx, :3, 3]))

    def apply_sub(rv, dt, c, pt):
        R = Rotation.from_rotvec(rv).as_matrix()
        return R @ (pt - c) + dt + c

    def residuals(x):
        res = []
        # 1. Anisotropic ICP factors (weighted by sqrt(J^T W J) -> tight perpendicular to walls, loose along corridor!)
        for m, T_icp, L_info, c_icp, _ in sub_icp:
            rv = x[6 * m : 6 * m + 3]
            dt = x[6 * m + 3 : 6 * m + 6]
            R_m = Rotation.from_rotvec(rv).as_matrix()
            # Current transform evaluated at c_icp
            t_cur_at_icp = R_m @ (c_icp - sub_centers[m]) + dt + sub_centers[m] - c_icp
            t_icp_at_icp = T_icp[:3, :3] @ c_icp + T_icp[:3, 3] - c_icp
            dR = R_m @ T_icp[:3, :3].T
            err_6 = np.r_[Rotation.from_matrix(dR).as_rotvec(), t_cur_at_icp - t_icp_at_icp]
            res.append(L_info @ err_6)

        # 2. High-stiffness intra-trip VIO/BA continuity edges between consecutive submaps (m, m+1)
        for m, mp, p_b in boundaries:
            rv0, dt0 = x[6 * m : 6 * m + 3], x[6 * m + 3 : 6 * m + 6]
            rv1, dt1 = x[6 * mp : 6 * mp + 3], x[6 * mp + 3 : 6 * mp + 6]
            p0 = apply_sub(rv0, dt0, sub_centers[m], p_b)
            p1 = apply_sub(rv1, dt1, sub_centers[mp], p_b)
            # Strong continuity weight (sigma ~ 3 cm translation, 0.3 deg rotation) to prevent tearing VIO!
            res.append((p0 - p1) * 18.0)
            R0 = Rotation.from_rotvec(rv0).as_matrix()
            R1 = Rotation.from_rotvec(rv1).as_matrix()
            res.append(Rotation.from_matrix(R0 @ R1.T).as_rotvec() * 90.0)

        # 3. Mild gauge regularization toward initial OSM/GPS alignment on non-overlapping submaps
        res.append(x * 0.25)
        return np.concatenate(res)

    # Build exact Jacobian sparsity mask (each factor only depends on 1 or 2 submaps -> ~20x faster TRF solve)
    n_res = 6 * len(sub_icp) + 6 * len(boundaries) + 6 * M
    from scipy.sparse import lil_matrix
    sparsity = lil_matrix((n_res, 6 * M), dtype=int)
    row = 0
    for m, _, _, _, _ in sub_icp:
        sparsity[row : row + 6, 6 * m : 6 * m + 6] = 1
        row += 6
    for m, mp, _ in boundaries:
        sparsity[row : row + 6, 6 * m : 6 * m + 6] = 1
        sparsity[row : row + 6, 6 * mp : 6 * mp + 6] = 1
        row += 6
    for i in range(6 * M):
        sparsity[row + i, i] = 1

    sol = least_squares(residuals, x0, method="trf", jac_sparsity=sparsity, loss="soft_l1", f_scale=0.5, max_nfev=250)

    # Convert each submap's solved correction into a world-frame SE(3) matrix T_corr[m]
    sub_T = []
    sub_mid_m = []
    for m in range(M):
        rv = sol.x[6 * m : 6 * m + 3]
        dt = sol.x[6 * m + 3 : 6 * m + 6]
        R = Rotation.from_rotvec(rv).as_matrix()
        c = sub_centers[m]
        Tm = np.eye(4, dtype=np.float64)
        Tm[:3, :3] = R
        Tm[:3, 3] = dt + c - R @ c
        sub_T.append(Tm)
        s, e = sub_frame_ranges[m]
        sub_mid_m.append(float(0.5 * (walked[s] + walked[e - 1])))
    sub_mid_m = np.array(sub_mid_m)

    # Smoothly interpolate SE(3) correction across every frame of target_whole
    z_orig = schemas.Whole.load(target_whole).model_dump()
    C_orig_ref = tgt_C.copy()
    C_fused_ref = np.zeros_like(C_orig_ref)
    frame_T = np.zeros((len(C_orig_ref), 4, 4), dtype=np.float64)

    for i in range(len(C_orig_ref)):
        wi = float(walked[i])
        if wi <= sub_mid_m[0] or M == 1:
            Ti = sub_T[0]
        elif wi >= sub_mid_m[-1]:
            Ti = sub_T[-1]
        else:
            k = int(np.searchsorted(sub_mid_m, wi)) - 1
            k = max(0, min(M - 2, k))
            alpha = (wi - sub_mid_m[k]) / max(1e-6, sub_mid_m[k + 1] - sub_mid_m[k])
            Ti = np.eye(4, dtype=np.float64)
            Ti[:3, 3] = (1.0 - alpha) * sub_T[k][:3, 3] + alpha * sub_T[k + 1][:3, 3]
            rots = Rotation.from_matrix(np.stack([sub_T[k][:3, :3], sub_T[k + 1][:3, :3]], axis=0))
            Ti[:3, :3] = Slerp([0.0, 1.0], rots)([alpha]).as_matrix()[0]
        frame_T[i] = Ti
        C_fused_ref[i] = Ti @ C_orig_ref[i]

    # Transform target points with frame_T to measure AFTER surface alignment error!
    R_p = frame_T[tgt_fidx, :3, :3]
    t_p = frame_T[tgt_fidx, :3, 3]
    tgt_pts_after = np.einsum("nij,nj->ni", R_p, tgt_pts) + t_p
    tgt_nrm_after = np.einsum("nij,nj->ni", R_p, tgt_nrm)

    d_after, idx_a = anc_tree.query(tgt_pts_after, workers=-1)
    ov_a = (d_after < max_corr_dist) & (np.abs(np.sum(tgt_nrm_after * anc_nrm[idx_a], axis=1)) > 0.72)
    p2pl_after = np.abs(np.sum(anc_nrm[idx_a[ov_a]] * (tgt_pts_after[ov_a] - anc_pts[idx_a[ov_a]]), axis=1))
    after_stats = {
        "overlap_pts": int(ov_a.sum()),
        "med_p2pt_cm": round(100.0 * float(np.median(d_after[ov_a])), 1) if ov_a.any() else None,
        "p90_p2pt_cm": round(100.0 * float(np.percentile(d_after[ov_a], 90)), 1) if ov_a.any() else None,
        "med_p2pl_cm": round(100.0 * float(np.median(p2pl_after)), 1) if ov_a.any() else None,
        "p90_p2pl_cm": round(100.0 * float(np.percentile(p2pl_after, 90)), 1) if ov_a.any() else None,
    }

    # Check VIO step preservation (no tearing!)
    s_orig = np.linalg.norm(np.diff(C_orig_ref[:, :3, 3], axis=0), axis=1)
    s_fused = np.linalg.norm(np.diff(C_fused_ref[:, :3, 3], axis=0), axis=1)
    step_change_pct = float(100.0 * np.median(np.abs(s_fused - s_orig) / np.maximum(s_orig, 0.05)))
    shift_applied = np.linalg.norm(C_fused_ref[:, :3, 3] - C_orig_ref[:, :3, 3], axis=1)

    print(f"  AFTER  fusion ({after_stats['overlap_pts']:,} overlap pts): med_p2pl={after_stats['med_p2pl_cm']} cm (p90 {after_stats['p90_p2pl_cm']} cm), med_p2pt={after_stats['med_p2pt_cm']} cm", flush=True)
    print(f"  Trajectory correction: med={np.median(shift_applied):.2f} m, max={np.max(shift_applied):.2f} m | VIO step distortion med={step_change_pct:.2f}% | {time.time()-t0:.1f}s", flush=True)

    # Shift back from ref_origin into target_scene's own ENU frame and save schemas.Whole!
    C_out = C_fused_ref.copy()
    C_out[:, :3, 3] -= tgt_meta["shift_to_ref"]
    out_whole.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_whole,
        frame=z_orig["frame"],
        c2w=C_out,
        K=z_orig["K"],
        stretch=z_orig["stretch"],
    )
    schemas.Whole.load(out_whole)  # validate strict schema!

    return {
        "target": target_scene.name,
        "n_submaps": M,
        "n_icp_accepted": len(sub_icp),
        "before": before_stats,
        "after": after_stats,
        "med_shift_m": round(float(np.median(shift_applied)), 2),
        "max_shift_m": round(float(np.max(shift_applied)), 2),
        "vio_step_distortion_pct": round(step_change_pct, 2),
        "elapsed_s": round(time.time() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("anchor_scene", type=Path)
    ap.add_argument("anchor_whole", type=Path)
    ap.add_argument("target_scene", type=Path)
    ap.add_argument("target_whole", type=Path)
    ap.add_argument("out_whole", type=Path)
    ap.add_argument("--submap-m", type=float, default=40.0)
    ap.add_argument("--max-dist", type=float, default=4.0)
    ap.add_argument("--coarse-search-m", type=float, default=16.0)
    args = ap.parse_args()
    res = fuse_target_to_anchor(
        args.anchor_scene, args.anchor_whole, args.target_scene, args.target_whole, args.out_whole,
        submap_m=args.submap_m, max_corr_dist=args.max_dist, coarse_search_m=args.coarse_search_m,
    )
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()

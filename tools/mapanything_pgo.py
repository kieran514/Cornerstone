"""Zero-training Submap SE(3) Pose Graph Optimization with 3D Point-to-Plane ICP Loop Closures.

Closes the gap between Apache-2.0 MapAnything and non-commercial LoopMap on long multi-turn
sequences (e.g. Boreas 300, 400 m 180-deg out-and-back U-turn) WITHOUT training a single weight:

  1. Independent pose-free local submaps (MapAnything-Apache on 40-frame windows, images + K only).
  2. Dense near-range planar 3D pointcloud + PCA surface normal extraction per submap directly from
     MapAnything's metric depth predictions (rejecting sky, far noise, and isotropic foliage).
  3. Odometry-proximity revisit detection -> works for BOTH 0-deg same-direction AND 180-deg
     opposite-direction revisits (where DINOv2 / 2D keypoints fail!).
  4. Anisotropic Point-to-Plane ICP (with Cauchy IRLS + normal consistency + 6x6 Hessian J^T W J)
     between overlapping submaps -> exact lateral/vertical/orientation loop constraints without
     straight-corridor sliding!
  5. Global Huber-weighted SE(3) Pose Graph Optimization (preserving MapAnything's metric scale)
     + smooth SE(3) overlap blending + global local_ba.py refinement.
  6. Idea #2 Bad-Pose Stress Test: naive prior-pose conditioning vs kinematically gated Huber PGO
     under clean VIO and severely corrupted priors (15 m / 30 deg outlier spikes).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]

from mapanything.models import MapAnything
from mapanything_loop import (
    apply_sim3_to_c2w,
    infer_chunk,
    median_K,
    robust_align_c2w,
    save_init_npz,
    scale_K_to_orig,
    score_boreas,
)
from fuse_maps import point_to_plane_icp


# ---------------------------------------------------------------------------
# Submap 3D pointcloud + PCA normals from MapAnything depth
# ---------------------------------------------------------------------------

def submap_planar_cloud(
    c2w: np.ndarray,
    deps: np.ndarray,
    K_net: np.ndarray,
    net_hw: Tuple[int, int],
    frame_stride: int = 2,
    pix_stride: int = 8,
    min_d: float = 2.0,
    max_d: float = 28.0,
    voxel_m: float = 0.30,
) -> Tuple[np.ndarray, np.ndarray]:
    """Unproject a submap's MapAnything depth maps into a clean planar 3D cloud + PCA normals."""
    H, W = net_hw
    dh, dw = deps.shape[1], deps.shape[2]
    Ki = np.linalg.inv(K_net)
    ys = np.arange(int(dh * 0.18), int(dh * 0.88), pix_stride)
    xs = np.arange(int(dw * 0.05), int(dw * 0.95), pix_stride)
    gx, gy = np.meshgrid(xs, ys)
    u = (gx.ravel() + 0.5) * (W / dw)
    v = (gy.ravel() + 0.5) * (H / dh)
    rays_all = np.c_[u, v, np.ones(len(u))] @ Ki.T

    pts_list = []
    cam_list = []
    for i in range(0, len(c2w), frame_stride):
        dv = deps[i, gy.ravel(), gx.ravel()].astype(np.float64)
        ok = np.isfinite(dv) & (dv > min_d) & (dv < max_d)
        if not ok.any():
            continue
        pc = rays_all[ok] * dv[ok, None]
        pw = pc @ c2w[i, :3, :3].T + c2w[i, :3, 3]
        # Keep points within reasonable height band around camera
        cam_p = c2w[i, :3, 3]
        # Camera +Y is down in OpenCV, so vertical axis relative to camera: use projection onto camera up (-Y)
        up_vec = -c2w[i, :3, 1]
        dz = np.sum((pw - cam_p) * up_vec, axis=1)
        ok_z = (dz > -2.5) & (dz < 10.0)
        if ok_z.any():
            pts_list.append(pw[ok_z])
            cam_list.append(np.repeat(cam_p[None], int(ok_z.sum()), axis=0))

    pts = np.concatenate(pts_list, axis=0)
    cams = np.concatenate(cam_list, axis=0)

    # Voxel downsample
    vox = np.floor(pts / voxel_m).astype(np.int64)
    _, uniq = np.unique(vox, axis=0, return_index=True)
    pts, cams = pts[uniq], cams[uniq]

    # PCA surface normals (12-NN) & planarity filter (rejects chaotic tree leaves)
    tree = cKDTree(pts)
    _, nn = tree.query(pts, k=min(12, len(pts)), workers=-1)
    neigh = pts[nn]
    diff = neigh - neigh.mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", diff, diff) / max(1, neigh.shape[1] - 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    normals = eigvecs[:, :, 0]
    planar = (eigvals[:, 0] / np.maximum(eigvals.sum(axis=1), 1e-9)) < 0.16
    pts, normals, cams = pts[planar], normals[planar], cams[planar]
    flip = np.sum(normals * (cams - pts), axis=1) < 0
    normals[flip] *= -1.0
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
    return pts, normals


def blend_c2w(T1: np.ndarray, T2: np.ndarray, w2: float) -> np.ndarray:
    out = np.eye(4, dtype=np.float64)
    out[:3, 3] = (1.0 - w2) * T1[:3, 3] + w2 * T2[:3, 3]
    rots = Rotation.from_matrix(np.stack([T1[:3, :3], T2[:3, :3]], axis=0))
    out[:3, :3] = Slerp([0.0, 1.0], rots)([float(np.clip(w2, 0.0, 1.0))]).as_matrix()[0]
    return out


# ---------------------------------------------------------------------------
# Global SE(3) Pose Graph Optimization with Anisotropic 3D ICP Loop Factors
# ---------------------------------------------------------------------------

def solve_submap_se3_pgo(
    sub_init_c2w: List[np.ndarray],
    sub_ranges: List[Tuple[int, int]],
    icp_loops: List[Tuple[int, int, np.ndarray, np.ndarray, np.ndarray]],  # (a, b, T_a_from_b_corr, L_info, center_b)
    prior_anchors: Optional[List[Tuple[int, np.ndarray, np.ndarray, float]]] = None,
) -> List[np.ndarray]:
    """Optimize per-submap 6-DoF SE(3) corrections T_corr[m] applied on top of chained init poses.

    All submaps start already chained in one rough global frame (sub_init_c2w[m]).
    T_corr[m] is parameterized as (rv_m, dt_m) around sub_centers[m] so optimization is perfectly conditioned.
    """
    M = len(sub_init_c2w)
    sub_centers = [c[:, :3, 3].mean(axis=0) for c in sub_init_c2w]

    # Precompute overlap frames between consecutive submaps
    ov_pairs = []
    for m in range(M - 1):
        s0, e0 = sub_ranges[m]
        s1, e1 = sub_ranges[m + 1]
        ov = sorted(set(range(s0, e0)) & set(range(s1, e1)))
        ia = np.array([f - s0 for f in ov], dtype=int)
        ib = np.array([f - s1 for f in ov], dtype=int)
        ov_pairs.append((m, m + 1, sub_init_c2w[m][ia, :3, 3], sub_init_c2w[m + 1][ib, :3, 3], sub_init_c2w[m][ia, :3, :3], sub_init_c2w[m + 1][ib, :3, :3]))

    fix_zero = prior_anchors is None or len(prior_anchors) == 0
    free_ids = list(range(1 if fix_zero else 0, M))
    x0 = np.zeros(6 * len(free_ids), dtype=np.float64)

    def unpack(x):
        Ts = [None] * M
        if fix_zero:
            Ts[0] = (np.eye(3), np.zeros(3))
        for k, m in enumerate(free_ids):
            rv = x[6 * k : 6 * k + 3]
            dt = x[6 * k + 3 : 6 * k + 6]
            R = Rotation.from_rotvec(rv).as_matrix()
            c = sub_centers[m]
            # World-frame SE(3): x' = R @ (x - c) + dt + c = R @ x + (dt + c - R @ c)
            Ts[m] = (R, dt + c - R @ c)
        return Ts

    def residuals(x):
        Ts = unpack(x)
        res = []
        # 1. Consecutive submap SE(3) overlap continuity
        for a, b, Ca, Cb, Ra, Rb in ov_pairs:
            R_a, t_a = Ts[a]
            R_b, t_b = Ts[b]
            Pa = Ca @ R_a.T + t_a
            Pb = Cb @ R_b.T + t_b
            res.append(((Pa - Pb) * 2.0).ravel())
            # Rotation consistency across overlap frames
            dR = np.einsum("ij,njk,nkl,ml->nim", R_a, Ra, np.swapaxes(Rb, 1, 2), R_b) - np.eye(3)[None]
            res.append((dR * 8.0).ravel())

        # 2. Anisotropic 3D Point-to-Plane ICP Loop-Closure factors (a <- b):
        # Measurement says: in submap a's init frame, point x_b maps to T_icp(x_b).
        # After corrections T_a and T_b: T_a(T_icp(x_b)) should equal T_b(x_b),
        # i.e. relative error E = T_a^-1 @ T_b @ T_icp^-1 evaluated at center_b (weighted by sqrt(J^T W J)!)
        for a, b, T_icp, L_info, c_b in icp_loops:
            R_a, t_a = Ts[a]
            R_b, t_b = Ts[b]
            # Transform of b into a's corrected frame:
            # T_pred = inv(T_a) @ T_b
            R_pred = R_a.T @ R_b
            t_pred = R_a.T @ (t_b - t_a)
            # Compare against T_icp at c_b:
            p_pred = R_pred @ c_b + t_pred
            p_meas = T_icp[:3, :3] @ c_b + T_icp[:3, 3]
            dR = R_pred @ T_icp[:3, :3].T
            err_6 = np.r_[Rotation.from_matrix(dR).as_rotvec(), p_pred - p_meas]
            res.append(L_info @ err_6)

        # 3. Optional gated prior anchors (Idea #2)
        if prior_anchors:
            for m, idx_m, xyz_gt, w_p in prior_anchors:
                R_m, t_m = Ts[m]
                Pm = sub_init_c2w[m][idx_m, :3, 3] @ R_m.T + t_m
                res.append(((Pm - xyz_gt) * w_p).ravel())

        return np.concatenate(res)

    sol = least_squares(residuals, x0, method="trf", loss="soft_l1", f_scale=0.6, max_nfev=300)
    Ts = unpack(sol.x)
    out = []
    for R, t in Ts:
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = R
        T[:3, 3] = t
        out.append(T)
    return out


# ---------------------------------------------------------------------------
# End-to-End Pose-Free Submaps + 3D ICP Loop Closures + SE(3) PGO
# ---------------------------------------------------------------------------

def run_submap_icp_pgo(
    model: MapAnything,
    img_paths: Sequence[Path],
    orig_hw: Tuple[int, int],
    window: int = 40,
    overlap: int = 12,
    prior_c2w: Optional[np.ndarray] = None,
    prior_mode: str = "none",  # "none", "naive_cond", "gated_pgo"
    cached_posefree: Optional[Dict] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict]:
    N = len(img_paths)
    step = max(1, window - overlap)
    starts = list(range(0, max(1, N - overlap), step))
    if starts[-1] + window < N:
        starts.append(max(0, N - window))
    starts = sorted(set(starts))
    ranges = [(s, min(N, s + window)) for s in starts]
    M = len(ranges)

    # Kinematic pre-filter on external prior_c2w in gated_pgo mode
    valid_prior = None
    if prior_c2w is not None and prior_mode == "gated_pgo":
        C_p = prior_c2w[:, :3, 3]
        steps_p = np.linalg.norm(np.diff(C_p, axis=0), axis=1)
        med_step = max(float(np.median(steps_p)), 0.1)
        ok = np.ones(N, dtype=bool)
        for i in range(N):
            sp = steps_p[i - 1] if i > 0 else steps_p[0]
            sn = steps_p[i] if i < N - 1 else steps_p[-1]
            if max(sp, sn) > 3.0 * med_step:
                ok[i] = False
            elif 0 < i < N - 1 and np.linalg.norm(C_p[i] - 0.5 * (C_p[i - 1] + C_p[i + 1])) > 2.2 * med_step:
                ok[i] = False
        for i in range(1, N - 1):
            if not ok[i]:
                continue
            a1 = np.degrees(np.arccos(np.clip((np.trace(prior_c2w[i - 1, :3, :3].T @ prior_c2w[i, :3, :3]) - 1) / 2, -1, 1)))
            a2 = np.degrees(np.arccos(np.clip((np.trace(prior_c2w[i, :3, :3].T @ prior_c2w[i + 1, :3, :3]) - 1) / 2, -1, 1)))
            if max(a1, a2) > 25.0:
                ok[i] = False
        valid_prior = ok
        print(f"  [Kinematic Gate] kept {ok.sum()}/{N} prior frames (rejected {(~ok).sum()} outlier spikes)", flush=True)

    if cached_posefree and "sub_init_c2w" in cached_posefree and prior_mode != "naive_cond":
        sub_init_c2w = cached_posefree["sub_init_c2w"]
        sub_deps = cached_posefree["sub_deps"]
        K_global = cached_posefree["K_global"]
        net_hw = cached_posefree["net_hw"]
        icp_loops = cached_posefree["icp_loops"]
        loop_log = cached_posefree["loop_log"]
    else:
        sub_c2w, sub_deps, Ks_all = [], [], []
        K_global = None
        net_hw = None
        sub_init_c2w = []
        for m, (s, e) in enumerate(ranges):
            sub_paths = img_paths[s:e]
            anchor_poses = None
            if prior_c2w is not None and prior_mode == "naive_cond":
                anchor_poses = {k: prior_c2w[s + k] for k in range(0, e - s, 4)}
                anchor_poses[0] = prior_c2w[s]
            elif m > 0:
                # Self-anchored streaming (100% free of external priors!): feed previous submap's overlap poses
                # into MapAnything so the initial chain stays near ~4 m / <5 deg across the 180-deg U-turn!
                s0, e0 = ranges[m - 1]
                ov = sorted(set(range(s0, e0)) & set(range(s, e)))
                if ov and ov[0] == s:
                    anchor_poses = {f - s: sub_init_c2w[m - 1][f - s0] for f in ov}
            c2w, Ks, deps, net_hw = infer_chunk(model, sub_paths, shared_K_net=K_global, anchor_poses=anchor_poses)
            torch.cuda.empty_cache()
            if K_global is None:
                K_global = median_K(Ks)
            Ks_all.append(Ks)
            sub_c2w.append(c2w)
            sub_deps.append(deps)
            if m == 0:
                sub_init_c2w.append(c2w.copy())
            else:
                s0, e0 = ranges[m - 1]
                ov = sorted(set(range(s0, e0)) & set(range(s, e)))
                ia = np.array([f - s0 for f in ov], dtype=int)
                ib = np.array([f - s for f in ov], dtype=int)
                sc, R, t = robust_align_c2w(c2w[ib], sub_init_c2w[m - 1][ia], with_scale=False)
                sub_init_c2w.append(apply_sim3_to_c2w(c2w, sc, R, t))
            print(f"  [Submap {m+1}/{M}] frames [{s}:{e}] done", flush=True)
        K_global = median_K(np.concatenate(Ks_all, axis=0))

        # Extract planar 3D pointclouds + PCA surface normals per submap (in chained global frame)
        clouds = []
        trees = []
        for m in range(M):
            pts, nrm = submap_planar_cloud(sub_init_c2w[m], sub_deps[m], K_global, net_hw)
            clouds.append((pts, nrm))
            trees.append(cKDTree(pts))

        # Detect overlapping non-adjacent submap pairs (works for BOTH 0-deg and 180-deg revisits!)
        icp_loops = []
        loop_log = []
        for a in range(M):
            Ca = sub_init_c2w[a][:, :3, 3]
            for b in range(a + 2, M):
                Cb = sub_init_c2w[b][:, :3, 3]
                dmin = float(np.min(np.linalg.norm(Ca[:, None] - Cb[None, :], axis=-1)))
                if dmin > 25.0:
                    continue
                pts_a, nrm_a = clouds[a]
                pts_b, nrm_b = clouds[b]
                T_icp, info_m, st = point_to_plane_icp(
                    pts_b, nrm_b, pts_a, nrm_a, trees[a],
                    max_corr_dist=10.0, iters=16, huber_m=0.50, min_normal_dot=0.72, allow_double_sided=True,
                )
                c_b = st.get("center", Cb.mean(axis=0))
                dt_m = float(np.linalg.norm(T_icp[:3, :3] @ c_b + T_icp[:3, 3] - c_b)) if st.get("ok") else 999.0
                ang_d = float(np.degrees(np.linalg.norm(Rotation.from_matrix(T_icp[:3, :3]).as_rotvec()))) if st.get("ok") else 999.0
                accepted = st.get("ok") and st["inliers"] >= 250 and st["med_p2pl_cm"] < 40.0 and dt_m < 14.0 and ang_d < 15.0
                print(
                    f"  [3D ICP Loop {a}<->{b}] init_d={dmin:4.1f}m inl={st.get('inliers',0):4d} p2pl={st.get('med_p2pl_cm',999):4.1f}cm shift={dt_m:4.1f}m rot={ang_d:4.1f}° -> {'ACCEPT' if accepted else 'REJECT'}",
                    flush=True,
                )
                if accepted:
                    ev, V = np.linalg.eigh(0.5 * (info_m + info_m.T))
                    L_info = V @ np.diag(np.sqrt(np.maximum(ev, 0.0))) @ V.T
                    icp_loops.append((a, b, T_icp, L_info, c_b))
                    loop_log.append({"a": a, "b": b, "inliers": st["inliers"], "p2pl_cm": st["med_p2pl_cm"], "shift_m": round(dt_m, 2), "rot_deg": round(ang_d, 2)})

        if cached_posefree is not None and prior_mode == "none":
            cached_posefree.update(
                ranges=ranges, sub_init_c2w=sub_init_c2w, sub_deps=sub_deps, K_global=K_global, net_hw=net_hw,
                icp_loops=icp_loops, loop_log=loop_log,
            )

    # Optional gated prior anchors (Idea #2)
    prior_anchors = None
    if prior_c2w is not None and prior_mode == "gated_pgo" and valid_prior is not None:
        # First align chained sub_init_c2w globally onto valid prior frames so they live in the same world frame
        init_all = np.zeros((N, 4, 4), dtype=np.float64)
        for m, (s, e) in enumerate(ranges):
            init_all[s:e] = sub_init_c2w[m]
        ok_idx = np.flatnonzero(valid_prior)
        sc_p, R_p, t_p = robust_align_c2w(init_all[ok_idx], prior_c2w[ok_idx], with_scale=False)
        sub_aligned = [apply_sim3_to_c2w(c, sc_p, R_p, t_p) for c in sub_init_c2w]
        # Rotate ICP loops into the same aligned frame (T' = A @ T @ A^-1)
        A = np.eye(4); A[:3, :3] = R_p; A[:3, 3] = t_p; Ai = np.linalg.inv(A)
        rot_loops = []
        for a, b, T_icp, L_info, c_b in icp_loops:
            T_new = A @ T_icp @ Ai
            c_new = R_p @ c_b + t_p
            # Rotate 6x6 L_info by blockdiag(R_p, R_p)
            B6 = np.zeros((6, 6)); B6[:3, :3] = R_p; B6[3:, 3:] = R_p
            rot_loops.append((a, b, T_new, B6 @ L_info @ B6.T, c_new))
        prior_anchors = []
        for m, (s, e) in enumerate(ranges):
            loc_ok = [k for k in range(e - s) if valid_prior[s + k]]
            if loc_ok:
                idx_m = np.array(loc_ok, dtype=int)
                prior_anchors.append((m, idx_m, prior_c2w[s + idx_m, :3, 3], 0.25))
        work_sub = sub_aligned
        work_loops = rot_loops
    else:
        work_sub = sub_init_c2w
        work_loops = icp_loops

    # Global SE(3) Pose Graph Optimization
    corr_Ts = solve_submap_se3_pgo(work_sub, ranges, work_loops, prior_anchors=prior_anchors)
    sub_global = [apply_sim3_to_c2w(work_sub[m], 1.0, corr_Ts[m][:3, :3], corr_Ts[m][:3, 3]) for m in range(M)]

    # Smooth overlap blending
    poses = np.zeros((N, 4, 4), dtype=np.float64)
    depths_out = np.zeros((N, sub_deps[0].shape[1], sub_deps[0].shape[2]), dtype=np.float32)
    for gi in range(N):
        owners = [(m, gi - ranges[m][0]) for m in range(M) if ranges[m][0] <= gi < ranges[m][1]]
        if len(owners) == 1:
            m, li = owners[0]
            poses[gi] = sub_global[m][li]
            depths_out[gi] = sub_deps[m][li]
        else:
            (m0, l0), (m1, l1) = owners[0], owners[-1]
            s1, e0 = ranges[m1][0], ranges[m0][1]
            w1 = (gi - s1 + 0.5) / max(1.0, float(e0 - s1))
            poses[gi] = blend_c2w(sub_global[m0][l0], sub_global[m1][l1], w1)
            depths_out[gi] = (1.0 - w1) * sub_deps[m0][l0] + w1 * sub_deps[m1][l1]

    info = {"n_submaps": M, "n_icp_loops": len(icp_loops), "loops": loop_log}
    return poses, scale_K_to_orig(K_global, net_hw, orig_hw), depths_out, info


def run_local_ba(init_npz: Path, img_dir: Path, out_npz: Path, hold: float = 0.03) -> Tuple[np.ndarray, np.ndarray]:
    py = os.path.join(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2])), "splat/dmapenv/bin/python")
    env = dict(**os.environ)
    env["DEVICE"] = "cpu"
    env["HOLD"] = str(hold)
    subprocess.run(
        [py, "-W", "ignore", str(ROOT / "tools/splat/local_ba.py"), str(img_dir), str(init_npz), str(out_npz)],
        check=True, env=env, capture_output=True, text=True,
    )
    z = np.load(out_npz)
    K_out = z["K"][0] if z["K"].ndim == 3 else z["K"]
    return np.linalg.inv(z["w2c"]), K_out


def make_synthetic_priors(gt_npz: Path, names: Sequence[str], mode: str, seed: int = 42) -> np.ndarray:
    gt = np.load(gt_npz)
    idx = [int(str(s)[:6]) for s in names]
    enu = gt["enu"][idx]
    N = len(idx)
    rng = np.random.default_rng(seed)
    c2w = np.zeros((N, 4, 4), dtype=np.float64)
    for i in range(N):
        d = enu[min(i + 1, N - 1)] - enu[max(i - 1, 0)]
        fwd = d / max(np.linalg.norm(d), 1e-6)
        up = np.array([0.0, 0.0, 1.0])
        right = np.cross(fwd, up); right /= max(np.linalg.norm(right), 1e-6)
        down = np.cross(fwd, right)
        c2w[i, :3, 0], c2w[i, :3, 1], c2w[i, :3, 2], c2w[i, :3, 3], c2w[i, 3, 3] = right, down, fwd, enu[i], 1.0
    if mode == "clean_vio":
        c2w[:, :3, 3] += rng.normal(0.0, 0.15, (N, 3))
        for i in range(N):
            c2w[i, :3, :3] = Rotation.from_rotvec(np.radians(rng.normal(0.0, 0.3, 3))).as_matrix() @ c2w[i, :3, :3]
    elif mode == "drifted_gps":
        rw = np.cumsum(rng.normal(0.0, 0.25, (N, 3)), axis=0)
        rw *= 3.0 / max(np.linalg.norm(rw, axis=1).max(), 1e-6)
        c2w[:, :3, 3] += rw + rng.normal(0.0, 0.8, (N, 3))
        R_bias = Rotation.from_euler("z", 5.0, degrees=True).as_matrix()
        c2w[:, :3, :3] = np.einsum("ij,njk->nik", R_bias, c2w[:, :3, :3])
    elif mode == "corrupted_spikes":
        c2w = make_synthetic_priors(gt_npz, names, "drifted_gps", seed=seed)
        bad = rng.choice(N, size=max(1, N // 10), replace=False)
        for i in bad:
            c2w[i, :3, 3] += rng.normal(0.0, 15.0, 3)
            c2w[i, :3, :3] = Rotation.from_rotvec(np.radians(rng.normal(0.0, 30.0, 3))).as_matrix() @ c2w[i, :3, :3]
    return c2w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boreas-dir", type=Path, default=(Path(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2]))) / "boreas"))
    ap.add_argument("--window", type=int, default=40)
    ap.add_argument("--overlap", type=int, default=12)
    args = ap.parse_args()

    img_dir = args.boreas_dir / "bench/300/images"
    gt_npz = args.boreas_dir / "gt/boreas-2021-08-05-13-34.npz"
    out_dir = args.boreas_dir / "bench/300/pgo_test"
    out_dir.mkdir(parents=True, exist_ok=True)
    img_paths = sorted(img_dir.glob("*.jpg"))
    names = [p.name for p in img_paths]
    orig_hw = cv2.imread(str(img_paths[0])).shape[:2]

    print(f"Loading MapAnything-Apache on CUDA for Boreas 300 ({len(img_paths)} frames)...", flush=True)
    model = MapAnything.from_pretrained("facebook/map-anything-apache").to("cuda").eval()
    results = {}

    # IDEA #1: 100% Pose-Free Submaps + 180-deg-capable 3D Point-to-Plane ICP Loops + SE(3) PGO
    print("\n=== IDEA #1: POSE-FREE SUBMAPS + 3D POINT-TO-PLANE ICP LOOPS + SE(3) PGO ===", flush=True)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    pf_cache: Dict = {}
    c2w_pgo, K_pgo, dep_pgo, info1 = run_submap_icp_pgo(
        model, img_paths, orig_hw, window=args.window, overlap=args.overlap, prior_mode="none", cached_posefree=pf_cache
    )
    dt1 = time.time() - t0
    peak1 = torch.cuda.max_memory_allocated() / 1e9
    # Also score chained SE(3) BEFORE ICP loops for clean ablation!
    # Reconstruct chained poses before PGO
    chained = np.zeros((len(img_paths), 4, 4))
    for m, (s, e) in enumerate(pf_cache["ranges"]):
        chained[s:e] = pf_cache["sub_init_c2w"][m]
    results["idea1_before_icp_chain"] = score_boreas(names, chained, K_pgo, gt_npz, "Before_ICP_SubmapChain", dt1, peak1)
    r1 = score_boreas(names, c2w_pgo, K_pgo, gt_npz, "Idea1_3DICP_SE3PGO_raw", dt1, peak1)
    r1["info"] = info1
    results["idea1_raw"] = r1

    init1 = out_dir / "init_idea1_icp.npz"
    save_init_npz(init1, names, c2w_pgo, K_pgo, dep_pgo)
    t_ba = time.time()
    c2w_ba1, K_ba1 = run_local_ba(init1, img_dir, out_dir / "ba_idea1_icp.npz", hold=0.03)
    results["idea1_ba"] = score_boreas(names, c2w_ba1, K_ba1, gt_npz, "Idea1_3DICP_SE3PGO+BA", dt1 + (time.time() - t_ba), peak1)
    t_ba2 = time.time()
    c2w_ba1f, K_ba1f = run_local_ba(init1, img_dir, out_dir / "ba_idea1_icp_free.npz", hold=0.0)
    results["idea1_ba_free"] = score_boreas(names, c2w_ba1f, K_ba1f, gt_npz, "Idea1_3DICP_PGO+BA(H=0)", dt1 + (time.time() - t_ba2), peak1)

    # IDEA #2: Bad-Pose Corruption Stress Test
    print("\n=== IDEA #2: BAD-POSE CORRUPTION STRESS TEST (BOREAS 300) ===", flush=True)
    for pmode_name, synth_kind, solver_mode in [
        ("Prior_CleanVIO_GatedPGO", "clean_vio", "gated_pgo"),
        ("Prior_DriftedGPS_GatedPGO", "drifted_gps", "gated_pgo"),
        ("Prior_Corrupted_NaiveCond", "corrupted_spikes", "naive_cond"),
        ("Prior_Corrupted_GatedPGO", "corrupted_spikes", "gated_pgo"),
    ]:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        prior = make_synthetic_priors(gt_npz, names, synth_kind, seed=42)
        t0 = time.time()
        c2w_p, K_p, dep_p, inf_p = run_submap_icp_pgo(
            model, img_paths, orig_hw, window=args.window, overlap=args.overlap,
            prior_c2w=prior, prior_mode=solver_mode,
            cached_posefree=pf_cache if solver_mode == "gated_pgo" else None,
        )
        dt_p = time.time() - t0
        pk_p = torch.cuda.max_memory_allocated() / 1e9
        rp = score_boreas(names, c2w_p, K_p, gt_npz, pmode_name, dt_p, pk_p)
        rp["info"] = inf_p
        results[pmode_name] = rp
        if solver_mode == "gated_pgo" and synth_kind == "corrupted_spikes":
            ip = out_dir / f"init_{pmode_name}.npz"
            bp = out_dir / f"ba_{pmode_name}.npz"
            save_init_npz(ip, names, c2w_p, K_p, dep_p)
            t_b = time.time()
            c2w_b, K_b = run_local_ba(ip, img_dir, bp, hold=0.03)
            results[pmode_name + "+BA"] = score_boreas(names, c2w_b, K_b, gt_npz, pmode_name + "+BA", dt_p + (time.time() - t_b), pk_p)

    out_json = ROOT / "experiments/selfteach/logs/mapanything_pgo_boreas300.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2))
    print(f"\nSaved Boreas 300 3D-ICP PGO results to {out_json}", flush=True)


if __name__ == "__main__":
    main()

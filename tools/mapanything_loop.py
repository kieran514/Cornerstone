"""Commercially viable (100% Apache-2.0) looped 3D reconstruction using facebook/map-anything-apache.

Applies LoopMap's multi-pass looping and global-context ideas to MapAnything-Apache
without retraining, comparing four mechanisms on Boreas 100 and Boreas 300:
  1. single          : Standard 1-pass MapAnything-Apache (or 100-fr Sim(3)-stitched windows).
  2. geom_loop       : Iterative geometric-feedback looping (Pass 1 RGB -> Pass 2+ feeds
                       shared median intrinsics K and/or predicted poses/depths back into
                       MapAnything's native geometric encoders, reusing cached DINOv2 features).
  3. latent_loop     : Training-free LoopMap/LoopVGGT-style damped latent block looping inside
                       info_sharing (MultiViewAlternatingAttentionTransformerIFR).
  4. anchored_stream : Pose-anchored chunk streaming (chunk k>0 receives chunk k-1's overlap
                       poses + shared K directly in MapAnything's geometric inputs).
  5. hloop           : Hierarchical Global-to-Local Looping (Loop 1: 100-frame global skeleton
                       spanning the whole route -> Loop 2: dense 100-frame local chunks anchored
                       directly on the loop-closed skeleton poses + global K).

Outputs standard init.npz (names, w2c, K, depth) directly compatible with tools/splat/local_ba.py
and tools/splat/bench_boreas.py.
"""
from __future__ import annotations

import os
import argparse
import contextlib
import dataclasses
import gc
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

from mapanything.models import MapAnything
from mapanything.utils.image import load_images
from uniception.models.info_sharing.base import MultiViewTransformerInput, MultiViewTransformerOutput

from warm import kept, others

torch.backends.cuda.matmul.allow_tf32 = True  # importing uniception does this too, but only once per process, and a worker (tools/warm.py) runs this script many times


# ---------------------------------------------------------------------------
# SE(3) / Sim(3) utilities and Boreas scoring
# ---------------------------------------------------------------------------

def align_points(src: np.ndarray, dst: np.ndarray, with_scale: bool = True) -> Tuple[float, np.ndarray, np.ndarray]:
    """Kabsch / Umeyama alignment: dst ~= scale * (src @ R.T) + t."""
    ms, md = src.mean(0), dst.mean(0)
    a, b = dst - md, src - ms
    U, s, Vt = np.linalg.svd(a.T @ b)
    S = np.array([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    R = (U * S) @ Vt
    scale = float((s * S).sum() / max((b ** 2).sum(), 1e-12)) if with_scale else 1.0
    t = md - scale * (ms @ R.T)
    return scale, R, t


def apply_sim3_to_c2w(c2w: np.ndarray, scale: float, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Transform cam2world poses by world-frame similarity (scale, R, t), projecting rotations onto exact SO(3)."""
    out = np.zeros_like(c2w)
    Rs = np.einsum("ij,njk->nik", R, c2w[:, :3, :3])
    U, _, Vt = np.linalg.svd(Rs)
    Rs = np.einsum("nij,njk->nik", U, Vt)
    neg = np.linalg.det(Rs) < 0
    if np.any(neg):
        U[neg, :, -1] *= -1
        Rs[neg] = np.einsum("nij,njk->nik", U[neg], Vt[neg])
    out[:, :3, :3] = Rs
    out[:, :3, 3] = scale * (c2w[:, :3, 3] @ R.T) + t
    out[:, 3, 3] = 1.0
    return out


def align_c2w_overlap(src_c2w: np.ndarray, dst_c2w: np.ndarray, with_scale: bool = True) -> Tuple[float, np.ndarray, np.ndarray]:
    """Align overlapping cam2world sequences using centers (or single-frame SE(3) if <3 frames)."""
    if len(src_c2w) < 3 or np.linalg.norm(src_c2w[:, :3, 3] - src_c2w[0, :3, 3], axis=1).max() < 1e-4:
        # Fallback to relative rigid transform at view 0
        T = dst_c2w[0] @ np.linalg.inv(src_c2w[0])
        return 1.0, T[:3, :3], T[:3, 3]
    return align_points(src_c2w[:, :3, 3], dst_c2w[:, :3, 3], with_scale=with_scale)


def robust_align_c2w(
    src_c2w: np.ndarray, dst_c2w: np.ndarray, with_scale: bool = False, iters: int = 6
) -> Tuple[float, np.ndarray, np.ndarray]:
    """IRLS Huber-weighted Kabsch/Umeyama alignment so a single outlier anchor cannot pull a chunk."""
    src, dst = src_c2w[:, :3, 3], dst_c2w[:, :3, 3]
    if len(src) < 4:
        return align_c2w_overlap(src_c2w, dst_c2w, with_scale=with_scale)
    w = np.ones(len(src), dtype=np.float64)
    sc, R, t = 1.0, np.eye(3), np.zeros(3)
    for _ in range(iters):
        wn = w / max(w.sum(), 1e-12)
        ms = (src * wn[:, None]).sum(0)
        md = (dst * wn[:, None]).sum(0)
        a, b = dst - md, src - ms
        H = (a * wn[:, None]).T @ b
        U, s, Vt = np.linalg.svd(H)
        S = np.array([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
        R = (U * S) @ Vt
        sc = float((s * S).sum() / max(((b ** 2).sum(1) * wn).sum(), 1e-12)) if with_scale else 1.0
        t = md - sc * (ms @ R.T)
        res = np.linalg.norm(dst - (sc * (src @ R.T) + t), axis=1)
        med = max(float(np.median(res)), 0.25)
        w = 1.0 / np.maximum(1.0, (res / (1.5 * med)) ** 2)
    return sc, R, t


def filter_skeleton_outliers(skel_c2w: np.ndarray, factor: float = 2.0) -> np.ndarray:
    """Purely kinematic filter flagging skeleton frames with implausible step or chord jumps."""
    C = skel_c2w[:, :3, 3]
    M = len(C)
    if M < 5:
        return np.ones(M, dtype=bool)
    steps = np.linalg.norm(np.diff(C, axis=0), axis=1)
    med = max(float(np.median(steps)), 1e-3)
    ok = np.ones(M, dtype=bool)
    # Flag frames whose adjacent steps or deviation from local chord jump anomalously
    for i in range(M):
        s_prev = steps[i - 1] if i > 0 else steps[0]
        s_next = steps[i] if i < M - 1 else steps[-1]
        if min(s_prev, s_next) > factor * med or max(s_prev, s_next) > 2.8 * med:
            ok[i] = False
        elif 0 < i < M - 1:
            mid = 0.5 * (C[i - 1] + C[i + 1])
            if np.linalg.norm(C[i] - mid) > factor * med:
                ok[i] = False
    # Always keep frame 0 if not wildly jumping so chunk 0 has a valid view-0 anchor
    if not ok[0] and steps[0] < 3.0 * med:
        ok[0] = True
    return ok


def score_boreas(
    names: Sequence[str],
    c2w: np.ndarray,
    K_orig: np.ndarray,
    gt_npz: Path,
    label: str = "",
    elapsed_s: float = 0.0,
    peak_gb: float = 0.0,
) -> Dict[str, float]:
    """Exact bench_boreas.py Sim(3) RMSE + Metric SE(3) RMSE + revisit loop gap."""
    gt = np.load(gt_npz)
    idx = [int(str(s)[:6]) for s in names]
    g = gt["enu"][idx]
    C = c2w[:, :3, 3]

    # Sim(3)
    s_sim, R_sim, t_sim = align_points(C, g, with_scale=True)
    al_sim = s_sim * (C @ R_sim.T) + t_sim
    e_sim = np.linalg.norm(g - al_sim, axis=1)
    rmse_sim = float(np.sqrt((e_sim ** 2).mean()))
    max_sim = float(e_sim.max())

    # Metric SE(3) (s=1.0)
    _, R_se3, t_se3 = align_points(C, g, with_scale=False)
    al_se3 = (C @ R_se3.T) + t_se3
    e_se3 = np.linalg.norm(g - al_se3, axis=1)
    rmse_se3 = float(np.sqrt((e_se3 ** 2).mean()))

    # Revisit loop gap (frames >=50 apart within 5 m GT)
    gap_med = float("nan")
    gap_rms = float("nan")
    if len(g) >= 200:
        D_gt = np.linalg.norm(g[:, None] - g[None, :], axis=-1)
        ii, jj = np.where((np.arange(len(g))[:, None] + 50 < np.arange(len(g))[None, :]) & (D_gt < 5.0))
        if len(ii):
            pair_err = np.linalg.norm((al_sim[ii] - al_sim[jj]) - (g[ii] - g[jj]), axis=1)
            gap_med = float(np.median(pair_err))
            gap_rms = float(np.sqrt((pair_err ** 2).mean()))

    f_pred = float(K_orig[0, 0])
    f_true = float(gt["focal"] * 1024.0)
    gap_txt = f" | gap_med={gap_med:.2f}m gap_rms={gap_rms:.2f}m" if np.isfinite(gap_med) else ""
    print(
        f"{label:28s} | Sim3 RMSE={rmse_sim:.3f}m (max {max_sim:.2f}m)"
        f" | Metric RMSE={rmse_se3:.3f}m (s={s_sim:.3f})"
        f" | f={f_pred:.1f}/{f_true:.0f}{gap_txt}"
        f" | {elapsed_s:.1f}s, {peak_gb:.2f}GB",
        flush=True,
    )
    return dict(
        rmse_sim=rmse_sim,
        max_sim=max_sim,
        rmse_se3=rmse_se3,
        scale_ratio=s_sim,
        focal=f_pred,
        gap_med=gap_med,
        gap_rms=gap_rms,
        elapsed_s=elapsed_s,
        peak_gb=peak_gb,
    )


def save_init_npz(out_path: Path, names: Sequence[str], c2w: np.ndarray, K_orig: np.ndarray, depth: np.ndarray) -> None:
    """Save init.npz in exact format expected by tools/splat/local_ba.py and bench_boreas.py."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    w2c = np.linalg.inv(c2w).astype(np.float64)
    np.savez(
        out_path,
        names=np.array(list(names)),
        w2c=w2c,
        K=K_orig.astype(np.float64),
        depth=depth.astype(np.float32),
    )


# ---------------------------------------------------------------------------
# Training-free latent block looping for MultiViewAlternatingAttentionTransformerIFR
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def latent_loop_context(
    model: MapAnything,
    n_loops: int = 2,
    start_block: int = 4,
    end_block: int = 12,
    alpha: float = 0.35,
):
    """Damped LoopMap-style latent replay over blocks [start_block, end_block) of info_sharing.

    Runs blocks 0..end_block-1, blends x <- (1 - alpha) * x_anchor + alpha * x (re-matching
    per-token RMS to prevent activation drift without retraining), replays start_block..end_block-1
    (n_loops - 1) additional times, then finishes end_block..depth-1 cleanly for DPT/pose readout.
    """
    info = model.info_sharing
    orig_forward = info.forward

    def looped_forward(model_input: MultiViewTransformerInput):
        multi_view_features = model_input.features
        num_of_views = len(multi_view_features)
        batch_size, _, height, width = multi_view_features[0].shape
        num_of_tokens_per_view = height * width

        if model_input.additional_input_tokens_per_view is not None:
            additional_tokens_per_view = model_input.additional_input_tokens_per_view
            num_of_additional_tokens_per_view = additional_tokens_per_view[0].shape[2]
            merged = []
            for vf, vt in zip(multi_view_features, additional_tokens_per_view):
                merged.append(torch.cat([vf.reshape(batch_size, info.input_embed_dim, height * width), vt], dim=2))
            multi_view_features = torch.stack(merged, dim=1).permute(0, 1, 3, 2).reshape(
                batch_size, num_of_views * (height * width + num_of_additional_tokens_per_view), info.input_embed_dim
            ).contiguous()
            num_of_tokens_per_view = height * width + num_of_additional_tokens_per_view
        else:
            multi_view_features = torch.stack(multi_view_features, dim=1).permute(0, 1, 3, 4, 2).reshape(
                batch_size, num_of_views * height * width, info.input_embed_dim
            ).contiguous()

        if model_input.additional_input_tokens is not None:
            additional_tokens = model_input.additional_input_tokens.permute(0, 2, 1).contiguous()
            multi_view_features = torch.cat([multi_view_features, additional_tokens], dim=1)

        multi_view_features = info.proj_embed(multi_view_features)

        if info.custom_positional_encoding is not None:
            multi_view_positions = torch.cat(
                [info.position_getter(batch_size, height, width, multi_view_features.device)] * num_of_views, dim=1
            )
        else:
            multi_view_positions = [None] * num_of_views
        if model_input.additional_input_tokens is not None:
            multi_view_positions = multi_view_positions + [None] * model_input.additional_input_tokens.shape[1]

        if info.distinguish_ref_and_non_ref_views:
            ref_pe = info.view_pos_table[0].clone().detach().reshape(1, 1, info.dim).repeat(batch_size, num_of_tokens_per_view, 1)
            ref_feat = multi_view_features[:, :num_of_tokens_per_view, :] + ref_pe
        else:
            ref_feat = multi_view_features[:, :num_of_tokens_per_view, :]

        non_ref_feat = multi_view_features[:, num_of_tokens_per_view : num_of_views * num_of_tokens_per_view, :]
        if info.distinguish_ref_and_non_ref_views and info.use_pe_for_non_reference_views:
            idx_pe = (
                torch.randint(low=1, high=info.max_num_views_for_pe, size=(num_of_views - 1,))
                if info.use_rand_idx_pe_for_non_reference_views
                else torch.arange(1, num_of_views)
            )
            nr_pe = info.view_pos_table[idx_pe].clone().detach().reshape(1, num_of_views - 1, info.dim)
            nr_pe = nr_pe.repeat_interleave(num_of_tokens_per_view, dim=1).repeat(batch_size, 1, 1)
            non_ref_feat = non_ref_feat + nr_pe

        if model_input.additional_input_tokens is not None:
            add_feat = multi_view_features[:, num_of_views * num_of_tokens_per_view :, :]
            multi_view_features = torch.cat([ref_feat, non_ref_feat, add_feat], dim=1)
        else:
            multi_view_features = torch.cat([ref_feat, non_ref_feat], dim=1)

        def run_block(depth_idx: int, x: torch.Tensor, pos):
            if depth_idx % 2 == 0:
                return info.self_attention_blocks[depth_idx](x, pos), pos
            add_f, add_p = None, None
            if model_input.additional_input_tokens is not None:
                add_f = x[:, num_of_views * num_of_tokens_per_view :, :]
                x = x[:, : num_of_views * num_of_tokens_per_view, :]
                if info.custom_positional_encoding is not None:
                    add_p = pos[:, num_of_views * num_of_tokens_per_view :, :]
                    pos = pos[:, : num_of_views * num_of_tokens_per_view, :]
            x = x.reshape(batch_size * num_of_views, num_of_tokens_per_view, info.dim).contiguous()
            if pos[0] is not None:
                pos = pos.reshape(batch_size * num_of_views, num_of_tokens_per_view, 2).contiguous()
            x = info.self_attention_blocks[depth_idx](x, pos)
            x = x.reshape(batch_size, num_of_views * num_of_tokens_per_view, info.dim).contiguous()
            if pos[0] is not None:
                pos = pos.reshape(batch_size, num_of_views * num_of_tokens_per_view, 2).contiguous()
            if add_f is not None:
                x = torch.cat([x, add_f], dim=1)
                if add_p is not None:
                    pos = torch.cat([pos, add_p], dim=1)
            return x, pos

        # Prefix blocks [0, start_block)
        for d in range(start_block):
            multi_view_features, multi_view_positions = run_block(d, multi_view_features, multi_view_positions)

        x_anchor = multi_view_features
        anchor_rms = x_anchor.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)

        take_indices = set(info.indices)
        intermediates: Dict[int, torch.Tensor] = {}

        # Looped window [start_block, end_block)
        for loop_idx in range(n_loops):
            if loop_idx > 0:
                cur_rms = multi_view_features.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)
                rescaled = (multi_view_features.float() * (anchor_rms / cur_rms)).to(multi_view_features.dtype)
                multi_view_features = (1.0 - alpha) * x_anchor + alpha * rescaled
            for d in range(start_block, end_block):
                multi_view_features, multi_view_positions = run_block(d, multi_view_features, multi_view_positions)
                if loop_idx == n_loops - 1 and d in take_indices:
                    intermediates[d] = info.norm(multi_view_features) if info.norm_intermediate else multi_view_features

        # Suffix blocks [end_block, depth)
        for d in range(end_block, info.depth):
            multi_view_features, multi_view_positions = run_block(d, multi_view_features, multi_view_positions)
            if d in take_indices:
                intermediates[d] = info.norm(multi_view_features) if info.norm_intermediate else multi_view_features

        def unpack(feat_tensor: torch.Tensor) -> MultiViewTransformerOutput:
            vf_flat = feat_tensor[:, : num_of_views * num_of_tokens_per_view, :]
            add_pv = None
            if model_input.additional_input_tokens_per_view is not None:
                vwt = vf_flat.reshape(batch_size, num_of_views, num_of_tokens_per_view, info.dim)
                sp = height * width
                vf = vwt[:, :, :sp, :].reshape(batch_size, num_of_views, height, width, info.dim).permute(0, 1, 4, 2, 3).contiguous()
                vf = [t.squeeze(1) for t in vf.split(1, dim=1)]
                add_pv = [t.squeeze(1).permute(0, 2, 1).contiguous() for t in vwt[:, :, sp:, :].split(1, dim=1)]
            else:
                vf = vf_flat.reshape(batch_size, num_of_views, height, width, info.dim).permute(0, 1, 4, 2, 3).contiguous()
                vf = [t.squeeze(1) for t in vf.split(1, dim=1)]
            add_g = None
            if model_input.additional_input_tokens is not None:
                add_g = feat_tensor[:, num_of_views * num_of_tokens_per_view :, :].permute(0, 2, 1).contiguous()
            return MultiViewTransformerOutput(features=vf, additional_token_features=add_g, additional_token_features_per_view=add_pv)

        inter_list = [unpack(intermediates[d]) for d in info.indices]
        final_out = unpack(info.norm(multi_view_features))
        return final_out, inter_list

    info.forward = looped_forward
    try:
        yield
    finally:
        info.forward = orig_forward


# ---------------------------------------------------------------------------
# Core MapAnything runners
# ---------------------------------------------------------------------------

def infer_chunk(
    model: MapAnything,
    img_paths: Sequence[Path],
    shared_K_net: Optional[np.ndarray] = None,
    anchor_poses: Optional[Dict[int, np.ndarray]] = None,
    anchor_depths: Optional[Dict[int, np.ndarray]] = None,
    reuse_views: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[int, int]]:
    """Run one MapAnything-Apache forward pass on a list of image paths.

    Returns:
        c2w        : (N, 4, 4) float64 camera-to-world poses (OpenCV RDF, metric meters)
        Ks_net     : (N, 3, 3) float64 predicted intrinsics at network (H_net, W_net) resolution
        depths_z   : (N, H_net, W_net) float32 metric Z-depth maps
        net_hw     : (H_net, W_net)
    """
    base_views = reuse_views if reuse_views is not None else load_images([str(p) for p in img_paths])
    views: List[Dict[str, Any]] = []
    for i, bv in enumerate(base_views):
        v = {k: bv[k] for k in ("img", "data_norm_type", "true_shape", "idx", "instance") if k in bv}
        if shared_K_net is not None:
            v["intrinsics"] = torch.from_numpy(shared_K_net.astype(np.float32))[None]  # (1, 3, 3)
        if anchor_poses is not None and i in anchor_poses:
            v["camera_poses"] = torch.from_numpy(anchor_poses[i].astype(np.float32))[None]  # (1, 4, 4)
            v["is_metric_scale"] = torch.tensor([True], dtype=torch.bool)
        if anchor_depths is not None and i in anchor_depths:
            assert shared_K_net is not None, "depth_z requires intrinsics"
            v["depth_z"] = torch.from_numpy(anchor_depths[i].astype(np.float32))[None]  # (1, H, W)
            v["is_metric_scale"] = torch.tensor([True], dtype=torch.bool)
        views.append(v)

    _amp_str = "bf16" if (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8) else "fp16"
    preds = model.infer(
        views,
        memory_efficient_inference=True,
        use_amp=True,
        amp_dtype=_amp_str,
        apply_mask=False,
        mask_edges=False,
    )
    H_net, W_net = int(views[0]["img"].shape[-2]), int(views[0]["img"].shape[-1])
    c2w = np.stack([p["camera_poses"][0].float().cpu().numpy() for p in preds]).astype(np.float64)
    Ks_net = np.stack([p["intrinsics"][0].float().cpu().numpy() for p in preds]).astype(np.float64)
    depths_z = np.stack([p["depth_z"][0, ..., 0].float().cpu().numpy() for p in preds]).astype(np.float32)
    del preds, views
    return c2w, Ks_net, depths_z, (H_net, W_net)


def median_K(Ks: np.ndarray) -> np.ndarray:
    """Compute a clean shared pinhole K from per-view predicted intrinsics."""
    f = float(np.median(0.5 * (Ks[:, 0, 0] + Ks[:, 1, 1])))
    cx = float(np.median(Ks[:, 0, 2]))
    cy = float(np.median(Ks[:, 1, 2]))
    return np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


def scale_K_to_orig(K_net: np.ndarray, net_hw: Tuple[int, int], orig_hw: Tuple[int, int]) -> np.ndarray:
    """Scale intrinsics from network resolution to original photo resolution."""
    hn, wn = net_hw
    ho, wo = orig_hw
    sx, sy = wo / wn, ho / hn
    K = K_net.copy()
    K[0, 0] *= sx
    K[1, 1] *= sy
    K[0, 2] = wo / 2.0
    K[1, 2] = ho / 2.0
    return K


def run_single_window(model: MapAnything, img_paths: Sequence[Path], orig_hw: Tuple[int, int]):
    c2w, Ks, depths, net_hw = infer_chunk(model, img_paths)
    K_net = median_K(Ks)
    return c2w, scale_K_to_orig(K_net, net_hw, orig_hw), depths, K_net


def run_geom_loop(
    model: MapAnything,
    img_paths: Sequence[Path],
    orig_hw: Tuple[int, int],
    n_passes: int = 2,
    feed_pose: bool = False,
    feed_depth: bool = False,
    pose_stride: int = 1,
):
    """Iterative geometric-feedback looping reusing cached ViT-G encoder features."""
    base_views = load_images([str(p) for p in img_paths])
    model._encoder_feature_cache = {}
    try:
        c2w, Ks, depths, net_hw = infer_chunk(model, img_paths, reuse_views=base_views)
        K_net = median_K(Ks)
        for _ in range(1, n_passes):
            ap = {i: c2w[i] for i in range(0, len(img_paths), pose_stride)} if feed_pose else None
            ad = {i: depths[i] for i in range(0, len(img_paths), pose_stride)} if feed_depth else None
            c2w, Ks, depths, net_hw = infer_chunk(
                model, img_paths, shared_K_net=K_net, anchor_poses=ap, anchor_depths=ad, reuse_views=base_views
            )
            K_net = median_K(Ks)
    finally:
        model._encoder_feature_cache = None
    return c2w, scale_K_to_orig(K_net, net_hw, orig_hw), depths, K_net


def run_windowed_single(
    model: MapAnything,
    img_paths: Sequence[Path],
    orig_hw: Tuple[int, int],
    window: int = 100,
    overlap: int = 20,
    with_scale: bool = True,
):
    """Standard sliding-window MapAnything stitched post-hoc on overlaps (Sim(3) or SE(3))."""
    N = len(img_paths)
    stride = window - overlap
    starts = list(range(0, max(1, N - overlap), stride))
    if starts[-1] + window < N:
        starts.append(N - window)
    elif len(starts) > 1 and starts[-1] >= N - overlap:
        starts[-1] = N - window
    starts = sorted(set(max(0, s) for s in starts))

    poses = np.zeros((N, 4, 4), dtype=np.float64)
    depths_out = None
    Ks_all = []
    net_hw = None
    filled = np.zeros(N, dtype=bool)

    for ci, s in enumerate(starts):
        e = min(N, s + window)
        c2w, Ks, deps, net_hw = infer_chunk(model, img_paths[s:e])
        Ks_all.append(Ks)
        if depths_out is None:
            depths_out = np.zeros((N, deps.shape[1], deps.shape[2]), dtype=np.float32)
        if ci == 0:
            poses[s:e] = c2w
            depths_out[s:e] = deps
            filled[s:e] = True
        else:
            ov = np.where(filled[s:e])[0]
            sc, R, t = align_c2w_overlap(c2w[ov], poses[s + ov], with_scale=with_scale)
            c2w_al = apply_sim3_to_c2w(c2w, sc, R, t)
            new_mask = ~filled[s:e]
            poses[s:e][new_mask] = c2w_al[new_mask]
            depths_out[s:e][new_mask] = deps[new_mask] * sc
            filled[s:e] = True

    K_net = median_K(np.concatenate(Ks_all, axis=0))
    return poses, scale_K_to_orig(K_net, net_hw, orig_hw), depths_out, K_net


def run_anchored_stream(
    model: MapAnything,
    img_paths: Sequence[Path],
    orig_hw: Tuple[int, int],
    window: int = 100,
    overlap: int = 20,
    post_align: str = "se3",
):
    """Pose-anchored chunk streaming: chunk k>0 receives chunk k-1's overlap poses + shared K."""
    N = len(img_paths)
    stride = window - overlap
    starts = list(range(0, max(1, N - overlap), stride))
    if starts[-1] + window < N:
        starts.append(N - window)
    starts = sorted(set(max(0, s) for s in starts))

    poses = np.zeros((N, 4, 4), dtype=np.float64)
    depths_out = None
    K_shared = None
    Ks_all = []
    net_hw = None
    filled = np.zeros(N, dtype=bool)

    for ci, s in enumerate(starts):
        e = min(N, s + window)
        if ci == 0:
            c2w, Ks, deps, net_hw = infer_chunk(model, img_paths[s:e])
            K_shared = median_K(Ks)
            Ks_all.append(Ks)
            depths_out = np.zeros((N, deps.shape[1], deps.shape[2]), dtype=np.float32)
            poses[s:e] = c2w
            depths_out[s:e] = deps
            filled[s:e] = True
        else:
            ov = np.where(filled[s:e])[0]
            assert 0 in ov, "view 0 must be in overlap for pose anchoring"
            anchor_poses = {int(k): poses[s + int(k)] for k in ov}
            c2w, Ks, deps, net_hw = infer_chunk(
                model, img_paths[s:e], shared_K_net=K_shared, anchor_poses=anchor_poses
            )
            Ks_all.append(Ks)
            if post_align == "direct":
                # Pure view-0 rigid transform (tests MapAnything's raw anchored metric scale!)
                T0 = poses[s] @ np.linalg.inv(c2w[0])
                sc, R, t = 1.0, T0[:3, :3], T0[:3, 3]
            elif post_align == "se3":
                sc, R, t = align_c2w_overlap(c2w[ov], poses[s + ov], with_scale=False)
            else:
                sc, R, t = align_c2w_overlap(c2w[ov], poses[s + ov], with_scale=True)
            c2w_al = apply_sim3_to_c2w(c2w, sc, R, t)
            new_mask = ~filled[s:e]
            poses[s:e][new_mask] = c2w_al[new_mask]
            depths_out[s:e][new_mask] = deps[new_mask] * sc
            filled[s:e] = True

    K_net = median_K(np.concatenate(Ks_all, axis=0))
    return poses, scale_K_to_orig(K_net, net_hw, orig_hw), depths_out, K_net


def run_hloop(
    model: MapAnything,
    img_paths: Sequence[Path],
    orig_hw: Tuple[int, int],
    skel_size: int = 100,
    chunk_size: int = 100,
    skel_loop_K: bool = True,
    post_align: str = "se3",
    robust_filter: bool = False,
):
    """Hierarchical Global-to-Local Looping (MapAnything-HLoop):
      Loop 1 (Global Skeleton): ~skel_size frames spanning the entire sequence in ONE global
              alternating-attention pass -> resolves loop closure, global scale, and shared K.
      Loop 2 (Anchored Local): Dense ~chunk_size chunks covering all frames, each conditioned on
              valid skeleton poses falling inside that chunk plus global K -> places every dense
              frame directly in the loop-closed global frame.
    """
    N = len(img_paths)
    skel_idx = np.unique(np.round(np.linspace(0, N - 1, min(skel_size, N))).astype(int))
    skel_paths = [img_paths[i] for i in skel_idx]

    # Loop 1: Global skeleton pass (optional 2nd pass with shared median K)
    if skel_loop_K:
        skel_c2w, _, skel_deps, K_global = run_geom_loop(model, skel_paths, orig_hw, n_passes=2, feed_pose=False)
    else:
        skel_c2w, _, skel_deps, K_global = run_single_window(model, skel_paths, orig_hw)

    if robust_filter:
        inlier_mask = filter_skeleton_outliers(skel_c2w, factor=2.0)
        n_drop = int((~inlier_mask).sum())
        if n_drop > 0:
            print(f"  [HLoop] kinematic filter dropped {n_drop}/{len(skel_idx)} skeleton outlier anchors", flush=True)
        skel_idx = skel_idx[inlier_mask]
        skel_c2w = skel_c2w[inlier_mask]

    skel_pose_map = {int(g_idx): skel_c2w[k] for k, g_idx in enumerate(skel_idx)}

    # Partition [0, N) into dense chunks whose first frame is always a valid skeleton frame
    chunks: List[Tuple[int, int]] = []
    cur = int(skel_idx[0])
    if cur > 0:
        chunks.append((0, min(N, chunk_size)))
    while cur < N:
        end = min(N, cur + chunk_size)
        if end < N:
            prev_skels = skel_idx[(skel_idx > cur) & (skel_idx < end)]
            if len(prev_skels) >= 2 and int(prev_skels[-2]) > cur:
                nxt = int(prev_skels[-2])
            elif len(prev_skels) >= 1:
                nxt = int(prev_skels[-1])
            else:
                # Gap in valid skeleton anchors (e.g. sharp U-turn): advance to next valid anchor or overlap
                nxt = max(cur + chunk_size // 2, end - 12)
            chunks.append((cur, end))
            if nxt <= cur:
                break
            cur = nxt
        else:
            start_cand = max(0, N - chunk_size)
            sk_before = skel_idx[skel_idx <= start_cand]
            cur_adj = int(sk_before[-1]) if len(sk_before) else 0
            chunks.append((cur_adj, N))
            break

    # Deduplicate overlapping chunk coverage by preferring frames closer to a chunk center
    poses = np.zeros((N, 4, 4), dtype=np.float64)
    depths_out = None
    best_dist = np.full(N, 1e9, dtype=np.float64)
    net_hw = None

    for s, e in chunks:
        sub_paths = img_paths[s:e]
        anchor_poses = {g_idx - s: skel_pose_map[g_idx] for g_idx in skel_idx if s <= g_idx < e}
        # MapAnything requires view 0 to have camera_poses if any view does
        if 0 not in anchor_poses:
            anchor_poses = None
        c2w, _, deps, net_hw = infer_chunk(
            model, sub_paths, shared_K_net=K_global, anchor_poses=anchor_poses
        )
        if depths_out is None:
            depths_out = np.zeros((N, deps.shape[1], deps.shape[2]), dtype=np.float32)

        anc_local = sorted(anchor_poses.keys()) if anchor_poses else []
        if len(anc_local) >= 3:
            dst_anc = np.stack([anchor_poses[k] for k in anc_local])
            src_anc = c2w[anc_local]
            if post_align == "direct":
                T0 = anchor_poses[0] @ np.linalg.inv(c2w[0])
                sc, R, t = 1.0, T0[:3, :3], T0[:3, 3]
            elif robust_filter:
                sc, R, t = robust_align_c2w(src_anc, dst_anc, with_scale=(post_align == "sim3"))
            elif post_align == "se3":
                sc, R, t = align_c2w_overlap(src_anc, dst_anc, with_scale=False)
            else:
                sc, R, t = align_c2w_overlap(src_anc, dst_anc, with_scale=True)
        else:
            # Fallback: align to already-placed overlap frames
            ov = np.where(best_dist[s:e] < 1e8)[0]
            sc, R, t = robust_align_c2w(c2w[ov], poses[s + ov], with_scale=False) if len(ov) >= 3 else (1.0, np.eye(3), np.zeros(3))
        c2w_al = apply_sim3_to_c2w(c2w, sc, R, t)

        center = 0.5 * (s + e - 1)
        for local_i in range(e - s):
            gi = s + local_i
            dist = abs(gi - center)
            if dist < best_dist[gi]:
                best_dist[gi] = dist
                poses[gi] = c2w_al[local_i]
                depths_out[gi] = deps[local_i] * sc

    return poses, scale_K_to_orig(K_global, net_hw, orig_hw), depths_out, K_global


# ---------------------------------------------------------------------------
# Benchmark CLI
# ---------------------------------------------------------------------------

def timed_run(fn):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    out = fn()
    torch.cuda.synchronize()
    dt = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 1e9
    return out, dt, peak


def export_video_chunks(
    model: MapAnything,
    photos_dir: Path,
    out_dir: Path,
    stride: int = 4,
    window: int = 32,
    overlap: int = 10,
) -> None:
    """Drop-in Apache-2.0 replacement for tools/loopmap_video.py: writes schemas.Chunk chunk_XXX.npz files
    using pose-anchored MapAnything-Apache streaming so run_video.py can chain them identically."""
    files = sorted(photos_dir.glob("*.jpg"))
    if not files:
        raise SystemExit(f"No .jpg photos in {photos_dir}")
    keys = np.arange(0, len(files), stride)
    if keys[-1] != len(files) - 1:
        keys = np.r_[keys, len(files) - 1]
    N = len(keys)
    step = max(1, window - overlap)
    starts = list(range(0, max(1, N - overlap), step))
    if starts[-1] + window < N:
        starts.append(max(0, N - window))
    starts = sorted(set(starts))

    out_dir.mkdir(parents=True, exist_ok=True)
    poses_so_far: Dict[int, np.ndarray] = {}
    K_shared = None
    t0 = time.time()

    for ci, s in enumerate(starts):
        e = min(N, s + window)
        k_chunk = keys[s:e]
        path = out_dir / f"chunk_{ci:03d}.npz"
        if path.exists():
            z = np.load(path)
            for gi, P in zip(z["frames"], z["poses"]):
                poses_so_far[int(gi)] = P.astype(np.float64)
            if K_shared is None and "K" in z:
                K_shared = median_K(z["K"])
            print(f"   MapAnything window {ci + 1} of {len(starts)} (cached), {time.time() - t0:.0f} s", flush=True)
            continue

        sub_paths = [files[int(i)] for i in k_chunk]
        anchor_poses = {li: poses_so_far[int(gi)] for li, gi in enumerate(k_chunk) if int(gi) in poses_so_far}
        if 0 not in anchor_poses:
            anchor_poses = None
        c2w, Ks, deps, net_hw = infer_chunk(
            model, sub_paths, shared_K_net=K_shared, anchor_poses=anchor_poses
        )
        if K_shared is None:
            K_shared = median_K(Ks)
        if anchor_poses and len(anchor_poses) >= 3:
            ov = sorted(anchor_poses.keys())
            dst = np.stack([anchor_poses[idx] for idx in ov])
            sc, R, t = align_c2w_overlap(c2w[ov], dst, with_scale=False)
            c2w = apply_sim3_to_c2w(c2w, sc, R, t)
        for gi, P in zip(k_chunk, c2w):
            poses_so_far[int(gi)] = P
        deps_ds = np.maximum(deps[:, 2::4, 2::4], 1e-3).astype(np.float32)
        np.savez(
            path,
            frames=k_chunk.astype(np.int64),
            poses=c2w.astype(np.float32),
            depth=deps_ds,
            K=Ks.astype(np.float32),
            size=np.array(net_hw, dtype=np.int64),
        )
        print(f"   MapAnything-Apache window {ci + 1} of {len(starts)}, {time.time() - t0:.0f} s", flush=True)
    print(f"   peak GPU memory {torch.cuda.max_memory_reserved() / 2**30:.1f} GiB", flush=True)
    (out_dir / ".complete").touch()


def fit_12gb(model: MapAnything) -> MapAnything:
    """Hold the weights in bf16 on Ampere+ (sm_80+) so the network fits a 12 GB card.

    On Turing / Tesla T4 (sm_75, 15+ GB VRAM), keep fp32 weights and rely on fp16 autocast inside
    `model.infer(...)`: casting DPT/ray heads to fp16 overflows >65504 and causes singular intrinsics.
    """
    if not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8):
        return model.to(device="cuda").eval()
    low_dtype = torch.bfloat16
    model = model.to(device="cuda", dtype=low_dtype).eval()

    def cast(x, dtype):
        if isinstance(x, torch.Tensor):
            return x.to(dtype) if x.is_floating_point() else x
        if isinstance(x, (list, tuple)):
            return type(x)(cast(y, dtype) for y in x)
        if dataclasses.is_dataclass(x):
            return dataclasses.replace(x, **{f.name: cast(getattr(x, f.name), dtype) for f in dataclasses.fields(x) if f.init})
        return x

    def cast_inputs(module, dtype):
        module.register_forward_pre_hook(lambda _, args, kw: (cast(args, dtype), {k: cast(v, dtype) for k, v in kw.items()}), with_kwargs=True)

    for name, module in model.named_children():
        if name not in ("encoder", "info_sharing"):  # autocast is on for these two
            cast_inputs(module, torch.float32 if next(module.parameters(), None) is None else low_dtype)

    # these write fp32 rays and depths into a tensor of the image features' type
    rays, depths = model._encode_and_fuse_ray_dirs, model._encode_and_fuse_depths
    model._encode_and_fuse_ray_dirs = lambda views, n, b, features, mask: rays(views, n, b, features.float(), mask)
    model._encode_and_fuse_depths = lambda views, n, b, features, mask: depths(views, n, b, features.float(), mask)
    return model


def load_model() -> MapAnything:
    try:  # the downloaded copy first, so mapping works offline
        model = MapAnything.from_pretrained("facebook/map-anything-apache", local_files_only=True)
    except (OSError, ValueError):
        print("Downloading facebook/map-anything-apache (Apache-2.0, once)", flush=True)
        model = MapAnything.from_pretrained("facebook/map-anything-apache")
    return alone_on_gpu(fit_12gb(model))


def alone_on_gpu(model: MapAnything) -> MapAnything:
    """Optional repeatability helper (CORNERSTONE_FAKE_FREE_VRAM=1): pretend other warm models' VRAM is free so
    MapAnything picks the same adaptive minibatch size as in a standalone process. Off by default to avoid CUDA OOMs on 15 GB T4 GPUs."""
    if os.environ.get("CORNERSTONE_FAKE_FREE_VRAM") != "1":
        return model
    choose = getattr(model, "_compute_adaptive_minibatch_size", None)
    if choose is None:
        return model

    def as_if_alone(*a, **kw):
        real = torch.cuda.mem_get_info
        torch.cuda.mem_get_info = lambda *b, **c: (real(*b, **c)[0] + others("mapanything"), real(*b, **c)[1])
        try:
            size = choose(*a, **kw)
        finally:
            torch.cuda.mem_get_info = real
        print(f"   batch size {size}", flush=True)
        return size

    model._compute_adaptive_minibatch_size = as_if_alone
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", choices=["boreas100", "boreas100_win", "boreas300", "boreas300_robust", "both"], default=None)
    ap.add_argument("--video-chunks", nargs=3, metavar=("PHOTOS_DIR", "OUT_DIR", "STRIDE"), help="Export schemas.Chunk files for run_video.py")
    ap.add_argument("--batch-video-chunks", type=Path, default=None, help="JSON list of {photos, out, stride} jobs with one model load")
    ap.add_argument("--boreas-dir", type=Path, default=(Path(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2]))) / "boreas"))
    ap.add_argument("--save-best", action="store_true", help="Save best init_ma.npz under boreas/bench/{100,300}/")
    ap.add_argument("--window", type=int, default=32, help="Window size for streaming/hloop")
    ap.add_argument("--overlap", type=int, default=10, help="Overlap size for streaming")
    ap.add_argument("--skel", type=int, default=100, help="Global skeleton size for HLoop")
    args = ap.parse_args()
    if args.bench is None and args.video_chunks is None and args.batch_video_chunks is None:
        args.bench = "both"

    gt_npz = args.boreas_dir / "gt/boreas-2021-08-05-13-34.npz"

    t_load = time.time()
    model = kept("mapanything", load_model)
    print(f"Loaded facebook/map-anything-apache (bf16, Apache-2.0) in {time.time() - t_load:.1f}s\n", flush=True)

    if args.batch_video_chunks is not None:
        import json
        jobs = json.loads(args.batch_video_chunks.read_text())
        for j in jobs:
            print(f"\n=== MapAnything-Apache chunks: {j['out']} (stride={j.get('stride', 4)}) ===", flush=True)
            export_video_chunks(model, Path(j["photos"]), Path(j["out"]), int(j.get("stride", 4)), window=args.window, overlap=args.overlap)
            gc.collect()
            torch.cuda.empty_cache()
        return

    if args.video_chunks is not None:
        photos_dir, out_dir, stride_s = args.video_chunks
        export_video_chunks(model, Path(photos_dir), Path(out_dir), int(stride_s), window=args.window, overlap=args.overlap)
        return

    if args.bench in ("boreas100", "both"):
        img_dir = args.boreas_dir / "bench/100/images"
        imgs = sorted(img_dir.glob("*.jpg"))
        names = [p.name for p in imgs]
        orig_hw = cv2.imread(str(imgs[0])).shape[:2]
        print(f"=== BOREAS 100 ({len(imgs)} photos, {orig_hw[1]}x{orig_hw[0]}) ===", flush=True)

        best = (1e9, None, None)

        # 1. Single pass
        (c2w, K_orig, deps, _), dt, pk = timed_run(lambda: run_single_window(model, imgs, orig_hw))
        m = score_boreas(names, c2w, K_orig, gt_npz, "100 ma_single (1-pass)", dt, pk)
        if m["rmse_sim"] < best[0]:
            best = (m["rmse_sim"], "ma_single", (c2w, K_orig, deps))

        # 2. Geometric-feedback loop: shared median K (2 passes)
        (c2w, K_orig, deps, _), dt, pk = timed_run(
            lambda: run_geom_loop(model, imgs, orig_hw, n_passes=2, feed_pose=False)
        )
        m = score_boreas(names, c2w, K_orig, gt_npz, "100 ma_geom_loop_K (2p)", dt, pk)
        if m["rmse_sim"] < best[0]:
            best = (m["rmse_sim"], "ma_geom_loop_K", (c2w, K_orig, deps))

        # 3. Geometric-feedback loop: shared K + Pass 1 poses (2 passes)
        (c2w, K_orig, deps, _), dt, pk = timed_run(
            lambda: run_geom_loop(model, imgs, orig_hw, n_passes=2, feed_pose=True, pose_stride=1)
        )
        m = score_boreas(names, c2w, K_orig, gt_npz, "100 ma_geom_loop_K+pose", dt, pk)
        if m["rmse_sim"] < best[0]:
            best = (m["rmse_sim"], "ma_geom_loop_K+pose", (c2w, K_orig, deps))

        # 4. Geometric-feedback loop: shared K + sparse Pass 1 poses (stride 5)
        (c2w, K_orig, deps, _), dt, pk = timed_run(
            lambda: run_geom_loop(model, imgs, orig_hw, n_passes=2, feed_pose=True, pose_stride=5)
        )
        m = score_boreas(names, c2w, K_orig, gt_npz, "100 ma_geom_loop_K+p(s5)", dt, pk)
        if m["rmse_sim"] < best[0]:
            best = (m["rmse_sim"], "ma_geom_loop_K+p(s5)", (c2w, K_orig, deps))

        # 5. Geometric-feedback loop: shared K + Pass 1 poses + depths
        (c2w, K_orig, deps, _), dt, pk = timed_run(
            lambda: run_geom_loop(model, imgs, orig_hw, n_passes=2, feed_pose=True, feed_depth=True, pose_stride=1)
        )
        m = score_boreas(names, c2w, K_orig, gt_npz, "100 ma_geom_loop_K+p+d", dt, pk)
        if m["rmse_sim"] < best[0]:
            best = (m["rmse_sim"], "ma_geom_loop_K+p+d", (c2w, K_orig, deps))

        # 6. Training-free latent block looping (LoopMap/LoopVGGT-style damped replay)
        for sb, eb, alpha in [(4, 12, 0.25), (4, 12, 0.50), (0, 16, 0.25)]:
            def _run_lat():
                with latent_loop_context(model, n_loops=2, start_block=sb, end_block=eb, alpha=alpha):
                    return run_single_window(model, imgs, orig_hw)
            (c2w, K_orig, deps, _), dt, pk = timed_run(_run_lat)
            tag = f"100 ma_latent[{sb}:{eb}]a={alpha:.2f}"
            m = score_boreas(names, c2w, K_orig, gt_npz, tag, dt, pk)
            if m["rmse_sim"] < best[0]:
                best = (m["rmse_sim"], tag, (c2w, K_orig, deps))

        if args.save_best and best[2] is not None:
            out_p = args.boreas_dir / "bench/100/init_ma.npz"
            save_init_npz(out_p, names, *best[2])
            print(f"Saved best Boreas 100 ({best[1]}, RMSE={best[0]:.3f}m) -> {out_p}\n", flush=True)

    if args.bench == "boreas100_win":
        img_dir = args.boreas_dir / "bench/100/images"
        imgs = sorted(img_dir.glob("*.jpg"))
        names = [p.name for p in imgs]
        orig_hw = cv2.imread(str(imgs[0])).shape[:2]
        print(f"=== BOREAS 100 IN-DISTRIBUTION WINDOWS ({len(imgs)} photos, {orig_hw[1]}x{orig_hw[0]}) ===", flush=True)

        best = (1e9, None, None)
        for win, ov in [(24, 8), (32, 10), (48, 12)]:
            (c2w, K_orig, deps, _), dt, pk = timed_run(
                lambda w=win, o=ov: run_windowed_single(model, imgs, orig_hw, window=w, overlap=o, with_scale=True)
            )
            m = score_boreas(names, c2w, K_orig, gt_npz, f"100 win{win}_ov{ov}_sim3", dt, pk)
            if m["rmse_sim"] < best[0]:
                best = (m["rmse_sim"], f"win{win}_ov{ov}_sim3", (c2w, K_orig, deps))

            (c2w, K_orig, deps, _), dt, pk = timed_run(
                lambda w=win, o=ov: run_anchored_stream(model, imgs, orig_hw, window=w, overlap=o, post_align="se3")
            )
            m = score_boreas(names, c2w, K_orig, gt_npz, f"100 anch{win}_ov{ov}_se3", dt, pk)
            if m["rmse_sim"] < best[0]:
                best = (m["rmse_sim"], f"anch{win}_ov{ov}_se3", (c2w, K_orig, deps))

            (c2w, K_orig, deps, _), dt, pk = timed_run(
                lambda w=win, o=ov: run_anchored_stream(model, imgs, orig_hw, window=w, overlap=o, post_align="sim3")
            )
            m = score_boreas(names, c2w, K_orig, gt_npz, f"100 anch{win}_ov{ov}_sim3", dt, pk)
            if m["rmse_sim"] < best[0]:
                best = (m["rmse_sim"], f"anch{win}_ov{ov}_sim3", (c2w, K_orig, deps))

            (c2w, K_orig, deps, _), dt, pk = timed_run(
                lambda w=win: run_hloop(model, imgs, orig_hw, skel_size=w, chunk_size=w, skel_loop_K=True, post_align="se3")
            )
            m = score_boreas(names, c2w, K_orig, gt_npz, f"100 hloop{win}_2pK_se3", dt, pk)
            if m["rmse_sim"] < best[0]:
                best = (m["rmse_sim"], f"hloop{win}_2pK_se3", (c2w, K_orig, deps))

        if args.save_best and best[2] is not None:
            out_p = args.boreas_dir / "bench/100/init_ma_best.npz"
            save_init_npz(out_p, names, *best[2])
            print(f"Saved best Boreas 100 win ({best[1]}, RMSE={best[0]:.3f}m) -> {out_p}\n", flush=True)

    if args.bench in ("boreas300", "both"):
        img_dir = args.boreas_dir / "bench/300/images"
        imgs = sorted(img_dir.glob("*.jpg"))
        names = [p.name for p in imgs]
        orig_hw = cv2.imread(str(imgs[0])).shape[:2]
        W, OV, SK = args.window, args.overlap, args.skel
        print(f"=== BOREAS 300 ({len(imgs)} photos, {orig_hw[1]}x{orig_hw[0]}, W={W}, OV={OV}, SK={SK}) ===", flush=True)

        best = (1e9, None, None)

        # 1. Windowed RGB-only + Sim(3) stitching
        (c2w, K_orig, deps, _), dt, pk = timed_run(
            lambda: run_windowed_single(model, imgs, orig_hw, window=W, overlap=OV, with_scale=True)
        )
        m = score_boreas(names, c2w, K_orig, gt_npz, f"300 ma_win{W}_sim3", dt, pk)
        if m["rmse_sim"] < best[0]:
            best = (m["rmse_sim"], f"ma_win{W}_sim3", (c2w, K_orig, deps))

        # 2. Pose-anchored chunk streaming (SE(3))
        (c2w, K_orig, deps, _), dt, pk = timed_run(
            lambda: run_anchored_stream(model, imgs, orig_hw, window=W, overlap=OV, post_align="se3")
        )
        m = score_boreas(names, c2w, K_orig, gt_npz, f"300 ma_anch{W}_se3", dt, pk)
        if m["rmse_sim"] < best[0]:
            best = (m["rmse_sim"], f"ma_anch{W}_se3", (c2w, K_orig, deps))

        # 3. Pose-anchored chunk streaming (Sim(3))
        (c2w, K_orig, deps, _), dt, pk = timed_run(
            lambda: run_anchored_stream(model, imgs, orig_hw, window=W, overlap=OV, post_align="sim3")
        )
        m = score_boreas(names, c2w, K_orig, gt_npz, f"300 ma_anch{W}_sim3", dt, pk)
        if m["rmse_sim"] < best[0]:
            best = (m["rmse_sim"], f"ma_anch{W}_sim3", (c2w, K_orig, deps))

        # 4. Hierarchical Global-to-Local Looping (HLoop): global skeleton -> anchored local chunks (SE(3))
        (c2w, K_orig, deps, _), dt, pk = timed_run(
            lambda: run_hloop(model, imgs, orig_hw, skel_size=SK, chunk_size=W, skel_loop_K=False, post_align="se3")
        )
        m = score_boreas(names, c2w, K_orig, gt_npz, f"300 ma_hloop{SK}->{W}_1p", dt, pk)
        if m["rmse_sim"] < best[0]:
            best = (m["rmse_sim"], f"ma_hloop{SK}->{W}_1p", (c2w, K_orig, deps))

        # 5. Hierarchical Global-to-Local Looping (HLoop) + 2-pass K-loop on global skeleton
        (c2w, K_orig, deps, _), dt, pk = timed_run(
            lambda: run_hloop(model, imgs, orig_hw, skel_size=SK, chunk_size=W, skel_loop_K=True, post_align="se3")
        )
        m = score_boreas(names, c2w, K_orig, gt_npz, f"300 ma_hloop{SK}->{W}_2pK", dt, pk)
        if m["rmse_sim"] < best[0]:
            best = (m["rmse_sim"], f"ma_hloop{SK}->{W}_2pK", (c2w, K_orig, deps))

        if args.save_best and best[2] is not None:
            out_p = args.boreas_dir / "bench/300/init_ma.npz"
            save_init_npz(out_p, names, *best[2])
            print(f"Saved best Boreas 300 ({best[1]}, RMSE={best[0]:.3f}m) -> {out_p}\n", flush=True)

    if args.bench == "boreas300_robust":
        img_dir = args.boreas_dir / "bench/300/images"
        imgs = sorted(img_dir.glob("*.jpg"))
        names = [p.name for p in imgs]
        orig_hw = cv2.imread(str(imgs[0])).shape[:2]
        print(f"=== BOREAS 300 ROBUST HLOOP & LARGER WINDOWS ({len(imgs)} photos) ===", flush=True)

        best = (1e9, None, None)

        # 1. 64-view pose-anchored streaming (overlap 16, SE(3))
        (c2w, K_orig, deps, _), dt, pk = timed_run(
            lambda: run_anchored_stream(model, imgs, orig_hw, window=64, overlap=16, post_align="se3")
        )
        m = score_boreas(names, c2w, K_orig, gt_npz, "300 ma_anch64_se3", dt, pk)
        if m["rmse_sim"] < best[0]:
            best = (m["rmse_sim"], "ma_anch64_se3", (c2w, K_orig, deps))

        # 2. 100-view pose-anchored streaming (overlap 20, SE(3) — same window size as LoopMap!)
        (c2w, K_orig, deps, _), dt, pk = timed_run(
            lambda: run_anchored_stream(model, imgs, orig_hw, window=100, overlap=20, post_align="se3")
        )
        m = score_boreas(names, c2w, K_orig, gt_npz, "300 ma_anch100_se3", dt, pk)
        if m["rmse_sim"] < best[0]:
            best = (m["rmse_sim"], "ma_anch100_se3", (c2w, K_orig, deps))

        # 3. Robust HLoop 100->48 (kinematic outlier filter + IRLS SE(3))
        (c2w, K_orig, deps, _), dt, pk = timed_run(
            lambda: run_hloop(model, imgs, orig_hw, skel_size=100, chunk_size=48, skel_loop_K=False, post_align="se3", robust_filter=True)
        )
        m = score_boreas(names, c2w, K_orig, gt_npz, "300 ma_hloop_rob100->48", dt, pk)
        if m["rmse_sim"] < best[0]:
            best = (m["rmse_sim"], "ma_hloop_rob100->48", (c2w, K_orig, deps))

        # 4. Robust HLoop 100->64 (kinematic outlier filter + IRLS SE(3))
        (c2w, K_orig, deps, _), dt, pk = timed_run(
            lambda: run_hloop(model, imgs, orig_hw, skel_size=100, chunk_size=64, skel_loop_K=False, post_align="se3", robust_filter=True)
        )
        m = score_boreas(names, c2w, K_orig, gt_npz, "300 ma_hloop_rob100->64", dt, pk)
        if m["rmse_sim"] < best[0]:
            best = (m["rmse_sim"], "ma_hloop_rob100->64", (c2w, K_orig, deps))

        if args.save_best and best[2] is not None:
            out_p = args.boreas_dir / "bench/300/init_ma_rob.npz"
            save_init_npz(out_p, names, *best[2])
            print(f"Saved best Boreas 300 robust ({best[1]}, RMSE={best[0]:.3f}m) -> {out_p}\n", flush=True)


if __name__ == "__main__":
    main()

"""Build compact (~1.7 MB/block), privacy-preserving VPS maps from a finished run_video.py output.

Reads posed metric ENU frames + LoopMap depths from `out/<name>/`, splits the route into
overlapping ~100 m geo-indexed street blocks, trains one SlotCrossAttnMap per block with
strong weather/night augmentations (and optional 3D Gaussian Splat novel views!), discards all
raw images, and evaluates held-out 6-DoF relocalization accuracy.

Usage:
  python vps/build_map.py --scene out/birmingham_3min --out out/birmingham_3min/vps
  python vps/build_map.py --scene out/birmingham --out out/birmingham/vps --block-m 100 --steps 2500
  python vps/build_map.py --scene out/birmingham_3min --out out/birmingham_3min/vps --splat path/to/splat.pt
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]

import scenelib
from vps.model import (
    FeatureBackbone,
    SlotCrossAttnMap,
    augment_bgr,
    enu_projection_scales,
    patch_grid_centers,
    preprocess_bgr,
)


def load_scene_frames(scene_dir: Path) -> Tuple[List[dict], dict]:
    """Reconstruct exact metric ENU camera poses, intrinsics, and depths matching scenelib.py."""
    work = scene_dir / "work"
    lm = np.load(work / "motion.npz")
    P, keys, chunks, lm_scales = lm["poses"], lm["keyframes"], lm["chunk"], lm["scale"]
    L, _ = scenelib.level(P, keys)

    # Read geo-referenced track.csv
    rows = list(csv.DictReader((scene_dir / "track.csv").open()))
    t_sec = np.array([float(r["seconds"]) for r in rows])
    lats = np.array([float(r["lat"]) for r in rows])
    lons = np.array([float(r["lon"]) for r in rows])
    alts = np.array([float(r["height_m"]) for r in rows])
    yaws = np.array([float(r["heading_deg"]) for r in rows])

    settings = json.loads((work / "settings.json").read_text())
    start_s = float(settings.get("start", 0.0))
    fps = 10.0
    frame_idx = np.round((t_sec - start_s) * fps).astype(int)
    first_frame = int(frame_idx[0])

    # Local ENU origin at first frame
    lat0, lon0, alt0 = float(lats[0]), float(lons[0]), float(alts[0])
    kx, ky = enu_projection_scales(lat0)
    track_e = (lons - lon0) * kx
    track_n = (lats - lat0) * ky
    track_u = alts - alt0

    # Interpolate to every frame index 0..len(P)-1
    every = np.arange(len(P))
    e_all = np.interp(every, frame_idx, track_e)
    n_all = np.interp(every, frame_idx, track_n)
    u_all = np.interp(every, frame_idx, track_u)
    yaw_rad = np.deg2rad(yaws)
    yaw_all = np.rad2deg(
        np.arctan2(np.interp(every, frame_idx, np.sin(yaw_rad)), np.interp(every, frame_idx, np.cos(yaw_rad)))
    ) % 360.0

    # Recover per-frame metric scale relative to LoopMap's planar path (matches run_video.py:298)
    path, turn = scenelib.plan(L)
    xy_all = np.c_[e_all, n_all]
    _, _, scale_all = scenelib.attach(path, turn, frame_idx, np.c_[track_e, track_n])

    parts = [np.load(f) for f in sorted((work / "chunks").glob("chunk_*.npz"))]
    photo_dir = work / "photos"

    frames = []
    for k, c, s_chunk in zip(keys, chunks, lm_scales):
        k = int(k)
        if k < first_frame:
            continue
        img_path = photo_dir / f"{k:06d}.jpg"
        if not img_path.exists():
            continue
        part = parts[int(c)]
        j = int(np.searchsorted(part["frames"], k))
        if j >= len(part["frames"]) or int(part["frames"][j]) != k:
            continue

        # Exact camera-to-ENU rotation matching scenelib.py:142-157
        R_tilt = L[k, :3, :3].T @ P[k, :3, :3]  # cam -> level (X right, Y down, Z fwd)
        a = math.radians(float(yaw_all[k]))
        R_lvl_to_enu = np.array(
            [
                [math.cos(a), 0.0, math.sin(a)],
                [-math.sin(a), 0.0, math.cos(a)],
                [0.0, -1.0, 0.0],
            ],
            dtype=np.float64,
        )
        R_c2w = R_lvl_to_enu @ R_tilt
        t_c2w = np.array([e_all[k], n_all[k], u_all[k]], dtype=np.float64)

        depth_m = (part["depth"][j] * float(s_chunk) * float(scale_all[k])).astype(np.float32)
        K_small = part["K"][j].astype(np.float64)
        h_s, w_s = int(part["size"][0]), int(part["size"][1])

        frames.append(
            dict(
                frame=k,
                path=img_path,
                R_c2w=R_c2w,
                t_c2w=t_c2w,
                depth=depth_m,
                K_small=K_small,
                depth_img_hw=(h_s, w_s),
                lat=float(lat0 + n_all[k] / ky),
                lon=float(lon0 + e_all[k] / kx),
                alt=float(alt0 + u_all[k]),
                yaw=float(yaw_all[k]),
            )
        )

    origin = dict(lat0=lat0, lon0=lon0, alt0=alt0, kx=kx, ky=ky)
    return frames, origin


def scale_K(K_small: np.ndarray, small_hw: Tuple[int, int], target_hw: Tuple[int, int]) -> np.ndarray:
    hs, ws = small_hw
    ht, wt = target_hw
    K = K_small.copy()
    K[0, :] *= wt / ws
    K[1, :] *= ht / hs
    return K


def lift_patches_to_enu(
    frame: dict,
    bgr: np.ndarray,
    uv_orig: np.ndarray,
    d_min: float = 1.0,
    d_max: float = 28.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Lift patch centers uv_orig [N, 2] into metric ENU 3D points + validity mask."""
    H, W = bgr.shape[:2]
    K = scale_K(frame["K_small"], frame["depth_img_hw"], (H, W))
    depth = frame["depth"]
    hd, wd = depth.shape

    u_d = ((uv_orig[:, 0] + 0.5) * wd / W - 0.5).astype(np.float32)
    v_d = ((uv_orig[:, 1] + 0.5) * hd / H - 0.5).astype(np.float32)
    d = cv2.remap(depth, u_d[:, None], v_d[:, None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[:, 0]

    # Filter depth discontinuities (thin objects / sky edges) using local depth ratio
    d_dil = cv2.dilate(depth, np.ones((3, 3), np.uint8))
    d_ero = cv2.erode(depth, np.ones((3, 3), np.uint8))
    ratio = cv2.remap(
        d_dil / np.maximum(d_ero, 1e-4),
        u_d[:, None],
        v_d[:, None],
        cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_REPLICATE,
    )[:, 0]

    # Filter sky using scenelib's sky_mask
    sky = scenelib.sky_mask(bgr)
    ui = np.clip(np.round(uv_orig[:, 0]).astype(int), 0, W - 1)
    vi = np.clip(np.round(uv_orig[:, 1]).astype(int), 0, H - 1)
    is_sky = sky[vi, ui]

    x_cam = (uv_orig[:, 0] - K[0, 2]) / K[0, 0] * d
    y_cam = (uv_orig[:, 1] - K[1, 2]) / K[1, 1] * d
    X_cam = np.stack([x_cam, y_cam, d], axis=1)
    X_enu = (X_cam @ frame["R_c2w"].T + frame["t_c2w"]).astype(np.float32)

    valid = (d > d_min) & (d < d_max) & (ratio < 1.35) & (~is_sky) & np.isfinite(X_enu).all(1)
    return X_enu, valid


def apply_refined(block_frames: List[dict], ba_file: Path) -> List[dict]:
    """The block's frames with the BA-refined cameras, lens and depth from vps/refine.py."""
    z = np.load(ba_file)
    assert [f["frame"] for f in block_frames] == z["frame"].tolist(), "refined for a different split"
    h, w = cv2.imread(str(block_frames[0]["path"])).shape[:2]
    return [
        dict(f, R_c2w=T[:3, :3], t_c2w=T[:3, 3], depth=f["depth"] * np.float32(s), K_small=scale_K(z["K"], (h, w), f["depth_img_hw"]))
        for f, T, s in zip(block_frames, z["c2w"], z["stretch"])
    ]


def split_into_blocks(frames: List[dict], block_m: float = 100.0, overlap_m: float = 20.0) -> List[List[int]]:
    """Split sequential frames into overlapping ~block_m metre street blocks."""
    pts = np.array([f["t_c2w"][:2] for f in frames])
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    total = float(arc[-1])
    if total <= block_m * 1.25:
        return [list(range(len(frames)))]

    step = max(10.0, block_m - overlap_m)
    blocks = []
    start_s = 0.0
    while start_s < total - 15.0:
        end_s = start_s + block_m
        idxs = np.flatnonzero((arc >= start_s) & (arc <= end_s)).tolist()
        if len(idxs) >= 12:
            blocks.append(idxs)
        if end_s >= total:
            break
        start_s += step
    return blocks


def solve_pnp_frame(
    uv: np.ndarray,
    xyz_enu: np.ndarray,
    conf: np.ndarray,
    K: np.ndarray,
    top_k: int = 300,
) -> Optional[Tuple[np.ndarray, np.ndarray, int]]:
    """Solve 6-DoF camera pose (R_c2w, t_c2w, num_inliers) from predicted 2D-3D correspondences."""
    if len(uv) < 8:
        return None
    order = np.argsort(-conf)[: min(top_k, len(uv))]
    pts2d = uv[order].astype(np.float64)
    pts3d = xyz_enu[order].astype(np.float64)

    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        pts3d,
        pts2d,
        K.astype(np.float64),
        None,
        iterationsCount=500,
        reprojectionError=8.0,
        confidence=0.99,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not ok or inliers is None or len(inliers) < 8:
        return None
    inl = inliers[:, 0]
    rvec, tvec = cv2.solvePnPRefineLM(pts3d[inl], pts2d[inl], K.astype(np.float64), None, rvec, tvec)
    R_w2c, _ = cv2.Rodrigues(rvec)
    R_c2w = R_w2c.T
    t_c2w = (-R_c2w @ tvec.reshape(3)).reshape(3)
    return R_c2w, t_c2w, int(len(inl))


def pose_errors(R_pred: np.ndarray, t_pred: np.ndarray, R_gt: np.ndarray, t_gt: np.ndarray) -> Tuple[float, float]:
    t_err = float(np.linalg.norm(t_pred - t_gt))
    cos_a = float(np.clip((np.trace(R_pred.T @ R_gt) - 1.0) / 2.0, -1.0, 1.0))
    r_err = math.degrees(math.acos(cos_a))
    return t_err, r_err


def train_block(
    block_frames: List[dict],
    backbone: FeatureBackbone,
    origin: dict,
    args: argparse.Namespace,
    device: str,
) -> Tuple[dict, dict]:
    """Train one compact SlotCrossAttnMap block and evaluate on held-out frames."""
    # Split train / held-out frames (every Nth frame held out strictly for eval)
    held_idx = set(range(args.holdout // 2, len(block_frames), args.holdout)) if args.holdout > 0 else set()
    train_frames = [f for i, f in enumerate(block_frames) if i not in held_idx]
    val_frames = [f for i, f in enumerate(block_frames) if i in held_idx]

    # Block local ENU center (so coordinates stay small around 0 for crisp MLP precision)
    block_center = np.mean([f["t_c2w"] for f in train_frames], axis=0).astype(np.float32)

    # Pre-cache clean + augmented frozen features + 3D ENU targets in RAM (fast, low VRAM)
    feat_bank, xyz_bank, uv_bank = [], [], []
    aug_copies = max(1, args.aug_copies)
    for f in train_frames:
        bgr0 = cv2.imread(str(f["path"]))
        t0, sx, sy = preprocess_bgr(bgr0, args.long_side, backbone.stride)
        hf, wf = t0.shape[2] // backbone.stride, t0.shape[3] // backbone.stride
        uv = patch_grid_centers(hf, wf, backbone.stride, sx, sy)
        X_enu, valid = lift_patches_to_enu(f, bgr0, uv)
        if valid.sum() < 24:
            continue
        X_local = X_enu[valid] - block_center

        # Copy 0 = clean; Copies 1..aug_copies-1 = night/rain/blur/jitter augmented
        for c_idx in range(aug_copies):
            bgr = bgr0 if c_idx == 0 else augment_bgr(bgr0, strong=True)
            t_in, _, _ = preprocess_bgr(bgr, args.long_side, backbone.stride)
            with torch.no_grad():
                fm = backbone(t_in.to(device))[0]  # [C, hf, wf]
            toks = fm.permute(1, 2, 0).reshape(-1, backbone.out_dim)[valid].half().cpu()
            feat_bank.append(toks)
            xyz_bank.append(torch.from_numpy(X_local).half())
            uv_bank.append(torch.from_numpy(uv[valid]).float())

    if not feat_bank:
        raise RuntimeError("No valid 3D patches found in this block.")

    all_feat = torch.cat(feat_bank, dim=0)  # [M_total, C] fp16 in RAM
    all_xyz = torch.cat(xyz_bank, dim=0)    # [M_total, 3] fp16 in RAM
    n_total = len(all_feat)

    model = SlotCrossAttnMap(
        in_dim=backbone.out_dim,
        dim=args.dim,
        num_slots=args.slots,
        num_layers=args.layers,
        num_heads=4,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.1)

    t_start = time.time()
    model.train()
    batch_patches = min(args.batch_patches, n_total)
    for step in range(args.steps):
        idx = torch.randint(0, n_total, (batch_patches,))
        x = all_feat[idx].to(device, dtype=torch.float32)[None]  # [1, B, C]
        y = all_xyz[idx].to(device, dtype=torch.float32)[None]   # [1, B, 3]

        _dt = torch.bfloat16 if (device == "cuda" and torch.cuda.get_device_capability()[0] >= 8) else torch.float16
        with torch.amp.autocast("cuda", dtype=_dt, enabled=device == "cuda"):
            pred_xyz, log_sigma = model(x)
            err = F.smooth_l1_loss(pred_xyz, y, beta=0.5, reduction="none").sum(-1)  # [1, B]
            # Aleatoric uncertainty loss (automatically down-weights ambiguous/dynamic patches)
            loss = (torch.exp(-log_sigma) * err + 0.25 * log_sigma).mean()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

    train_s = time.time() - t_start

    # Evaluate on held-out frames (both clean and synthetic night/rain!)
    model.eval()
    eval_stats = {}
    for split_name, do_aug in (("clean", False), ("night_rain", True)):
        t_errs, r_errs, inliers_list = [], [], []
        for f in val_frames:
            bgr = cv2.imread(str(f["path"]))
            if do_aug:
                bgr = augment_bgr(bgr, strong=True)
            H, W = bgr.shape[:2]
            K = scale_K(f["K_small"], f["depth_img_hw"], (H, W))
            t_in, sx, sy = preprocess_bgr(bgr, args.long_side, backbone.stride)
            hf, wf = t_in.shape[2] // backbone.stride, t_in.shape[3] // backbone.stride
            uv = patch_grid_centers(hf, wf, backbone.stride, sx, sy)
            with torch.no_grad():
                fm = backbone(t_in.to(device))[0]
                toks = fm.permute(1, 2, 0).reshape(1, -1, backbone.out_dim)
                pred_xyz, log_sigma = model(toks)
            xyz_enu = pred_xyz[0].cpu().numpy() + block_center
            conf = (-log_sigma[0]).cpu().numpy()
            sol = solve_pnp_frame(uv, xyz_enu, conf, K)
            if sol is None:
                t_errs.append(999.0)
                r_errs.append(180.0)
                inliers_list.append(0)
            else:
                R_p, t_p, n_inl = sol
                te, re = pose_errors(R_p, t_p, f["R_c2w"], f["t_c2w"])
                t_errs.append(te)
                r_errs.append(re)
                inliers_list.append(n_inl)

        if t_errs:
            te_a, re_a = np.array(t_errs), np.array(r_errs)
            eval_stats[split_name] = dict(
                n=len(te_a),
                med_t_m=round(float(np.median(te_a)), 3),
                med_r_deg=round(float(np.median(re_a)), 2),
                acc_25cm_2deg=round(float(100.0 * np.mean((te_a < 0.25) & (re_a < 2.0))), 1),
                acc_50cm_5deg=round(float(100.0 * np.mean((te_a < 0.50) & (re_a < 5.0))), 1),
                acc_1m_5deg=round(float(100.0 * np.mean((te_a < 1.00) & (re_a < 5.0))), 1),
                med_inliers=int(np.median(inliers_list)),
            )

    # Compute GPS bounding box for coarse block selection
    lats = [f["lat"] for f in train_frames]
    lons = [f["lon"] for f in train_frames]
    meta = dict(
        backbone=backbone.kind,
        long_side=args.long_side,
        model_cfg=model.config(),
        origin=origin,
        block_center_enu=block_center.tolist(),
        lat_min=float(min(lats)),
        lat_max=float(max(lats)),
        lon_min=float(min(lons)),
        lon_max=float(max(lons)),
        n_train_frames=len(train_frames),
        n_patches=n_total,
        train_s=round(train_s, 1),
        eval=eval_stats,
    )
    payload = dict(
        meta=meta,
        state_dict={k: v.detach().half().cpu() for k, v in model.state_dict().items()},
    )
    return payload, meta


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scene", type=Path, required=True, help="Finished run_video.py output dir (e.g. out/birmingham_3min)")
    p.add_argument("--out", type=Path, required=True, help="Output VPS map folder (stores ONLY compact .pt blocks + index.json)")
    p.add_argument("--backbone", choices=["dinov2", "resnet34"], default="dinov2")
    p.add_argument("--long-side", type=int, default=518)
    p.add_argument("--block-m", type=float, default=100.0, help="Street block length in metres")
    p.add_argument("--overlap-m", type=float, default=20.0, help="Overlap between adjacent blocks in metres")
    p.add_argument("--slots", type=int, default=256, help="Number of learned abstract 3D map slots per block")
    p.add_argument("--dim", type=int, default=256, help="Cross-attention hidden dim")
    p.add_argument("--layers", type=int, default=2, help="Cross-attention decoder layers")
    p.add_argument("--steps", type=int, default=2000, help="Optimization steps per block")
    p.add_argument("--batch-patches", type=int, default=1024)
    p.add_argument("--aug-copies", type=int, default=3, help="1 clean + (N-1) night/rain/blur copies per training frame")
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--holdout", type=int, default=8, help="Hold out every Nth frame for quantitative evaluation")
    p.add_argument("--ba", type=Path, default=None, help="Folder from vps/refine.py: BA-refined cameras per block")
    p.add_argument("--only", type=int, nargs="*", default=None, help="Build only these blocks")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Loading scene poses & depths from {args.scene} ...", flush=True)
    frames, origin = load_scene_frames(args.scene)
    blocks = split_into_blocks(frames, args.block_m, args.overlap_m)
    print(f"Loaded {len(frames)} keyframes -> {len(blocks)} geo-blocks (~{args.block_m:.0f} m each)", flush=True)

    backbone = FeatureBackbone(args.backbone).to(device)
    args.out.mkdir(parents=True, exist_ok=True)

    index = dict(scene=str(args.scene), origin=origin, backbone=args.backbone, blocks=[])
    total_mb = 0.0
    for b_idx, idxs in enumerate(blocks):
        if args.only is not None and b_idx not in args.only:
            continue
        b_frames = [frames[i] for i in idxs]
        if args.ba:
            b_frames = apply_refined(b_frames, args.ba / f"block_{b_idx:03d}.npz")
        print(f"\n[Block {b_idx:03d}] {len(b_frames)} frames ...", flush=True)
        payload, meta = train_block(b_frames, backbone, origin, args, device)
        b_path = args.out / f"block_{b_idx:03d}.pt"
        torch.save(payload, b_path)
        size_mb = b_path.stat().st_size / (1024 * 1024)
        total_mb += size_mb
        meta["file"] = b_path.name
        meta["size_mb"] = round(size_mb, 2)
        index["blocks"].append(meta)

        ev = meta["eval"].get("clean", {})
        ev_n = meta["eval"].get("night_rain", {})
        print(
            f"  saved {b_path.name} ({size_mb:.2f} MB) in {meta['train_s']:.1f}s | "
            f"held-out clean: med {ev.get('med_t_m', -1):.2f} m / {ev.get('med_r_deg', -1):.1f} deg "
            f"(<50cm/5deg: {ev.get('acc_50cm_5deg', 0):.1f}%) | "
            f"night/rain: med {ev_n.get('med_t_m', -1):.2f} m / {ev_n.get('med_r_deg', -1):.1f} deg",
            flush=True,
        )

    (args.out / "index.json").write_text(json.dumps(index, indent=2))
    print(f"\nDone! Packed {len(blocks)} privacy-preserving blocks ({total_mb:.2f} MB total, 0 photos stored) -> {args.out}", flush=True)


if __name__ == "__main__":
    main()

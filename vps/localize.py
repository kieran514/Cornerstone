"""Coarse-to-fine 6-DoF relocalization against compact privacy-preserving VPS blocks.

Step 1 (Coarse): Given a noisy GPS coordinate (--lat --lon) or auto-search, selects candidate
                 ~100 m geo-blocks from `index.json` (each ~1.7 MB, zero raw photos stored).
Step 2 (Fine):   Runs frozen DINOv2/ResNet34 + block SlotCrossAttnMap -> dense 2D-3D ENU coords ->
                 cv2.solvePnPRansac + LM refinement -> exact 6-DoF (lat, lon, alt, yaw, pitch, roll).
Step 3 (Verify): Optionally projects the Pass-1 3D point cloud from `out/<scene>/scene.js` onto
                 the query photo so you can visually verify cm-level alignment without RTK GT!

Usage:
  python vps/localize.py --map out/birmingham_3min/vps --image query.jpg --lat LAT --lon LON
  python vps/localize.py --map out/birmingham_3min/vps --image query.jpg --lat LAT --lon LON --scene out/birmingham_3min --save-vis verify.jpg
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]

from vps.build_map import solve_pnp_frame
from vps.model import (
    FeatureBackbone,
    SlotCrossAttnMap,
    enu_projection_scales,
    patch_grid_centers,
    preprocess_bgr,
)


def select_blocks(index: dict, lat: Optional[float], lon: Optional[float], radius_m: float = 60.0) -> List[dict]:
    """Select candidate map blocks within radius_m of coarse (lat, lon), or all blocks if None."""
    blocks = index["blocks"]
    if lat is None or lon is None:
        return blocks
    kx, ky = enu_projection_scales(lat)
    scored = []
    for b in blocks:
        dlat = max(0.0, b["lat_min"] - lat, lat - b["lat_max"]) * ky
        dlon = max(0.0, b["lon_min"] - lon, lon - b["lon_max"]) * kx
        dist = math.hypot(dlat, dlon)
        if dist <= radius_m:
            scored.append((dist, b))
    scored.sort(key=lambda x: x[0])
    return [b for _, b in scored] or [min(blocks, key=lambda b: math.hypot((0.5 * (b["lat_min"] + b["lat_max"]) - lat) * ky, (0.5 * (b["lon_min"] + b["lon_max"]) - lon) * kx))]


def estimate_K(W: int, H: int, fov_deg: float = 68.0) -> np.ndarray:
    """Default pinhole K from horizontal FOV (iPhone 1x landscape is ~68 deg)."""
    f = 0.5 * W / math.tan(math.radians(fov_deg) / 2.0)
    return np.array([[f, 0.0, W / 2.0], [0.0, f, H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def enu_pose_to_geo(R_c2w: np.ndarray, t_c2w: np.ndarray, origin: dict) -> dict:
    """Convert local ENU camera pose (R_c2w, t_c2w) to (lat, lon, height_m, yaw, pitch, roll)."""
    lat = origin["lat0"] + float(t_c2w[1]) / origin["ky"]
    lon = origin["lon0"] + float(t_c2w[0]) / origin["kx"]
    alt = origin["alt0"] + float(t_c2w[2])
    fwd = R_c2w[:, 2]  # camera +Z in ENU [E, N, U]
    right = R_c2w[:, 0]
    yaw = math.degrees(math.atan2(fwd[0], fwd[1])) % 360.0
    pitch = math.degrees(math.asin(float(np.clip(fwd[2], -1.0, 1.0))))
    roll = math.degrees(math.atan2(-right[2], -R_c2w[2, 1]))
    return dict(lat=lat, lon=lon, height_m=alt, heading_deg=yaw, pitch_deg=pitch, roll_deg=roll)


def project_scene_overlay(
    bgr: np.ndarray,
    K: np.ndarray,
    R_c2w: np.ndarray,
    t_c2w: np.ndarray,
    scene_dir: Path,
    origin: dict,
) -> np.ndarray:
    """Project Pass-1 3D point cloud from scene.js onto the query photo for visual verification."""
    text = (scene_dir / "scene.js").read_text()
    # scene.js format: window.LOCAL={json:{...},bin:"..."}
    j_start = text.index("json:") + 5
    b_tag = text.index(',bin:"')
    meta = json.loads(text[j_start:b_tag])
    b64 = text[b_tag + 6 : text.rindex('"')]
    raw = base64.b64decode(b64)

    n_pts = meta["cum"][-1]
    pts_u2 = np.frombuffer(raw[: n_pts * 6], dtype="<u2").reshape(n_pts, 3).astype(np.float32)
    rgb_u1 = np.frombuffer(raw[n_pts * 6 : n_pts * 9], dtype=np.uint8).reshape(n_pts, 3)

    # scenelib.py stores [e, up_rel_cam, -n] quantized by unit + offset
    pts_s = pts_u2 * float(meta["unit"]) + np.array(meta["offset"], np.float32)
    # Convert back to ENU: E = pts_s[:, 0], N = -pts_s[:, 2], U = pts_s[:, 1] - camera_height_approx
    # Note: scene.js offset was relative to projection(lat_start, lon_start); align using first track point
    # First transform into camera coordinates
    E = pts_s[:, 0]
    N = -pts_s[:, 2]
    U = pts_s[:, 1] - 1.5  # relative ground->camera height offset
    # Shift scene coordinates to match our ENU origin (first track point in scene.js)
    tr0 = meta["track"][0]
    X_enu = np.stack([E - tr0[1], N - tr0[2], U], axis=1).astype(np.float64)

    R_w2c = R_c2w.T
    X_cam = (X_enu - t_c2w[None]) @ R_w2c.T
    z = X_cam[:, 2]
    ok = (z > 0.8) & (z < 35.0)
    X_cam, rgb_u1, z = X_cam[ok], rgb_u1[ok], z[ok]

    H, W = bgr.shape[:2]
    u = (X_cam[:, 0] / z * K[0, 0] + K[0, 2]).astype(int)
    v = (X_cam[:, 1] / z * K[1, 1] + K[1, 2]).astype(int)
    in_im = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u, v, rgb_u1, z = u[in_im], v[in_im], rgb_u1[in_im], z[in_im]

    # Painter's algorithm (far to near)
    order = np.argsort(-z)
    canvas = bgr.copy()
    proj = np.zeros_like(bgr)
    proj[v[order], u[order]] = rgb_u1[order, ::-1]
    mask = proj.any(axis=2)
    canvas[mask] = (0.45 * canvas[mask] + 0.55 * proj[mask]).astype(np.uint8)
    return np.hstack([bgr, canvas])


def localize_one(
    img_path: Path,
    index: dict,
    map_dir: Path,
    backbone: FeatureBackbone,
    lat: Optional[float],
    lon: Optional[float],
    radius_m: float,
    fov_deg: float,
    device: str,
) -> dict:
    t0 = time.time()
    bgr = cv2.imread(str(img_path))
    if bgr is None:
        raise FileNotFoundError(img_path)
    H, W = bgr.shape[:2]
    K = estimate_K(W, H, fov_deg)

    candidates = select_blocks(index, lat, lon, radius_m)
    long_side = candidates[0]["long_side"]
    t_in, sx, sy = preprocess_bgr(bgr, long_side, backbone.stride)
    hf, wf = t_in.shape[2] // backbone.stride, t_in.shape[3] // backbone.stride
    uv = patch_grid_centers(hf, wf, backbone.stride, sx, sy)

    with torch.no_grad():
        fm = backbone(t_in.to(device))[0]
        toks = fm.permute(1, 2, 0).reshape(1, -1, backbone.out_dim)

    best = None
    for b_meta in candidates:
        ckpt = torch.load(map_dir / b_meta["file"], map_location=device, weights_only=False)
        model = SlotCrossAttnMap(**b_meta["model_cfg"]).to(device)
        model.load_state_dict({k: v.float() for k, v in ckpt["state_dict"].items()})
        model.eval()
        with torch.no_grad():
            pred_xyz, log_sigma = model(toks)
        center = np.array(b_meta["block_center_enu"], dtype=np.float32)
        xyz_enu = pred_xyz[0].cpu().numpy() + center
        conf = (-log_sigma[0]).cpu().numpy()
        sol = solve_pnp_frame(uv, xyz_enu, conf, K)
        if sol is not None:
            R_c2w, t_c2w, n_inl = sol
            if best is None or n_inl > best["inliers"]:
                best = dict(
                    block=b_meta["file"],
                    inliers=n_inl,
                    R_c2w=R_c2w,
                    t_c2w=t_c2w,
                    K=K,
                    bgr=bgr,
                )

    elapsed_ms = (time.time() - t0) * 1000.0
    if best is None:
        return dict(ok=False, image=img_path.name, ms=round(elapsed_ms, 1))

    geo = enu_pose_to_geo(best["R_c2w"], best["t_c2w"], index["origin"])
    best.update(ok=True, image=img_path.name, ms=round(elapsed_ms, 1), geo=geo)
    return best


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--map", type=Path, required=True, help="VPS map directory containing index.json and block_*.pt")
    p.add_argument("--image", type=Path, required=True, help="Query image file (or directory of images)")
    p.add_argument("--lat", type=float, default=None, help="Coarse GPS latitude (optional)")
    p.add_argument("--lon", type=float, default=None, help="Coarse GPS longitude (optional)")
    p.add_argument("--radius", type=float, default=60.0, help="Coarse GPS block search radius in metres")
    p.add_argument("--fov", type=float, default=68.0, help="Query horizontal FOV in degrees (iPhone 1x ~68)")
    p.add_argument("--scene", type=Path, default=None, help="Optional run_video.py scene dir for 3D overlay verification")
    p.add_argument("--save-vis", type=Path, default=None, help="Path to save side-by-side 3D projection overlay")
    args = p.parse_args()

    index = json.loads((args.map / "index.json").read_text())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    backbone = FeatureBackbone(index["backbone"]).to(device)

    images = sorted(args.image.glob("*.jpg")) + sorted(args.image.glob("*.png")) if args.image.is_dir() else [args.image]
    for img_path in images:
        res = localize_one(img_path, index, args.map, backbone, args.lat, args.lon, args.radius, args.fov, device)
        if not res["ok"]:
            print(f"{img_path.name}: FAILED ({res['ms']:.0f} ms)", flush=True)
            continue
        g = res["geo"]
        print(
            f"{img_path.name}: {res['block']} | {res['inliers']} inliers | {res['ms']:.0f} ms | "
            f"lat={g['lat']:.7f}, lon={g['lon']:.7f}, alt={g['height_m']:.2f} m, "
            f"yaw={g['heading_deg']:.1f} deg, pitch={g['pitch_deg']:.1f} deg, roll={g['roll_deg']:.1f} deg",
            flush=True,
        )
        if args.scene and args.save_vis:
            vis = project_scene_overlay(res["bgr"], res["K"], res["R_c2w"], res["t_c2w"], args.scene, index["origin"])
            out_path = args.save_vis / f"verify_{img_path.name}" if args.image.is_dir() else args.save_vis
            out_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_path), vis)
            print(f"  saved visual verification -> {out_path}", flush=True)


if __name__ == "__main__":
    main()

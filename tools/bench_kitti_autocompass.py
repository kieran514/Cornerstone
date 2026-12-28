"""Official KITTI Test2 Single-Frame AutoCompass / OrienterNet Benchmark.

Evaluates BOTH:
  - OrienterNet (CC-BY-NC-SA, `orienternet_mgl.ckpt`)
  - Cornerstone-Compass v1 / v2 (100% Apache-2.0)

on the exact official KITTI Test2 split (`test2_files.txt`, 7,542 images across 8 unseen drives,
with official fixed `shifts` at +-20 m), using the exact `LateralLongitudinalError` + `AngleError`
metrics from OrienterNet Table 2 and Niantic AutoCompass Table 1:
  - Protocol A (Official KITTI +-20 m, +-10 deg prior): directly comparable to Niantic AutoCompass
    published KITTI Lateral (70.8 / 91.1 / 94.2%) and Longitudinal (34.1 / 70.8 / 77.6%) @ 1/3/5 m.
  - Protocol B (Cold-start +-20 m, 360 deg unknown heading): full 3-DoF search with no compass prior.

Runs in `OrienterNet/.venv`.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]

from autocompass_net import CornerstoneCompass
from autocompass_v2 import CornerstoneCompassV2
from bench_autocompass_ground import fft_correlate_any_map
from maploc.data import KittiDataModule
from maploc.models.metrics import angle_error
from maploc.models.utils import deg2rad, rotmat2d

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def decode_volume(
    lp_hwr: torch.Tensor,          # (H, W, R) log-prob / logits at ppm=2
    map_mask: torch.Tensor,        # (H, W) bool
    yaw_prior: Optional[torch.Tensor] = None,  # (2,) [yaw_init_deg, range_deg] or None for 360 deg
) -> tuple[float, float, float]:
    """Decode (u, v, yaw_deg) from (H, W, R) volume with local 3x3x3 sub-pixel soft-argmax."""
    H, W, R = lp_hwr.shape
    device = lp_hwr.device
    vol = lp_hwr.float().clone()
    vol[~map_mask] = -1e9

    if yaw_prior is not None:
        yaw_init = float(yaw_prior[0].item()) % 360.0
        yaw_rng = float(yaw_prior[1].item())
        bin_deg = 360.0 / R
        angles = torch.arange(R, device=device, dtype=torch.float32) * bin_deg
        diff = torch.abs(((angles - yaw_init + 180.0) % 360.0) - 180.0)
        # Allow a half-bin margin so discrete bins covering the +-range are never dropped
        rot_ok = diff <= (yaw_rng + 0.5 * bin_deg)
        vol[:, :, ~rot_ok] = -1e9

    idx = int(vol.view(-1).argmax().item())
    v0 = idx // (W * R)
    rem = idx % (W * R)
    u0 = rem // R
    r0 = rem % R

    # 3x3x3 sub-pixel / sub-bin soft-argmax refinement around peak
    dv = torch.tensor([-1, 0, 1], device=device)
    du = torch.tensor([-1, 0, 1], device=device)
    dr = torch.tensor([-1, 0, 1], device=device)
    gv, gu, gr = torch.meshgrid(dv, du, dr, indexing="ij")
    gv, gu, gr = gv.reshape(-1), gu.reshape(-1), gr.reshape(-1)
    vv = (v0 + gv).clamp(0, H - 1)
    uu = (u0 + gu).clamp(0, W - 1)
    rr = (r0 + gr) % R
    vals = vol[vv, uu, rr]
    valid_nb = vals > -1e8
    if valid_nb.any():
        w = F.softmax(vals.masked_fill(~valid_nb, -1e9), dim=0)
        v_sub = float(v0) + float((w * (vv - v0).float()).sum().item())
        u_sub = float(u0) + float((w * (uu - u0).float()).sum().item())
        r_sub = (float(r0) + float((w * gr.float()).sum().item())) % R
    else:
        v_sub, u_sub, r_sub = float(v0), float(u0), float(r0)
    yaw_deg = (r_sub * (360.0 / R)) % 360.0
    return u_sub, v_sub, yaw_deg


def summarize_errors(lat_m, lon_m, xy_m, yaw_deg) -> Dict:
    lat = np.asarray(lat_m, dtype=np.float64)
    lon = np.asarray(lon_m, dtype=np.float64)
    xy = np.asarray(xy_m, dtype=np.float64)
    yaw = np.asarray(yaw_deg, dtype=np.float64)
    return {
        "n": int(len(lat)),
        "lat_r1": round(100.0 * float(np.mean(lat < 1.0)), 1),
        "lat_r3": round(100.0 * float(np.mean(lat < 3.0)), 1),
        "lat_r5": round(100.0 * float(np.mean(lat < 5.0)), 1),
        "lon_r1": round(100.0 * float(np.mean(lon < 1.0)), 1),
        "lon_r3": round(100.0 * float(np.mean(lon < 3.0)), 1),
        "lon_r5": round(100.0 * float(np.mean(lon < 5.0)), 1),
        "yaw_r1": round(100.0 * float(np.mean(yaw < 1.0)), 1),
        "yaw_r3": round(100.0 * float(np.mean(yaw < 3.0)), 1),
        "yaw_r5": round(100.0 * float(np.mean(yaw < 5.0)), 1),
        "yaw_r10": round(100.0 * float(np.mean(yaw < 10.0)), 1),
        "med_xy_m": round(float(np.median(xy)), 2),
        "med_lat_m": round(float(np.median(lat)), 2),
        "med_lon_m": round(float(np.median(lon)), 2),
        "med_yaw_deg": round(float(np.median(yaw)), 2),
        "xy_r3": round(100.0 * float(np.mean(xy < 3.0)), 1),
        "xy_r5": round(100.0 * float(np.mean(xy < 5.0)), 1),
        "xy_r10": round(100.0 * float(np.mean(xy < 10.0)), 1),
    }


def record_error(u_p, v_p, yaw_p, uv_gt, yaw_gt, ppm, store):
    uv_t = torch.tensor([u_p, v_p], dtype=torch.float32)
    gt_t = uv_gt.float().cpu()
    yaw_gt_t = torch.tensor(float(yaw_gt), dtype=torch.float32)
    shift = (uv_t - gt_t) * torch.tensor([-1.0, 1.0])
    dir_err = torch.abs((rotmat2d(deg2rad(yaw_gt_t)) @ shift.unsqueeze(-1)).squeeze(-1)) / float(ppm)
    lat_m = float(dir_err[0].item())
    lon_m = float(dir_err[1].item())
    xy_m = float(torch.norm(uv_t - gt_t).item() / float(ppm))
    y_err = float(angle_error(torch.tensor(yaw_p), yaw_gt_t).item())
    store["lat"].append(lat_m)
    store["lon"].append(lon_m)
    store["xy"].append(xy_m)
    store["yaw"].append(y_err)


def eval_compass(ds, indices, ckpt_path: Path, force_v2: bool, img_size: int = 280):
    ck = torch.load(ckpt_path, map_location="cuda", weights_only=False)
    is_v2 = force_v2 or ck.get("feat_dim", 16) == 24
    if is_v2:
        model = CornerstoneCompassV2(
            feat_dim=ck.get("feat_dim", 24),
            n_rot=ck.get("n_rot", 64),
            backbone=ck.get("backbone", "dinov2_vits14_reg"),
            load_dino=True,
        ).cuda().eval()
    else:
        model = CornerstoneCompass(feat_dim=16, n_rot=48, load_dino=True).cuda().eval()
    model.load_state_dict(ck["model"], strict=False)
    mean = IMAGENET_MEAN.cuda()
    std = IMAGENET_STD.cuda()

    err_prior = {"lat": [], "lon": [], "xy": [], "yaw": []}
    err_360 = {"lat": [], "lon": [], "xy": [], "yaw": []}
    t0 = time.time()

    with torch.no_grad():
        for k, idx in enumerate(indices, 1):
            d = ds[int(idx)]
            im = d["image"].float().cuda().unsqueeze(0)
            _, _, H_im, W_im = im.shape
            cam = d["camera"]
            w_cam = float(cam.size[0])
            fx = float(cam.f[0])
            im_norm0 = (im - mean) / std
            if H_im != W_im:
                S = max(H_im, W_im)
                pt = (S - H_im) // 2; pb = S - H_im - pt
                pl = (S - W_im) // 2; pr = S - W_im - pl
                im_norm0 = F.pad(im_norm0, (pl, pr, pt, pb), value=0.0)
                w_eff = w_cam * (S / max(W_im, 1.0))
            else:
                w_eff = w_cam
            hfov = torch.tensor([2.0 * math.atan(w_eff / (2.0 * max(fx, 1.0)))], device="cuda", dtype=torch.float32)
            im_norm = F.interpolate(im_norm0, size=(img_size, img_size), mode="bilinear", align_corners=False)

            raster = d["map"]  # (3, H_osm, W_osm) at ppm=2
            H_osm, W_osm = raster.shape[1], raster.shape[2]
            ph = (8 - H_osm % 8) % 8
            pw = (8 - W_osm % 8) % 8
            r_in = F.pad(raster[None].long().cuda(), (0, pw, 0, ph))

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                dino_f = model.extract_dino(im_norm)
                out_bev = model.bev_lifter(dino_f, hfov)
                bev, valid = out_bev[0], out_bev[1]
                map_f = model.map_encoder(r_in)
                vol = fft_correlate_any_map(map_f, bev, valid, n_rot=model.n_rot)
                lp = vol * model.log_temp.exp().clamp(1.0, 50.0)

            lp_up = F.interpolate(lp.float(), size=(H_osm + ph, W_osm + pw), mode="bilinear", align_corners=False)[0, :, :H_osm, :W_osm]
            lp_hwr = lp_up.permute(1, 2, 0).contiguous()  # (H_osm, W_osm, R)
            map_mask = d["map_mask"].bool().cuda()
            uv_gt = d["uv"]
            yaw_gt = float(d["roll_pitch_yaw"][-1].item())
            ppm = float(d["pixels_per_meter"].item())

            up, vp, yp = decode_volume(lp_hwr, map_mask, d["yaw_prior"])
            record_error(up, vp, yp, uv_gt, yaw_gt, ppm, err_prior)

            u3, v3, y3 = decode_volume(lp_hwr, map_mask, None)
            record_error(u3, v3, y3, uv_gt, yaw_gt, ppm, err_360)

            if k % 250 == 0 or k == len(indices):
                print(f"  [Compass] {k}/{len(indices)} ({k/(time.time()-t0):.1f} img/s)", flush=True)

    return {
        "model": f"Cornerstone-Compass-{'v2' if is_v2 else 'v1'}",
        "ckpt": str(ckpt_path),
        "epoch": ck.get("epoch"),
        "prior_20m_10deg": summarize_errors(err_prior["lat"], err_prior["lon"], err_prior["xy"], err_prior["yaw"]),
        "cold_20m_360deg": summarize_errors(err_360["lat"], err_360["lon"], err_360["xy"], err_360["yaw"]),
    }


def eval_orienternet(ds, indices):
    from scale_window import Matcher, encode_images

    matcher = Matcher()
    err_prior = {"lat": [], "lon": [], "xy": [], "yaw": []}
    err_360 = {"lat": [], "lon": [], "xy": [], "yaw": []}
    t0 = time.time()

    with torch.no_grad():
        for k, idx in enumerate(indices, 1):
            d = ds[int(idx)]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                bev = encode_images(matcher, {0: (d["image"].half(), d["camera"]._data)}, [0])
                lp_hwr = matcher(*bev, d["map"][None].cuda())[0]  # (H, W, R)

            map_mask = d["map_mask"].bool().cuda()
            uv_gt = d["uv"]
            yaw_gt = float(d["roll_pitch_yaw"][-1].item())
            ppm = float(d["pixels_per_meter"].item())

            up, vp, yp = decode_volume(lp_hwr, map_mask, d["yaw_prior"])
            record_error(up, vp, yp, uv_gt, yaw_gt, ppm, err_prior)

            u3, v3, y3 = decode_volume(lp_hwr, map_mask, None)
            record_error(u3, v3, y3, uv_gt, yaw_gt, ppm, err_360)

            if k % 250 == 0 or k == len(indices):
                print(f"  [OrienterNet] {k}/{len(indices)} ({k/(time.time()-t0):.1f} img/s)", flush=True)

    return {
        "model": "OrienterNet (CC-BY-NC-SA, MGL-13)",
        "prior_20m_10deg": summarize_errors(err_prior["lat"], err_prior["lon"], err_prior["xy"], err_prior["yaw"]),
        "cold_20m_360deg": summarize_errors(err_360["lat"], err_360["lon"], err_360["xy"], err_360["yaw"]),
    }


def fmt_row(label: str, m: Dict) -> str:
    return (
        f"  {label:32s} | Lat 1/3/5m: {m['lat_r1']:4.1f} / {m['lat_r3']:4.1f} / {m['lat_r5']:4.1f}%"
        f" | Lon 1/3/5m: {m['lon_r1']:4.1f} / {m['lon_r3']:4.1f} / {m['lon_r5']:4.1f}%"
        f" | Yaw 1/3/5°: {m['yaw_r1']:4.1f} / {m['yaw_r3']:4.1f} / {m['yaw_r5']:4.1f}%"
        f" | 2D med={m['med_xy_m']:4.2f}m R@5m={m['xy_r5']:4.1f}%"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["test", "val"], help="test = KITTI Test2 (7542), val = Test1")
    ap.add_argument("--stride", type=int, default=8, help="Evaluate every N-th frame (8 -> 943 frames; 1 -> all 7542)")
    ap.add_argument("--orienternet", action="store_true", help="Also benchmark CC-BY-NC-SA OrienterNet")
    ap.add_argument("--ckpt", type=Path, default=None, help="Cornerstone-Compass checkpoint (.pt)")
    ap.add_argument("--v2", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    dm = KittiDataModule(dict(max_init_error=20, max_init_error_rotation=10))
    dm.setup(args.split)
    ds = dm.dataset(args.split)
    indices = list(range(0, len(ds), args.stride))
    print(f"KITTI {args.split} (test2_files.txt): evaluating {len(indices)}/{len(ds)} frames (stride={args.stride})", flush=True)

    out = {"split": args.split, "n_eval": len(indices), "n_total": len(ds), "stride": args.stride, "results": {}}
    if args.orienternet:
        res_on = eval_orienternet(ds, indices)
        out["results"]["orienternet"] = res_on
        print("\n--- OrienterNet (CC-BY-NC-SA, MGL-13) ---")
        print(fmt_row("+-20m, +-10deg prior", res_on["prior_20m_10deg"]))
        print(fmt_row("+-20m, 360deg cold-start", res_on["cold_20m_360deg"]))
        torch.cuda.empty_cache()

    if args.ckpt is not None:
        res_cc = eval_compass(ds, indices, args.ckpt, args.v2)
        out["results"]["compass"] = res_cc
        print(f"\n--- {res_cc['model']} (ep {res_cc['epoch']}) ---")
        print(fmt_row("+-20m, +-10deg prior", res_cc["prior_20m_10deg"]))
        print(fmt_row("+-20m, 360deg cold-start", res_cc["cold_20m_360deg"]))

    print("\n--- Reference: Published Niantic AutoCompass (KITTI, trained on Mapillary/KITTI) ---")
    print("  AutoCompass (published)          | Lat 1/3/5m: 70.8 / 91.1 / 94.2% | Lon 1/3/5m: 34.1 / 70.8 / 77.6%")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=2))
        print(f"\nSaved KITTI AutoCompass benchmark to {args.out}", flush=True)


if __name__ == "__main__":
    main()

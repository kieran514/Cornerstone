"""Drop-in navpf3 evaluation of our trained 100% Apache-2.0 Cornerstone-Compass (AutoCompass)
on LaMAria pedestrian walks (sequence_1_19, R_11_5cp) and KITTI drives (s07, 0020, 0018, s10),
directly comparable head-to-head against CC-BY-NC-SA OrienterNet and hand-crafted geom_maploc!

Runs in OrienterNet/.venv (which has navpf3, LazyMap, and cached LaMAria/KITTI OSM tiles).
"""
from __future__ import annotations

import os
import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]

from autocompass_net import CornerstoneCompass
from autocompass_v2 import CornerstoneCompassV2
import navpf3 as nf
import run_video as rv
import scenelib
from maploc.utils.geo import Projection
from navigate import evaluate, get_tile, show
from scale_long import ALL, LONG, load

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def fft_correlate_any_map(
    map_feat: torch.Tensor,  # (1, C, Hm, Wm) at 1.0 m/px
    bev_feat: torch.Tensor,  # (1, C, Hb, Wb) at 1.0 m/px (Hb=Wb=64, camera centered)
    bev_mask: torch.Tensor,  # (1, 1, Hb, Wb)
    n_rot: int = 48,
    rot_chunk: int = 16,
) -> torch.Tensor:
    """Chunked 3-DoF FFT correlation for arbitrary map size (Hm, Wm) >= (Hb, Wb) with low VRAM."""
    B, C, Hm, Wm = map_feat.shape
    Hb, Wb = bev_feat.shape[-2:]
    device = map_feat.device

    angles = torch.arange(n_rot, device=device, dtype=torch.float32) * (2.0 * math.pi / n_rot)
    cos_a, sin_a = torch.cos(angles), torch.sin(angles)
    theta = torch.zeros((n_rot, 2, 3), device=device, dtype=torch.float32)
    theta[:, 0, 0], theta[:, 0, 1] = cos_a, sin_a
    theta[:, 1, 0], theta[:, 1, 1] = -sin_a, cos_a
    grid_all = F.affine_grid(theta, size=(n_rot, 1, Hb, Wb), align_corners=False)

    area = bev_mask.float().sum().clamp(min=16.0).sqrt()
    H2, W2 = Hm + Hb // 2, Wm + Wb // 2
    F_map = torch.fft.rfft2(F.pad(map_feat.float(), (0, W2 - Wm, 0, H2 - Hm)))  # (1, C, H2, W2//2+1)

    out_chunks = []
    bf = bev_feat.float()
    for r0 in range(0, n_rot, rot_chunk):
        gc = grid_all[r0 : min(n_rot, r0 + rot_chunk)]
        rc = gc.shape[0]
        bev_rot = F.grid_sample(
            bf.expand(rc, -1, -1, -1), gc, mode="bilinear", padding_mode="zeros", align_corners=False
        )  # (rc, C, Hb, Wb)
        F_bev = torch.fft.rfft2(F.pad(bev_rot, (0, W2 - Wb, 0, H2 - Hb))).unsqueeze(0)
        prod = (F_map.unsqueeze(1) * torch.conj(F_bev)).sum(dim=2)
        corr = torch.fft.irfft2(prod, s=(H2, W2))
        corr = torch.roll(corr, shifts=(Hb // 2, Wb // 2), dims=(-2, -1))
        out_chunks.append(corr[:, :, :Hm, :Wm] / area)
    return torch.cat(out_chunks, dim=1)  # (1, R, Hm, Wm)


class CompassTracker(nf.Tracker):
    """navpf3.Tracker powered by our clean-room Apache-2.0 Cornerstone-Compass instead of OrienterNet."""

    def __init__(self, data, poses, compass_model: CornerstoneCompass, img_size: int = 280):
        # Avoid loading OrienterNet's CC-BY-NC-SA checkpoint in Navigator.__init__!
        self.data, self.P, self.photos = data, poses, data.dataset("test")
        self.model, self.bev, self.volumes = None, {}, {}
        self.step = np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1)
        self.arc = np.r_[0, np.cumsum(self.step)]
        self.keep = {}
        self.compass = compass_model
        self.img_size = img_size
        self.mean = IMAGENET_MEAN.cuda()
        self.std = IMAGENET_STD.cuda()

    def encoded(self, j):
        if j not in self.keep:
            d = self.photos[int(j)]
            im = d["image"].float().cuda().unsqueeze(0)  # (1, 3, H, W) in [0, 1]
            # Aspect-preserving pad to square so ultra-wide cameras (e.g. KITTI 3.3:1) are never squashed
            # relative to 1:1 MGL training images; horizontal FOV updates cleanly if padded horizontally.
            _, _, H_im, W_im = im.shape
            cam = d["camera"]
            w_cam = float(cam.size[0])
            fx = float(cam.f[0])
            im_norm0 = (im - self.mean) / self.std
            if H_im != W_im:
                S = max(H_im, W_im)
                pt = (S - H_im) // 2; pb = S - H_im - pt
                pl = (S - W_im) // 2; pr = S - W_im - pl
                im_norm0 = F.pad(im_norm0, (pl, pr, pt, pb), value=0.0)
                w_eff = w_cam * (S / max(W_im, 1.0))
            else:
                w_eff = w_cam
            hfov = torch.tensor([2.0 * math.atan(w_eff / (2.0 * max(fx, 1.0)))], device="cuda", dtype=torch.float32)
            im_norm = F.interpolate(im_norm0, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
            _dt = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=_dt):
                dino_f = self.compass.extract_dino(im_norm)
                out_bev = self.compass.bev_lifter(dino_f, hfov)
                bev, valid = out_bev[0], out_bev[1]
            self.keep[j] = (bev.half().cpu(), valid.half().cpu())
        bev, valid = self.keep[j]
        return bev.cuda().float(), valid.cuda().float()

    def ratio(self, j, center, p, T, alpha):
        reach = torch.quantile(p[:2, :: max(p.shape[1] // 100_000, 1)].abs().max(0).values, 0.995).item() + 10
        half = 64 if reach < 64 else 96 if reach < 96 else 140
        raster, canvas = get_tile(self.data, center, half)
        # raster is (3, H_osm, W_osm) long at PPM=2 (0.5 m/px)
        H_osm, W_osm = raster.shape[1], raster.shape[2]
        # Pad to multiple of 8 for U-Net
        ph = (8 - H_osm % 8) % 8
        pw = (8 - W_osm % 8) % 8
        r_in = F.pad(raster[None].long().cuda(), (0, pw, 0, ph))
        bev, valid = self.encoded(j)
        _dt = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=_dt):
            map_f = self.compass.map_encoder(r_in)  # (1, C, Hm, Wm) at 1.0 m/px
            vol = fft_correlate_any_map(map_f, bev, valid, n_rot=self.compass.n_rot)
            lp = vol * self.compass.log_temp.exp().clamp(1.0, 40.0)
        # Upsample back to exact (H_osm, W_osm) at PPM=2 and permute to (H, W, R) for navpf3.lookup!
        lp_up = F.interpolate(lp.float(), size=(H_osm + ph, W_osm + pw), mode="bilinear", align_corners=False)[0, :, :H_osm, :W_osm]
        lp_hwr = lp_up.permute(1, 2, 0).contiguous() / T  # (H_osm, W_osm, R)
        P = torch.exp(lp_hwr - lp_hwr.flatten().double().logsumexp(0).float()) * lp_hwr.numel()
        value, inside = nf.lookup(P, canvas, center, p)
        return torch.where(inside, (1 - alpha) * value + alpha, alpha)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=ROOT / "experiments/selfteach/autocompass/best.pt")
    ap.add_argument("--v2", action="store_true")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cuda", weights_only=False)
    if args.v2 or ck.get("feat_dim", 16) == 24:
        compass = CornerstoneCompassV2(
            feat_dim=ck.get("feat_dim", 24),
            n_rot=ck.get("n_rot", 64),
            backbone=ck.get("backbone", "dinov2_vits14_reg"),
            load_dino=True,
        ).cuda().eval()
    else:
        compass = CornerstoneCompass(feat_dim=16, n_rot=48, load_dino=True).cuda().eval()
    compass.load_state_dict(ck["model"], strict=False)
    print(f"Loaded Apache-2.0 Cornerstone-Compass ({'v2' if isinstance(compass, CornerstoneCompassV2) else 'v1'}) from {args.ckpt} (epoch {ck.get('epoch')})", flush=True)

    cfg = json.loads((nf.LOG / "navpf2_config.json").read_text())
    pf_base = json.loads(nf.CONFIG.read_text())
    results = {}

    def run_seq(tag, data, L, P, keys, lm_chunk, lm_scale, parts, truth, speed_range):
        nf.SPEED = speed_range
        nf.PRIOR = 2.0
        nav = CompassTracker(data, L, compass)
        nav.sigma, nav.join = cfg["sigma"], cfg["join"]
        nav.chunks = lm_chunk[(np.searchsorted(keys, np.arange(len(P)), "right") - 1).clip(0)]
        nav.height = scenelib.height_scale(P, L, keys, lm_chunk, lm_scale, parts, half=max(1, round(10 * nf.HZ / float(np.median(np.diff(keys))))))
        moving = np.flatnonzero(nav.step > 0.1 * np.percentile(nav.step, 90))[:61]
        nav.start_frame = lambda m=moving: (int(m[0]), m)
        at = truth[moving[0], :2] + np.random.RandomState(0).uniform(-1, 1, 2) * nf.PRIOR
        t0 = time.time()
        try:
            z = nav.track(at, None, False, seed=0, **pf_base)
            dt = time.time() - t0
            ml = evaluate(z, L, truth)
            ms = evaluate(nav.smoothed, L, truth)
            print(f"  {tag:24s} | live: {show(ml)} | smooth: {show(ms)} | {dt:.1f}s", flush=True)
            results[tag] = {"live": show(ml), "smooth": show(ms), "dt": round(dt, 1)}
        except Exception as exc:
            print(f"  {tag:24s} | FAILED ({type(exc).__name__}: {str(exc)[:100]})", flush=True)
            results[tag] = {"error": str(exc)[:120]}
        del nav
        torch.cuda.empty_cache()

    # 1. LaMAria pedestrian walks (where hand-crafted geom_maploc LOST BOTH at 118 m & 149 m!)
    print("\n=== ZERO-SHOT SEQUENCE GROUNDING: LaMAria PEDESTRIAN WALKS ===", flush=True)
    for seq in ("sequence_1_19", "R_11_5cp"):
        LROOT = (Path(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2]))) / "lamaria")
        work = LROOT / "runs" / seq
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
        run_seq(f"LaMAria_{seq}", data, L, P, keys, lm["chunk"], lm["scale"], parts, truth, (0.3, 3.5))

    # 2. KITTI driving sequences (strictly zero-shot — model trained ONLY on 4 European MGL cities!)
    print("\n=== ZERO-SHOT SEQUENCE GROUNDING: KITTI DRIVES ===", flush=True)
    import geom_maploc as gm
    for name in ("s07", "0020", "0018", "s10"):
        data, _, xy, yaw, _, _ = load({**ALL, **LONG}[name])
        truth = np.c_[xy, yaw]
        lm = np.load(gm.OUT / f"loopmap_{name}.npz")
        P, keys = lm["poses"], lm["keyframes"]
        parts = [dict(np.load(f)) for f in sorted((gm.CHUNKS_ROOT / name).glob("chunk_*.npz"))]
        L, _ = scenelib.level(P, keys)
        run_seq(f"KITTI_{name}", data, L, P, keys, lm["chunk"], lm["scale"], parts, truth, (2.0, 40.0))

    out_p = ROOT / "experiments/selfteach/autocompass/seq_ground_bench.json"
    out_p.write_text(json.dumps(results, indent=2))
    print(f"\nSaved sequence grounding results to {out_p}", flush=True)


if __name__ == "__main__":
    main()

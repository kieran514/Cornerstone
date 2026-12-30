"""Train Cornerstone-Compass v3: Day + Night + Vertical-Portrait Robust Neural BEV-to-OSM AutoCompass.

Builds directly on Apache-2.0 Cornerstone-Compass v2 (`best.pt`) with zero extra iOS runtime cost
(exports to the exact same 46.2 MB fp16 `CompassBEV.mlpackage` + 4.0 MB `CompassOSM.mlpackage`):

  1. Unfreezes the last 4 ViT blocks + LayerNorm of `dinov2_vits14_reg` (low differential LR)
     so the vision backbone itself adapts to low-light silhouettes, glare, and high-ISO grain.
  2. Physics-based Synthetic Night & Weather Augmentation (40% night/dusk, 10% overcast/rain/fog):
     dark exposure gamma, crushed night sky, warm sodium / cool LED streetlamp color casts,
     localized headlight/lamp bloom + wet-asphalt specular streaks, Poisson/Gaussian ISO grain,
     and handheld walking motion blur.
  3. Paired Day-Teacher BEV Distillation:
     Keeps frozen `v2/best.pt` as a clean-daylight teacher and aligns `v3(night)` 3D BEV embeddings
     to `v2(day)` inside the valid camera frustum (`1 - cos_sim`), preventing daylight regression.
  4. 35% Vertical Phone Portrait Crops (25% 3:4 ARKit portrait + 10% 9:16 portrait), including
     combined Night + Portrait examples, with exact aspect-preserving square padding & hFOV math.
  5. Real-World Night + Day Validation Gate every epoch:
     Tracks MGL 11-city daytime validation, MGL synthetic-night+portrait validation, AND real
     Birmingham iPhone Night Walk (4:3 landscape + 3:4 vertical portrait, 5-frame ARKit VIO).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]

from autocompass_v2 import CornerstoneCompassV2, decode_pose_subpixel, fft_correlate_3dof_v2
from geo_utils import BoundaryBox, OSMTileManager, Projection
from train_autocompass import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    MGL_ROOT,
    MGL_VAL_ROOT,
    SEEN_VAL_CITIES,
    TRAIN_CITIES,
    UNSEEN_VAL_CITIES,
    CityTileStore,
    index_city_views,
    soft_pose_nll_loss,
)
from train_autocompass_v2 import (
    _pad_imagenet_mean,
    aux_bev_semantic_loss,
    evaluate_v2,
    tracked_state_keys,
    update_ema,
)

DEFAULT_V2_CKPT = ROOT.parent / "experiments/selfteach/autocompass_v2/best.pt"
DEFAULT_OUT_DIR = ROOT.parent / "experiments/selfteach/autocompass_v3"
DEFAULT_NIGHT_WALK = ROOT.parent / "phone/recordings/street-2026-12-28-16-53-07"


def apply_multi_aspect_crop_pad_v3(im_rgb: np.ndarray, hfov_rad: float) -> Tuple[np.ndarray, float]:
    """Multi-aspect crop & ImageNet-mean square padding with 35% vertical phone portrait coverage
    (25% 3:4 ARKit portrait + 10% 9:16 portrait) + mild zoom invariance."""
    H, W = im_rgb.shape[:2]
    if random.random() < 0.25 and min(H, W) >= 128:
        sc = random.uniform(0.82, 0.98)
        nh, nw = max(64, int(round(H * sc))), max(64, int(round(W * sc)))
        y0 = (H - nh) // 2
        x0 = (W - nw) // 2
        im_rgb = im_rgb[y0 : y0 + nh, x0 : x0 + nw]
        hfov_rad = 2.0 * math.atan(sc * math.tan(0.5 * hfov_rad))
        H, W = im_rgb.shape[:2]

    r = random.random()
    if r < 0.25:
        return im_rgb, hfov_rad  # native 1:1
    if r < 0.45:
        # 16:9 landscape
        new_h = max(64, int(round(W * 9.0 / 16.0)))
        y0 = max(0, min(H - new_h, (H - new_h) // 2 + random.randint(-new_h // 10, new_h // 10)))
        crop = im_rgb[y0 : y0 + new_h, :]
        pt = (W - new_h) // 2
        return _pad_imagenet_mean(crop, pt, W - new_h - pt, 0, 0), hfov_rad
    if r < 0.65:
        # 2.4:1 - 3.3:1 KITTI / dashcam wide strip
        ar = random.uniform(2.4, 3.3)
        new_h = max(64, int(round(W / ar)))
        y0 = max(0, min(H - new_h, (H - new_h) // 2 + random.randint(-new_h // 8, new_h // 8)))
        crop = im_rgb[y0 : y0 + new_h, :]
        pt = (W - new_h) // 2
        return _pad_imagenet_mean(crop, pt, W - new_h - pt, 0, 0), hfov_rad
    if r < 0.90:
        # 3:4 upright ARKit portrait phone crop (effective padded hfov unchanged)
        new_w = max(64, int(round(H * 3.0 / 4.0)))
        x0 = max(0, min(W - new_w, (W - new_w) // 2 + random.randint(-new_w // 12, new_w // 12)))
        crop = im_rgb[:, x0 : x0 + new_w]
        pl = (H - new_w) // 2
        return _pad_imagenet_mean(crop, 0, 0, pl, H - new_w - pl), hfov_rad
    # 9:16 tall upright smartphone portrait crop
    new_w = max(64, int(round(H * 9.0 / 16.0)))
    x0 = max(0, min(W - new_w, (W - new_w) // 2 + random.randint(-new_w // 12, new_w // 12)))
    crop = im_rgb[:, x0 : x0 + new_w]
    pl = (H - new_w) // 2
    return _pad_imagenet_mean(crop, 0, 0, pl, H - new_w - pl), hfov_rad


def synth_night_image(im_rgb: np.ndarray, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Fast physics-inspired Day -> Night transformation matching real iPhone night camera statistics
    (target meanLuma ~ 14..52 / 255): dark gamma, crushed night sky, sodium/LED cast, localized
    streetlamp/headlight halos + wet-road specular bloom, ISO noise, and optional handheld blur."""
    H, W = im_rgb.shape[:2]
    if rng is None:
        u = random.uniform
        ri = random.randint
    else:
        u = lambda a, b: float(rng.uniform(a, b))
        ri = lambda a, b: int(rng.integers(a, b + 1))

    # Detect non-padded active mask so padded ImageNet-mean borders stay clean after augmentation
    x = im_rgb.astype(np.float32) / 255.0

    # 1. Dark exposure curve (non-linear gamma + underexposure gain -> real night dynamic range)
    gamma = u(2.0, 4.0)
    gain = u(0.32, 0.72)
    x = np.power(np.clip(x, 1e-4, 1.0), gamma) * gain

    # 2. Sky crush: upper ~38% of frame gets darker (night sky is dark blue/black, not bright grey)
    sky_h = int(H * u(0.28, 0.45))
    if sky_h > 4:
        grad = np.linspace(u(0.18, 0.42), 1.0, sky_h, dtype=np.float32)[:, None, None]
        x[:sky_h] *= grad

    # 3. Streetlamp white-balance color cast (sodium orange, cool LED, or deep twilight blue)
    style = u(0.0, 1.0)
    if style < 0.45:
        # Warm UK/EU sodium or warm-white streetlamps
        tint = np.array([u(1.08, 1.28), u(0.86, 1.00), u(0.55, 0.78)], dtype=np.float32)
    elif style < 0.80:
        # Modern cool-white LED streetlamps
        tint = np.array([u(0.84, 0.98), u(0.94, 1.06), u(1.06, 1.24)], dtype=np.float32)
    else:
        # Blue-hour / deep dusk
        tint = np.array([u(0.70, 0.86), u(0.82, 0.96), u(1.12, 1.32)], dtype=np.float32)
    x *= tint[None, None, :]

    # 4. Localized streetlamp / car-headlight point blooms + subtle wet-asphalt reflection (60%)
    if u(0.0, 1.0) < 0.60:
        n_lights = ri(1, 4)
        ys = np.arange(H, dtype=np.float32)[:, None]
        xs = np.arange(W, dtype=np.float32)[None, :]
        glow = np.zeros((H, W, 3), dtype=np.float32)
        for _ in range(n_lights):
            lx = u(0.12 * W, 0.88 * W)
            ly = u(0.14 * H, 0.62 * H)
            rad = u(0.06, 0.19) * W
            strength = u(0.18, 0.55)
            d2 = ((xs - lx) ** 2 + (ys - ly) ** 2) / (2.0 * rad * rad)
            spot = np.exp(-d2) * strength
            if u(0.0, 1.0) < 0.5:
                col = np.array([1.0, 0.82, 0.52], dtype=np.float32)  # warm streetlamp / amber
            else:
                col = np.array([0.92, 0.96, 1.0], dtype=np.float32)  # white LED / headlight
            glow += spot[:, :, None] * col[None, None, :]
        x = np.clip(x + glow, 0.0, 1.0)

    # 5. Mild handheld night walking motion blur (30%)
    if u(0.0, 1.0) < 0.30:
        k = ri(1, 2) * 2 + 1  # 3 or 5 px
        kern = np.zeros((k, k), dtype=np.float32)
        if u(0.0, 1.0) < 0.5:
            kern[k // 2, :] = 1.0 / k
        else:
            kern[:, k // 2] = 1.0 / k
        x = cv2.filter2D(x, -1, kern)

    # 6. High-ISO smartphone sensor noise (shot + read noise)
    sigma = u(0.015, 0.055)
    if rng is None:
        noise = np.random.normal(0.0, sigma, size=x.shape).astype(np.float32)
    else:
        noise = rng.normal(0.0, sigma, size=x.shape).astype(np.float32)
    # Stronger relative noise in dark areas + mild chroma grain
    x = np.clip(x + noise * (0.65 + 0.55 * np.sqrt(np.clip(x, 0.0, 1.0))), 0.0, 1.0)
    return (x * 255.0).astype(np.uint8)


def synth_overcast_weather(im_rgb: np.ndarray) -> np.ndarray:
    """Overcast dusk, fog/haze veil, or dimmed rainy daylight."""
    x = im_rgb.astype(np.float32) / 255.0
    # Slight desaturation + overcast gamma
    gray = (0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2])[..., None]
    sat = random.uniform(0.55, 0.90)
    x = gray + sat * (x - gray)
    x = np.power(np.clip(x, 1e-4, 1.0), random.uniform(1.15, 1.75)) * random.uniform(0.65, 0.95)
    if random.random() < 0.5:
        # Subtle fog/mist veil
        veil = random.uniform(0.06, 0.18)
        x = x * (1.0 - veil) + veil * random.uniform(0.55, 0.78)
    return (np.clip(x, 0.0, 1.0) * 255.0).astype(np.uint8)


class MGLCompassV3Dataset(Dataset):
    """Yields paired (img_aug, img_clean, is_night, hfov, osm, gt_pose, city) for Day+Night self-teaching."""

    def __init__(
        self,
        records: List[Tuple[str, str, float, float, float, float]],
        tile_paths: Dict[str, Path],
        img_size: int = 280,
        crop_m: float = 64.0,
        max_shift_m: float = 18.0,
        train: bool = True,
        night_prob: float = 0.40,
        weather_prob: float = 0.12,
        fixed_seed: int = 999,
        eval_night_portrait: bool = False,
    ):
        self.records = records
        self.tile_paths = tile_paths
        self.img_size = img_size
        self.crop_m = crop_m
        self.max_shift_m = max_shift_m
        self.train = train
        self.night_prob = night_prob
        self.weather_prob = weather_prob
        self.fixed_seed = fixed_seed
        self.eval_night_portrait = eval_night_portrait
        self._stores: Dict[str, CityTileStore] = {}

    def _store(self, city_key: str) -> CityTileStore:
        if city_key not in self._stores:
            self._stores[city_key] = CityTileStore(self.tile_paths[city_key], max_cache=256)
        return self._stores[city_key]

    def __len__(self) -> int:
        return len(self.records)

    def _norm_tensor(self, im_rgb: np.ndarray) -> torch.Tensor:
        t = (im_rgb.astype(np.float32).transpose(2, 0, 1) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(t)

    def __getitem__(self, idx: int):
        city_key, img_path, x, y, yaw_deg, hfov_rad = self.records[idx]
        im = cv2.imread(img_path)
        if im is None:
            im = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        else:
            im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

        if self.train:
            im, hfov_rad = apply_multi_aspect_crop_pad_v3(im, hfov_rad)
            im = cv2.resize(im, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
            sx = random.uniform(-self.max_shift_m, self.max_shift_m)
            sy = random.uniform(-self.max_shift_m, self.max_shift_m)
            osm = self._store(city_key).crop(x - sx, y - sy, crop_m=self.crop_m)

            if random.random() < 0.5:
                im = np.ascontiguousarray(im[:, ::-1, :])
                osm = np.ascontiguousarray(osm[:, ::-1, :])
                sx = -sx
                yaw_deg = (360.0 - yaw_deg) % 360.0

            im_clean = im
            # Track non-padded pixels (exact ImageNet mean border [124,116,104] -> keep padded border clean!)
            pad_mask = (im[:, :, 0] == 124) & (im[:, :, 1] == 116) & (im[:, :, 2] == 104)

            r_phot = random.random()
            is_night = 0
            if r_phot < self.night_prob:
                im_aug = synth_night_image(im)
                if pad_mask.any():
                    im_aug[pad_mask] = im[pad_mask]
                is_night = 1
            elif r_phot < self.night_prob + self.weather_prob:
                im_aug = synth_overcast_weather(im)
                if pad_mask.any():
                    im_aug[pad_mask] = im[pad_mask]
                is_night = 1  # also distill dusk/overcast -> clean daylight BEV!
            else:
                im_aug = im
                if random.random() < 0.5:
                    alpha = random.uniform(0.78, 1.22)
                    beta = random.uniform(-18.0, 18.0)
                    im_aug = np.clip(im.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
                    if pad_mask.any():
                        im_aug[pad_mask] = im[pad_mask]

            return (
                self._norm_tensor(im_aug),
                self._norm_tensor(im_clean),
                torch.tensor(is_night, dtype=torch.bool),
                torch.tensor(hfov_rad, dtype=torch.float32),
                torch.from_numpy(osm.transpose(2, 0, 1).astype(np.int64)),
                torch.tensor([sx, sy, yaw_deg], dtype=torch.float32),
                city_key,
            )

        # Deterministic validation mode
        rng = np.random.default_rng(self.fixed_seed + idx)
        if self.eval_night_portrait:
            # Deterministic 3:4 portrait + synthetic night test on unseen MGL cities
            H, W = im.shape[:2]
            nw = max(64, int(round(H * 3.0 / 4.0)))
            x0 = (W - nw) // 2
            pl = (H - nw) // 2
            im = _pad_imagenet_mean(im[:, x0 : x0 + nw], 0, 0, pl, H - nw - pl)
            im = cv2.resize(im, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
            pad_mask = (im[:, :, 0] == 124) & (im[:, :, 1] == 116) & (im[:, :, 2] == 104)
            im_n = synth_night_image(im, rng=rng)
            if pad_mask.any():
                im_n[pad_mask] = im[pad_mask]
            im = im_n
        else:
            im = cv2.resize(im, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)

        sx = float(rng.uniform(-self.max_shift_m, self.max_shift_m))
        sy = float(rng.uniform(-self.max_shift_m, self.max_shift_m))
        osm = self._store(city_key).crop(x - sx, y - sy, crop_m=self.crop_m)
        return (
            self._norm_tensor(im),
            torch.tensor(hfov_rad, dtype=torch.float32),
            torch.from_numpy(osm.transpose(2, 0, 1).astype(np.int64)),
            torch.tensor([sx, sy, yaw_deg], dtype=torch.float32),
            city_key,
        )


class RealNightWalkBench:
    """Fast (~3 s/epoch) real-world iPhone night benchmark (public arterial segment t=130..185s,
    strictly >500 m outside all residential privacy boxes). Tests BOTH 4:3 Landscape & 3:4 Portrait."""

    def __init__(self, walk_dir: Path = DEFAULT_NIGHT_WALK):
        self.ready = False
        if not (walk_dir / "video.mov").exists() or not (walk_dir / "gps.csv").exists():
            return
        gps_rows = [
            r for r in csv.DictReader((walk_dir / "gps.csv").open())
            if 130.0 <= float(r["t"]) <= 185.0 and float(r["accuracy"]) < 25.0
        ]
        if len(gps_rows) < 15:
            return
        lat0 = float(np.median([float(r["lat"]) for r in gps_rows]))
        lon0 = float(np.median([float(r["lon"]) for r in gps_rows]))
        osm_p = self._find_osm(lat0, lon0)
        if osm_p is None:
            return

        vio_rows = list(csv.DictReader((walk_dir / "frames.csv").open()))
        vio_t = np.array([float(r["t"]) for r in vio_rows])
        proj = Projection(lat0, lon0)
        gps_ts = np.array([float(r["t"]) for r in gps_rows])
        gps_en = np.array([proj.project(np.array([float(r["lat"]), float(r["lon"])])) for r in gps_rows])
        vio_xy = np.array([
            [float(vio_rows[int(np.argmin(np.abs(vio_t - t)))]["x"]), -float(vio_rows[int(np.argmin(np.abs(vio_t - t)))]["z"])]
            for t in gps_ts
        ])
        c_v, c_g = vio_xy.mean(axis=0), gps_en.mean(axis=0)
        U, _, Vt = np.linalg.svd((vio_xy - c_v).T @ (gps_en - c_g))
        R2 = Vt.T @ U.T
        if np.linalg.det(R2) < 0:
            Vt[-1, :] *= -1
            R2 = Vt.T @ U.T
        self.aligned_en = (vio_xy - c_v) @ R2.T + c_g
        self.gt_yaws = []
        for i in range(len(self.aligned_en)):
            d = self.aligned_en[min(len(self.aligned_en) - 1, i + 2)] - self.aligned_en[max(0, i - 2)]
            self.gt_yaws.append((math.degrees(math.atan2(d[0], d[1])) + 360.0) % 360.0)

        self.pick_idxs = np.linspace(0, len(gps_rows) - 1, 30).astype(int)
        self.frames = []
        with tempfile.TemporaryDirectory() as td:
            for k, idx in enumerate(self.pick_idxs):
                out_j = Path(td) / f"n_{k:02d}.jpg"
                subprocess.run(
                    ["ffmpeg", "-y", "-ss", f"{gps_ts[idx]:.2f}", "-i", str(walk_dir / "video.mov"),
                     "-frames:v", "1", "-q:v", "3", str(out_j), "-loglevel", "error"],
                    check=True,
                )
                self.frames.append(cv2.imread(str(out_j)))

        fx = float(vio_rows[0]["fx"])
        self.hfov_land_deg = math.degrees(2.0 * math.atan(1920.0 / (2.0 * fx)))
        self.tm = OSMTileManager.from_bbox(
            proj,
            BoundaryBox(self.aligned_en.min(axis=0) - 80.0, self.aligned_en.max(axis=0) + 80.0),
            ppm=2.0,
            osm_json_path=osm_p,
        )
        # Pre-generate fixed noisy GPS + OSM crops for deterministic epoch-to-epoch comparison
        rng = np.random.default_rng(42)
        self.queries = []
        for a in range(0, len(self.pick_idxs) - 5):
            sub = list(range(a, a + 5))
            gt_xy0 = self.aligned_en[self.pick_idxs[sub[0]]]
            gt_yaw0 = self.gt_yaws[self.pick_idxs[sub[0]]]
            noise_xy = np.clip(rng.normal(0.0, 10.0, size=2), -22.0, 22.0)
            gps_xy = gt_xy0 + noise_xy
            gps_yaw = (gt_yaw0 + float(rng.normal(0.0, 25.0))) % 360.0
            canvas = self.tm.query(BoundaryBox(gps_xy - 32.0, gps_xy + 32.0))
            r_in = canvas.raster[:3, :128, :128].astype(np.int64)
            psi0_r = math.radians(gt_yaw0)
            rel_vio = []
            for si in sub:
                xy_k = self.aligned_en[self.pick_idxs[si]]
                dE, dN = float(xy_k[0] - gt_xy0[0]), float(xy_k[1] - gt_xy0[1])
                rel_vio.append((
                    dE * math.sin(psi0_r) + dN * math.cos(psi0_r),
                    dE * math.cos(psi0_r) - dN * math.sin(psi0_r),
                    ((self.gt_yaws[self.pick_idxs[si]] - gt_yaw0 + 180.0) % 360.0) - 180.0,
                ))
            self.queries.append((sub, gt_xy0, gt_yaw0, gps_xy, gps_yaw, r_in, rel_vio))
        self.ready = True

    @staticmethod
    def _find_osm(lat: float, lon: float) -> Optional[Path]:
        best, best_d = None, 1e9
        for p in (ROOT / "cache").glob("osm_*.json"):
            parts = p.stem.split("_")
            if len(parts) != 3:
                continue
            la, lo = float(parts[1]), float(parts[2])
            d = math.hypot((la - lat) * 111_195.0, (lo - lon) * 111_195.0 * math.cos(math.radians(lat)))
            if d < best_d:
                best, best_d = p, d
        return best if best_d < 800.0 else None

    @staticmethod
    def _prep_frame(bgr: np.ndarray, hfov_deg: float, portrait: bool, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        if portrait:
            h, w = bgr.shape[:2]
            nw = min(w, int(round(h * 3.0 / 4.0)))
            x0 = (w - nw) // 2
            bgr = bgr[:, x0 : x0 + nw]
            hfov_deg = math.degrees(2.0 * math.atan(math.tan(math.radians(hfov_deg * 0.5)) * (nw / float(w))))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        im = (torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device) - mean) / std
        _, _, H, W = im.shape
        S = max(H, W)
        if H != W:
            pt = (S - H) // 2; pb = S - H - pt
            pl = (S - W) // 2; pr = S - W - pl
            im = F.pad(im, (pl, pr, pt, pb), value=0.0)
            hfov_rad = 2.0 * math.atan(math.tan(math.radians(hfov_deg * 0.5)) * (S / float(W)))
        else:
            hfov_rad = math.radians(hfov_deg)
        im = F.interpolate(im, size=(280, 280), mode="bilinear", align_corners=False)
        return im, torch.tensor([hfov_rad], device=device, dtype=torch.float32)

    @staticmethod
    def _fuse_and_decode(vols: List[torch.Tensor], rel_vio: List[Tuple[float, float, float]], temp: float, gps_yaw: float):
        R, H, W = vols[0].shape
        dev = vols[0].device
        fused = vols[0].clone()
        ys = torch.arange(H, device=dev, dtype=torch.float32)
        xs = torch.arange(W, device=dev, dtype=torch.float32)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        angles = torch.arange(R, device=dev, dtype=torch.float32) * (2.0 * math.pi / R)
        cp, sp = torch.cos(angles).view(R, 1, 1), torch.sin(angles).view(R, 1, 1)
        for vk, (df, dr, dy) in zip(vols[1:], rel_vio[1:]):
            dE = dr * cp + df * sp
            dN = -dr * sp + df * cp
            uk = 2.0 * (gx.unsqueeze(0) + dE) / (W - 1) - 1.0
            vk_y = 2.0 * (gy.unsqueeze(0) - dN) / (H - 1) - 1.0
            grid = torch.stack([uk, vk_y], dim=-1)
            r_src = (torch.arange(R, device=dev) + int(round(dy / (360.0 / R)))) % R
            fused = fused + F.grid_sample(vk[r_src].unsqueeze(1), grid, mode="bilinear", padding_mode="border", align_corners=True).squeeze(1)

        lp = fused.float() * (temp / 2.0)
        coords = torch.linspace(-31.5, 31.5, H, device=dev)
        gy2, gx2 = torch.meshgrid(coords, coords, indexing="ij")
        lp = lp - 0.5 * (gx2 * gx2 + gy2 * gy2).unsqueeze(0) / 100.0
        yaws = torch.arange(R, device=dev, dtype=torch.float32) * (360.0 / R)
        dy_c = ((yaws - gps_yaw + 180.0) % 360.0) - 180.0
        lp = lp - 0.5 * (dy_c / 35.0).pow(2).view(R, 1, 1)
        dx, dn, yaw = decode_pose_subpixel(lp.unsqueeze(0), ppm_out=1.0)
        return float(dx.item()), float(dn.item()), float(yaw.item())

    @torch.no_grad()
    def evaluate(self, model: CornerstoneCompassV2, device: torch.device) -> Dict:
        if not self.ready:
            return {}
        model.eval()
        temp = float(model.log_temp.exp().clamp(1.0, 40.0).item())
        out = {}
        for key, portrait in [("night_land_4x3", False), ("night_port_3x4", True)]:
            bevs = {}
            for i, fr in enumerate(self.frames):
                im_t, hf_t = self._prep_frame(fr, self.hfov_land_deg, portrait, device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    df = model.extract_dino(im_t)
                    bev, val, _ = model.bev_lifter(df, hf_t)
                bevs[i] = (bev.float(), val.float())
            xy_e, y_e = [], []
            for sub, gt_xy0, gt_yaw0, gps_xy, gps_yaw, r_in, rel_vio in self.queries:
                r_t = torch.from_numpy(r_in).unsqueeze(0).to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    mf = model.map_encoder(r_t).float()
                vols = [fft_correlate_3dof_v2(mf, bevs[si][0], bevs[si][1], n_rot=model.n_rot)[0] for si in sub]
                e5, n5, yaw5 = self._fuse_and_decode(vols, rel_vio, temp, gps_yaw)
                xy_e.append(float(np.linalg.norm(gps_xy + np.array([e5, n5]) - gt_xy0)))
                y_e.append(abs(((yaw5 - gt_yaw0 + 180.0) % 360.0) - 180.0))
            out[key] = {
                "med_xy_m": round(float(np.median(xy_e)), 2),
                "med_yaw_deg": round(float(np.median(y_e)), 1),
                "pct_yaw_10": round(100.0 * float(np.mean(np.array(y_e) < 10.0)), 1),
            }
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-ckpt", type=Path, default=DEFAULT_V2_CKPT, help="Pretrained v2 checkpoint to fine-tune from")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--max-per-city", type=int, default=0, help="0 = ALL 172k MGL images; e.g. 400 for fast sanity check")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=32, help="32 fits RTX 3060 12 GB cleanly with 4 unfrozen DINO blocks + teacher")
    ap.add_argument("--lr", type=float, default=3.0e-4, help="Fine-tuning LR for BEV lifter & OSM U-Net")
    ap.add_argument("--dino-lr-mult", type=float, default=0.07, help="Low LR (~2.1e-5) for last 4 unfrozen DINOv2 blocks")
    ap.add_argument("--unfreeze-dino-blocks", type=int, default=4)
    ap.add_argument("--night-prob", type=float, default=0.40)
    ap.add_argument("--weather-prob", type=float, default=0.12)
    ap.add_argument("--aux-weight", type=float, default=0.6)
    ap.add_argument("--distill-weight", type=float, default=8.0, help="Day-teacher -> Night-student BEV cosine distillation weight")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-hours", type=float, default=7.2, help="Graceful stop before morning")
    ap.add_argument("--sanity-check", action="store_true", help="Fast 2-minute end-to-end check (VRAM, throughput, real-night eval)")
    args = ap.parse_args()

    if args.sanity_check:
        args.max_per_city = 200
        args.epochs = 1
        args.out_dir = Path("/tmp/autocompass_v3_sanity")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = json.loads((MGL_ROOT / "splits_MGL_13loc.json").read_text())

    train_records, train_tiles = [], {}
    for city in TRAIN_CITIES:
        cdir = MGL_ROOT / city
        if not cdir.exists():
            continue
        train_tiles[city] = cdir / "tiles.pkl"
        allowed = set(map(str, splits["train"].get(city, [])))
        recs = index_city_views(cdir, allowed, max_per_city=(args.max_per_city or None), seed=42)
        train_records.extend([(city, *r) for r in recs])
        print(f"  [Train] {city:10s}: {len(recs):6d} imgs", flush=True)
    print(f"  [Train] TOTAL: {len(train_records):,} imgs (night={100*args.night_prob:.0f}%, weather={100*args.weather_prob:.0f}%, portrait=35%)", flush=True)

    val_records, val_tiles = [], {}
    for city in list(UNSEEN_VAL_CITIES) + list(SEEN_VAL_CITIES):
        cdir = MGL_VAL_ROOT / city
        if not cdir.exists():
            continue
        val_tiles[city] = cdir / "tiles.pkl"
        recs = index_city_views(cdir, allowed_chunks=None, max_per_city=(25 if args.sanity_check else None))
        val_records.extend([(city, *r) for r in recs])
    unseen_night_recs = [r for r in val_records if r[0] in UNSEEN_VAL_CITIES][: (120 if args.sanity_check else 320)]
    print(f"  [Val]   Daytime={len(val_records)} imgs | Synth Night+Portrait={len(unseen_night_recs)} imgs", flush=True)

    train_ds = MGLCompassV3Dataset(
        train_records, train_tiles, max_shift_m=18.0, train=True,
        night_prob=args.night_prob, weather_prob=args.weather_prob,
    )
    val_day_ds = MGLCompassV3Dataset(val_records, val_tiles, max_shift_m=18.0, train=False, fixed_seed=999, eval_night_portrait=False)
    val_np_ds = MGLCompassV3Dataset(unseen_night_recs, val_tiles, max_shift_m=18.0, train=False, fixed_seed=1999, eval_night_portrait=True)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=True, drop_last=True, persistent_workers=True)
    val_day_loader = DataLoader(val_day_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True, persistent_workers=True)
    val_np_loader = DataLoader(val_np_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True, persistent_workers=True)

    # Pre-load real iPhone night walk frames once (takes ~2 s, evaluated every epoch!)
    real_night_bench = RealNightWalkBench()
    print(f"  [Val]   Real Birmingham iPhone Night Walk ready={real_night_bench.ready} ({len(getattr(real_night_bench, 'queries', []))} 5-frame queries)", flush=True)

    # Load Student v3 initialized from v2/best.pt with last 4 ViT blocks unfrozen
    ck_init = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
    backbone = ck_init.get("backbone", "dinov2_vits14_reg")
    model = CornerstoneCompassV2(
        feat_dim=ck_init.get("feat_dim", 24),
        n_rot=ck_init.get("n_rot", 64),
        backbone=backbone,
        load_dino=True,
        unfreeze_dino_blocks=args.unfreeze_dino_blocks,
    ).to(device)
    missing, unexpected = model.load_state_dict(ck_init["model"], strict=False)
    print(f"  Loaded v2 init weights from {args.init_ckpt} (epoch {ck_init.get('epoch')}, {len(ck_init['model'])} tensors, unexpected={len(unexpected)})", flush=True)

    # Load Frozen Clean-Day Teacher (exact v2/best.pt, eval-only, zero gradients)
    teacher = CornerstoneCompassV2(
        feat_dim=ck_init.get("feat_dim", 24),
        n_rot=ck_init.get("n_rot", 64),
        backbone=backbone,
        load_dino=True,
        unfreeze_dino_blocks=0,
    ).to(device).eval()
    teacher.load_state_dict(ck_init["model"], strict=False)
    for p in teacher.parameters():
        p.requires_grad_(False)

    head_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("dino.")]
    dino_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("dino.")]
    print(
        f"Cornerstone-Compass v3 ({backbone}, unfreeze={args.unfreeze_dino_blocks}) on {device}: "
        f"{sum(p.numel() for p in head_params)/1e6:.2f}M head + {sum(p.numel() for p in dino_params)/1e6:.2f}M DINO tail "
        f"= {(sum(p.numel() for p in head_params)+sum(p.numel() for p in dino_params))/1e6:.2f}M trainable params",
        flush=True,
    )

    # Baseline v2 measurement before epoch 1 (proves exact delta from v2 -> v3!)
    base_rn = real_night_bench.evaluate(model, device)
    base_np = evaluate_v2(model, val_np_loader, device)["all"]
    print(f"  [Baseline v2] Synth Night+Port: xy={base_np['med_xy_m']}m yaw={base_np['med_yaw_deg']}° R@5m={base_np['r_5m']}% | Real Night: {base_rn}", flush=True)

    ema_keys = tracked_state_keys(model)
    sd0 = model.state_dict()
    ema_state = {k: sd0[k].detach().clone() for k in ema_keys}
    trainable_params = head_params + dino_params
    param_groups = [
        {"params": head_params, "lr": args.lr, "weight_decay": 1e-4},
        {"params": dino_params, "lr": args.lr * args.dino_lr_mult, "weight_decay": 1e-2},
    ]
    opt = torch.optim.AdamW(param_groups)
    total_steps = args.epochs * len(train_loader)
    warmup_steps = min(400, max(10, total_steps // 12))

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    best_composite = -1e9
    best_day_r5 = -1.0
    best_night_score = -1e9
    history = [{"epoch": 0, "baseline_synth_np": base_np, "baseline_real_night": base_rn}]
    t_start = time.time()
    g_step = 0
    torch.cuda.reset_peak_memory_stats(device)

    for ep in range(1, args.epochs + 1):
        model.train()
        model.dino.eval()
        ep_loss = ep_pose = ep_aux = ep_dist = 0.0
        n_steps = 0
        t_ep = time.time()

        for step, (img_aug, img_clean, is_night, hfov, osm_t, gt_pose, _) in enumerate(train_loader, 1):
            img_aug = img_aug.to(device, non_blocking=True)
            hfov = hfov.to(device, non_blocking=True)
            osm_t = osm_t.to(device, non_blocking=True)
            gt_pose = gt_pose.to(device, non_blocking=True)
            is_night_b = is_night.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                dino_f = model.extract_dino(img_aug)
                bev_feat, bev_mask, aux_logits = model.bev_lifter(dino_f, hfov)
                map_feat = model.map_encoder(osm_t)
                raw = fft_correlate_3dof_v2(map_feat, bev_feat, bev_mask, n_rot=model.n_rot)
                logits = raw * model.log_temp.exp().clamp(1.0, 50.0)

                l_pose = soft_pose_nll_loss(logits, gt_pose, sigma_m=1.25, sigma_deg=5.625, ppm_out=1.0)
                l_aux = aux_bev_semantic_loss(aux_logits, osm_t, gt_pose, bev_mask)

                # Paired Day-Teacher -> Night-Student BEV cosine distillation (only on night/weather subset!)
                if args.distill_weight > 0 and is_night_b.any():
                    idx_n = torch.where(is_night_b)[0]
                    img_c_n = img_clean[idx_n.cpu()].to(device, non_blocking=True)
                    hf_n = hfov[idx_n]
                    with torch.no_grad():
                        t_dino = teacher.extract_dino(img_c_n)
                        t_bev, t_mask, _ = teacher.bev_lifter(t_dino, hf_n)
                    s_bev = bev_feat[idx_n]
                    cos_sim = (s_bev.float() * t_bev.float()).sum(dim=1, keepdim=True)
                    m_n = t_mask.float()
                    l_dist = ((1.0 - cos_sim) * m_n).sum() / m_n.sum().clamp(min=1.0)
                else:
                    l_dist = torch.zeros((), device=device)

                loss = l_pose + args.aux_weight * l_aux + args.distill_weight * l_dist

            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 2.0)
            opt.step()
            sched.step()
            g_step += 1
            ema_decay = min(0.9985, (1.0 + g_step) / (10.0 + g_step))
            update_ema(ema_state, model, ema_decay)

            ep_loss += float(loss.item())
            ep_pose += float(l_pose.item())
            ep_aux += float(l_aux.item())
            ep_dist += float(l_dist.item())
            n_steps += 1
            log_every = 10 if args.sanity_check else 500
            if step % log_every == 0 or step == len(train_loader):
                ips = (step * args.batch_size) / max(1e-3, time.time() - t_ep)
                vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                print(
                    f"  Ep {ep:02d}/{args.epochs} [{step:4d}/{len(train_loader)}] loss={ep_loss/n_steps:.3f} "
                    f"(pose={ep_pose/n_steps:.3f}, aux={ep_aux/n_steps:.3f}, dist={ep_dist/n_steps:.3f}) "
                    f"temp={model.log_temp.exp().item():.1f} lr={sched.get_last_lr()[0]:.1e} ({ips:.1f} img/s, peak={vram_gb:.2f} GiB)",
                    flush=True,
                )

        # Evaluate EMA weights on Daytime + Synth Night/Portrait + REAL Birmingham iPhone Night
        sd_live = model.state_dict()
        live_backup = {k: sd_live[k].detach().clone() for k in ema_keys}
        model.load_state_dict(ema_state, strict=False)
        val_day = evaluate_v2(model, val_day_loader, device)
        val_np = evaluate_v2(model, val_np_loader, device)["all"]
        val_rn = real_night_bench.evaluate(model, device)
        model.load_state_dict(live_backup, strict=False)

        u = val_day["unseen_cities"]
        dt_ep = time.time() - t_ep
        hrs_el = (time.time() - t_start) / 3600.0
        rn_l = val_rn.get("night_land_4x3", {})
        rn_p = val_rn.get("night_port_3x4", {})
        print(
            f"=> Ep {ep:02d} ({dt_ep:.0f}s, {hrs_el:.2f}h) | DAY UNSEEN8: med={u['med_xy_m']}m yaw={u['med_yaw_deg']}° R@5m={u['r_5m']}% "
            f"| SYNTH N+P: med={val_np['med_xy_m']}m yaw={val_np['med_yaw_deg']}° R@5m={val_np['r_5m']}% "
            f"| REAL NIGHT 4:3={rn_l.get('med_xy_m')}m/{rn_l.get('med_yaw_deg')}° 3:4={rn_p.get('med_xy_m')}m/{rn_p.get('med_yaw_deg')}°",
            flush=True,
        )

        # Composite score: 50% unseen daytime R@5m + 50% unseen synth night+portrait R@5m
        # (also separately tracks best_day.pt and best_night.pt!)
        comp = 0.5 * u["r_5m"] + 0.5 * val_np["r_5m"]
        night_score = val_np["r_5m"] - 0.5 * (rn_p.get("med_xy_m", 10.0) + 0.2 * rn_p.get("med_yaw_deg", 15.0))

        history.append({
            "epoch": ep,
            "pose_loss": round(ep_pose / n_steps, 4),
            "aux_loss": round(ep_aux / n_steps, 4),
            "distill_loss": round(ep_dist / n_steps, 4),
            "val_day": val_day,
            "val_synth_night_portrait": val_np,
            "val_real_night": val_rn,
            "composite_r5": round(comp, 2),
            "ep_s": round(dt_ep, 1),
        })
        ckpt_ema = {
            "epoch": ep,
            "version": "v3_day_night_portrait",
            "backbone": backbone,
            "feat_dim": ck_init.get("feat_dim", 24),
            "n_rot": ck_init.get("n_rot", 64),
            "unfreeze_dino_blocks": args.unfreeze_dino_blocks,
            "model": {k: v.cpu() for k, v in ema_state.items()},
            "val_day": val_day,
            "val_synth_night_portrait": val_np,
            "val_real_night": val_rn,
        }
        torch.save(ckpt_ema, args.out_dir / "last.pt")
        if comp > best_composite:
            best_composite = comp
            torch.save(ckpt_ema, args.out_dir / "best.pt")
        if u["r_5m"] > best_day_r5:
            best_day_r5 = u["r_5m"]
            torch.save(ckpt_ema, args.out_dir / "best_day.pt")
        if night_score > best_night_score:
            best_night_score = night_score
            torch.save(ckpt_ema, args.out_dir / "best_night.pt")
        (args.out_dir / "history.json").write_text(json.dumps(history, indent=2))

        if hrs_el + (dt_ep / 3600.0) * 1.05 > args.max_hours:
            print(f"Reached --max-hours={args.max_hours:.2f}h gracefully after Ep {ep}. Stopping cleanly.", flush=True)
            break

    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    print(f"\nCornerstone-Compass v3 complete in {(time.time()-t_start)/60:.1f} min | peak VRAM={peak_gb:.2f} GiB | best composite R@5m={best_composite:.1f}%", flush=True)
    if args.sanity_check:
        # Extrapolate full 172,000-image epoch time!
        full_ep_min = (172000.0 / max(1.0, len(train_records))) * (dt_ep / 60.0)
        print(f"SANITY CHECK PASSED! Estimated full-dataset speed: ~{full_ep_min:.1f} min/epoch (~{full_ep_min * 6 / 60:.1f} hrs for 6 epochs).", flush=True)


if __name__ == "__main__":
    main()

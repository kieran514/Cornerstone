"""Train & evaluate Cornerstone-Compass v2 (100% Apache-2.0 AutoCompass 2.0).

Upgrades over v1 (validated via 3-epoch controlled gate test before full overnight run):
  - Backbone: frozen dinov2_vits14_reg4 (Apache-2.0, register tokens remove background artifacts).
  - Higher capacity: 3.19M trainable params, feat_dim=24, z_bins=32, n_rot=64 (5.625 deg/bin).
  - Auxiliary BEV Semantic Supervision from OSM: dense BCE loss predicting [building, road/path, wall]
    inside the camera's canonical 64x64 metric BEV frustum.
  - Exact horizontal-flip symmetry augmentation (2x street diversity: 344k unique MGL scenes!)
    + multi-aspect cropping (1:1, 16:9, 2.8:1 KITTI/dashcam, 3:4 portrait phone) with exact
    aspect-preserving square pad & hfov update.
  - EMA weights (decay=0.998) + sub-pixel 3x3x3 soft-argmax decode + graceful --max-hours cutoff.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import subprocess
import sys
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

from autocompass_v2 import CornerstoneCompassV2, decode_pose_subpixel, warp_osm_to_canonical_bev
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


def _pad_imagenet_mean(crop: np.ndarray, pad_top: int, pad_bot: int, pad_l: int, pad_r: int) -> np.ndarray:
    """Pad uint8 RGB image with ImageNet mean [124, 116, 104] -> exact 0.0 after normalization."""
    H, W = crop.shape[:2]
    out = np.empty((H + pad_top + pad_bot, W + pad_l + pad_r, 3), dtype=np.uint8)
    out[:, :, 0] = 124
    out[:, :, 1] = 116
    out[:, :, 2] = 104
    out[pad_top : pad_top + H, pad_l : pad_l + W] = crop
    return out


def apply_multi_aspect_crop_pad(im_rgb: np.ndarray, hfov_rad: float) -> Tuple[np.ndarray, float]:
    """Randomly simulate real-world camera aspect ratios (1:1, 16:9, 2.8:1 KITTI/dashcam, 3:4 portrait)
    + mild focal-length/FOV zoom with exact aspect-preserving square padding and updated effective horizontal FOV."""
    H, W = im_rgb.shape[:2]
    # 25% of samples: mild centered zoom crop (0.82-0.98x) updating hfov_rad exactly for cross-camera FOV invariance
    if random.random() < 0.25 and min(H, W) >= 128:
        sc = random.uniform(0.82, 0.98)
        nh, nw = max(64, int(round(H * sc))), max(64, int(round(W * sc)))
        y0 = (H - nh) // 2
        x0 = (W - nw) // 2
        im_rgb = im_rgb[y0 : y0 + nh, x0 : x0 + nw]
        hfov_rad = 2.0 * math.atan(sc * math.tan(0.5 * hfov_rad))
        H, W = im_rgb.shape[:2]

    r = random.random()
    if r < 0.45:
        return im_rgb, hfov_rad  # native 1:1
    if r < 0.65:
        # 16:9 landscape crop (vertical crop -> hfov unchanged!)
        new_h = max(64, int(round(W * 9.0 / 16.0)))
        y0 = (H - new_h) // 2 + random.randint(-new_h // 10, new_h // 10)
        y0 = max(0, min(H - new_h, y0))
        crop = im_rgb[y0 : y0 + new_h, :]
        pad_top = (W - new_h) // 2
        pad_bot = W - new_h - pad_top
        return _pad_imagenet_mean(crop, pad_top, pad_bot, 0, 0), hfov_rad
    if r < 0.85:
        # 2.5:1 - 3.3:1 KITTI / dashcam wide strip (vertical crop -> hfov unchanged!)
        ar = random.uniform(2.4, 3.3)
        new_h = max(64, int(round(W / ar)))
        y0 = (H - new_h) // 2 + random.randint(-new_h // 8, new_h // 8)
        y0 = max(0, min(H - new_h, y0))
        crop = im_rgb[y0 : y0 + new_h, :]
        pad_top = (W - new_h) // 2
        pad_bot = W - new_h - pad_top
        return _pad_imagenet_mean(crop, pad_top, pad_bot, 0, 0), hfov_rad
    # 3:4 upright portrait phone crop (horizontal crop -> padded back to square, effective hfov unchanged
    # because focal length fx and padded width W are identical!)
    new_w = max(64, int(round(H * 3.0 / 4.0)))
    x0 = (W - new_w) // 2
    crop = im_rgb[:, x0 : x0 + new_w]
    pad_l = (H - new_w) // 2
    pad_r = H - new_w - pad_l
    return _pad_imagenet_mean(crop, 0, 0, pad_l, pad_r), hfov_rad


class MGLCompassV2Dataset(Dataset):
    def __init__(
        self,
        records: List[Tuple[str, str, float, float, float, float]],
        tile_paths: Dict[str, Path],
        img_size: int = 280,
        crop_m: float = 64.0,
        max_shift_m: float = 18.0,
        train: bool = True,
        multi_aspect: bool = True,
        fixed_seed: int = 999,
    ):
        self.records = records
        self.tile_paths = tile_paths
        self.img_size = img_size
        self.crop_m = crop_m
        self.max_shift_m = max_shift_m
        self.train = train
        self.multi_aspect = multi_aspect
        self.fixed_seed = fixed_seed
        self._stores: Dict[str, CityTileStore] = {}

    def _store(self, city_key: str) -> CityTileStore:
        if city_key not in self._stores:
            self._stores[city_key] = CityTileStore(self.tile_paths[city_key], max_cache=256)
        return self._stores[city_key]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        city_key, img_path, x, y, yaw_deg, hfov_rad = self.records[idx]
        im = cv2.imread(img_path)
        if im is None:
            im = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        else:
            im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

        if self.train:
            if self.multi_aspect:
                im, hfov_rad = apply_multi_aspect_crop_pad(im, hfov_rad)
            im = cv2.resize(im, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
            if random.random() < 0.6:
                alpha = random.uniform(0.75, 1.25)
                beta = random.uniform(-20.0, 20.0)
                im = np.clip(im.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
            sx = random.uniform(-self.max_shift_m, self.max_shift_m)
            sy = random.uniform(-self.max_shift_m, self.max_shift_m)
        else:
            im = cv2.resize(im, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
            rng = np.random.default_rng(self.fixed_seed + idx)
            sx = float(rng.uniform(-self.max_shift_m, self.max_shift_m))
            sy = float(rng.uniform(-self.max_shift_m, self.max_shift_m))

        osm = self._store(city_key).crop(x - sx, y - sy, crop_m=self.crop_m)

        # Exact horizontal-flip symmetry augmentation (East <-> West mirror):
        # Flipping both image and OSM map horizontally negates sx and mirrors yaw -> (360 - yaw) % 360!
        if self.train and random.random() < 0.5:
            im = np.ascontiguousarray(im[:, ::-1, :])
            osm = np.ascontiguousarray(osm[:, ::-1, :])
            sx = -sx
            yaw_deg = (360.0 - yaw_deg) % 360.0

        img_t = (im.astype(np.float32).transpose(2, 0, 1) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        osm_t = osm.transpose(2, 0, 1).astype(np.int64)
        return (
            torch.from_numpy(img_t),
            torch.tensor(hfov_rad, dtype=torch.float32),
            torch.from_numpy(osm_t),
            torch.tensor([sx, sy, yaw_deg], dtype=torch.float32),
            city_key,
        )


def aux_bev_semantic_loss(aux_logits: torch.Tensor, osm_idx: torch.Tensor, gt_pose: torch.Tensor, bev_mask: torch.Tensor) -> torch.Tensor:
    """Masked BCE loss supervising [building, road/path, wall/boundary, landmark_node] inside camera's canonical BEV frustum."""
    targets = warp_osm_to_canonical_bev(osm_idx, gt_pose, bev_size=aux_logits.shape[-1], max_range=32.0)
    bce = F.binary_cross_entropy_with_logits(aux_logits.float(), targets, reduction="none")  # (B, 4, 64, 64)
    m = bev_mask.float()  # (B, 1, 64, 64)
    return (bce * m).sum() / (m.sum() * float(aux_logits.shape[1])).clamp(min=1.0)


@torch.no_grad()
def evaluate_v2(model: CornerstoneCompassV2, loader: DataLoader, device: torch.device) -> Dict:
    model.eval()
    errs_xy, errs_yaw = [], []
    by_city: Dict[str, Tuple[List[float], List[float]]] = {}
    for img_t, hfov, osm_t, gt_pose, cities in loader:
        img_t = img_t.to(device, non_blocking=True)
        hfov = hfov.to(device, non_blocking=True)
        osm_t = osm_t.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(img_t, hfov, osm_t)
        px, pn, pyaw = decode_pose_subpixel(logits.float(), ppm_out=1.0)
        gt_np = gt_pose.numpy()
        exy = np.hypot(px.cpu().numpy() - gt_np[:, 0], pn.cpu().numpy() - gt_np[:, 1])
        ey = np.abs(((pyaw.cpu().numpy() - gt_np[:, 2] + 180.0) % 360.0) - 180.0)
        errs_xy.extend(exy.tolist())
        errs_yaw.extend(ey.tolist())
        for c, ex, ea in zip(cities, exy, ey):
            by_city.setdefault(c, ([], []))
            by_city[c][0].append(float(ex))
            by_city[c][1].append(float(ea))

    def summ(ex_l, ea_l):
        ex = np.asarray(ex_l); ea = np.asarray(ea_l)
        return {
            "n": len(ex),
            "med_xy_m": round(float(np.median(ex)), 2),
            "med_yaw_deg": round(float(np.median(ea)), 1),
            "r_3m": round(100.0 * float(np.mean(ex < 3.0)), 1),
            "r_5m": round(100.0 * float(np.mean(ex < 5.0)), 1),
            "r_10m": round(100.0 * float(np.mean(ex < 10.0)), 1),
            "r_5m_15deg": round(100.0 * float(np.mean((ex < 5.0) & (ea < 15.0))), 1),
        }

    u_ex, u_ea, s_ex, s_ea = [], [], [], []
    per_city = {}
    for c, (ex_l, ea_l) in sorted(by_city.items()):
        per_city[c] = summ(ex_l, ea_l)
        if c in UNSEEN_VAL_CITIES:
            u_ex.extend(ex_l); u_ea.extend(ea_l)
        else:
            s_ex.extend(ex_l); s_ea.extend(ea_l)
    return {
        "all": summ(errs_xy, errs_yaw),
        "unseen_cities": summ(u_ex, u_ea),
        "seen_cities_val": summ(s_ex, s_ea),
        "per_city": per_city,
    }


def tracked_state_keys(model: CornerstoneCompassV2) -> List[str]:
    """Keys to track in EMA and save in checkpoints: all non-DINO state + any unfrozen DINO parameters."""
    trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}
    return [k for k in model.state_dict().keys() if (not k.startswith("dino.")) or (k in trainable_names)]


def update_ema(ema_state: Dict[str, torch.Tensor], model: CornerstoneCompassV2, decay: float):
    sd = model.state_dict()
    with torch.no_grad():
        for k, ema_v in ema_state.items():
            v = sd[k]
            if v.is_floating_point():
                ema_v.mul_(decay).add_(v.detach(), alpha=1.0 - decay)
            else:
                ema_v.copy_(v.detach())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=ROOT / "experiments/selfteach/autocompass_v2")
    ap.add_argument("--max-per-city", type=int, default=0, help="0 = ALL 172k train imgs; e.g. 6000 for 24k gate test")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--dino-lr-mult", type=float, default=0.07, help="Differential LR multiplier for unfrozen DINOv2 tail blocks")
    ap.add_argument("--unfreeze-dino-blocks", type=int, default=2, help="Unfreeze last N ViT blocks + norm of dinov2_vits14_reg")
    ap.add_argument("--aux-weight", type=float, default=0.6)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-hours", type=float, default=6.45, help="Graceful stop before morning deadline")
    ap.add_argument("--backbone", type=str, default="dinov2_vits14_reg")
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--run-seq-bench", action="store_true", help="Automatically run LaMAria+KITTI navpf3 + KITTI Test2 AutoCompass benchmark after training")
    args = ap.parse_args()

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
    print(f"  [Train] TOTAL: {len(train_records):,} imgs (+ 2x H-flip + multi-aspect + FOV zoom aug)", flush=True)

    val_records, val_tiles = [], {}
    for city in list(UNSEEN_VAL_CITIES) + list(SEEN_VAL_CITIES):
        cdir = MGL_VAL_ROOT / city
        if not cdir.exists():
            continue
        val_tiles[city] = cdir / "tiles.pkl"
        recs = index_city_views(cdir, allowed_chunks=None, max_per_city=None)
        val_records.extend([(city, *r) for r in recs])
    print(f"  [Val]   11 cities: {len(val_records)} imgs (8 unseen + 3 seen)", flush=True)

    train_ds = MGLCompassV2Dataset(train_records, train_tiles, max_shift_m=18.0, train=True, multi_aspect=True)
    val_ds = MGLCompassV2Dataset(val_records, val_tiles, max_shift_m=18.0, train=False, multi_aspect=False, fixed_seed=999)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=True, drop_last=True, persistent_workers=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True, persistent_workers=True)

    model = CornerstoneCompassV2(
        feat_dim=24,
        n_rot=64,
        backbone=args.backbone,
        load_dino=True,
        unfreeze_dino_blocks=args.unfreeze_dino_blocks,
    ).to(device)
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("dino.")]
    dino_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("dino.")]
    n_head = sum(p.numel() for p in head_params)
    n_dino = sum(p.numel() for p in dino_params)
    print(
        f"CornerstoneCompassV2 ({args.backbone}, unfreeze={args.unfreeze_dino_blocks}) on {device}: "
        f"{n_head/1e6:.2f}M head + {n_dino/1e6:.2f}M DINO tail = {(n_head+n_dino)/1e6:.2f}M trainable params",
        flush=True,
    )

    if args.resume and args.resume.exists():
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"], strict=False)
        print(f"Resumed weights from {args.resume}", flush=True)

    ema_keys = tracked_state_keys(model)
    sd0 = model.state_dict()
    ema_state = {k: sd0[k].detach().clone() for k in ema_keys}
    trainable_params = head_params + dino_params
    param_groups = [{"params": head_params, "lr": args.lr, "weight_decay": 1e-4}]
    if dino_params:
        param_groups.append({"params": dino_params, "lr": args.lr * args.dino_lr_mult, "weight_decay": 1e-2})
    opt = torch.optim.AdamW(param_groups)
    total_steps = args.epochs * len(train_loader)
    warmup_steps = min(500, total_steps // 10)

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    best_unseen_r5 = -1.0
    history = []
    t_start = time.time()
    g_step = 0

    for ep in range(1, args.epochs + 1):
        model.train()
        model.dino.eval()
        ep_loss = ep_pose = ep_aux = 0.0
        n_steps = 0
        t_ep = time.time()

        for step, (img_t, hfov, osm_t, gt_pose, _) in enumerate(train_loader, 1):
            img_t = img_t.to(device, non_blocking=True)
            hfov = hfov.to(device, non_blocking=True)
            osm_t = osm_t.to(device, non_blocking=True)
            gt_pose = gt_pose.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, aux_logits, bev_mask = model(img_t, hfov, osm_t, return_aux=True)
                l_pose = soft_pose_nll_loss(logits, gt_pose, sigma_m=1.25, sigma_deg=5.625, ppm_out=1.0)
                l_aux = aux_bev_semantic_loss(aux_logits, osm_t, gt_pose, bev_mask)
                loss = l_pose + args.aux_weight * l_aux

            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 2.0)
            opt.step()
            sched.step()
            g_step += 1
            ema_decay = min(0.998, (1.0 + g_step) / (10.0 + g_step))
            update_ema(ema_state, model, ema_decay)

            ep_loss += float(loss.item())
            ep_pose += float(l_pose.item())
            ep_aux += float(l_aux.item())
            n_steps += 1
            if step % 500 == 0 or step == len(train_loader):
                ips = (step * args.batch_size) / max(1e-3, time.time() - t_ep)
                print(
                    f"  Ep {ep:02d}/{args.epochs} [{step:4d}/{len(train_loader)}] loss={ep_loss/n_steps:.3f} (pose={ep_pose/n_steps:.3f}, aux={ep_aux/n_steps:.3f}) temp={model.log_temp.exp().item():.1f} lr={sched.get_last_lr()[0]:.1e} ({ips:.0f} img/s)",
                    flush=True,
                )

        # Evaluate EMA weights (swap in cleanly, then restore live weights)
        sd_live = model.state_dict()
        live_backup = {k: sd_live[k].detach().clone() for k in ema_keys}
        model.load_state_dict(ema_state, strict=False)
        val_m = evaluate_v2(model, val_loader, device)
        model.load_state_dict(live_backup, strict=False)

        u, s = val_m["unseen_cities"], val_m["seen_cities_val"]
        dt_ep = time.time() - t_ep
        hrs_el = (time.time() - t_start) / 3600.0
        print(
            f"=> Ep {ep:02d} ({dt_ep:.0f}s, {hrs_el:.2f}h) | UNSEEN 8: med={u['med_xy_m']}m yaw={u['med_yaw_deg']}° R@3m={u['r_3m']}% R@5m={u['r_5m']}% R@10m={u['r_10m']}% "
            f"| SEEN 3: med={s['med_xy_m']}m yaw={s['med_yaw_deg']}° R@5m={s['r_5m']}%",
            flush=True,
        )
        history.append({"epoch": ep, "pose_loss": round(ep_pose / n_steps, 4), "aux_loss": round(ep_aux / n_steps, 4), "val_ema": val_m, "ep_s": round(dt_ep, 1)})
        ckpt_ema = {
            "epoch": ep,
            "backbone": args.backbone,
            "feat_dim": 24,
            "n_rot": 64,
            "unfreeze_dino_blocks": args.unfreeze_dino_blocks,
            "model": {k: v.cpu() for k, v in ema_state.items()},
            "val": val_m,
        }
        torch.save(ckpt_ema, args.out_dir / "last.pt")
        if u["r_5m"] > best_unseen_r5:
            best_unseen_r5 = u["r_5m"]
            torch.save(ckpt_ema, args.out_dir / "best.pt")
        (args.out_dir / "history.json").write_text(json.dumps(history, indent=2))

        if hrs_el + (dt_ep / 3600.0) * 1.05 > args.max_hours:
            print(f"Reached --max-hours={args.max_hours:.2f}h gracefully after Ep {ep}. Stopping cleanly.", flush=True)
            break

    print(f"\nAutoCompass v2 training complete in {(time.time()-t_start)/60:.1f} min. Best unseen 8-city R@5m = {best_unseen_r5:.1f}%", flush=True)

    if args.run_seq_bench:
        py_venv = "./.venv/bin/python"
        print("\n=== RUNNING AUTOMATIC OFFICIAL KITTI TEST2 AUTOCOMPASS BENCHMARK (1,886 frames) ===", flush=True)
        subprocess.run(
            [py_venv, "-u", str(ROOT / "tools/bench_kitti_autocompass.py"), "--stride", "4", "--ckpt", str(args.out_dir / "best.pt"), "--v2", "--out", str(args.out_dir / "kitti_test2_v2_overnight.json")],
            check=False,
        )
        print("\n=== RUNNING AUTOMATIC ZERO-SHOT LaMAria + KITTI SEQUENCE BENCHMARK ===", flush=True)
        subprocess.run(
            [py_venv, "-u", str(ROOT / "tools/bench_autocompass_ground.py"), "--ckpt", str(args.out_dir / "best.pt"), "--v2"],
            check=False,
        )


if __name__ == "__main__":
    main()

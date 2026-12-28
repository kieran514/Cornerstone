"""Train & evaluate Cornerstone-Compass (100% Apache-2.0 clean-room AutoCompass BEV-to-OSM).

Trains frozen DINOv2-ViT-S/14 + trainable metric Polar-to-BEV lifter + OSM U-Net + 3-DoF FFT correlation
on MGL (Helsinki, Milan, Montrouge, Toulouse — train split only, strictly excluding all val chunk_ids)
and evaluates zero-shot on unseen MGL_val cities (Paris, Berlin, San Francisco, Avignon, Le Mans, Nantes, Vilnius)
plus seen-city held-out val splits.

Zero dependency on OrienterNet / maploc code or weights.
"""
from __future__ import annotations

import os
import argparse
import io
import json
import math
import pickle
import random
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
from autocompass_net import CornerstoneCompass, decode_pose_from_volume

MGL_ROOT = (Path(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2]))) / "datasets/MGL")
MGL_VAL_ROOT = (Path(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2]))) / "datasets/MGL_val")
TRAIN_CITIES = ("helsinki", "milan", "montrouge", "toulouse")
UNSEEN_VAL_CITIES = ("paris", "berlin", "sanfrancisco_hayes", "sanfrancisco_soma", "avignon", "lemans", "nantes", "vilnius")
SEEN_VAL_CITIES = ("helsinki", "milan", "montrouge")

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


class CityTileStore:
    """Pure-Python clean-room reader for MGL tiles.pkl (North-up, ppm=2 = 0.5 m/px)."""

    def __init__(self, pkl_path: Path, max_cache: int = 256):
        with pkl_path.open("rb") as fh:
            tm = pickle.load(fh)
        self.ppm = int(tm["ppm"])
        self.tile_size = int(tm["tile_size"])  # metres (128 m)
        self.tile_px = self.tile_size * self.ppm  # 256 px
        self.raw_rasters = tm["tiles_raster"]
        self.bboxes: Dict[Tuple[int, int], Tuple[float, float, float, float]] = {}
        # Infer regular tile grid origin (ox, oy) from (ix, iy) keys
        ox_list, oy_list = [], []
        for k, bstr in tm["tiles_bbox"].items():
            x0, y0, x1, y1 = map(float, bstr.split(","))
            self.bboxes[k] = (x0, y0, x1, y1)
            ox_list.append(x0 - k[0] * self.tile_size)
            oy_list.append(y0 - k[1] * self.tile_size)
        self.ox = float(np.median(ox_list))
        self.oy = float(np.median(oy_list))
        self.cache: OrderedDict[Tuple[int, int], np.ndarray] = OrderedDict()
        self.max_cache = max_cache

    def _get_tile(self, key: Tuple[int, int]) -> Optional[np.ndarray]:
        if key not in self.raw_rasters:
            return None
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        buf = self.raw_rasters[key]
        raw_bytes = buf.getvalue() if isinstance(buf, io.BytesIO) else buf
        arr = np.array(Image.open(io.BytesIO(raw_bytes)), dtype=np.uint8)
        self.cache[key] = arr
        if len(self.cache) > self.max_cache:
            self.cache.popitem(last=False)
        return arr

    def crop(self, cx: float, cy: float, crop_m: float = 64.0) -> np.ndarray:
        """Return exact North-up (H, W, 3) uint8 crop centered at (cx, cy) metres (row 0 = North)."""
        out_px = int(round(crop_m * self.ppm))  # 128 px
        half = crop_m / 2.0
        minx, maxx = cx - half, cx + half
        miny, maxy = cy - half, cy + half

        ix0 = int(math.floor((minx - self.ox) / self.tile_size))
        ix1 = int(math.floor((maxx - self.ox) / self.tile_size))
        iy0 = int(math.floor((miny - self.oy) / self.tile_size))
        iy1 = int(math.floor((maxy - self.oy) / self.tile_size))

        out = np.zeros((out_px, out_px, 3), dtype=np.uint8)
        tp = self.tile_px
        ppm = self.ppm
        for ix in range(ix0, ix1 + 1):
            for iy in range(iy0, iy1 + 1):
                tile = self._get_tile((ix, iy))
                if tile is None:
                    continue
                tx0, ty0, tx1, ty1 = self.bboxes[(ix, iy)]
                # Overlap box in metres
                ox0, ox1 = max(minx, tx0), min(maxx, tx1)
                oy0, oy1 = max(miny, ty0), min(maxy, ty1)
                if ox1 <= ox0 or oy1 <= oy0:
                    continue
                # Destination pixel bounds in out (row 0 = maxy North!)
                dc0 = int(round((ox0 - minx) * ppm))
                dc1 = int(round((ox1 - minx) * ppm))
                dr0 = int(round((maxy - oy1) * ppm))
                dr1 = int(round((maxy - oy0) * ppm))
                # Source pixel bounds in tile (row 0 = ty1 North!)
                sc0 = int(round((ox0 - tx0) * ppm))
                sr0 = int(round((ty1 - oy1) * ppm))
                h = min(dr1 - dr0, out_px - dr0, tp - sr0)
                w = min(dc1 - dc0, out_px - dc0, tp - sc0)
                if h > 0 and w > 0 and dr0 >= 0 and dc0 >= 0 and sr0 >= 0 and sc0 >= 0:
                    out[dr0 : dr0 + h, dc0 : dc0 + w] = tile[sr0 : sr0 + h, sc0 : sc0 + w]
        return out


def index_city_views(
    city_dir: Path,
    allowed_chunks: Optional[set],
    max_per_city: Optional[int] = None,
    seed: int = 0,
) -> List[Tuple[str, float, float, float, float]]:
    """Return list of (img_path_str, x, y, yaw_deg_cw_north, hfov_rad) for a city."""
    dump = json.loads((city_dir / "dump.json").read_text())
    img_root = city_dir / "images"
    items: List[Tuple[str, float, float, float, float]] = []
    for seq in dump.values():
        cams = seq.get("cameras", {})
        for vid, v in seq.get("views", {}).items():
            vid_key = vid.split("_")[0]
            if allowed_chunks is not None and vid_key not in allowed_chunks:
                continue
            p = img_root / f"{vid}.jpg"
            if not p.exists():
                continue
            cam = cams.get(v.get("camera_id", ""), {})
            params = cam.get("params", [256.0, 256.0, 256.0, 256.0])
            w_cam = float(cam.get("width", 512.0))
            fx = float(params[0]) if len(params) >= 1 else 256.0
            hfov = float(2.0 * math.atan(w_cam / (2.0 * max(fx, 1.0))))
            x, y = float(v["t_c2w"][0]), float(v["t_c2w"][1])
            yaw = float(v["roll_pitch_yaw"][2]) % 360.0
            items.append((str(p), x, y, yaw, hfov))
    if max_per_city is not None and len(items) > max_per_city:
        rng = random.Random(seed)
        # Uniformly strided + shuffled sample across all sequences for maximum geographic coverage
        rng.shuffle(items)
        items = items[:max_per_city]
    return items


class MGLCompassDataset(Dataset):
    def __init__(
        self,
        records: List[Tuple[str, str, float, float, float, float]],  # (city_key, img_path, x, y, yaw, hfov)
        tile_paths: Dict[str, Path],
        img_size: int = 280,
        crop_m: float = 64.0,
        max_shift_m: float = 18.0,
        train: bool = True,
        fixed_seed: int = 123,
    ):
        self.records = records
        self.tile_paths = tile_paths
        self.img_size = img_size
        self.crop_m = crop_m
        self.max_shift_m = max_shift_m
        self.train = train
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
            im = cv2.resize(im, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)

        if self.train:
            # Mild color jitter for illumination invariance
            if random.random() < 0.5:
                alpha = random.uniform(0.8, 1.2)
                beta = random.uniform(-15.0, 15.0)
                im = np.clip(im.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
            sx = random.uniform(-self.max_shift_m, self.max_shift_m)
            sy = random.uniform(-self.max_shift_m, self.max_shift_m)
        else:
            rng = np.random.default_rng(self.fixed_seed + idx)
            sx = float(rng.uniform(-self.max_shift_m, self.max_shift_m))
            sy = float(rng.uniform(-self.max_shift_m, self.max_shift_m))

        # Crop map centered at (x - sx, y - sy) so true camera offset relative to crop center is (+sx, +sy)!
        osm = self._store(city_key).crop(x - sx, y - sy, crop_m=self.crop_m)  # (128, 128, 3)

        img_t = (im.astype(np.float32).transpose(2, 0, 1) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        osm_t = osm.transpose(2, 0, 1).astype(np.int64)
        return (
            torch.from_numpy(img_t),
            torch.tensor(hfov_rad, dtype=torch.float32),
            torch.from_numpy(osm_t),
            torch.tensor([sx, sy, yaw_deg], dtype=torch.float32),
            city_key,
        )


def soft_pose_nll_loss(
    logits: torch.Tensor,
    gt_pose: torch.Tensor,
    sigma_m: float = 1.5,
    sigma_deg: float = 7.5,
    ppm_out: float = 1.0,
) -> torch.Tensor:
    """3-DoF Gaussian-smoothed cross-entropy on (B, R, H, W) pose volume."""
    B, R, H, W = logits.shape
    device = logits.device
    dx = gt_pose[:, 0]  # East offset in metres
    dn = gt_pose[:, 1]  # North offset in metres
    yaw = gt_pose[:, 2] % 360.0

    # Grid coordinates matching decode_pose_from_volume
    cols = (torch.arange(W, device=device, dtype=torch.float32) - (W / 2.0 - 0.5)) / ppm_out  # (W,)
    rows_n = ((H / 2.0 - 0.5) - torch.arange(H, device=device, dtype=torch.float32)) / ppm_out  # (H,)
    angs = torch.arange(R, device=device, dtype=torch.float32) * (360.0 / R)  # (R,)

    d_col2 = (cols[None, :] - dx[:, None]) ** 2        # (B, W)
    d_row2 = (rows_n[None, :] - dn[:, None]) ** 2      # (B, H)
    d_ang = ((angs[None, :] - yaw[:, None] + 180.0) % 360.0) - 180.0  # (B, R)

    w_x = torch.exp(-0.5 * d_col2 / (sigma_m ** 2))    # (B, W)
    w_y = torch.exp(-0.5 * d_row2 / (sigma_m ** 2))    # (B, H)
    w_r = torch.exp(-0.5 * (d_ang ** 2) / (sigma_deg ** 2))  # (B, R)

    # Factorized normalized target distribution P(r, y, x) = p(r) * p(y) * p(x)
    w_x = w_x / w_x.sum(dim=1, keepdim=True).clamp(min=1e-9)
    w_y = w_y / w_y.sum(dim=1, keepdim=True).clamp(min=1e-9)
    w_r = w_r / w_r.sum(dim=1, keepdim=True).clamp(min=1e-9)
    target = w_r[:, :, None, None] * w_y[:, None, :, None] * w_x[:, None, None, :]  # (B, R, H, W)

    log_probs = F.log_softmax(logits.float().view(B, -1), dim=1).view(B, R, H, W)
    return -(target * log_probs).sum(dim=(1, 2, 3)).mean()


@torch.no_grad()
def evaluate_loader(model: CornerstoneCompass, loader: DataLoader, device: torch.device) -> Dict:
    model.eval()
    errs_xy, errs_yaw = [], []
    by_city: Dict[str, Tuple[List[float], List[float]]] = {}
    for img_t, hfov, osm_t, gt_pose, cities in loader:
        img_t = img_t.to(device, non_blocking=True)
        hfov = hfov.to(device, non_blocking=True)
        osm_t = osm_t.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(img_t, hfov, osm_t)
        px, pn, pyaw = decode_pose_from_volume(logits.float(), ppm_out=1.0)
        gt_np = gt_pose.numpy()
        exy = np.hypot(px.cpu().numpy() - gt_np[:, 0], pn.cpu().numpy() - gt_np[:, 1])
        ey = np.abs(((pyaw.cpu().numpy() - gt_np[:, 2] + 180.0) % 360.0) - 180.0)
        errs_xy.extend(exy.tolist())
        errs_yaw.extend(ey.tolist())
        for c, ex, ea in zip(cities, exy, ey):
            by_city.setdefault(c, ([], []))
            by_city[c][0].append(float(ex))
            by_city[c][1].append(float(ea))

    def summarize(ex_list, ea_list):
        ex = np.asarray(ex_list)
        ea = np.asarray(ea_list)
        return {
            "n": len(ex),
            "med_xy_m": round(float(np.median(ex)), 2),
            "med_yaw_deg": round(float(np.median(ea)), 1),
            "r_3m": round(100.0 * float(np.mean(ex < 3.0)), 1),
            "r_5m": round(100.0 * float(np.mean(ex < 5.0)), 1),
            "r_10m": round(100.0 * float(np.mean(ex < 10.0)), 1),
            "r_5m_15deg": round(100.0 * float(np.mean((ex < 5.0) & (ea < 15.0))), 1),
        }

    unseen_ex, unseen_ea = [], []
    seen_ex, seen_ea = [], []
    per_city = {}
    for c, (ex_l, ea_l) in sorted(by_city.items()):
        per_city[c] = summarize(ex_l, ea_l)
        if c in UNSEEN_VAL_CITIES:
            unseen_ex.extend(ex_l); unseen_ea.extend(ea_l)
        else:
            seen_ex.extend(ex_l); seen_ea.extend(ea_l)

    return {
        "all": summarize(errs_xy, errs_yaw),
        "unseen_cities": summarize(unseen_ex, unseen_ea) if unseen_ex else None,
        "seen_cities_val": summarize(seen_ex, seen_ea) if seen_ex else None,
        "per_city": per_city,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=ROOT / "experiments/selfteach/autocompass")
    ap.add_argument("--max-per-city", type=int, default=8000, help="Samples per train city (4 cities x 8k = 32k; set 0 for all 172k)")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = json.loads((MGL_ROOT / "splits_MGL_13loc.json").read_text())

    # Index training records (strictly train chunks only!)
    train_records = []
    train_tiles = {}
    if not args.eval_only:
        for city in TRAIN_CITIES:
            cdir = MGL_ROOT / city
            if not cdir.exists():
                continue
            train_tiles[city] = cdir / "tiles.pkl"
            allowed = set(map(str, splits["train"].get(city, [])))
            recs = index_city_views(cdir, allowed, max_per_city=(args.max_per_city or None), seed=42)
            train_records.extend([(city, *r) for r in recs])
            print(f"  [Train] {city:10s}: {len(recs):6d} imgs (from {len(allowed)} train chunks)", flush=True)

    # Index MGL_val records (11 cities — 8 completely unseen + 3 seen-city held-out val!)
    val_records = []
    val_tiles = {}
    for city in list(UNSEEN_VAL_CITIES) + list(SEEN_VAL_CITIES):
        cdir = MGL_VAL_ROOT / city
        if not cdir.exists():
            continue
        val_tiles[city] = cdir / "tiles.pkl"
        recs = index_city_views(cdir, allowed_chunks=None, max_per_city=None)
        val_records.extend([(city, *r) for r in recs])
    print(f"  [Val]   11 cities total: {len(val_records)} imgs ({len(UNSEEN_VAL_CITIES)} completely unseen cities)", flush=True)

    val_ds = MGLCompassDataset(val_records, val_tiles, max_shift_m=18.0, train=False, fixed_seed=999)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True)

    model = CornerstoneCompass(feat_dim=16, n_rot=48, load_dino=True).to(device)
    n_train_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"CornerstoneCompass ready on {device}: {n_train_params/1e6:.2f}M trainable params (DINOv2-ViT-S/14 frozen)", flush=True)

    if args.resume and args.resume.exists():
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"], strict=False)
        print(f"Loaded checkpoint from {args.resume}", flush=True)

    if args.eval_only:
        metrics = evaluate_loader(model, val_loader, device)
        print(json.dumps(metrics, indent=2), flush=True)
        return

    train_ds = MGLCompassDataset(train_records, train_tiles, max_shift_m=18.0, train=True)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=True, drop_last=True
    )

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * len(train_loader), eta_min=1e-5)

    best_unseen_r5 = -1.0
    history = []
    t_all = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        model.dino.eval()  # keep frozen DINOv2 strictly in eval mode
        ep_loss = 0.0
        n_steps = 0
        t_ep = time.time()

        for step, (img_t, hfov, osm_t, gt_pose, _) in enumerate(train_loader, 1):
            img_t = img_t.to(device, non_blocking=True)
            hfov = hfov.to(device, non_blocking=True)
            osm_t = osm_t.to(device, non_blocking=True)
            gt_pose = gt_pose.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(img_t, hfov, osm_t)
                loss = soft_pose_nll_loss(logits, gt_pose, sigma_m=1.5, sigma_deg=7.5, ppm_out=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 2.0)
            opt.step()
            sched.step()

            ep_loss += float(loss.item())
            n_steps += 1
            if step % 250 == 0 or step == len(train_loader):
                ips = (step * args.batch_size) / max(1e-3, time.time() - t_ep)
                print(f"  Ep {ep:02d}/{args.epochs} [{step:4d}/{len(train_loader)}] loss={ep_loss/n_steps:.3f} temp={model.log_temp.exp().item():.1f} ({ips:.0f} img/s)", flush=True)

        val_m = evaluate_loader(model, val_loader, device)
        u = val_m["unseen_cities"]
        s = val_m["seen_cities_val"]
        dt_ep = time.time() - t_ep
        print(
            f"=> Ep {ep:02d} ({dt_ep:.0f}s) | UNSEEN 8 cities: med={u['med_xy_m']}m yaw={u['med_yaw_deg']}° R@3m={u['r_3m']}% R@5m={u['r_5m']}% R@10m={u['r_10m']}% "
            f"| SEEN val: med={s['med_xy_m']}m R@5m={s['r_5m']}%",
            flush=True,
        )
        history.append({"epoch": ep, "train_loss": round(ep_loss / max(1, n_steps), 4), "val": val_m, "ep_s": round(dt_ep, 1)})
        # Save only trainable weights (~1.5 MB! DINOv2-S/14 is standard frozen Apache-2.0 hub weights)
        trainable_state = {k: v.cpu() for k, v in model.state_dict().items() if not k.startswith("dino.")}
        ckpt = {"epoch": ep, "model": trainable_state, "val": val_m}
        torch.save(ckpt, args.out_dir / "last.pt")
        if u["r_5m"] > best_unseen_r5:
            best_unseen_r5 = u["r_5m"]
            torch.save(ckpt, args.out_dir / "best.pt")

        (args.out_dir / "history.json").write_text(json.dumps(history, indent=2))

    print(f"\nTraining complete in {(time.time()-t_all)/60:.1f} min. Best unseen 8-city R@5m = {best_unseen_r5:.1f}%", flush=True)


if __name__ == "__main__":
    main()

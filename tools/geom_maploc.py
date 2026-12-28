"""Zero-training, 100% commercially viable (zero CC-BY-NC OrienterNet weights) 2D map geo-grounding.
Projects LoopMap 3D depth into scale-invariant camera-local wall (building facade) and road/ground points,
and scores every particle (x, y, yaw, log_scale) directly against OSM / Overture building footprints and roads
via GPU bilinear sampling. Unlike 2D OrienterNet, each particle's own scale stretches the 3D points directly
against building spacing, making metric scale directly observable per frame.

Run:
  cd OrienterNet && PYTHONPATH=.:tools .venv/bin/python -u tools/geom_maploc.py [s07 0020 0018 0033 ...]
"""
import os
import json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
import cv2, numpy as np, torch
from scipy.ndimage import distance_transform_edt

import navpf3 as nf
import navpf4
import scenelib
from navigate import evaluate, get_tile, show, PPM, PRIOR, SPEED, HZ, KEY
from scale_long import ALL, LONG, load

CHUNKS_ROOT = (Path(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2]))) / "loopmap/out")
OUT = ROOT / "experiments/selfteach"


def extract_bev_points(P, L, keys, chunks, scales, parts, n_wall=96, n_gnd=64):
    """Per keyframe: (wall_xz, gnd_xz) in chained LoopMap units (right, forward), scale-invariant via camera height."""
    pts = {}
    rng = np.random.default_rng(0)
    for k, c_idx, s_c in zip(keys, chunks, scales):
        k = int(k)
        part = parts[int(c_idx)]
        j = int(np.searchsorted(part["frames"], k))
        if j >= len(part["frames"]) or int(part["frames"][j]) != k:
            continue
        d = part["depth"][j].astype(np.float32) * float(s_c)
        h, w = d.shape
        K = part["K"][j].astype(np.float32)
        h_s, w_s = (float(part["size"][0]), float(part["size"][1])) if "size" in part else (float(2 * K[1, 2]), float(2 * K[0, 2]))
        fx, fy = K[0, 0] * (w / w_s), K[1, 1] * (h / h_s)
        cx, cy = K[0, 2] * (w / w_s), K[1, 2] * (h / h_s)
        st = 2 if h > 40 else 1
        vv, uu = np.mgrid[0:h:st, 0:w:st]
        dd = d[0:h:st, 0:w:st]
        X_cam = np.stack([(uu - cx) / fx * dd, (vv - cy) / fy * dd, dd], axis=-1)
        R_tilt = (L[k, :3, :3].T @ P[k, :3, :3]).astype(np.float32)
        X_lvl = X_cam @ R_tilt.T  # x=right, y=down, z=forward
        # Estimate camera height above ground from lower-central strip
        strip = (vv > 0.78 * h) & (np.abs(uu - cx) < 0.44 * cx) & (dd > 0)
        if strip.sum() < 10:
            continue
        h_cam = float(np.median(X_lvl[strip, 1]))
        if not np.isfinite(h_cam) or h_cam <= 1e-4:
            continue
        # Scale-invariant height above ground in multiples of camera height (~1.6 m for car/walk)
        h_rel = (h_cam - X_lvl[..., 1]) / h_cam
        z_rel = X_lvl[..., 2] / h_cam
        # Vertical building walls: > 1.5x camera height (above cars ~1.0x), < 9x (below sky), depth 2..32x
        wall_mask = (h_rel > 1.5) & (h_rel < 9.0) & (z_rel > 2.0) & (z_rel < 32.0) & (np.abs(X_lvl[..., 0]) < 24.0 * h_cam)
        # Road / drivable ground: near ground plane (|h_rel| < 0.3), depth 1.5..22x
        gnd_mask = (np.abs(h_rel) < 0.30) & (z_rel > 1.5) & (z_rel < 22.0) & (np.abs(X_lvl[..., 0]) < 14.0 * h_cam)

        def pick(mask, n_keep):
            xy = X_lvl[mask][:, [0, 2]]  # (right, forward)
            if len(xy) == 0:
                return np.zeros((0, 2), np.float32)
            idx = rng.choice(len(xy), min(n_keep, len(xy)), replace=False)
            return xy[idx].astype(np.float32)

        pts[k] = (pick(wall_mask, n_wall), pick(gnd_mask, n_gnd))
    return pts


def build_map_fields(raster):
    """3-channel geometric likelihood field from OSM/Overture raster (3, H, W) at PPM=2 px/m:
    ch0: building outline proximity (Gaussian sigma=3.0 m)
    ch1: road/path proximity (Gaussian sigma=4.5 m)
    ch2: building interior indicator (eroded slightly so wall boundaries aren't penalized)"""
    r = raster.cpu().numpy() if torch.is_tensor(raster) else np.asarray(raster)
    bldg = (r[0] == 1).astype(np.uint8)
    outline = ((r[1] == 5) | ((bldg > 0) & (cv2.erode(bldg, np.ones((3, 3), np.uint8)) == 0))).astype(np.uint8)
    road = np.isin(r[1], (6, 7, 8, 9)).astype(np.uint8)  # cycleway, path, road, busway
    d_wall = distance_transform_edt(1 - outline) / PPM if outline.any() else np.full(bldg.shape, 50.0, np.float32)
    d_road = distance_transform_edt(1 - road) / PPM if road.any() else np.full(bldg.shape, 50.0, np.float32)
    f_wall = np.exp(-0.5 * (d_wall / 3.0) ** 2).astype(np.float32)
    f_road = np.exp(-0.5 * (d_road / 4.5) ** 2).astype(np.float32)
    bldg_in = cv2.erode(bldg, np.ones((3, 3), np.uint8)).astype(np.float32)
    return torch.tensor(np.stack([f_wall, f_road, bldg_in]), device="cuda", dtype=torch.float32)  # (3, H, W)


class GeomTracker(nf.Tracker):
    """Drop-in replacement for OrienterNet inside navpf3.Tracker: zero neural map weights."""
    def __init__(self, data, poses, bev_pts, keys):
        self.data, self.P, self.photos = data, poses, None
        self.model, self.bev, self.volumes = None, {}, {}
        self.step = np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1)
        self.arc = np.r_[0, np.cumsum(self.step)]
        self.keep = {}
        self.sigma, self.join, self.chunks, self.height = 0.001, 0.02, None, None
        self.bev_pts = bev_pts
        self.keys = np.asarray(keys, int)
        self._tile_cache = None

    def _nearest_pts(self, j):
        idx = int(np.argmin(np.abs(self.keys - j)))
        k = int(self.keys[idx])
        return self.bev_pts.get(k, (np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32)))

    def ratio(self, j, center, p, T, alpha):
        reach = torch.quantile(p[:2, :: max(p.shape[1] // 100_000, 1)].abs().max(0).values, 0.995).item() + 45.0
        half = 96 if reach < 96 else 140 if reach < 140 else 200
        raster, canvas = get_tile(self.data, center, half)
        fields = build_map_fields(raster)[None]  # (1, 3, H, W)
        H, W = fields.shape[2], fields.shape[3]
        c0 = canvas.to_uv(np.asarray(center, float))
        c0x, c0y = float(c0[0]), float(c0[1])

        w_pts, g_pts = self._nearest_pts(int(j))
        wt = torch.tensor(w_pts, device="cuda", dtype=torch.float32)  # (Nw, 2)
        gt = torch.tensor(g_pts, device="cuda", dtype=torch.float32)  # (Ng, 2)

        N = p.shape[1]
        ll = torch.zeros(N, device="cuda", dtype=torch.float32)
        chunk = 120_000

        def sample_pts(ex, ey):
            # ex, ey: (B, K) in metres around center
            u = (c0x + ex * PPM) / (W - 1) * 2.0 - 1.0
            v = (c0y - ey * PPM) / (H - 1) * 2.0 - 1.0
            grid = torch.stack([u, v], dim=-1)[None]  # (1, B, K, 2)
            vals = torch.nn.functional.grid_sample(fields, grid, mode="bilinear", padding_mode="border", align_corners=True)[0]  # (3, B, K)
            return vals

        def score_batch(px, py, yaw_deg, sc):
            ang = torch.deg2rad(yaw_deg)
            ca, sa = torch.cos(ang), torch.sin(ang)
            cam_v = sample_pts(px[:, None], py[:, None])[:, :, 0]  # (3, B)
            score = 2.5 * cam_v[1] - 4.0 * cam_v[2]
            if len(gt) > 0:
                gx = px[:, None] + (ca[:, None] * gt[None, :, 0] + sa[:, None] * gt[None, :, 1]) * sc[:, None]
                gy = py[:, None] + (-sa[:, None] * gt[None, :, 0] + ca[:, None] * gt[None, :, 1]) * sc[:, None]
                gv = sample_pts(gx, gy)
                score = score + 2.0 * gv[1].mean(1) - 3.5 * gv[2].mean(1)
            if len(wt) > 0:
                wx = px[:, None] + (ca[:, None] * wt[None, :, 0] + sa[:, None] * wt[None, :, 1]) * sc[:, None]
                wy = py[:, None] + (-sa[:, None] * wt[None, :, 0] + ca[:, None] * wt[None, :, 1]) * sc[:, None]
                wv = sample_pts(wx, wy)
                score = score + 3.0 * wv[0].mean(1)
            return score

        for s0 in range(0, N, chunk):
            s1 = min(N, s0 + chunk)
            ll[s0:s1] = score_batch(p[0, s0:s1], p[1, s0:s1], p[2, s0:s1], p[3, s0:s1].exp())

        # Normalize against 4,096 uniform random poses across the map tile -> exact Bayesian likelihood ratio p(obs|x)/p(obs|uniform)
        g_bg = torch.Generator("cuda").manual_seed(int(j) + 17)
        nb = 4096
        bx = (2.0 * torch.rand(nb, device="cuda", generator=g_bg) - 1.0) * (half - 10.0)
        by = (2.0 * torch.rand(nb, device="cuda", generator=g_bg) - 1.0) * (half - 10.0)
        byaw = torch.rand(nb, device="cuda", generator=g_bg) * 360.0
        med_s = torch.median(p[3, :: max(N // 20_000, 1)]).exp().expand(nb)
        bg_ll = score_batch(bx, by, byaw, med_s)
        log_z_bg = (bg_ll / T).double().logsumexp(0).float() - float(np.log(nb))
        P = torch.exp((ll / T - log_z_bg).clamp(-20.0, 20.0))
        inside = (p[0].abs() <= half) & (p[1].abs() <= half)
        return torch.where(inside, (1.0 - alpha) * P + alpha, alpha)


def run_drive(name, seed=0):
    data, _, xy, yaw, _, frames = load({**ALL, **LONG}[name])
    gt = np.c_[xy, yaw]
    lm = np.load(OUT / f"loopmap_{name}.npz")
    P, keys, chunks, scales = lm["poses"], lm["keyframes"], lm["chunk"], lm["scale"]
    L, _ = scenelib.level(P, keys)
    parts = [dict(np.load(f)) for f in sorted((CHUNKS_ROOT / name).glob("chunk_*.npz"))]
    bev_pts = extract_bev_points(P, L, keys, chunks, scales, parts)

    nav = navpf4.choosing(GeomTracker)(data, L, bev_pts, keys)
    cfg = json.loads((nf.LOG / "navpf2_config.json").read_text())
    nav.sigma, nav.join = cfg["sigma"], cfg["join"]
    nav.height = scenelib.height_scale(P, L, keys, chunks, scales, parts, half=max(1, round(10 * 10 / float(np.median(np.diff(keys))))))
    nav.chunks = chunks[(np.searchsorted(keys, np.arange(len(P)), "right") - 1).clip(0)]
    moving = np.flatnonzero(nav.step > 0.1 * np.percentile(nav.step, 90))[:61]
    first = int(moving[0])
    nav.start_frame = lambda: (first, moving)
    nf.PRIOR = 2.0  # MoM position-only start (±2 m, unknown heading)
    nf.SPEED = (2.0, 40.0)
    navpf4.GOOD = 0.7
    t0 = time.time()
    z = nav.track(xy[first], None, False, T=1.5, alpha=0.2, seed=seed)
    dt = time.time() - t0
    m_live = evaluate(z, nav.P, gt)
    m_sm = evaluate(nav.smoothed, nav.P, gt)
    print(f"KITTI {name} (zero-NC geom PF, seed {seed}, {len(z['frame'])} steps, {dt:.0f}s) | LIVE: {show(m_live)} | SMOOTH: {show(m_sm)}", flush=True)
    return name, m_live, m_sm, dt


class HybridTracker(nf.Tracker):
    """Fuses OrienterNet's neural BEV likelihood ratio with geom_maploc's scale-coupled 3D wall/ground prior."""
    def __init__(self, data, poses, bev_pts, keys, geom_weight=0.35):
        super().__init__(data, poses)
        self._geom = GeomTracker(data, poses, bev_pts, keys)
        self.geom_weight = float(geom_weight)

    def ratio(self, j, center, p, T, alpha):
        r_or = super().ratio(j, center, p, T, alpha)
        r_gm = self._geom.ratio(j, center, p, 1.5, alpha)
        return r_or * (r_gm.clamp(min=1e-6) ** self.geom_weight)


if __name__ == "__main__":
    drives = sys.argv[1:] or ["s07", "0020", "0018", "0033", "s10"]
    print("=== Stage 4: Commercial Zero-NC Geometric 3D-to-Map Particle Filter (T=1.5 + 4-quadrant probe) ===", flush=True)
    results = []
    for d in drives:
        results.append(run_drive(d, seed=0))
    print("\nSummary:", flush=True)
    for d, ml, ms, dt in results:
        print(f"  {d:5s} ({dt:.0f} s) | LIVE: {show(ml)} | SMOOTH: {show(ms)}", flush=True)

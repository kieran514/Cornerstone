"""The particle filter that places a street on OpenStreetMap, for `--stack commercial` (Apache-2.0).

This is the project's own filter from navpf3.py without the parts that load OrienterNet, so nothing here imports `maploc/`.
"""
from __future__ import annotations

import numpy as np
import torch

from geo_utils import BoundaryBox

PPM = 2          # OSM raster pixels per metre (0.5 m/px)
PRIOR = 20       # coarse start radius in metres
HZ = 10          # frame rate of extracted photos
KEY = 3          # metres between filter keyframes
SPEED = (1, 30)  # m/s start speed search bounds

N, N0 = 1_000_000, 4_000_000
SWITCH = 0.01
TRUST = 0.5
SETTINGS, SIGMA, JOIN = dict(T=1, alpha=0.2), 0.001, 0.001
f32 = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32, device="cuda")


def planar(poses, i, j):
    """Motion from i to j in the ground plane: (right, forward) and clockwise turn in degrees."""
    rel = np.linalg.inv(poses[i]) @ poses[j]
    return rel[[0, 2], 3], np.rad2deg(np.arctan2(rel[0, 2], rel[2, 2]))


def get_tile(data, center, half):
    """Query an OSM raster crop of size (2*half*PPM, 2*half*PPM) around `center`."""
    c = np.asarray(center, dtype=float)
    canvas = data.tile_manager.query(BoundaryBox(c - half, c + half))
    size = int(2 * half * PPM)
    assert canvas.raster.shape[-2:] == (size, size), canvas.raster.shape
    return torch.from_numpy(np.ascontiguousarray(canvas.raster)).long(), canvas


def lookup(volume, canvas, center, p):
    """Trilinear value of the likelihood volume at particles `p`, and whether they are inside."""
    c0 = canvas.to_uv(np.asarray(center, float))
    u, v = c0[0] + p[0] * PPM, c0[1] - p[1] * PPM  # north is up
    h, w, _ = volume.shape
    x = torch.cat([volume, volume[..., :1]], -1)[None, None]
    grid = torch.stack([(p[2] / 360 % 1), u / (w - 1), v / (h - 1)], -1) * 2 - 1
    inside = (grid[:, 1:].abs() <= 1).all(-1)
    value = torch.nn.functional.grid_sample(x, grid[None, None, None], align_corners=True, mode="bilinear")
    return value.flatten(), inside


class ParticleTracker:
    """Particle filter + offline backward smoother over (x, y, yaw, log_scale[, ruler])."""

    def __init__(self, data, poses):
        self.data, self.P, self.photos = data, poses, data.dataset("test")
        self.step = np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1)
        self.arc = np.r_[0, np.cumsum(self.step)]
        self.keep = {}
        self.sigma, self.join, self.chunks, self.height = 0.02, 0.02, None, None

    def start_frame(self):
        moving = np.flatnonzero(self.step > 0.1 * np.percentile(self.step, 90))[:61]
        return moving[30], moving

    def noise(self, i, k):
        """Scale noise between two photos; larger if reconstruction changed chunk in between."""
        if self.chunks is not None and self.chunks[i] != self.chunks[k]:
            return max(self.sigma, self.join)
        return self.sigma

    def smooth(self, history, steps, M=1000):
        """Backward simulation over the stored particles: uses the whole drive, so offline."""
        g = torch.Generator("cuda").manual_seed(0)
        T, res, ess = len(history), [], []
        c, q = history[-1]
        q = q.cuda()
        cur, cc = q[:, torch.randint(q.shape[1], (M,), device="cuda", generator=g)], c
        for t in range(T - 1, -1, -1):
            if t < T - 1:
                c, q = history[t]
                delta, turn, sg, dh = steps[t]
                q = q.cuda()
                a, sc = torch.deg2rad(q[2]), q[3].exp()
                off = c - cc
                x = q[0] + off[0] + (torch.cos(a) * delta[0] + torch.sin(a) * delta[1]) * sc
                y = q[1] + off[1] + (-torch.sin(a) * delta[0] + torch.cos(a) * delta[1]) * sc
                r = (cur[2][:, None] - q[2] - turn + 180) % 360 - 180
                l = ((cur[0][:, None] - x) ** 2 + (cur[1][:, None] - y) ** 2) / 0.15**2 + r**2 / 0.5**2
                if sg:
                    shift = 0 if self.height is None else cur[4][:, None] * dh
                    l = l + (cur[3][:, None] - q[3] - shift) ** 2 / sg**2
                if self.height is not None:
                    l = l - 2 * torch.where(cur[4][:, None] == q[4], np.log(1 - SWITCH), np.log(SWITCH))
                pr = torch.softmax(-l / 2, 1)
                ess.append((1 / (pr**2).sum(1)).median().item())
                cur, cc = q[:, torch.multinomial(pr, 1, generator=g)[:, 0]], c
            d = torch.cdist(cur[:2].T, cur[:2].T)
            near = d[(d < 3).sum(1).argmax()] < 3
            z = cur[:, near]
            a = torch.deg2rad(z[2])
            yaw = torch.rad2deg(torch.atan2(a.sin().mean(), a.cos().mean())).item() % 360
            res.append((c[0] + z[0].mean().item(), c[1] + z[1].mean().item(), yaw, np.exp(z[3].mean().item()), near.float().mean().item(), z[4].mean().item() if len(z) > 4 else 0.0))
        print(f"smoothing: matching particles per step, median {np.median(ess):.0f}, lowest {np.min(ess):.1f}", flush=True)
        return dict(zip(("x", "y", "yaw", "scale", "share", "ruler"), np.array(res[::-1]).T))

    def estimate(self, p, w):
        """Peak of the density over position and heading, then the mean around it."""
        n = 320
        sub = p[:2, :: max(p.shape[1] // 50_000, 1)]
        med = torch.quantile(sub, 0.5, dim=1)
        span = torch.quantile((sub - med[:, None]).abs(), 0.99, dim=1).max().item()
        half = min(max(160.0, span + 10.0), 640.0)
        cell = (2.0 * half) / n
        lo_x, lo_y = med[0].item() - half, med[1].item() - half
        ix = ((p[0] - lo_x) / cell).floor().long()
        iy = ((p[1] - lo_y) / cell).floor().long()
        inside = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n)
        if not inside.any():
            inside = torch.ones_like(ix, dtype=torch.bool)
            ix, iy = ix.clamp(0, n - 1), iy.clamp(0, n - 1)
        r = (p[2, inside] % 360 / 5.625).round().long() % 64
        hist = torch.bincount((iy[inside] * n + ix[inside]) * 64 + r, w[inside].double(), n * n * 64).view(1, 1, n, n, 64).float()
        hist = torch.cat([hist[..., -1:], hist, hist[..., :1]], -1)
        hist = torch.nn.functional.avg_pool3d(hist, 3, 1, (1, 1, 0))[0, 0]
        k = hist.argmax().item()
        c = f32([lo_x + (k // 64 % n + 0.5) * cell, lo_y + (k // 64 // n + 0.5) * cell])
        turn = (p[2] - (k % 64) * 5.625 + 180) % 360 - 180
        near = w * ((p[:2] - c[:, None]).norm(dim=0) < max(3.0, 2.5 * cell)) * (turn.abs() < 10)
        total = near.sum()
        if total <= 0:
            near = w
            total = w.sum()
        return (
            [((p[0] * near).sum() / total).item(), ((p[1] * near).sum() / total).item()],
            (k % 64) * 5.625 + ((turn * near).sum() / total).item(),
            ((p[3] * near).sum() / total).item(),
            (total / w.sum()).item(),
        )

    def track(self, start, heading, rtk, T, alpha, seed, limit=None):
        g = torch.Generator("cuda").manual_seed(seed)
        rand = lambda n: torch.rand(n, device="cuda", generator=g)
        norm = lambda n: torch.randn(n, device="cuda", generator=g)
        i, moving = self.start_frame()
        center, pos = np.array(start, float), self.P[:, :3, 3]
        n = N0
        box = PRIOR if heading is None else 2
        speed = (self.arc[moving[-1]] - self.arc[moving[0]]) / (len(moving) - 1) * HZ
        lo, hi = np.log(SPEED[0] / speed), np.log(SPEED[1] / speed)
        p = torch.stack([
            (2 * rand(n) - 1) * box, (2 * rand(n) - 1) * box,
            rand(n) * 360 if heading is None else heading + (2 * rand(n) - 1) * 6,
            torch.zeros(n, device="cuda") if rtk else lo + rand(n) * (hi - lo),
        ])
        gm = torch.Generator("cuda").manual_seed(seed + 1000)
        if self.height is not None:
            p = torch.cat([p, (torch.rand(1, n, device="cuda", generator=gm) < TRUST).float()])
        w, out = torch.full((n,), 1 / n, device="cuda"), []
        gs, history, steps = torch.Generator("cuda").manual_seed(seed), [], []
        while True:
            w = w * self.ratio(i, center, p, T, alpha)
            w = w / w.sum()
            xy, yaw, logs, share = self.estimate(p, w)
            s = np.exp(logs)
            assert np.isfinite([*xy, yaw, s]).all()
            out.append(dict(frame=i, x=center[0] + xy[0], y=center[1] + xy[1], yaw=yaw % 360, scale=s, share=share, ruler=(w * p[4]).sum().item() if len(p) > 4 else 0.0))
            c = w.double().cumsum(0)
            at = (torch.arange(20_000, device="cuda", dtype=torch.float64) + torch.rand(1, device="cuda", generator=gs).double()) / 20_000 * c[-1]
            history.append((center.copy(), p[:, torch.searchsorted(c, at).clamp(max=len(w) - 1)].cpu()))
            far = np.flatnonzero(np.linalg.norm(pos[i:] - pos[i], axis=1) * s >= KEY)
            if len(far) == 0 or len(out) == limit:
                break
            k = i + far[0]
            if 1 / (w**2).sum() < len(w) / 2:
                c = w.double().cumsum(0)
                at = (torch.arange(N, device="cuda", dtype=torch.float64) + rand(1).double()) / N * c[-1]
                p = p[:, torch.searchsorted(c, at).clamp(max=len(w) - 1)]
                w = torch.full((N,), 1 / N, device="cuda")
            m = len(w)
            delta, turn = planar(self.P, i, k)
            sg = 0.0 if rtk else self.noise(i, k)
            dh = 0.0 if self.height is None else float(np.log(self.height[k] / self.height[i]))
            steps.append((delta, float(turn), sg, dh))
            if self.height is not None:
                p[4] = torch.where(torch.rand(m, device="cuda", generator=gm) < SWITCH, 1 - p[4], p[4])
            a, sc = torch.deg2rad(p[2]), p[3].exp()
            p[0] += (torch.cos(a) * delta[0] + torch.sin(a) * delta[1]) * sc + 0.15 * norm(m)
            p[1] += (-torch.sin(a) * delta[0] + torch.cos(a) * delta[1]) * sc + 0.15 * norm(m)
            p[2] = (p[2] + turn + 0.5 * norm(m)) % 360
            if not rtk:
                p[3] += sg * norm(m)
            if self.height is not None:
                p[3] += p[4] * dh
            t = np.deg2rad(yaw)
            shift = np.array(xy) + np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]]) @ delta * s
            center, p[0], p[1] = center + shift, p[0] - shift[0], p[1] - shift[1]
            area = self.data.tile_manager.bbox
            if (center - 200 < area.min_).any() or (center + 200 > area.max_).any():
                print("left the map", flush=True)
                break
            i = k
        steps = steps[: len(history) - 1]
        frames = np.array([o["frame"] for o in out])
        self.smoothed = dict(frame=frames, **self.smooth(history, steps))
        return {q: np.array([o[q] for o in out]) for q in out[0]}

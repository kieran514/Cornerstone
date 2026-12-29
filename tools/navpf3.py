"""tools/navpf2.py where every particle also carries a choice of ruler: LoopMap's own distances, or LoopMap's
distances corrected by the camera's height above the ground (scenelib.height_scale). It keeps its choice, except for
a SWITCH chance per photo (~every 300 m); the street map decides which survive. Set nav.height to the correction per
frame; None gives exactly navpf2. SWITCH and the even start were set before any test, not tuned.

causal    the filter's estimate at each photo, no look-ahead by the filter
smoothed  backward simulation over 20000 stored particles per photo: OFFLINE, saved as TAGsm
python tools/navpf2.py MOTION START SEEDS SIGMA JOIN TAG DRIVE...
MOTION rtk | loopmap | live, START pose | mom, SIGMA scale noise per photo, JOIN at chunk joins
"""
import json
import sys
import time

from navigate import *

N, N0 = 1_000_000, 4_000_000
SWITCH = 0.01
TRUST = 0.5  # share of guesses that start with the camera's height as their ruler
LOG = OUT / "logs"
CONFIG = LOG / "navpf_config.json"
SETTINGS, SIGMA, JOIN = dict(T=1, alpha=0.2), 0.001, 0.001  # what navpf.py and navpf2.py chose on KITTI
f32 = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32, device="cuda")


def lookup(volume, canvas, center, p):
    """Trilinear value of the volume at the particles, and whether they are inside."""
    c0 = canvas.to_uv(np.asarray(center, float))
    u, v = c0[0] + p[0] * PPM, c0[1] - p[1] * PPM  # north is up
    h, w, r = volume.shape
    x = torch.cat([volume, volume[..., :1]], -1)[None, None]
    grid = torch.stack([(p[2] / 360 % 1), u / (w - 1), v / (h - 1)], -1) * 2 - 1
    inside = (grid[:, 1:].abs() <= 1).all(-1)
    value = torch.nn.functional.grid_sample(x, grid[None, None, None], align_corners=True, mode="bilinear")
    return value.flatten(), inside


class Tracker(Navigator):
    def __init__(self, data, poses):
        super().__init__(data, poses)
        self.keep = {}
        self.sigma, self.join, self.chunks, self.height = 0.02, 0.02, None, None

    def noise(self, i, k):
        """Scale noise between two photos; larger if LoopMap changed chunk in between."""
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

    def encoded(self, j):
        if j not in self.keep:
            d = self.photos[int(j)]
            _dt = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
            with torch.no_grad(), torch.autocast("cuda", _dt):
                bev, valid = encode(self.model, {j: (d["image"].half(), d["camera"]._data)}, [j])
            self.keep[j] = bev.half().cpu(), valid.cpu()
        bev, valid = self.keep[j]
        return bev.cuda().float(), valid.cuda()

    def ratio(self, j, center, p, T, alpha):
        reach = torch.quantile(p[:2, :: max(p.shape[1] // 100_000, 1)].abs().max(0).values, 0.995).item() + 10
        half = 64 if reach < 64 else 96 if reach < 96 else 140
        raster, canvas = get_tile(self.data, center, half)
        _dt = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        with torch.no_grad(), torch.autocast("cuda", _dt):
            lp = self.model(*self.encoded(j), raster[None].cuda())[0]
        lp = lp.float() / T
        P = torch.exp(lp - lp.flatten().double().logsumexp(0).float()) * lp.numel()
        value, inside = lookup(P, canvas, center, p)
        return torch.where(inside, (1 - alpha) * value + alpha, alpha)

    def estimate(self, p, w):
        """Peak of the density over position and heading, then the mean around it.
        Uses dynamic bounds centered on the cloud so particles beyond ±160 m never pile onto the border wall."""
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
        gm = torch.Generator("cuda").manual_seed(seed + 1000)  # own generator: with no height, exactly navpf2
        if self.height is not None:
            p = torch.cat([p, (torch.rand(1, n, device="cuda", generator=gm) < TRUST).float()])
        w, out = torch.full((n,), 1 / n, device="cuda"), []
        gs, history, steps = torch.Generator("cuda").manual_seed(seed), [], []  # own generator: the filter is unaffected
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
            if self.height is not None:  # the height says the distances' unit changed by this much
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


class Drive:
    def __init__(self, name):
        self.name = name
        self.data, _, self.xy, self.yaw, _, frames = load({**ALL, **LONG}[name])
        assert np.array_equal(frames, np.arange(len(frames)))
        self.data.data["test"]["roll_pitch_yaw"][:, :2] = 0  # nominal tilt
        self.gt = np.c_[self.xy, self.yaw]
        vo = np.load(OUT / f"vo_{name}.npz")["poses"]
        self.poses = dict(vo=vo, rtk=true_poses(self.xy, self.yaw))
        self.nav = Tracker(self.data, vo)
        self.first = self.nav.start_frame()[0]  # the same first photo for both motions

    def run(self, motion, start, seed, T, alpha):
        nav = self.nav
        nav.P = self.poses[motion]
        nav.step = np.linalg.norm(np.diff(nav.P[:, :3, 3], axis=0), axis=1)
        nav.arc = np.r_[0, np.cumsum(nav.step)]
        nav.start_frame = lambda: (self.first, np.flatnonzero(nav.step > 0.1 * np.percentile(nav.step, 90))[:61])
        at, heading = self.xy[self.first], self.yaw[self.first]
        if start == "noisy":
            at, heading = at + np.random.RandomState(seed).uniform(-1, 1, 2) * PRIOR, None
        t = time.time()
        z = nav.track(at, heading, motion == "rtk", T, alpha, seed)
        m = evaluate(z, nav.P, self.gt)
        print(f"{self.name} {motion} {start} seed {seed} T {T} alpha {alpha}: {len(z['frame'])} photos, {time.time() - t:.0f} s | {show(m)}", flush=True)
        return z, m

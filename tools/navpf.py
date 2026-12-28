"""Robust multi-hypothesis navigation from monocular video on OSM: a particle filter over
(x, y, heading, log scale). Written on 2026-12-23. T and ALPHA chosen on drive 0020 only.

Photo    likelihood relative to uniform: (1 - ALPHA) x normalized P^(1/T) + ALPHA, with P
         from OrienterNet on a tile around the particles. Outside of the tile: ALPHA.
Motion   VO x scale, noise per photo (~3 m): 0.15 m, 0.5 deg, scale 2% (4% per 12 m).
Modes    1M particles, resampled only when the effective number is below half. At each
         photo 0.025% restart uniformly within +-32 m of the estimate, any heading.
Start    noisy: +-20 m per axis, any heading. pose: true position +-2 m, heading +-6 deg.
         Both: speed log-uniform in 1-30 m/s, resolved by the filter itself, no look-ahead.
Output   the densest cell (1 m, 5.6 deg, any scale), refined by the mean around it.
KITTI's position is used at the start and to score. rtk: KITTI's motion, scale 1.

python tools/navpf.py check | tune T | choose | run DRIVE... | summary
"""
import json
import sys
import time

from navigate import *

N, N0 = 1_000_000, 4_000_000
LOG = OUT / "logs"
CONFIG = LOG / "navpf_config.json"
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

    def encoded(self, j):
        if j not in self.keep:
            d = self.photos[int(j)]
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                bev, valid = encode(self.model, {j: (d["image"].half(), d["camera"]._data)}, [j])
            self.keep[j] = bev.half().cpu(), valid.cpu()
        bev, valid = self.keep[j]
        return bev.cuda().float(), valid.cuda()

    def ratio(self, j, center, p, T, alpha):
        reach = torch.quantile(p[:2, :: max(p.shape[1] // 100_000, 1)].abs().max(0).values, 0.995).item() + 10
        half = 64 if reach < 64 else 96 if reach < 96 else 140
        raster, canvas = get_tile(self.data, center, half)
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            lp = self.model(*self.encoded(j), raster[None].cuda())[0]
        lp = lp.float() / T
        P = torch.exp(lp - lp.flatten().double().logsumexp(0).float()) * lp.numel()
        value, inside = lookup(P, canvas, center, p)
        return torch.where(inside, (1 - alpha) * value + alpha, alpha)

    def estimate(self, p, w):
        """Peak of the density over position and heading, then the mean around it."""
        lo, n = -160, 320
        ij = ((p[:2] - lo).floor().long()).clamp(0, n - 1)
        r = (p[2] % 360 / 5.625).round().long() % 64
        hist = torch.bincount((ij[1] * n + ij[0]) * 64 + r, w.double(), n * n * 64).view(1, 1, n, n, 64).float()
        hist = torch.cat([hist[..., -1:], hist, hist[..., :1]], -1)
        hist = torch.nn.functional.avg_pool3d(hist, 3, 1, (1, 1, 0))[0, 0]
        k = hist.argmax().item()
        c = f32([lo + k // 64 % n + 0.5, lo + k // 64 // n + 0.5])
        turn = (p[2] - (k % 64) * 5.625 + 180) % 360 - 180
        near = w * ((p[:2] - c[:, None]).norm(dim=0) < 3) * (turn.abs() < 10)
        total = near.sum()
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
        w, out = torch.full((n,), 1 / n, device="cuda"), []
        while True:
            w = w * self.ratio(i, center, p, T, alpha)
            w = w / w.sum()
            xy, yaw, logs, share = self.estimate(p, w)
            s = np.exp(logs)
            assert np.isfinite([*xy, yaw, s]).all()
            out.append(dict(frame=i, x=center[0] + xy[0], y=center[1] + xy[1], yaw=yaw % 360, scale=s, share=share))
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
            new = int(2.5e-4 * m)  # recovery
            idx = torch.randint(m, (new,), device="cuda", generator=g)
            p[0, idx] = xy[0] + (2 * rand(new) - 1) * 32
            p[1, idx] = xy[1] + (2 * rand(new) - 1) * 32
            p[2, idx], p[3, idx] = rand(new) * 360, logs
            w[idx] = 1 / m
            delta, turn = planar(self.P, i, k)
            a, sc = torch.deg2rad(p[2]), p[3].exp()
            p[0] += (torch.cos(a) * delta[0] + torch.sin(a) * delta[1]) * sc + 0.15 * norm(m)
            p[1] += (-torch.sin(a) * delta[0] + torch.cos(a) * delta[1]) * sc + 0.15 * norm(m)
            p[2] = (p[2] + turn + 0.5 * norm(m)) % 360
            if not rtk:
                p[3] += 0.02 * norm(m)
            t = np.deg2rad(yaw)
            shift = np.array(xy) + np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]]) @ delta * s
            center, p[0], p[1] = center + shift, p[0] - shift[0], p[1] - shift[1]
            area = self.data.tile_manager.bbox
            if (center - 200 < area.min_).any() or (center + 200 > area.max_).any():
                print("left the map", flush=True)
                break
            i = k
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


def check():
    d = Drive("0020")
    c = d.xy[100]
    raster, canvas = get_tile(d.data, c, 64)
    vol = torch.randn(canvas.h, canvas.w, 64, device="cuda")
    ref = get_tile(d.data, c + 5, 8)[1]
    a, valid = propagate_belief(tensor([0.0, 0.0]), tensor(0.0), ref, canvas, vol, num_rotations=128)
    u, v, r = np.random.RandomState(0).randint(0, [ref.w, ref.h, 128], (500, 3)).T
    q = ref.to_xy(np.stack([u, v], -1).astype(float)) - c
    b, _ = lookup(vol, canvas, c, f32(np.c_[q, r * 360 / 128].T))
    print("sampler vs propagate_belief:", (a[0, 0][v, u, r] - b).abs().max().item())
    d.run("rtk", "pose", 0, 2, 0.1)
    d.run("vo", "noisy", 0, 2, 0.1)
    print(f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "check":
        check()
    elif command == "tune":
        d, table = Drive("0020"), {}
        for T in [int(sys.argv[2])]:  # one process per T
            for alpha in (0.02, 0.2):
                r = [d.run(m, s, k, T, alpha)[1]["e"] for m in ("vo", "rtk") for s in ("pose", "noisy") for k in (0, 1)]
                table[T, alpha] = [100 * np.mean([np.mean(e < 5) for e in x]) for x in (r[:4], r[4:])]
                print("==", T, alpha, "within 5 m: VO %.1f, RTK %.1f" % tuple(table[T, alpha]), flush=True)
        (LOG / f"navpf_tune_{T}.json").write_text(json.dumps([[*k, *v] for k, v in table.items()]))
    elif command == "choose":  # highest mean of VO and RTK within 5 m
        rows = [r for T in (1, 2, 4) for r in json.loads((LOG / f"navpf_tune_{T}.json").read_text())]
        T, alpha, *_ = max(rows, key=lambda r: r[2] + r[3])
        CONFIG.write_text(json.dumps(dict(T=T, alpha=alpha)))
        print("CHOSEN", T, alpha)
    elif command == "run":
        cfg = json.loads(CONFIG.read_text())
        for name in sys.argv[2:]:
            d = Drive(name)
            for start in ("pose", "noisy"):
                for motion in ("rtk", "vo"):
                    for seed in range(3):
                        z, _ = d.run(motion, start, seed, **cfg)
                        np.savez(OUT / f"navpf_{name}_{motion}_{start}_{seed}.npz", poses=d.nav.P, gt=d.gt, **z)
        print("RUNDONE", flush=True)

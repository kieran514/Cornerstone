"""Causal navigation from monocular video on OSM: a joint histogram filter over position,
heading and odometry scale. KITTI's position is used ONCE, at the start, and to score.
Written on 2026-12-23. Parameters set a priori from the previous experiments; the design was
developed on drive 0020 only.

State    x, y over +-32 m around the estimate (0.5 m), 128 headings, 29 scales (5% apart)
         that follow the best scale. No look-ahead: each photo is used once.
Motion   VO x scale. The scale drifts by 4% (1 sigma) per 12 m. Every 12 m, 0.1% of the
         mass is spread uniformly, to recover from mistakes.
Photo    one every 3 estimated meters, times the single-image likelihood of OrienterNet.
Start    uniform over +-20 m around a noisy position, any heading; scale from the first
         +-3 s for speeds of 1-30 m/s (tools/navigate.py).
Modes    fixed, plain, rtk: see navigate.py. gated: plain, but the photos do not change the
         belief on the scale while zero motion fits the last 30 m as well as the best scale.

--pose   added after the first results: start from the true position (+-2 m) and heading
         (+-6 deg) to separate the drift from the initialization. The scale is still found.

python tools/navfilter.py run DRIVE MODE [--seed N] [--tilt] [--pose] [--source vo] | summary [DRIVE]
"""
import argparse

import navigate
from navigate import *

SIZE, HALF_TILE, SCALES = 32, 96, 29
MOVE = 0.5 * 0.04**2 / 4 / STEP**2  # chance of +-1 scale per photo
SPREAD = 1e-3 / 4


def file(a, drive, mode):
    return OUT / f"navf_{a.source}_{drive}_{mode}_{a.seed}{'_tilt' if a.tilt else ''}{'_pose' if a.pose else ''}.npz"


class Filter(Navigator):
    def sample(self, belief, old, new, delta, turn):
        value, valid = propagate_belief(tensor(delta), tensor(turn), new, old, belief, num_rotations=ROTATIONS)
        return torch.where(valid[0], value[0, 0], torch.zeros_like(value[0, 0]))

    def canvas(self, center):
        return get_tile(self.data, np.asarray(center), SIZE)[1]

    def observe(self, j, center):
        self.volume(j, center, HALF_TILE)
        return self.volumes[j][:2]

    def zero_motion_wins(self, i, scales):
        """Joint evidence of the last 30 m, any pose in the grid: zero motion or the best scale?"""
        now, ref = np.exp(np.median(scales) * STEP), self.canvas(self.center)
        window = [j for j in self.volumes if (self.arc[i] - self.arc[j]) * now <= WINDOW]
        motion = [planar(self.P, i, j) for j in window]

        def evidence(s):
            total = torch.zeros((ref.h, ref.w, ROTATIONS), device="cuda")
            for j, (d, a) in zip(window, motion):
                lp, canvas = self.volumes[j][:2]
                value, valid = propagate_belief(tensor(d * s), tensor(a), ref, canvas, lp.float(), num_rotations=ROTATIONS)
                total += torch.where(valid[0], value[0, 0], lp.float().min())
            return total.flatten().double().logsumexp(0).item()

        # every fourth scale within x/1.8 of the present one
        return evidence(0) >= max(evidence(np.exp(k * STEP)) for k in scales[2:-2:4])

    def near(self, ref, start, heading):
        grid = ref.to_xy(np.stack(np.meshgrid(np.arange(ref.w), np.arange(ref.h)), -1).astype(float))
        box = torch.from_numpy((np.abs(grid - start) <= 2).all(-1)).cuda()
        turn = (torch.arange(ROTATIONS, device="cuda") * 360 / ROTATIONS - heading + 180) % 360 - 180
        return box[..., None] & (turn.abs() <= 6)

    def initial_scale_at(self, start, heading):
        """As initial_scale, for a known pose."""
        i, moving = self.start_frame()
        a = self.arc[moving]
        window = np.unique([moving[np.abs(a - x).argmin()] for x in np.linspace(a[0], a[-1], 17)])
        speed = (a[-1] - a[0]) / (len(moving) - 1) * HZ
        lattice = np.arange(*(int(round(np.log(v / speed) / STEP)) for v in SPEED))
        for j in window:
            self.volume(j, start, 190)
        ref = get_tile(self.data, start, PRIOR)[1]
        prior = torch.where(self.near(ref, start, heading), 0.0, -1e6)
        motion = [planar(self.P, i, j) for j in window]
        ev = [self.fuse(window, ref, [(d * np.exp(k * STEP), t) for d, t in motion], prior)[0] for k in lattice]
        self.volumes.clear()
        return lattice[int(np.argmax(ev))]

    def run(self, start, mode, limit=None, heading=None):
        i, _ = self.start_frame()
        many = mode in ("plain", "gated")
        k = 0 if mode == "rtk" else self.initial_scale(start)[0] if heading is None else self.initial_scale_at(start, heading)
        scales = np.arange(k - SCALES // 2, k + SCALES // 2 + 1) if many else np.array([k])
        T, out, hold = self.P[:, :3, 3], [], False
        self.center = np.array(start)
        ref = self.canvas(start)
        yy = ref.to_xy(np.stack(np.meshgrid(np.arange(ref.w), np.arange(ref.h)), -1).astype(float))
        box = torch.from_numpy((np.abs(yy - start) <= PRIOR).all(-1)).cuda()
        w = torch.exp(-0.5 * (torch.from_numpy(scales - k).cuda() * STEP / 0.2) ** 2).float()
        belief = box[None, ..., None] * w[:, None, None, None] * torch.ones(ROTATIONS, device="cuda")
        if heading is not None:
            belief = belief * self.near(ref, start, heading)
        belief /= belief.sum()
        while True:
            lp, canvas = self.observe(i, self.center)
            value, valid = propagate_belief(tensor([0.0, 0.0]), tensor(0.0), ref, canvas, lp.float(), num_rotations=ROTATIONS)
            assert valid.all()
            before = belief.sum((1, 2, 3))
            belief *= torch.exp(value[0, 0] - value.max())
            belief /= belief.sum().clamp(min=1e-30)
            if hold:
                belief *= (before / belief.sum((1, 2, 3)).clamp(min=1e-30))[:, None, None, None]
                belief /= belief.sum()
            assert torch.isfinite(belief).all() and abs(belief.sum().item() - 1) < 1e-2
            mass = belief.sum((1, 2, 3))
            best = mass.argmax().item()
            u, v, r = argmax_xyr(belief.sum(0)[None])[0].tolist()
            pose = [*np.ravel(ref.to_xy(np.array([u, v]))), r]
            s = np.exp(scales[best] * STEP)
            out.append(dict(frame=i, x=pose[0], y=pose[1], yaw=pose[2], scale=s, sure=belief.max().item(), trigger=hold))
            far = np.flatnonzero(np.linalg.norm(T[i:] - T[i], axis=1) * s >= KEY)
            if len(far) == 0 or len(out) == limit:
                break
            n = i + far[0]
            if mode == "gated" and len(out) % 4 == 0 and len(out) >= 8:
                hold = self.zero_motion_wins(i, scales)
            for j in [j for j in self.volumes if (self.arc[i] - self.arc[j]) * s > WINDOW + KEY]:
                del self.volumes[j]
            self.bev.clear()
            # the scales follow the best one
            if many and (shift := best - SCALES // 2):
                moved = torch.zeros_like(belief)
                a, b = (slice(shift, None), slice(None, -shift)) if shift > 0 else (slice(None, shift), slice(-shift, None))
                moved[b] = belief[a]
                belief, scales = moved / moved.sum(), scales + shift
            delta, turn = planar(self.P, i, n)
            self.center = advance(pose, delta * s)
            area = self.data.tile_manager.bbox
            if (self.center - 200 < area.min_).any() or (self.center + 200 > area.max_).any():
                print("left the map", flush=True)
                break
            new, (back, unturn) = self.canvas(self.center), planar(self.P, n, i)
            belief = torch.stack([self.sample(b, ref, new, back * np.exp(q * STEP), unturn) for b, q in zip(belief, scales)])
            if many and not hold:
                up, down = torch.zeros_like(belief), torch.zeros_like(belief)
                up[1:], down[:-1] = belief[:-1], belief[1:]
                belief = (1 - 2 * MOVE) * belief + MOVE * (up + down)
            belief /= belief.sum().clamp(min=1e-30)
            mass = belief.sum((1, 2, 3))
            belief = (1 - SPREAD) * belief + SPREAD * mass[:, None, None, None] / belief[0].numel()
            i, ref = n, new
        return {q: np.array([o[q] for o in out]) for q in out[0]}


def run(a):
    data, _, xy, yaw, _, frames = load({**ALL, **LONG}[a.drive])
    assert np.array_equal(frames, np.arange(len(frames)))
    if not a.tilt:
        data.data["test"]["roll_pitch_yaw"][:, :2] = 0
    poses = true_poses(xy, yaw) if a.mode == "rtk" else np.load(OUT / f"{a.source}_{a.drive}.npz")["poses"]
    nav, t = Filter(data, poses), time.time()
    i, _ = nav.start_frame()
    start = xy[i] + np.random.RandomState(a.seed).uniform(-1, 1, 2) * PRIOR  # the only use of GT
    if a.pose:
        start = xy[i]
    with torch.no_grad():
        out = nav.run(start, a.mode, a.limit, yaw[i] if a.pose else None)
    if a.limit is None:
        np.savez(file(a, a.drive, a.mode), poses=poses, gt=np.c_[xy, yaw], **out)
    m = evaluate(out, poses, np.c_[xy, yaw])
    print(f"{a.drive} {a.mode} seed {a.seed}{' KITTI tilt' if a.tilt else ''}{' known pose' if a.pose else ''}: {len(out['frame'])} photos, {time.time() - t:.0f} s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB, held {100 * np.mean(out['trigger']):.0f}% | {show(m)}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command")
    p.add_argument("drive", nargs="?")
    p.add_argument("mode", nargs="?", default="plain")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int)
    p.add_argument("--tilt", action="store_true")
    p.add_argument("--pose", action="store_true")
    p.add_argument("--source", default="vo")
    a = p.parse_args()
    if a.command == "run":
        run(a)
    else:
        for d in [a.drive] if a.drive else ("0018", "0033", "0027", "0020", "0101"):
            for mode in ("rtk", "dead", "fixed", "plain", "gated"):
                f = file(a, d, "fixed" if mode == "dead" else mode)
                if f.exists():
                    z = np.load(f)
                    print(d, f"{mode:6s}", show(evaluate(z, z["poses"], z["gt"], mode == "dead")))

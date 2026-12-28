"""Sequential navigation from monocular video on OSM. KITTI's position is used ONCE, at the
start (+-20 m), and then only to score. Written on 2026-12-23 before any result.

Video + VO + intrinsics + map -> for each reference photo (every ~12 estimated m):
  pose     belief over x, y, heading, moved by the VO, blurred (1 m, 2.8 deg) and mixed with
           0.1% of uniform over +-20 m and all headings; then x evidence^(1/4), because
           neighbouring windows share their photos. --memoryless: only the uniform part,
           centered on the last pose. That was the first version: a wrong heading in one
           window (180 deg) loses the track, even with KITTI's motion.
  window   photos every 3 estimated m, within +-30 estimated m (so a lag of 30 m)
  scale    lattice within ~x/2 of the last scale; filter over time with 4% drift and
           evidence / 4, as before, but causal
  start    unknown scale and heading: +-3 s around the start, for speeds of 1-30 m/s
  tilt     nominal (0, 0), or KITTI's with --tilt
Modes: fixed (the scale found at the start), plain (Sim(2) tracking), gated (as plain, but
hold the scale when zero motion fits as well or the best scale is at the edge of the
search), rtk (KITTI's motion; an upper bound).

python tools/navigate.py run DRIVE MODE [--seed N] [--tilt] [--limit N] [--source vo]
python tools/navigate.py summary [DRIVE...]
"""
import argparse
import sys
import time

from scale_long import *

STARTS = 14  # half range of the scale search, in steps of 5%
KEY, EVERY = 3, 4
TILE = 140
BLUR, UNIFORM = 1.0, 1e-3  # m, probability. Set a priori, developed on 0020 only


def file(a, drive, mode):
    return OUT / f"nav_{a.source}_{drive}_{mode}_{a.seed}{'_tilt' if a.tilt else ''}{'_memoryless' if a.memoryless else ''}.npz"


def true_poses(xy, yaw):
    """KITTI's planar motion with the axes of the odometry, in meters."""
    a = np.deg2rad(yaw)
    P = np.tile(np.eye(4), (len(xy), 1, 1))
    P[:, 0, 0], P[:, 2, 0], P[:, 0, 2], P[:, 2, 2] = np.cos(a), -np.sin(a), np.sin(a), np.cos(a)
    P[:, 0, 3], P[:, 2, 3] = xy[:, 0], xy[:, 1]
    return P


def advance(pose, delta):
    a = np.deg2rad(pose[2])
    return np.array(pose[:2]) + np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) @ delta


class Navigator:
    """Sees the photos, their relative motion and the map. Never the true positions."""

    def __init__(self, data, poses):
        self.data, self.P, self.photos = data, poses, data.dataset("test")
        self.model, self.bev, self.volumes = Matcher(), {}, {}
        self.step = np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1)
        self.arc = np.r_[0, np.cumsum(self.step)]

    def volume(self, j, center, half):
        if j not in self.bev:
            d = self.photos[int(j)]
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                self.bev[j] = encode(self.model, {j: (d["image"].half(), d["camera"]._data)}, [j])
        raster, canvas = get_tile(self.data, np.asarray(center), half)
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            lp = self.model(*self.bev[j], raster[None].cuda())[0]
        self.volumes[j] = lp.half(), canvas, np.asarray(center), half

    def fuse(self, window, ref, motion, prior=None):
        belief = torch.zeros((ref.h, ref.w, ROTATIONS), device="cuda")
        for j, (delta, turn) in zip(window, motion):
            lp, canvas = self.volumes[j][:2]
            value, valid = propagate_belief(
                tensor(delta), tensor(turn), ref, canvas, lp.float(), num_rotations=ROTATIONS
            )
            assert valid.all(), "a hypothesis is outside of the tile"
            belief += value[0, 0]
        if prior is not None:  # x 4: the caller divides the evidence by 4
            belief = belief / 4 + prior
        u, v, r = argmax_xyr(belief[None])[0].tolist()
        evidence = belief.flatten().double().logsumexp(0).item() * (1 if prior is None else 4)
        return evidence, [*np.ravel(ref.to_xy(np.array([u, v]))), r], belief

    def predict(self, ref, i, n, scale):
        """Belief at photo n in the tile ref, from the one at photo i."""
        old, canvas = self.belief
        delta, turn = planar(self.P, n, i)
        b, valid = propagate_belief(tensor(delta * scale), tensor(turn), ref, canvas, old, num_rotations=ROTATIONS)
        b = torch.where(valid[0], b[0, 0], -torch.inf)
        b = (b - old.flatten().logsumexp(0)).exp().nan_to_num(0)
        x = torch.arange(-6, 7, device="cuda") / PPM
        g = torch.exp(-0.5 * (x / BLUR) ** 2)
        g = g / g.sum()
        b = b.permute(2, 0, 1)[:, None]  # rotations as a batch
        b = torch.nn.functional.conv2d(b, g[None, None, None], padding=(0, 6))
        b = torch.nn.functional.conv2d(b, g[None, None, :, None], padding=(6, 0))[:, 0]
        b = 0.25 * b.roll(1, 0) + 0.5 * b + 0.25 * b.roll(-1, 0)
        b = b.permute(1, 2, 0)
        return torch.log((1 - UNIFORM) * b / b.sum().clamp(min=1e-12) + UNIFORM / b.numel())

    def search(self, i, window, center, lattice, zero=False, last=None):
        motion = [planar(self.P, i, j) for j in window]
        _, ref = get_tile(self.data, center, PRIOR)
        prior = None if last is None else self.predict(ref, last[0], i, last[1])
        ev, poses, beliefs = zip(*[self.fuse(window, ref, [(d * np.exp(k * STEP), a) for d, a in motion], prior) for k in lattice])
        still = self.fuse(window, ref, [(0 * d, a) for d, a in motion], prior)[0] if zero else np.nan
        return np.array(ev), poses, still, [(b if prior is not None else b / 4, ref) for b in beliefs]

    def start_frame(self):
        moving = np.flatnonzero(self.step > 0.1 * np.percentile(self.step, 90))[:61]
        return moving[30], moving

    def initial_scale(self, center):
        i, moving = self.start_frame()
        a = self.arc[moving]
        window = np.unique([moving[np.abs(a - x).argmin()] for x in np.linspace(a[0], a[-1], 17)])
        speed = (a[-1] - a[0]) / (len(moving) - 1) * HZ  # odometry units per second
        lattice = np.arange(*(int(round(np.log(v / speed) / STEP)) for v in SPEED))
        for j in window:
            self.volume(j, center, 190)
        ev, *_ = self.search(i, window, center, lattice)
        self.volumes.clear()
        return lattice[ev.argmax()], ev, lattice

    def run(self, center, mode, limit=None, memory=True):
        i, _ = self.start_frame()
        k = 0 if mode == "rtk" else self.initial_scale(center)[0]
        base, size = k - 150, 301  # lattice of the filter
        a = np.arange(size) * STEP
        move = -0.5 * ((a[:, None] - a[None]) / 0.04) ** 2
        score, out = None, []
        T = self.P[:, :3, 3]
        keys, s = [i], np.exp(k * STEP)
        while keys[0] > 0:  # photos before the start
            far = np.flatnonzero(np.linalg.norm(T[: keys[0]] - T[keys[0]], axis=1) * s >= KEY)
            if len(far) == 0:
                break
            keys.insert(0, far[-1])
        while limit is None or len(out) < limit:
            s = np.exp(k * STEP)
            done = False
            while (self.arc[keys[-1]] - self.arc[i]) * s < WINDOW + KEY:
                far = np.flatnonzero(np.linalg.norm(T[keys[-1] :] - T[keys[-1]], axis=1) * s >= KEY)
                if len(far) == 0:
                    done = True
                    break
                keys.append(keys[-1] + far[0])
            K = np.array(keys)
            near = (np.abs(self.arc[K] - self.arc[i]) * s <= WINDOW) & (np.linalg.norm(T[K] - T[i], axis=1) * s <= WINDOW)
            window = K[near]
            r = STARTS if mode in ("plain", "gated") else 0
            lattice = np.arange(k - r, k + r + 1)
            for j in window:
                d = planar(self.P, i, j)[0]
                reach = PRIOR + 2 + np.linalg.norm(d) * np.exp(lattice[-1] * STEP)
                ok = j in self.volumes and np.abs(self.volumes[j][2] - center).max() + reach < self.volumes[j][3]
                if not ok:
                    c = center if not out else advance([*center, out[-1]["yaw_next"]], d * s)
                    if np.abs(c - center).max() + reach >= TILE:
                        c = center
                    self.volume(j, c, TILE)
            for cache_ in (self.volumes, self.bev):
                for j in [j for j in cache_ if j < window[0]]:
                    del cache_[j]
            last = (out[-1]["frame"], out[-1]["scale"]) if out and memory else None
            ev, poses, still, beliefs = self.search(i, window, center, lattice, zero=r > 0, last=last)
            trigger = r > 0 and (ev.max() <= still or ev.argmax() in (0, len(ev) - 1))
            hold = trigger and mode == "gated"
            g = np.zeros(size) if hold else np.full(size, -1e4)
            if not hold:
                g[lattice - base] = np.maximum(ev - ev.max(), -1e4)
            before = None if score is None else (score[:, None] + move).max(0)
            if before is None:  # the first window: keep to the initial scale if it holds
                before = -0.5 * ((a - (k - base) * STEP) / 0.2) ** 2
            score = before + g / 4
            score -= score.max()
            k = int(np.clip(score.argmax() + base, lattice[0], lattice[-1]))
            pose, self.belief = poses[k - lattice[0]], beliefs[k - lattice[0]]
            del beliefs
            out.append(dict(frame=i, x=pose[0], y=pose[1], yaw=pose[2], scale=np.exp(k * STEP), photos=len(window), move=ev.max() - still, trigger=trigger, yaw_next=pose[2]))
            at = keys.index(i) + EVERY
            if at >= len(keys):
                if done:
                    break
                raise RuntimeError("no next photo")
            n = keys[at]
            delta, turn = planar(self.P, i, n)
            center = advance(pose, delta * np.exp(k * STEP))
            out[-1]["yaw_next"] = pose[2] + turn
            box = self.data.tile_manager.bbox
            if (center - 400 < box.min_).any() or (center + 400 > box.max_).any():
                print("left the map", flush=True)
                break
            i = n
        return {q: np.array([o[q] for o in out]) for q in out[0]}


def run(a):
    data, _, xy, yaw, _, frames = load({**ALL, **LONG}[a.drive])
    assert np.array_equal(frames, np.arange(len(frames)))
    if not a.tilt:
        data.data["test"]["roll_pitch_yaw"][:, :2] = 0
    poses = true_poses(xy, yaw) if a.mode == "rtk" else np.load(OUT / f"{a.source}_{a.drive}.npz")["poses"]
    nav, t = Navigator(data, poses), time.time()
    i, _ = nav.start_frame()
    center = xy[i] + np.random.RandomState(a.seed).uniform(-1, 1, 2) * PRIOR  # the only use of GT
    out = nav.run(center, a.mode, a.limit, not a.memoryless)
    out.pop("yaw_next")
    if a.limit is None:
        np.savez(file(a, a.drive, a.mode), poses=poses, gt=np.c_[xy, yaw], **out)
    m = evaluate(out, poses, np.c_[xy, yaw])
    print(f"{a.drive} {a.mode} seed {a.seed}{' KITTI tilt' if a.tilt else ''}: {len(out['frame'])} windows, {time.time() - t:.0f} s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB | {show(m)}", flush=True)


def evaluate(z, poses, gt, dead=False):
    """Position error every meter of the true path. No alignment, no resets."""
    ref, pred = z["frame"], np.full((len(gt), 2), np.nan)
    ends = np.r_[ref[1:], len(gt)]
    if dead:
        ref, ends = ref[:1], [len(gt)]
    for n, (i, e) in enumerate(zip(ref, ends)):
        for f in range(i, e):
            pred[f] = advance([z["x"][n], z["y"][n], z["yaw"][n]], planar(poses, i, f)[0] * z["scale"][n])
    path = np.r_[0, np.cumsum(np.linalg.norm(np.diff(gt[:, :2], axis=0), axis=1))]
    at = np.unique(np.searchsorted(path, np.arange(path[ref[0]], path[-1], 1.0)))
    e, d = np.linalg.norm(pred - gt[:, :2], axis=1)[at], path[at] - path[ref[0]]
    lost = np.nan  # start of the first 50 m spent beyond 10 m
    for n in np.flatnonzero(e > 10):
        if (e[(d >= d[n]) & (d <= d[n] + 50)] > 10).all():
            lost = d[n]
            break
    return dict(e=e, d=d, lost=lost)


def show(m):
    e = m["e"]
    lost = "never lost" if np.isnan(m["lost"]) else f"lost at {m['lost']:.0f} of {m['d'][-1]:.0f} m"
    return f"{'/'.join(f'{100 * np.mean(e < t):.1f}' for t in (3, 5, 10))}% within 3/5/10 m, median {np.median(e):.1f}, RMSE {np.sqrt(np.mean(e**2)):.1f}, 90th {np.percentile(e, 90):.1f}, max {e.max():.1f} m, {lost}"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command")
    p.add_argument("drive", nargs="?")
    p.add_argument("mode", nargs="?", default="plain")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int)
    p.add_argument("--tilt", action="store_true")
    p.add_argument("--memoryless", action="store_true")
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

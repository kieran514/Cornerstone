"""Amended on 2026-12-23, before any localization result on 0018 and 0033: the cap of
108 m now applies to each window instead of the worst window of the drive, because a 5x
drift pushed the true scale out of the range. Otherwise equal to scale_frozen.py, whose
results follow from the same run ("v1"). Text of the original:

FROZEN test of the order-corrected scale on drives never used to develop it.

Fixed on 2026-12-22 before any localization result on TEST. Same as analyze_scale_tests.py
"tracked, forward minus worst" (evidence / 4, 4% drift, +-30 m windows, seeds), except:
  - the range of scales is the same for a whole drive and does not use the true scale:
    those for which the median frame-to-frame step of the odometry is 1-30 m/s, and no
    window reaches further than the map tile (108 m; the windows really reach 30 m);
  - the starting scale is unknown (flat prior).
Still from KITTI: spacing of the photos, windows, tilt, position prior of +-20 m.

python tools/scale_window.py run DRIVE [LIMIT] | summary DRIVE...
"""
import sys
import time

from fuse_vo import *

TEST = {
    "0039": "2011_09_26_drive_0039", "0071": "2011_09_29_drive_0071",
    "0005": "2011_09_26_drive_0005", "0057": "2011_09_26_drive_0057",
    "0037": "2011_09_28_drive_0037",
}
ALL = {**DRIVES, **TEST}
SPEED, HZ = (1, 30), 10
TILE = 190  # m, half: 108 m of motion, 30 m between photos, 2 x 20 m of prior, 10 m of offset, 2 m to spare


def run(number, limit=None):
    data, _, XY, YAW, drives, index = load_data()
    keys = keyframes(XY, drives, index)[ALL[number]]
    xy, yaw, frame = XY[keys], YAW[keys], index[keys]
    poses = np.load(OUT / f"vo_{number}.npz")["poses"]
    path = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    unit = np.median(np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1))
    lo, hi = (int(np.round(np.log(v / HZ / unit) / STEP)) for v in SPEED)
    labels = np.arange(len(keys))[::4]
    near = lambda i: np.flatnonzero((np.abs(path - path[i]) <= WINDOW) & (np.linalg.norm(xy - xy[i], axis=1) <= WINDOW))
    motions = [[planar(poses, frame[i], frame[j]) for j in near(i)] for i in labels]
    half, reach = TILE, np.array([max(np.linalg.norm(d) for d, _ in m) for m in motions])
    caps = np.minimum(hi, np.floor(np.log((half - WINDOW - 2 * PRIOR - 12) / reach) / STEP).astype(int))
    caps -= (caps - lo) % 2
    lattice, v1 = np.arange(lo, caps.max() + 1), caps.min() - lo + 1
    pad = lambda x, n: [*x, *[np.nan] * (n - len(x))]
    reach = (reach * np.exp(caps * STEP)).max()
    cached = torch.load(OUT / "images_variety.pt")
    model, rng = Matcher(), np.random.RandomState(0)
    offsets = rng.uniform(-10, 10, (len(xy), 2))
    centers = xy + rng.uniform(-1, 1, (len(xy), 2)) * PRIOR
    order = np.random.RandomState(1)
    names = ("evidence", "poses", "reversed", "shuffled", "true", "rtk", "gt", "path")
    volumes, out, start = {}, {k: [] for k in names}, time.time()
    print(f"{number}: {len(labels)} labels, {len(lattice)} scales, reach {reach:.0f} m, tiles +-{half} m", flush=True)

    def fuse(window, ref, motion):
        belief = torch.zeros((ref.h, ref.w, ROTATIONS), device="cuda")
        for j, (delta, turn) in zip(window, motion):
            lp, canvas = volumes[j]
            value, valid = propagate_belief(
                tensor(delta), tensor(turn), ref, canvas, lp.float(), num_rotations=ROTATIONS
            )
            assert valid.all(), "a hypothesis is outside of the tile"
            belief += value[0, 0]
        u, v, r = argmax_xyr(belief[None])[0].tolist()
        return belief.flatten().double().logsumexp(0).item(), [*np.ravel(ref.to_xy(np.array([u, v]))), r]

    for i, vo, cap in list(zip(labels, motions, caps))[:limit]:
        window = near(i)
        for j in window:
            if j not in volumes:
                raster, canvas = get_tile(data, xy[j] + offsets[j], half)
                with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                    lp = model(*encode_images(model, cached, [keys[j]]), raster[None].cuda())[0]
                volumes[j] = lp.half(), canvas
        for j in [j for j in volumes if j < window[0]]:
            del volumes[j]
        _, ref = get_tile(data, centers[i], PRIOR)
        D, A = np.array([d for d, _ in vo]), [a for _, a in vo]
        perm, s = order.permutation(len(window)), np.exp(np.arange(lo, cap + 1) * STEP)
        ev, ps = zip(*[fuse(window, ref, zip(D * x, A)) for x in s])
        out["evidence"].append(pad(ev, len(lattice)))
        out["poses"].append([*ps, *[[np.nan] * 3] * (len(lattice) - len(ps))])
        out["reversed"].append(pad([fuse(window, ref, zip(-D * x, A))[0] for x in s[::2]], (len(lattice) + 1) // 2))
        out["shuffled"].append(pad([fuse(window, ref, zip(D[perm] * x, A))[0] for x in s[::2]], (len(lattice) + 1) // 2))
        R = rotmat2d(deg2rad(tensor(yaw[i]))).cpu().numpy()
        out["rtk"].append(fuse(window, ref, [(R @ (xy[j] - xy[i]), yaw[j] - yaw[i]) for j in window])[1])
        far = [k for k, j in enumerate(window) if abs(path[j] - path[i]) > 10]  # only to score
        true = np.median([np.linalg.norm(D[k]) / np.linalg.norm(xy[window[k]] - xy[i]) for k in far])
        for k, x in (("true", true), ("gt", [*xy[i], yaw[i]]), ("path", path[i])):
            out[k].append(x)
    out = {k: np.array(v) for k, v in out.items()}
    assert all(np.isfinite(v).all() for k, v in out.items() if k in ("true", "rtk", "gt", "path"))
    assert np.isfinite(out["evidence"][:, :v1]).all() and np.isfinite(out["reversed"][:, : v1 // 2 + 1]).all()
    if limit is None:
        np.savez(OUT / f"window_{number}.npz", lattice=lattice, v1=v1, **out)
    print(f"   {len(out['path'])} labels in {time.time() - start:.0f} s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)


def track(E, lattice, start=None):
    g = np.maximum(E - E.max(1, keepdims=True), -1e4) / 4
    a = lattice * STEP
    move = -0.5 * ((a[:, None] - a[None]) / 0.04) ** 2
    s, back = g[0].copy(), []
    if start is not None:
        s -= 0.5 * ((a - start) / 0.05) ** 2
    for i in range(1, len(g)):
        q = s[:, None] + move
        back.append(q.argmax(0))
        s = q.max(0) + g[i]
    k = [s.argmax()]
    for b in back[::-1]:
        k.append(b[k[-1]])
    return np.array(k[::-1])


def results(number, original=False):
    """Position error (m) and scale error (%) per label, for each method."""
    z = dict(np.load(OUT / f"window_{number}.npz"))
    if original:
        v1 = int(z["v1"])
        z = {**z, "lattice": z["lattice"][:v1], "evidence": z["evidence"][:, :v1], "poses": z["poses"][:, :v1]}
        z.update({k: z[k][:, : v1 // 2 + 1] for k in ("reversed", "shuffled")})
    F, L, n = z["evidence"], z["lattice"], np.arange(len(z["path"]))
    full = lambda x: np.stack([np.interp(np.arange(len(L)), np.arange(0, len(L), 2), r) for r in x])
    C = F - np.maximum(full(z["reversed"]), full(z["shuffled"]))
    seen = np.isfinite(F)
    F, C = np.where(seen, F, -1e9), np.where(seen, C, -1e9)
    logs = L[None] * STEP + np.log(z["true"])[:, None]  # log of the metric scale, 0 = right
    last = seen.sum(1) - 1
    inside = (logs > np.log(0.4)) & (logs < np.log(2.5))
    old, start = np.where(inside, C, -1e9), np.log(1 / z["true"][0])
    chosen = {
        "correct scale": np.where(seen, np.abs(logs), np.inf).argmin(1),
        "fixed at the known start": np.minimum(np.abs(L * STEP - start).argmin(), last),
        "tracked, no control": track(F, L),
        "FROZEN: tracked, order-corrected": track(C, L),
        "same with the two old shortcuts": track(old, L, start),
    }
    err = lambda p: np.linalg.norm(p[:, :2] - z["gt"][:, :2], axis=1)
    out = {"KITTI's own motion": (err(z["rtk"]), np.zeros(len(n)))}
    for k, c in chosen.items():
        assert seen[n, c].all(), k
        out[k] = err(z["poses"][n, c]), 100 * np.expm1(np.abs(logs[n, c]))
    return out, z["path"], (np.exp(logs.min(1)).min(), np.exp(logs[n, last]).min())


def summary(numbers, original=False):
    R = {d: results(d, original) for d in numbers}
    line = lambda e, s: f"{'/'.join(f'{100 * np.mean(e < t):.1f}' for t in (1, 3, 5)):16s} scale off: median {np.median(s):.0f}%, 90th {np.percentile(s, 90):.0f}%"
    for d in numbers:
        print(f"{d}: {len(R[d][1])} labels, lowest scale searched {R[d][2][0]:.2f}x of the truth, highest at least {R[d][2][1]:.2f}x")
        for k, v in R[d][0].items():
            print(f"  {k:34s} {line(*v)}")
    pool = {k: [np.concatenate([R[d][0][k][m] for d in numbers]) for m in (0, 1)] for k in R[numbers[0]][0]}
    print(f"ALL {len(numbers)} drives: {len(pool[k][0])} labels")
    for k, v in pool.items():
        print(f"  {k:34s} {line(*v)}")
    blocks = np.unique(np.concatenate([[f"{d}-{int(p // 100)}" for p in R[d][1]] for d in numbers]), return_inverse=True)[1]
    rng, n = np.random.RandomState(0), blocks.max() + 1
    W = np.stack([np.bincount(rng.randint(0, n, n), minlength=n) for _ in range(5000)])
    print(f"frozen minus the others, 95% range from {n} blocks of 100 m")
    f = "FROZEN: tracked, order-corrected"
    for k in pool:
        if k != f:
            text = []
            for t in (1, 3, 5):
                diff = 100 * ((pool[f][0] < t).astype(float) - (pool[k][0] < t))
                a, c = (np.bincount(blocks, w, n) for w in (diff, None))
                b = (W @ a) / (W @ c)
                text.append(f"{t} m {diff.mean():+.1f} [{np.percentile(b, 2.5):+.1f}, {np.percentile(b, 97.5):+.1f}]")
            print(f"  {k:34s} " + "  ".join(text))


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summary(sys.argv[2:])
    else:
        run(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None)

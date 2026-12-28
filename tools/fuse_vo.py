"""Fuse single-image volumes with REAL monocular odometry of unknown, drifting scale.

Input: experiments/selfteach/{SOURCE}_{DRIVE}.npz with camera-to-world `poses` for all
the frames, OpenCV axes, any scale (tools/mono_vo.py, or LoopMap later).
The scales form a fixed lattice in the units of the odometry, with an arbitrary phase.
Each window tests those that put its motion within 0.4-2.5 of metric: a flat prior.
Tilt comes from the dataset; the search covers +-20 m around a noisy position, all headings.

python tools/fuse_vo.py run SOURCE DRIVE [LIMIT] | summary SOURCE
"""
import sys
import time

import numpy as np
import torch

from selfteach import (
    OUT, PPM, PRIOR, Matcher, argmax_xyr, encode_images, errors, get_tile, load_data,
    recalls,
)
from variety import keyframes
from maploc.models.sequential import propagate_belief
from maploc.models.utils import deg2rad, rotmat2d

STEP, HALF, WINDOW, ROTATIONS = np.log(1.05), 160, 30, 128
DRIVES = {"0027": "2011_10_03_drive_0027", "0020": "2011_09_30_drive_0020", "0101": "2011_09_26_drive_0101"}
tensor = lambda x: torch.tensor(x, dtype=torch.float64, device="cuda")


def planar(poses, i, j):
    """Motion from i to j in the ground plane: right, forward, clockwise turn."""
    rel = np.linalg.inv(poses[i]) @ poses[j]
    return rel[[0, 2], 3], np.rad2deg(np.arctan2(rel[0, 2], rel[2, 2]))


def run(source, number, limit=None):
    data, _, XY, YAW, drives, index = load_data()
    keys = keyframes(XY, drives, index)[DRIVES[number]]
    xy, yaw, frame = XY[keys], YAW[keys], index[keys]
    poses = np.load(OUT / f"{source}_{number}.npz")["poses"]
    path = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    cached = torch.load(OUT / "images_variety.pt")
    model, rng = Matcher(), np.random.RandomState(0)
    offsets = rng.uniform(-10, 10, (len(xy), 2))
    centers = xy + rng.uniform(-1, 1, (len(xy), 2)) * PRIOR
    volumes, out, start = {}, {k: [] for k in ("evidence", "poses", "margins", "first", "true", "rtk", "gt", "path")}, time.time()

    def fuse(window, ref, i, motion):
        belief = torch.zeros((ref.h, ref.w, ROTATIONS), device="cuda")
        for j, (delta, turn) in zip(window, motion):
            lp, canvas = volumes[j]
            value, valid = propagate_belief(
                tensor(delta), tensor(turn), ref, canvas, lp.float(), num_rotations=ROTATIONS
            )
            assert valid.all(), "a hypothesis is outside of the tile"
            belief += value[0, 0]
        u, v, r = argmax_xyr(belief[None])[0].tolist()
        lp_xy = belief.logsumexp(-1)
        vv, uu = torch.meshgrid(*(torch.arange(x, device="cuda") for x in lp_xy.shape), indexing="ij")
        far = torch.hypot(uu - u, vv - v) > 3 * PPM
        margin = (lp_xy.max() - lp_xy[far].max()).item()
        return belief.flatten().double().logsumexp(0).item(), [*np.ravel(ref.to_xy(np.array([u, v]))), r], margin

    for i in np.arange(len(keys))[::4][:limit]:
        window = np.flatnonzero((np.abs(path - path[i]) <= WINDOW) & (np.linalg.norm(xy - xy[i], axis=1) <= WINDOW))
        for j in window:
            if j not in volumes:
                raster, canvas = get_tile(data, xy[j] + offsets[j], HALF)
                with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                    lp = model(*encode_images(model, cached, [keys[j]]), raster[None].cuda())[0]
                volumes[j] = lp.half(), canvas
        for j in [j for j in volumes if j < window[0]]:
            del volumes[j]
        _, ref = get_tile(data, centers[i], PRIOR)
        vo = [planar(poses, frame[i], frame[j]) for j in window]
        # true scale of the odometry in this window: only to bound the search and to score
        far = [k for k, j in enumerate(window) if abs(path[j] - path[i]) > 10]
        true = np.median([np.linalg.norm(vo[k][0]) / np.linalg.norm(xy[window[k]] - xy[i]) for k in far])
        first = int(np.ceil(np.log(0.4 / true) / STEP))
        res = [fuse(window, ref, i, [(d * np.exp((first + n) * STEP), a) for d, a in vo]) for n in range(37)]
        R = rotmat2d(deg2rad(tensor(yaw[i]))).cpu().numpy()
        rtk = fuse(window, ref, i, [(R @ (xy[j] - xy[i]), yaw[j] - yaw[i]) for j in window])
        for k, x in zip(("evidence", "poses", "margins"), zip(*res)):
            out[k].append(x)
        for k, x in (("first", first), ("true", true), ("rtk", [*rtk[1], rtk[2]]), ("gt", [*xy[i], yaw[i]]), ("path", path[i])):
            out[k].append(x)
        if len(out["path"]) == 1:  # the sign conventions of the odometry must match KITTI
            for (d, a), j in zip(vo, window):
                assert np.linalg.norm(d / true - R @ (xy[j] - xy[i])) < 3 and abs((a - yaw[j] + yaw[i] + 180) % 360 - 180) < 5
    out = {k: np.array(v) for k, v in out.items()}
    assert all(np.isfinite(v).all() for v in out.values())
    if limit is None:
        np.savez(OUT / f"fuse_{source}_{number}.npz", **out)
    print(f"{source} {number}: {len(out['path'])} labels, {time.time() - start:.0f} s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
    return out


def analyse(z):
    """Pick a scale for each label. Returns lattice positions within its 37 hypotheses."""
    E, first, n = z["evidence"], z["first"], len(z["path"])
    lo, size = first.min(), first.max() - first.min() + 37
    grid = np.full((n, size), -np.inf)  # evidence on the common lattice
    for i in range(n):
        grid[i, first[i] - lo : first[i] - lo + 37] = E[i]
    grid -= grid.max(1, keepdims=True)
    # Neighbouring windows overlap: +-30 m every ~14 m counts each photo ~4 times.
    grid = np.maximum(grid, -1e4) / 4
    d = (np.arange(size)[:, None] - np.arange(size)[None]) * STEP
    move = -0.5 * (d / 0.04) ** 2  # scale drifts by 4% (1 sigma) between labels
    score, back = grid[0].copy(), []
    for i in range(1, n):
        s = score[:, None] + move
        back.append(s.argmax(0))
        score = s.max(0) + grid[i]
    k = [score.argmax()]
    for b in back[::-1]:
        k.append(b[k[-1]])
    tracked = np.clip(np.array(k[::-1]) - (first - lo), 0, 36)
    scales = np.exp((first[:, None] + np.arange(37)) * STEP) * z["true"][:, None]  # 1 = metric
    initial = np.log(1 / z["true"][0])  # correct at the start, never updated
    fixed = np.clip(np.round(initial / STEP).astype(int) - first, 0, 36)
    best = np.abs(np.log(scales)).argmin(1)
    return dict(oracle=best, fixed=fixed, single=E.argmax(1), tracked=tracked), scales


def summary(source):
    for number in DRIVES:
        file = OUT / f"fuse_{source}_{number}.npz"
        if not file.exists():
            continue
        z = dict(np.load(file))
        n, gt = np.arange(len(z["path"])), z["gt"]
        chosen, scales = analyse(z)
        print(f"\n{number}: {len(n)} labels. Within 1/3/5 m or deg; then the surest 75%")
        rows = [("KITTI's own motion (RTK)", z["rtk"][:, :3], z["rtk"][:, 3], None)]
        names = dict(oracle="odometry, correct scale per window", fixed="odometry, scale fixed at the start", single="odometry, scale search, one window", tracked="odometry, scale search, tracked")
        for k, name in names.items():
            c = chosen[k]
            rows.append((name, z["poses"][n, c], z["margins"][n, c], 100 * np.expm1(np.abs(np.log(scales[n, c])))))
        for name, pose, margin, err in rows:
            e = errors(pose[:, :2], pose[:, 2], gt[:, :2], gt[:, 2])
            top = np.argsort(-margin)[: int(0.75 * len(n))]
            tail = "" if err is None else f" | scale off: median {np.median(err):.0f}%, 90th {np.percentile(err, 90):.0f}%"
            print(f"  {name:36s} {recalls(*e)} | {recalls(e[0][top], e[1][top])}{tail}")


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summary(sys.argv[2])
    else:
        run(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else None)

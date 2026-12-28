"""Sim(2) fusion: recover the unknown scale of the relative motion from the map.

For each frame, single-image volumes within +-30 m of path are fused for a grid of
scales of the motion, with 1 = metric. The evidence of a scale sums over all poses.
Fusing motion with a scale error n without search is the row at scale n (rigid SE(2)).
Searching a correction c covers the scales n * c.

Tiles are large enough that no hypothesis falls outside: excluding some would leak the
true position, as tiles are placed around it. This is asserted.

python tools/scale_search.py run [LIMIT] | summary
"""
import sys

import numpy as np
import torch

from selfteach import (
    OUT, PPM, PRIOR, Matcher, argmax_xyr, errors, get_tile, load_data, recalls,
)

from maploc.models.sequential import propagate_belief
from maploc.models.utils import deg2rad, rotmat2d

SCALES = np.exp(np.linspace(np.log(0.4), np.log(2.5), 37))  # steps of 5%, includes 1
HALF, WINDOW, ROTATIONS = 160, 30, 128
FILE = OUT / "scale_search.npz"
tensor = lambda x: torch.tensor(x, dtype=torch.float64, device="cuda")


def setup():
    data, splits, xy, yaw, *_ = load_data()
    idx = splits["train"]
    xy, yaw = xy[idx], yaw[idx]
    path = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    return data, xy, yaw, path, np.arange(len(idx))[::4]


def run(limit=None):
    data, xy, yaw, path, frames = setup()
    frames = frames[:limit]
    bevs, valids = torch.load(OUT / "cache_train.pt")
    model, rng = Matcher(), np.random.RandomState(0)
    offsets = rng.uniform(-10, 10, (len(xy), 2))
    centers = xy + rng.uniform(-1, 1, (len(xy), 2)) * PRIOR
    volumes, evidence, poses, margins = {}, [], [], []
    for i in frames:
        window = np.flatnonzero(
            (np.abs(path - path[i]) <= WINDOW) & (np.linalg.norm(xy - xy[i], axis=1) <= WINDOW)
        )
        for j in window:
            if j not in volumes:
                raster, canvas = get_tile(data, xy[j] + offsets[j], HALF)
                with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                    lp = model(bevs[j][None].float().cuda(), valids[j][None].cuda(), raster[None].cuda())[0]
                volumes[j] = lp.half().cpu(), canvas
        for j in [j for j in volumes if j < window[0]]:
            del volumes[j]
        _, ref = get_tile(data, centers[i], PRIOR)
        belief = torch.zeros((len(SCALES), ref.h, ref.w, ROTATIONS), device="cuda")
        R = rotmat2d(deg2rad(tensor(yaw[i])))
        for j in window:
            lp, canvas = volumes[j]
            lp = lp.cuda().float()
            for k, scale in enumerate(SCALES):
                delta = R @ tensor(scale * (xy[j] - xy[i]))
                value, valid = propagate_belief(
                    delta, tensor(yaw[j] - yaw[i]), ref, canvas, lp, num_rotations=ROTATIONS
                )
                assert valid.all(), "a hypothesis is outside of the tile"
                belief[k] += value[0, 0]
        evidence.append(belief.flatten(1).double().logsumexp(-1).cpu().numpy())
        pose, margin = [], []
        for b in belief:
            u, v, r = argmax_xyr(b[None])[0].tolist()
            pose.append([*np.ravel(ref.to_xy(np.array([u, v]))), r])
            lp_xy = b.logsumexp(-1)
            vv, uu = torch.meshgrid(*(torch.arange(x, device="cuda") for x in lp_xy.shape), indexing="ij")
            far = torch.hypot(uu - u, vv - v) > 3 * PPM
            margin.append((lp_xy.max() - lp_xy[far].max()).item())
        poses.append(pose)
        margins.append(margin)
    out = dict(evidence=np.array(evidence), poses=np.array(poses), margins=np.array(margins), frames=frames)
    assert all(np.isfinite(v).all() for v in out.values())
    old = np.load(OUT / "labels256.npz")["fused"][frames]
    new = out["poses"][:, np.argmin(np.abs(SCALES - 1))]
    print("correct scale, within 1 m of the labels made earlier:", f"{np.mean(np.linalg.norm(new - old, axis=1)[:] < 4):.0%} (incl. heading)", f"{np.mean(np.linalg.norm(new[:, :2] - old[:, :2], axis=1) < 1):.0%}")
    if limit is None:
        np.savez(FILE, **out)
        print("SCALEDONE")
    else:
        print(f"best scale of {limit} frames:", SCALES[out["evidence"].argmax(1)].round(2))


def summary():
    _, xy, yaw, path, frames = setup()
    z = np.load(FILE)
    E, P, M = z["evidence"], z["poses"], z["margins"]
    n, L = np.arange(len(frames)), np.log(SCALES)
    one = np.argmin(np.abs(L))
    rng = np.random.RandomState(0)  # the same scale errors as in tools/odometry_noise.py
    rng.uniform(size=(len(xy), 2)), rng.uniform(size=(len(xy), 2))
    draws = rng.normal(size=(len(xy), 2))[frames, 0]
    closest = lambda x: np.abs(L[None] - np.log(x)[:, None]).argmin(1)
    # Motion drifts slowly in scale: share the evidence of windows up to 100 m away.
    near = np.abs(path[frames][:, None] - path[frames][None]) <= 100
    S = np.array([E[m].sum(0) for m in near])
    print(f"{len(frames)} labels; position and heading within 1/3/5; then the most confident 75%")

    def show(name, k):
        pose, margin = P[n, k], M[n, k]
        e = errors(pose[:, :2], pose[:, 2], xy[frames], yaw[frames])
        top = np.argsort(-margin)[: int(0.75 * len(n))]
        err = 100 * (np.exp(np.abs(L[k])) - 1)
        print(f"{name:44s} {recalls(*e)} | {recalls(e[0][top], e[1][top])} | scale off by: median {np.median(err):.0f}%, 90th pct {np.percentile(err, 90):.0f}%")

    show("correct scale (metric motion)", np.full(len(n), one))
    for noise in (0.2, 0.4):
        wrong = np.clip(1 + noise * draws, SCALES[0], SCALES[-1])
        show(f"{noise:.0%} scale error, no search", closest(wrong))
        window = np.abs(L[None] - np.log(wrong)[:, None]) <= np.log(2) + 1e-6
        show(f"{noise:.0%}, search within 2x, single window", np.where(window, E, -np.inf).argmax(1))
    show("unknown scale, search 0.4-2.5, single window", E.argmax(1))
    show("unknown scale, search 0.4-2.5, shared 200 m", S.argmax(1))
    edge = lambda x: np.isin(x.argmax(1), [0, len(L) - 1]).mean()
    print(f"best scale at the edge of the search: single {edge(E):.0%}, shared {edge(S):.0%}")


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summary()
    else:
        run(int(sys.argv[2]) if len(sys.argv) > 2 else None)

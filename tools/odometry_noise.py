"""Quality of the fused labels when the relative motion has errors like visual odometry.

Within each window, relative to the frame being labelled: a constant scale error
s ~ N(1, scale) and a heading drift linear in the path, rate ~ N(0, drift) deg/m.
Noise is synthetic: this is not a real odometry system.
"""
import sys

import numpy as np
import torch

from selfteach import (
    OUT, PPM, PRIOR, Matcher, RigidAligner, argmax_xyr, errors, get_tile, load_data,
    log_softmax_spatial, recalls,
)

LEVELS = [  # scale error (std), heading drift (std, deg/m)
    (0, 0), (0.02, 0), (0.05, 0), (0.10, 0), (0.20, 0), (0.40, 0),
    (0, 0.02), (0, 0.05), (0, 0.10), (0, 0.20), (0.05, 0.05), (0.10, 0.10),
]
limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
data, splits, xy, yaw, *_ = load_data()
idx = splits["train"]
bevs, valids = torch.load(OUT / "cache_train.pt")
model, rng = Matcher(), np.random.RandomState(0)
xy, yaw = xy[idx], yaw[idx]
path = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
offsets = rng.uniform(-10, 10, (len(idx), 2))
centers = xy + rng.uniform(-1, 1, (len(idx), 2)) * PRIOR
tensor = lambda x: torch.tensor(x, dtype=torch.float64, device="cuda")
frames = np.arange(len(idx))[::4][:limit]
z = rng.normal(size=(len(idx), 2))  # same draws at every level
volumes, labels, margins = {}, [[] for _ in LEVELS], [[] for _ in LEVELS]
for i in frames:
    window = np.flatnonzero((np.abs(path - path[i]) <= 30) & (np.linalg.norm(xy - xy[i], axis=1) <= 30))
    for j in window:
        if j not in volumes:
            raster, canvas = get_tile(data, xy[j] + offsets[j], 112)
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                lp = model(bevs[j][None].float().cuda(), valids[j][None].cuda(), raster[None].cuda())[0]
            volumes[j] = lp.half(), canvas
    for j in [j for j in volumes if j < window[0]]:
        del volumes[j]
    _, ref = get_tile(data, centers[i], PRIOR)
    for k, (scale, drift) in enumerate(LEVELS):
        aligner = RigidAligner(ref, tensor(xy[i]), tensor(yaw[i]), 256)
        for j in window:
            turn = drift * z[i, 1] * (path[j] - path[i])
            a, d = np.deg2rad(turn), (1 + scale * z[i, 0]) * (xy[j] - xy[i])
            d = np.array([d[0] * np.cos(a) + d[1] * np.sin(a), -d[0] * np.sin(a) + d[1] * np.cos(a)])
            lp, canvas = volumes[j]
            aligner.update(lp.float(), canvas, tensor(xy[i] + d), tensor(yaw[j] + turn))
        belief = log_softmax_spatial(aligner.belief[None])[0]
        u, v, r = argmax_xyr(belief[None])[0].tolist()
        labels[k].append([*np.ravel(ref.to_xy(np.array([u, v]))), r])
        lp_xy = belief.float().logsumexp(-1)
        vv, uu = torch.meshgrid(*(torch.arange(x, device="cuda") for x in lp_xy.shape), indexing="ij")
        far = torch.hypot(uu - u, vv - v) > 3 * PPM
        margins[k].append((lp_xy.max() - lp_xy[far].max()).item())
labels, margins = np.array(labels), np.array(margins)
if limit is None:
    np.savez(OUT / "odometry_noise.npz", labels=labels, margins=margins, frames=frames, levels=LEVELS)
print(f"{len(frames)} labels. Recall within 1/3/5 m or deg; then the most confident 75%")
for k, (scale, drift) in enumerate(LEVELS):
    e = errors(labels[k][:, :2], labels[k][:, 2], xy[frames], yaw[frames])
    top = np.argsort(-margins[k])[: int(0.75 * len(frames))]
    print(f"scale {scale:4.0%} drift {drift:.2f} deg/m: {recalls(*e)}  | {recalls(e[0][top], e[1][top])}")
same = np.load(OUT / "labels256.npz")["fused"][frames]
print("identical to the original labels without noise:", f"{np.mean(np.abs(labels[0] - same).max(1) < 1e-3):.1%}")
print("NOISEDONE")

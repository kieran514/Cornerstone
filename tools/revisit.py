"""Does learning a street on one pass help on a later pass? KITTI drive 0027.

Tested on the photos of the later passes, which are never used for training or for the
fused labels. Each model trains on the same number of photos of this drive:
  street_*   includes the first pass over the test streets
  control_*  only streets farther than 60 m from them: camera and city, not the place
Labels: fused (self-teaching), rel (AutoCompass relative poses), gt (true positions).

python tools/revisit.py check | run | summary
"""
import os
import sys
import time

import numpy as np
import torch

from selfteach import (
    OUT, PRIOR, Matcher, encode_images, get_tile, load_data, prior_mask, recalls,
    unfreeze, window_loss,
)
from variety import METRICS, evaluate
from maploc.models.voting import nll_loss_relative_pose

STEPS, SEEDS = int(os.environ.get("STEPS", 400)), (0, 1)
ARMS = ("street_fused", "control_fused", "street_rel", "street_gt")


def split(xy, yaw):
    """Indices among the keyframes: later passes, first pass, elsewhere."""
    path = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    D = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
    dy = np.abs((yaw[:, None] - yaw[None] + 180) % 360 - 180)
    ahead = path[:, None] - path[None]
    test = ((ahead > 150) & (D < 6) & (dy < 45)).any(1)
    # The fused labels use +-30 m of path: keep them free of photos of the later passes.
    clean = (np.abs(ahead)[:, test].min(1) > 35) & ~test
    first = clean & ((D < 10) & (dy < 45))[:, test].any(1)
    other = clean & (D[:, test].min(1) > 60)
    return np.flatnonzero(test), np.flatnonzero(first), np.flatnonzero(other), path


def selection(arm, first, other, seed):
    """Same number of photos for all, the most that the control allows."""
    if arm.startswith("control"):
        return other
    rng = np.random.RandomState(100 + seed)
    return np.sort(np.r_[first, rng.choice(other, len(other) - len(first), replace=False)])


def train(data, cached, idx, label, xy, kind, seed):
    torch.manual_seed(seed)
    rng, model = np.random.RandomState(seed), Matcher()
    net = model.net
    for p in net.parameters():
        p.requires_grad_(False)
    params = []
    for part in (net.bev_net, net.map_encoder, *unfreeze(net)):
        params += list(part.requires_grad_(True).parameters())
    optimizer, logs = torch.optim.Adam(params, lr=2e-5), []
    sigma = dict(fused=2, gt=None, rel=None)[kind]
    for _ in range(STEPS):
        if kind == "rel":
            batch = []
            for i in rng.choice(idx, 2):
                d = np.linalg.norm(xy[idx] - xy[i], axis=1)
                batch += [i, rng.choice(idx[(d <= 100) & (d > 0)])]
        else:
            batch = rng.choice(idx, 4)
        optimizer.zero_grad()
        for sub in (batch[:2], batch[2:]):
            maps, masks, uvs = [], [], []
            for i in sub:
                center = xy[i] + rng.uniform(-1, 1, 2) * PRIOR
                raster, canvas = get_tile(data, center, 64)
                maps.append(raster)
                masks.append(prior_mask(canvas, center))
                uvs.append(np.ravel(canvas.to_uv(label[i, :2])))
            uvs = torch.tensor(np.array(uvs)).float().cuda()
            yaws = torch.tensor(label[sub, 2]).float().cuda()
            with torch.autocast("cuda", torch.bfloat16):
                lp = model(
                    *encode_images(model, cached, sub),
                    torch.stack(maps).cuda(), torch.stack(masks).cuda(),
                )
            if kind == "rel":
                duv = (uvs[1] - uvs[0]).tolist()
                t, r = nll_loss_relative_pose(lp[0], lp[1], duv, (yaws[1] - yaws[0]).item())
                loss = (t + 0.1 * r) * (t < 1e3) / 2
            else:
                loss = window_loss(lp, uvs, yaws, sigma).mean() / 2
            loss.backward()
            logs.append(2 * loss.item())
        assert all(torch.isfinite(p.grad).all() for p in params if p.grad is not None)
        optimizer.step()
    q = max(len(logs) // 5, 1)
    return model, f"loss {np.mean(logs[:q]):.2f} -> {np.mean(logs[-q:]):.2f}"


data, splits, XY, YAW, *_ = load_data()
keys = splits["train"]  # keyframes of drive 0027; all indices below refer to them
xy, yaw = XY[keys], YAW[keys]
test, first, other, path = split(xy, yaw)
data.shifts["test"] = data.shifts["test"][keys]


def check():
    print(f"later passes {len(test)}, first pass {len(first)}, elsewhere {len(other)}")
    near = lambda a: np.linalg.norm(xy[a][:, None] - xy[test][None], axis=-1).min(1)
    gap = np.abs(path[first][:, None] - path[test][None]).min(1)
    cover = np.linalg.norm(xy[test][:, None] - xy[first][None], axis=-1).min(1)
    print(f"elsewhere: min {near(other).min():.0f} m from the test streets; first pass: at least {gap.min():.0f} m of path from a test photo")
    print(f"test photos with a training photo of the first pass within 6 m: {np.mean(cover < 6):.0%}")
    for arm in ARMS:
        s = selection(arm, first, other, 0)
        assert not set(s) & set(test) and len(s) == len(set(s)) == len(other)
        print(f"  {arm}: {len(s)} photos, {np.isin(s, first).sum()} of the test streets")


def run():
    cached = torch.load(OUT / "images_train.pt")
    label = {k: np.load(OUT / "labels256.npz")["fused"] for k in ("fused",)}
    label["gt"] = label["rel"] = np.c_[xy, yaw]
    for seed in ("original", *SEEDS):
        for arm in ("original",) if seed == "original" else ARMS:
            file = OUT / f"revisit_{arm}_{seed}.npz"
            if file.exists():
                continue
            start, log = time.time(), ""
            if arm == "original":
                model = Matcher()
            else:
                kind = arm.split("_")[1]
                s = selection(arm, first, other, seed)
                model, log = train(data, cached, s, label[kind], xy, kind, seed)
            e, pred = evaluate(model, data, cached, test, xy, yaw)
            if STEPS == 400:
                np.savez(file, errors=e, pred=pred)
            print(f"{arm} seed {seed}: {log} {recalls(e[:, 0], e[:, 3])} longitudinal {recalls(e[:, 2], e[:, 3]).split()[1]}, {time.time() - start:.0f} s", flush=True)
            del model
            torch.cuda.empty_cache()
    print("REVISITDONE", flush=True)


def summary():
    T = np.array([1, 3, 5])
    ok = {"original": np.load(OUT / "revisit_original_original.npz")["errors"][:, :, None] < T}
    for a in ARMS:
        ok[a] = np.mean([np.load(OUT / f"revisit_{a}_{s}.npz")["errors"][:, :, None] < T for s in SEEDS], 0)
    for a, x in ok.items():
        print(f"{a:14s}", "  ".join(f"{w} " + "/".join(f"{100 * v:.1f}" for v in y) for w, y in zip(METRICS, x.mean(0))))
    _, inv = np.unique((path[test] // 40).astype(int), return_inverse=True)
    n, size, rng = inv.max() + 1, np.bincount(inv), np.random.RandomState(0)
    c = np.stack([np.bincount(rng.randint(0, n, n), minlength=n) for _ in range(4000)])
    print(f"differences, 95% intervals over {n} blocks of 40 m")
    for a, b in (("street_fused", "control_fused"), ("street_fused", "original"), ("control_fused", "original"), ("street_fused", "street_rel"), ("street_fused", "street_gt")):
        out = []
        for q, w in enumerate(METRICS):
            for t in range(3):
                d = (1.0 * ok[a] - ok[b])[:, q, t]
                lo, hi = np.percentile(100 * (c @ np.bincount(inv, d)) / (c @ size), [2.5, 97.5])
                out.append(f"{w}@{T[t]} {100 * d.mean():+.1f} [{lo:+.1f},{hi:+.1f}]")
        print(f"{a} - {b}:", " | ".join(out))


dict(check=check, run=run, summary=summary)[sys.argv[1]]()

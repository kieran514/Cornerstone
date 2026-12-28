"""Does variety of places help on unseen streets? Same number of photos and same road
length, from one drive or from several. Labels: true positions, to isolate the variety.
The last image layers are trained, as in the arms _unf of tools/selfteach.py.

python tools/variety.py cache | run | summary
"""
import sys
import time

import numpy as np
import torch

from selfteach import (
    OUT, PRIOR, Matcher, argmax_xyr, encode_images, errors, get_tile, load_data,
    prior_mask, recalls, unfreeze, window_loss,
)

N, STEPS, SEEDS = 500, 400, (0, 1)
FOLDS = {  # held-out drives
    "A": ["2011_09_30_drive_0020"],
    "B": ["2011_09_26_drive_0101"],
    "C": ["2011_09_26_drive_0039", "2011_09_29_drive_0071", "2011_09_26_drive_0005",
          "2011_09_26_drive_0057", "2011_09_28_drive_0037"],
}
METRICS = ("2D", "lat", "lon", "head")
ONE = "2011_10_03_drive_0027"


def keyframes(xy, drives, index):
    out = {}
    for d in np.unique(drives):
        keep, last = [], None
        for i in sorted(np.flatnonzero(drives == d), key=lambda i: index[i]):
            if last is None or np.linalg.norm(xy[i] - xy[last]) >= 3:
                keep.append(i)
                last = i
        out[d.removesuffix("_sync")] = np.array(keep)
    return out


def select(keys, fold, seed):
    """N photos in contiguous stretches, from the start or the end of the drives."""
    cut = lambda k, n: k[:n] if seed % 2 == 0 else k[len(k) - n :]
    if fold == "one":
        return cut(keys[ONE], N)
    pool = {d: k for d, k in keys.items() if d not in FOLDS[fold]}
    counts, left = {}, N
    for j, d in enumerate(sorted(pool, key=lambda d: len(pool[d]))):  # fill evenly
        counts[d] = min(len(pool[d]), left // (len(pool) - j))
        left -= counts[d]
    assert left == 0
    return np.concatenate([cut(pool[d], n) for d, n in counts.items()])


def cache():
    data, _, xy, _, drives, index = load_data()
    idx = np.concatenate(list(keyframes(xy, drives, index).values()))
    loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(data.dataset("test"), idx.tolist()),
        batch_size=None, num_workers=6, collate_fn=lambda x: x,
    )
    out = {i: (d["image"].half().clone(), d["camera"]._data.clone()) for i, d in zip(idx, loader)}
    torch.save(out, OUT / "images_variety.pt")
    print(len(out), "photos cached")


def train(data, cached, idx, xy, yaw, seed):
    torch.manual_seed(seed)
    rng, model = np.random.RandomState(seed), Matcher()
    net = model.net
    for p in net.parameters():
        p.requires_grad_(False)
    params = []
    for part in (net.bev_net, net.map_encoder, *unfreeze(net)):
        params += list(part.requires_grad_(True).parameters())
    optimizer, logs = torch.optim.Adam(params, lr=2e-5), []
    for _ in range(STEPS):
        batch = idx[rng.randint(0, len(idx), 4)]
        optimizer.zero_grad()
        for sub in (batch[:2], batch[2:]):
            maps, masks, uvs = [], [], []
            for i in sub:
                center = xy[i] + rng.uniform(-1, 1, 2) * PRIOR
                raster, canvas = get_tile(data, center, 64)
                maps.append(raster)
                masks.append(prior_mask(canvas, center))
                uvs.append(np.ravel(canvas.to_uv(xy[i])))
            with torch.autocast("cuda", torch.bfloat16):
                lp = model(
                    *encode_images(model, cached, sub),
                    torch.stack(maps).cuda(), torch.stack(masks).cuda(),
                )
            uvs = torch.tensor(np.array(uvs)).float().cuda()
            loss = window_loss(lp, uvs, torch.tensor(yaw[sub]).float().cuda(), None).mean() / 2
            loss.backward()
            logs.append(2 * loss.item())
        assert all(torch.isfinite(p.grad).all() for p in params if p.grad is not None)
        optimizer.step()
    return model, f"loss {np.mean(logs[:160]):.2f} -> {np.mean(logs[-160:]):.2f}"


def evaluate(model, data, cached, idx, xy, yaw):
    """Identical to tools/selfteach.py: the official shifts and 256 rotations."""
    shifts, pred = data.shifts["test"], []
    for i in idx:
        a = np.deg2rad(90 - yaw[i])
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        center = xy[i] + R @ shifts[i][:2] * PRIOR
        raster, canvas = get_tile(data, center, 64)
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            lp = model(
                *encode_images(model, cached, [i]), raster[None].cuda(),
                prior_mask(canvas, center)[None].cuda(), 256,
            )
        u, v, r = argmax_xyr(lp)[0].tolist()
        pred.append([*np.ravel(canvas.to_xy(np.array([u, v]))), r])
    pred = np.array(pred)
    e_xy, e_yaw = errors(pred[:, :2], pred[:, 2], xy[idx], yaw[idx])
    d, a = pred[:, :2] - xy[idx], np.deg2rad(yaw[idx])  # clockwise from north
    lon = np.abs(d[:, 0] * np.sin(a) + d[:, 1] * np.cos(a))
    lat = np.abs(d[:, 0] * np.cos(a) - d[:, 1] * np.sin(a))
    return np.stack([e_xy, lat, lon, e_yaw], 1), pred


def run():
    data, splits, xy, yaw, drives, index = load_data()
    keys, test = keyframes(xy, drives, index), splits["test"]
    names = np.array([d.removesuffix("_sync") for d in drives])
    pool = torch.load(OUT / "images_variety.pt")
    cached = {**pool, **dict(zip(test.tolist(), torch.load(OUT / "images_test.pt")))}
    for seed in SEEDS:
        for fold in ("one", *FOLDS):
            path = OUT / f"variety_{fold}_{seed}.npz"
            if path.exists():
                continue
            start, idx = time.time(), select(keys, fold, seed)
            held = test if fold == "one" else test[np.isin(names[test], FOLDS[fold])]
            assert len(idx) == N and not set(names[idx]) & set(names[held])
            model, log = train(data, cached, idx, xy, yaw, seed)
            e, pred = evaluate(model, data, cached, held, xy, yaw)
            np.savez(path, frames=held, errors=e, pred=pred, gt=np.c_[xy, yaw][held])
            print(f"{fold} seed {seed}: {len(set(names[idx]))} drives, {log}, held-out {recalls(e[:, 0], e[:, 3])} longitudinal {recalls(e[:, 2], e[:, 3]).split()[1]}, {time.time() - start:.0f} s", flush=True)
            del model
            torch.cuda.empty_cache()
    print("VARIETYDONE", flush=True)


def summary():
    _, splits, _, _, drives, index = load_data()
    test = splits["test"]
    names = np.array([d.removesuffix("_sync") for d in drives])[test]
    base = np.load(OUT / "eval_original_0.npz")["test"]
    res = {"original": [base], "one": [], "several": []}
    for s in SEEDS:
        res["one"].append(np.load(OUT / f"variety_one_{s}.npz")["errors"])
        e = np.full((len(test), 4), np.nan)
        for f in FOLDS:
            z = np.load(OUT / f"variety_{f}_{s}.npz")
            e[np.searchsorted(test, z["frames"])] = z["errors"]
        assert np.isfinite(e).all()
        res["several"].append(e)
    ok = {k: np.mean([e[:, :, None] < np.array([1, 3, 5]) for e in v], 0) for k, v in res.items()}
    fmt = lambda x: "  ".join(f"{w} " + "/".join(f"{100 * v:.1f}" for v in y) for w, y in zip(METRICS, x))
    for g, held in {"ALL": None, **FOLDS}.items():
        m = np.ones(len(test), bool) if held is None else np.isin(names, held)
        print(f"\nheld out {g}: {m.sum()} photos")
        for k in ok:
            per_seed = "" if k == "original" else "   seeds " + " | ".join(fmt((e[m][:, :, None] < np.array([1, 3, 5])).mean(0)) for e in res[k])
            print(f"  {k:9s}", fmt(ok[k][m].mean(0)), per_seed)
        blocks = [f"{n}/{index[i] // 100}" for n, i in zip(names[m], test[m])]
        _, inv = np.unique(blocks, return_inverse=True)
        n, size, rng = inv.max() + 1, np.bincount(inv), np.random.RandomState(0)
        c = np.stack([np.bincount(rng.randint(0, n, n), minlength=n) for _ in range(4000)])
        for a, b in (("several", "one"), ("several", "original")):
            out = []
            for q, w in enumerate(METRICS):
                for t in range(3):
                    d = (ok[a] - ok[b])[m][:, q, t]
                    lo, hi = np.percentile(100 * (c @ np.bincount(inv, d)) / (c @ size), [2.5, 97.5])
                    out.append(f"{w}@{2 * t + 1} {100 * d.mean():+.1f} [{lo:+.1f},{hi:+.1f}]")
            print(f"  {a}-{b}:", " | ".join(out))


if __name__ == "__main__":
    dict(cache=cache, run=run, summary=summary)[sys.argv[1]]()

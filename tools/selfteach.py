"""Cheap test of self-teaching: fuse the predictions of nearby frames with their relative
motion, then train the single-image model to match the result. The image encoder is
frozen and its BEV features are cached.

python tools/selfteach.py cache|teacher|train|eval [--arm A --seed S]
Train: KITTI drive 2011_10_03_0027, never seen by the released model. Test: the 7 other
drives of Test2, at least 2.5 km away. Labels of the arms:
  gt: the ground truth (upper reference), fused: the teacher, single: the prediction of the
  model for the frame alone (control), rel: AutoCompass relative-pose loss,
  fused2: finer teacher headings and less smoothing, gt2: no heading smoothing.
With the suffix _unf, the last stage of the image encoder, its decoder and the depth
classifier are trained too, on cached images (command `images`).
Only `gt` and the evaluation use absolute poses. The tiles are centered at the ground truth
plus a random offset, to simulate a coarse prior.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import numpy as np
import torch

from maploc.data import KittiDataModule
from maploc.models.metrics import angle_error
from maploc.models.sequential import RigidAligner
from maploc.models.voting import (
    TemplateSampler,
    argmax_xyr,
    log_softmax_spatial,
    nll_loss_relative_pose,
)
from maploc.module import GenericModule
from maploc.utils.geo import BoundaryBox
from maploc.utils.wrappers import Camera

ROOT = Path(__file__).parent.parent
CKPT = ROOT / "experiments/orienternet_mgl.ckpt"
OUT = ROOT / "experiments/selfteach"
DRIVE = "2011_10_03_drive_0027_sync"
PPM, PRIOR = 2, 20  # pixels per meter, radius of the coarse prior in meters


def load_data():
    data = KittiDataModule(dict(max_init_error_rotation=None))
    data.setup("test")
    drives = np.array([n[1] for n in data.splits["test"]])
    index = data.data["test"]["index"].numpy()
    xy = data.data["test"]["t_c2w"][:, :2].double().numpy()
    train, last = [], None
    for i in sorted(np.flatnonzero(drives == DRIVE), key=lambda i: index[i]):
        if last is None or np.linalg.norm(xy[i] - xy[last]) >= 3:  # keyframes
            train.append(i)
            last = i
    test = np.flatnonzero(drives != DRIVE)[::4]
    yaw = data.data["test"]["roll_pitch_yaw"][:, 2].double().numpy()
    return data, dict(train=np.array(train), test=test), xy, yaw, drives, index


class Matcher(torch.nn.Module):
    """The part of OrienterNet after the image encoder and the projection to BEV."""

    def __init__(self, ckpt=CKPT):
        super().__init__()
        module = GenericModule.load_from_checkpoint(ckpt)
        self.net = module.model.eval().cuda()
        cfg = module.cfg
        # The official scores are divided by the batch size. Stick to the training one.
        self.batch_ref = cfg.data.loading.train.batch_size  # already per GPU: 4
        self.samplers = {}

    def sampler(self, n):
        if n not in self.samplers:
            grid = self.net.projection_bev.grid_xz.cpu()
            self.samplers[n] = TemplateSampler(grid, PPM, n).cuda()
        return self.samplers[n]

    def encode(self, data):
        net = self.net
        f = net.image_encoder(data)["feature_maps"][0]
        cam = data["camera"].scale(1 / net.image_encoder.scales[0]).to(f.device)
        polar = net.projection_polar(f, net.scale_classifier(f.moveaxis(1, -1)), cam)
        bev, valid, _ = net.projection_bev(polar.float(), None, cam.float())
        return bev, valid

    def forward(self, bev, valid, maps, mask=None, rotations=64, batch_ref=None):
        net = self.net
        pred_map = net.map_encoder({"map": maps})
        pred_bev = net.bev_net({"input": bev})
        net.template_sampler = self.sampler(rotations)
        scores = net.exhaustive_voting(
            pred_bev["output"].float(),
            pred_map["map_features"][0].float(),
            valid,
            pred_bev["confidence"].float(),
        )
        # exhaustive_voting divides by the number of valid cells of the whole batch
        cells = net.template_sampler(valid.float()[None]) > (1 - 1e-4)
        cells = cells.float().sum((-2, -1))[0].T  # B, N
        scores = scores * (cells.sum(0) / cells / (batch_ref or self.batch_ref))[
            ..., None, None
        ]
        scores = scores.moveaxis(1, -1) + pred_map["log_prior"][0].float()[..., None]
        if mask is not None:
            scores = scores.masked_fill(~mask[..., None], -np.inf)
        return log_softmax_spatial(scores)


def get_tile(data, center, half):
    canvas = data.tile_manager.query(BoundaryBox(center - half, center + half))
    size = int(2 * half * PPM)
    assert canvas.raster.shape[-2:] == (size, size), canvas.raster.shape
    return torch.from_numpy(np.ascontiguousarray(canvas.raster)).long(), canvas


def prior_mask(canvas, center):
    uv = canvas.to_uv(center)
    grid = np.stack(np.meshgrid(np.arange(canvas.w), np.arange(canvas.h)), -1)
    return torch.from_numpy((np.abs(grid - uv) <= PRIOR * PPM).all(-1))


def unfreeze(net):
    """The modules trained by the arms with the suffix _unf."""
    parts = [net.image_encoder.encoder.layer4, net.image_encoder.decoder]
    return [*parts, net.scale_classifier]


def images(args):
    data, splits, *_ = load_data()
    for name, idx in splits.items():
        subset = torch.utils.data.Subset(data.dataset("test"), idx.tolist())
        loader = torch.utils.data.DataLoader(
            subset, batch_size=None, num_workers=4, collate_fn=lambda x: x
        )
        out = [(d["image"].half().clone(), d["camera"]._data.clone()) for d in loader]
        torch.save(out, OUT / f"images_{name}.pt")
        print(name, len(out), "sizes", {tuple(x.shape) for x, _ in out})


def encode_images(model, cached, indices):
    out = []
    for i in indices:
        image, camera = cached[i]
        inputs = {"image": image[None].float().cuda(), "camera": Camera(camera)[None]}
        out.append(model.encode(inputs))
    bev, valid = zip(*out)
    return torch.cat(bev), torch.cat(valid)


def cache(args):
    data, splits, *_ = load_data()
    model, dataset = Matcher(), data.dataset("test")
    print("official batch size per GPU:", model.batch_ref)
    for name, idx in splits.items():
        subset = torch.utils.data.Subset(dataset, idx.tolist())
        loader = torch.utils.data.DataLoader(
            subset, batch_size=None, num_workers=6, collate_fn=lambda x: x
        )
        bevs = []
        for k, d in enumerate(loader):
            inputs = {"image": d["image"][None].cuda(), "camera": d["camera"][None]}
            with torch.no_grad():
                bev, valid = model.encode(inputs)
                if k == 0:  # equivalence with the official model, with a batch of 1
                    b = {n: d[n][None].cuda() for n in ("image", "map", "map_mask")}
                    ref = model.net({**b, "camera": d["camera"][None]})["log_probs"]
                    out = model(bev, valid, b["map"], b["map_mask"], batch_ref=1)
                    m = torch.isfinite(ref)
                    error = (ref - out)[m].abs().max().item()
                    print(name, "max difference with the official model:", error)
                    assert error < 1e-2 and (m == torch.isfinite(out)).all()
            bevs.append((bev[0].half().cpu(), valid[0].cpu()))
        torch.save([torch.stack(x) for x in zip(*bevs)], OUT / f"cache_{name}.pt")
        print(name, len(idx), "frames")


def errors(xy, yaw, xy_gt, yaw_gt):
    d = np.linalg.norm(xy - xy_gt, axis=-1)
    return d, np.abs((yaw - yaw_gt + 180) % 360 - 180)


def recalls(e_xy, e_yaw):
    r = lambda e: "/".join(f"{100 * np.mean(e < t):.1f}" for t in (1, 3, 5))
    return f"position {r(e_xy)} heading {r(e_yaw)}"


def teacher(args):
    """Predict on large tiles, then fuse the keyframes within 30 m of path."""
    data, splits, xy, yaw, *_ = load_data()
    idx = splits["train"]
    bevs, valids = torch.load(OUT / "cache_train.pt")
    model, rng = Matcher(), np.random.RandomState(0)
    xy, yaw = xy[idx], yaw[idx]
    path = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    window = [
        np.flatnonzero(
            (np.abs(path - path[i]) <= 30) & (np.linalg.norm(xy - xy[i], axis=1) <= 30)
        )
        for i in range(len(idx))
    ]
    # Every tile fully contains the search area, so it does not leak the position.
    offsets = rng.uniform(-10, 10, (len(idx), 2))
    centers = xy + rng.uniform(-1, 1, (len(idx), 2)) * PRIOR
    volumes, labels = {}, {k: [] for k in ("single", "fused")}
    confidence = {k: [] for k in labels}
    tensor = lambda x: torch.tensor(x, dtype=torch.float64, device="cuda")
    for i in range(len(idx)):
        for j in window[i]:
            if j not in volumes:
                raster, canvas = get_tile(data, xy[j] + offsets[j], 112)
                with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                    lp = model(
                        bevs[j][None].float().cuda(), valids[j][None].cuda(),
                        raster[None].cuda(),
                    )[0]
                volumes[j] = lp.half(), canvas
        for j in [j for j in volumes if j < window[i][0]]:
            del volumes[j]
        _, ref = get_tile(data, centers[i], PRIOR)
        for name, frames in (("single", [i]), ("fused", window[i])):
            aligner = RigidAligner(
                ref, tensor(xy[i]), tensor(yaw[i]), args.rotations
            )
            for j in frames:
                lp, canvas = volumes[j]
                aligner.update(lp.float(), canvas, tensor(xy[j]), tensor(yaw[j]))
            belief = log_softmax_spatial(aligner.belief[None])[0]
            u, v, r = argmax_xyr(belief[None])[0].tolist()
            labels[name].append([*np.ravel(ref.to_xy(np.array([u, v]))), r])
            lp_xy = belief.float().logsumexp(-1)
            vv, uu = torch.meshgrid(
                *(torch.arange(x, device="cuda") for x in lp_xy.shape), indexing="ij"
            )
            far = torch.hypot(uu - u, vv - v) > 3 * PPM
            margin = (lp_xy.max() - lp_xy[far].max()).item()  # to the second mode
            entropy = -(lp_xy.exp() * lp_xy.clamp(min=-1e4)).sum().item()
            confidence[name].append([margin, -entropy])
    labels = {k: np.array(v) for k, v in labels.items()}
    labels["gt"] = np.c_[xy, yaw]
    np.savez(OUT / f"confidence{args.rotations}.npz", **confidence)
    print("frames fused: median", np.median([len(w) for w in window]))
    for k in ("single", "fused"):
        e = errors(labels[k][:, :2], labels[k][:, 2], xy, yaw)
        print(f"{k:7s}", recalls(*e))
    np.savez(OUT / f"labels{args.rotations}.npz", **labels)


def window_loss(log_probs, uv, yaw, sigma_deg=5):
    """MoM Eq. 17: mass of a 3 x 3 window with a Gaussian-smoothed heading target."""
    b, h, w, n = log_probs.shape
    bins = torch.arange(n, device=uv.device) * 360 / n
    error = angle_error(bins[None], yaw[:, None])
    if sigma_deg is None:  # no smoothing, interpolate between the two closest bins
        k = (1 - error * n / 360).clamp(min=0)
    else:
        k = torch.exp(-0.5 * (error / sigma_deg) ** 2)
    k = k / k.sum(-1, keepdim=True)
    lp = (log_probs.clamp(min=-1e4) * k[:, None, None]).sum(-1)
    c = uv.round().long()
    losses = []
    for i in range(b):
        u, v = c[i].tolist()
        chunk = lp[i, max(v - 1, 0) : v + 2, max(u - 1, 0) : u + 2]
        losses.append(-chunk.flatten().logsumexp(0))
    loss = torch.stack(losses)
    return loss * (loss < 1e3)  # labels outside of the search area


def train(args):
    data, splits, xy, yaw, *_ = load_data()
    idx = splits["train"]
    xy, yaw = xy[idx], yaw[idx]
    bevs, valids = torch.load(OUT / "cache_train.pt")
    arm, unfrozen = args.arm.removesuffix("_unf"), args.arm.endswith("_unf")
    label = np.c_[xy, yaw]  # for `rel`, only the differences are used
    if arm in ("single", "fused"):
        label = np.load(OUT / "labels.npz")[arm]
    elif arm == "fused2":  # finer headings
        label = np.load(OUT / "labels256.npz")["fused"]
    sigma = dict(fused2=2, gt2=None).get(arm, 5)
    torch.manual_seed(args.seed)
    rng = np.random.RandomState(args.seed)
    model = Matcher()
    params = [*model.net.bev_net.parameters(), *model.net.map_encoder.parameters()]
    if unfrozen:
        cached = torch.load(OUT / "images_train.pt")
        for x in model.net.image_encoder.parameters():
            x.requires_grad_(False)
        for part in unfreeze(model.net):
            params += list(part.requires_grad_(True).parameters())
    optimizer = torch.optim.Adam(params, lr=args.lr)  # batch normalization stays frozen
    start, logs = time.time(), []
    for step in range(args.steps):
        if arm == "rel":
            batch = []
            for i in rng.randint(0, len(idx), args.batch // 2):
                dist = np.linalg.norm(xy - xy[i], axis=1)
                batch += [i, rng.choice(np.flatnonzero((dist <= 100) & (dist > 0)))]
        else:
            batch = rng.randint(0, len(idx), args.batch)
        maps, masks, uvs = [], [], []
        for i in batch:
            center = xy[i] + rng.uniform(-1, 1, 2) * PRIOR
            raster, canvas = get_tile(data, center, 64)
            maps.append(raster)
            masks.append(prior_mask(canvas, center))
            uvs.append(np.ravel(canvas.to_uv(label[i, :2])))
        uvs = torch.tensor(np.array(uvs)).float().cuda()
        yaws = torch.tensor(label[batch, 2]).float().cuda()
        optimizer.zero_grad()
        total = 0
        # Accumulating over parts is equivalent, as the normalization and scale are fixed.
        for part in np.split(np.arange(len(batch)), len(batch) // args.micro):
            sub = np.array(batch)[part]
            with torch.autocast("cuda", torch.bfloat16):
                if unfrozen:
                    bev, valid = encode_images(model, cached, sub)
                else:
                    bev, valid = bevs[sub].float().cuda(), valids[sub].cuda()
                lp = model(
                    bev, valid,
                    torch.stack([maps[i] for i in part]).cuda(),
                    torch.stack([masks[i] for i in part]).cuda(),
                )
            uv, yw = uvs[part], yaws[part]
            if arm == "rel":
                losses = []
                for i in range(0, len(part), 2):
                    duv = (uv[i + 1] - uv[i]).tolist()
                    t, r = nll_loss_relative_pose(
                        lp[i], lp[i + 1], duv, (yw[i + 1] - yw[i]).item()
                    )
                    losses.append((t + 0.1 * r) * (t < 1e3))
                loss = torch.stack(losses).mean()
            else:
                loss = window_loss(lp, uv, yw, sigma).mean()
            loss = loss * len(part) / len(batch)
            loss.backward()
            total += loss.item()
        assert all(torch.isfinite(p.grad).all() for p in params if p.grad is not None)
        optimizer.step()
        logs.append(total)
    q = max(args.steps // 5, 1)
    print(
        f"{args.arm} seed {args.seed}: loss {np.mean(logs[:q]):.2f} -> "
        f"{np.mean(logs[-q:]):.2f}, {time.time() - start:.0f} s, "
        f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB"
    )
    torch.save(
        {
            k: getattr(model.net, k).state_dict()
            for k in ("bev_net", "map_encoder")
            + (("image_encoder", "scale_classifier") if unfrozen else ())
        },
        OUT / f"head_{args.arm}_{args.seed}.pt",
    )


def evaluate(args):
    data, splits, xy, yaw, *_ = load_data()
    dataset = data.dataset("test")
    model = Matcher()
    if args.arm != "original":
        for k, v in torch.load(OUT / f"head_{args.arm}_{args.seed}.pt").items():
            getattr(model.net, k).load_state_dict(v)
    out = {}
    for name, idx in splits.items():
        bevs, valids = torch.load(OUT / f"cache_{name}.pt")
        if args.arm.endswith("_unf"):
            cached = torch.load(OUT / f"images_{name}.pt")
        select = np.arange(len(idx))[:: 1 if name == "test" else 3]
        pred = []
        for s in range(0, len(select)):
            maps, masks, canvases = [], [], []
            for k in select[s : s + 1]:
                # the official shifts of the benchmark, in the frame of the car
                shift = dataset.data["shifts"][idx[k]][:2].double().numpy()
                a = np.deg2rad(90 - yaw[idx[k]])
                R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
                center = xy[idx[k]] + R @ shift * PRIOR
                raster, canvas = get_tile(data, center, 64)
                maps.append(raster)
                masks.append(prior_mask(canvas, center))
                canvases.append(canvas)
            k = select[s : s + 1]
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                if args.arm.endswith("_unf"):
                    bev, valid = encode_images(model, cached, k)
                else:
                    bev, valid = bevs[k].float().cuda(), valids[k].cuda()
                lp = model(
                    bev, valid, torch.stack(maps).cuda(),
                    torch.stack(masks).cuda(), 256, args.batch_ref,
                )
            for (u, v, r), canvas in zip(argmax_xyr(lp).tolist(), canvases):
                pred.append([*np.ravel(canvas.to_xy(np.array([u, v]))), r])
        pred, i = np.array(pred), idx[select]
        delta, a = pred[:, :2] - xy[i], np.deg2rad(90 - yaw[i])
        lon = np.abs(delta[:, 0] * np.cos(a) + delta[:, 1] * np.sin(a))
        lat = np.abs(-delta[:, 0] * np.sin(a) + delta[:, 1] * np.cos(a))
        e_xy, e_yaw = errors(pred[:, :2], pred[:, 2], xy[i], yaw[i])
        out[name] = np.c_[e_xy, lat, lon, e_yaw]
        out[f"pred_{name}"], out[f"gt_{name}"] = pred, np.c_[xy[i], yaw[i]]
        print(f"{args.arm} {args.seed} {name}: {recalls(e_xy, e_yaw)}")
    tag = f"_b{args.batch_ref}" if args.batch_ref else ""
    np.savez(OUT / f"eval_{args.arm}_{args.seed}{tag}.npz", **out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["cache", "images", "teacher", "train", "eval"])
    p.add_argument("--arm", default="original")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--micro", type=int, default=2)  # images per forward pass
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--rotations", type=int, default=64)  # of the teacher
    p.add_argument("--batch_ref", type=int, default=None)
    args = p.parse_args()
    OUT.mkdir(exist_ok=True)
    dict(cache=cache, images=images, teacher=teacher, train=train, eval=evaluate)[args.command](args)

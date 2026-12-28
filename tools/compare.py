"""Paired comparison of checkpoints on identical images and map crops.

python tools/compare.py NAME=CKPT [NAME=CKPT ...] --scenes toulouse [--seeds 3]
The first model is the reference. Confidence intervals: bootstrap over panoramas, as the
views and crops of one panorama are not independent.
"""
import argparse, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import numpy as np
import torch
from omegaconf import OmegaConf
from tqdm import tqdm

from maploc.data import MapillaryDataModule
from maploc.data.torch import collate
from maploc.evaluation.mapillary import data_cfg
from maploc.module import GenericModule

p = argparse.ArgumentParser()
p.add_argument("models", nargs="+")
p.add_argument("--scenes", nargs="+", default=["toulouse"])
p.add_argument("--data_dir", default="datasets/MGL")
p.add_argument("--split_file", default="splits_MGL_13loc.json")
p.add_argument("--seeds", type=int, default=3, help="random map crops per view")
p.add_argument("--stride", type=int, default=1, help="evaluate every n-th view")
p.add_argument("--out", type=Path)
args = p.parse_args()

cfg = OmegaConf.merge(data_cfg, dict(scenes=args.scenes, data_dir=args.data_dir, split=args.split_file))
data = MapillaryDataModule(cfg)
data.prepare_data()
data.setup()
errors, names = {}, [m.split("=", 1)[0] for m in args.models]
for spec in args.models:
    name, ckpt = spec.split("=", 1)
    model = GenericModule.load_from_checkpoint(
        Path(ckpt), cfg=dict(model=dict(num_rotations=256, score_batch_size=1)), find_best=False
    ).eval().cuda()
    rows, ids = [], []
    for seed in range(args.seeds):
        dataset = data.dataset("val")
        dataset.cfg.seed = seed
        loader = torch.utils.data.DataLoader(
            torch.utils.data.Subset(dataset, range(0, len(dataset), args.stride)), 1, num_workers=6, collate_fn=collate
        )
        for batch in tqdm(loader, desc=f"{name} seed {seed}", mininterval=5):
            batch = model.transfer_batch_to_device(batch, model.device, 0)
            with torch.no_grad():
                pred = model(batch)
            uv, uv_gt, ppm = pred["uv_max"][0], batch["uv"][0], model.model.conf.pixel_per_meter
            dyaw = (pred["yaw_max"][0] - batch["roll_pitch_yaw"][0, -1]).abs() % 360
            rows.append([
                ((uv - uv_gt).norm() / ppm).item(),
                min(dyaw.item(), 360 - dyaw.item()),
                ((batch["uv_gps"][0] - uv_gt).norm() / ppm).item(),
            ])
            ids.append(batch["name"][0].rsplit("_", 1)[0])
    errors[name] = np.array(rows)
    del model

ids = np.array(ids)
panos, inv = np.unique(ids, return_inverse=True)
print(f"\n{len(ids)} evaluations, {len(ids) // args.seeds} views, {len(panos)} panoramas")
gps = errors[names[0]][: len(ids) // args.seeds, 2]
print("GPS vs SfM pose [m]: median %.2f, 90%% %.2f" % (np.median(gps), np.percentile(gps, 90)))
rng = np.random.RandomState(0)
counts = np.stack([np.bincount(rng.randint(0, len(panos), len(panos)), minlength=len(panos)) for _ in range(5000)])
size = np.bincount(inv)
ref = errors[names[0]]
for name in names:
    e = errors[name]
    print(f"\n{name}: median {np.median(e[:, 0]):.2f} m, {np.median(e[:, 1]):.2f} deg")
    for col, unit in ((0, "m"), (1, "deg")):
        for t in (1, 3, 5):
            ok, ok0 = e[:, col] < t, ref[:, col] < t
            line = f"  recall@{t}{unit:<4}{100 * ok.mean():6.1f}%"
            if name != names[0]:
                d = np.bincount(inv, ok.astype(float) - ok0)
                boot = 100 * (counts @ d) / (counts @ size)
                lo, hi = np.percentile(boot, [2.5, 97.5])
                line += f"   change {100 * (ok.mean() - ok0.mean()):+5.1f}  95% CI [{lo:+.1f}, {hi:+.1f}]"
            print(line)
if args.out:
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, ids=ids, **errors)

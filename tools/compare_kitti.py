"""Paired comparison on KITTI Test2, as in Tab. 1 of AutoCompass (no orientation prior).

python tools/compare_kitti.py NAME=CKPT ... [--stride 4] [--out x.npz]. The first is the reference.
Confidence intervals: bootstrap over blocks of ~10 s, as consecutive frames are not independent.
"""
import argparse, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import numpy as np
import torch
from tqdm import tqdm

from maploc.data import KittiDataModule
from maploc.data.torch import collate
from maploc.models.metrics import AngleError, LateralLongitudinalError
from maploc.module import GenericModule

p = argparse.ArgumentParser()
p.add_argument("models", nargs="+")
p.add_argument("--stride", type=int, default=4)
p.add_argument("--split", default="test2_files.txt")
p.add_argument("--out", type=Path)
args = p.parse_args()

data = KittiDataModule(dict(max_init_error_rotation=None, splits=dict(test=args.split)))
data.setup("test")
dataset = data.dataset("test")
index = list(range(0, len(dataset), args.stride))
loader = torch.utils.data.DataLoader(
    torch.utils.data.Subset(dataset, index), 1, num_workers=6, collate_fn=collate
)
models, metrics = {}, {}
for spec in args.models:
    k, ckpt = spec.split("=", 1)
    models[k] = GenericModule.load_from_checkpoint(
        Path(ckpt), cfg=dict(model=dict(num_rotations=256, score_batch_size=1))
    ).eval().cuda()
    metrics[k] = [LateralLongitudinalError(2).cuda(), AngleError("yaw_max").cuda()]
for batch in tqdm(loader, mininterval=10):
    assert "yaw_prior" not in batch
    for k, model in models.items():
        b = model.transfer_batch_to_device(batch, model.device, 0)
        with torch.no_grad():
            pred = model(b)
        for m in metrics[k]:
            m.update(pred, b)
errors = {}
for k, (d, a) in metrics.items():
    errors[k] = torch.cat([d.get_errors(), a.get_errors()[:, None]], 1).cpu().numpy()
    assert len(errors[k]) == len(index) and np.isfinite(errors[k]).all()

blocks = []
for i in index:
    date, drive, name = data.splits["test"][i]
    blocks.append(f"{drive}/{int(Path(name).stem) // 100}")
_, inv = np.unique(blocks, return_inverse=True)
n, size = inv.max() + 1, np.bincount(inv)
rng = np.random.RandomState(0)
counts = np.stack([np.bincount(rng.randint(0, n, n), minlength=n) for _ in range(5000)])
names = list(models)
print(f"\n{len(index)} images, {n} blocks, {len({b.split('/')[0] for b in blocks})} drives")
for col, what in enumerate(("lateral m", "longitudinal m", "heading deg")):
    for t in (1, 3, 5):
        ok = {k: (e[:, col] < t).astype(float) for k, e in errors.items()}
        line = f"{what:15s}@{t}  "
        for k in names:
            line += f"{k} {100 * ok[k].mean():5.1f}"
            if k != names[0]:
                boot = 100 * (counts @ np.bincount(inv, ok[k] - ok[names[0]])) / (counts @ size)
                line += " (%+.1f [%+.1f,%+.1f])" % (100 * (ok[k] - ok[names[0]]).mean(), *np.percentile(boot, [2.5, 97.5]))
            line += "  "
        print(line)
if args.out:
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, index=index, blocks=blocks, **errors)

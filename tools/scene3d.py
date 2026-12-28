"""Data for route_map/3d.html: whole KITTI drives. LoopMap's geometry on its own smooth path,
moved onto the smoothed filter positions by a slowly changing shift, rotation and scale
(scenelib.attach). No true position is used for placing. Run with the middle 2D error of three.
python tools/scene3d.py [DRIVE...]   CPU only
"""
import os
from pathlib import Path
from ate3d import *
import json

import scenelib

SITE = Path("route_map")
CHUNKS = (Path(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2]))) / "loopmap/out")
NAMES = ("0018", "0027", "0033", "0020", "s07", "s10")


def path_of(name, tag="tightsm", motion="loopmap"):
    """The viewer's path for each run: per frame x, y, heading, scale."""
    lm = np.load(OUT / f"loopmap_{name}.npz")
    P = lm["poses"]
    L, _ = scenelib.level(P, lm["keyframes"])
    path, turn = scenelib.plan(L)
    zs = [np.load(f) for f in sorted(OUT.glob(f"navpf_{name}_{motion}_{tag}_?.npz"))]
    return lm, P, L, zs, [scenelib.attach(path, turn, z["frame"], np.c_[z["x"], z["y"]]) for z in zs]


def errors(z, xy):
    i, gt = z["frame"][0], z["gt"]
    return np.linalg.norm(xy[i:] - gt[i:, :2], axis=1)


def scene(name):
    lm, P, L, zs, moved = path_of(name)
    rmse = [np.sqrt(np.mean(errors(z, m[0]) ** 2)) for z, m in zip(zs, moved)]
    pick = int(np.argsort(rmse)[len(rmse) // 2])
    z, (xy, yaw, scale) = zs[pick], moved[pick]
    parts = [np.load(f) for f in sorted((CHUNKS / name).glob("chunk_*.npz"))]
    src = Path("datasets/kitti") / FULL[name][:10] / f"{FULL[name]}_sync/image_02/data"
    projection = load(FULL[name])[0].tile_manager.projection
    n, _ = scenelib.build(name, SITE, lm, parts, P, L, xy, yaw, scale, lambda k: src / f"{k:010}.png", projection, z["frame"][0], z["gt"], extra=dict(run=pick + 1, smooth=True))
    return n, rmse


if __name__ == "__main__":
    for name in sys.argv[1:] or NAMES:
        n, rmse = scene(name)
        print(name, n, "points; 2D error of the viewer's path per run", np.round(rmse, 1), flush=True)
    names = [n for n in ("boreas", "boreasloop", *NAMES) if (SITE / f"scene/{n}.json").exists()]
    (SITE / "scene/index.json").write_text(json.dumps(names))

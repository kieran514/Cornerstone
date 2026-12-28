"""3D error with free Copernicus DEM heights (30 m surface model). CPU only.

Heights from the map position of the filter (never KITTI's): least squares over the drive of
  LoopMap's height change per photo x filter scale   (drift: 1% slope error lasting ~100 m, so 0.1 m per sqrt(m))
  DEM height at the estimated position + one offset  (error: 2.4 m, i.e. the 4 m LE90 of the DEM,
                                                      correlated over ~30 m, so down-weighted)
The first height is KITTI's, as for the other rows. Fixed on 2026-12-23 after a self-check and drive 0020 only.
python tools/dem3d.py TAG MOTION DRIVE...
"""
import os
from pathlib import Path
from ate3d import *
from demfuse import fuse
from maploc.utils.geo import Projection
from scipy.ndimage import map_coordinates

H = np.load(os.path.join(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2])), "dem/karlsruhe.npy"), mmap_mode="r")


def dem(data, xy):
    ll = data.tile_manager.projection.unproject(xy)
    return map_coordinates(H, [(50 - ll[:, 0]) * 3600, (ll[:, 1] - 8) * 3600], order=1)


def rows(name, motion, tag, data, seeds=range(3)):
    out = []
    for s in seeds:
        z = np.load(OUT / f"navpf_{name}_{motion}_{tag}_{s}.npz")
        P, gt, i = z["poses"], z["gt"], z["frame"][0]
        G = truth(name, gt[:, :2])
        path = np.r_[0, np.cumsum(np.linalg.norm(np.diff(gt[:, :2], axis=0), axis=1))]
        at = np.unique(np.searchsorted(path, np.arange(path[i], path[-1], 1.0)))
        first = np.arange(i, np.searchsorted(path, path[i] + 100))
        A = Rotation.from_matrix(G[first, :3, :3] @ P[first, :3, :3].transpose(0, 2, 1)).mean().as_matrix()
        length = lambda T: np.linalg.norm(np.diff(T[first, :3, 3], axis=0), axis=1).sum()
        world = (P[:, :3, 3] - P[i, :3, 3]) @ A.T
        raw = length(G) / length(P) * world + G[i, :3, 3]
        full, scale = np.full((len(gt), 3), np.nan), np.full(len(gt), np.nan)
        for n, (a, b) in enumerate(zip(z["frame"], np.r_[z["frame"][1:], len(gt)])):
            for f in range(a, b):
                full[f, :2] = advance([z["x"][n], z["y"][n], z["yaw"][n]], planar(P, a, f)[0] * z["scale"][n])
            scale[a:b] = z["scale"][n]
        dz = (np.diff(world[:, 2]) * scale[:-1])[i:]
        ds = (np.linalg.norm(np.diff(world, axis=0), axis=1) * scale[:-1])[i:]
        h = dem(data, full[i:, :2])
        z0 = G[i, 2, 3]
        for k, v in dict(vo=np.r_[0, np.cumsum(dz)], dem=h - h[0], fused=fuse(dz, ds, h)).items():
            full[i:, 2] = z0 + v
            out.append((k, score(full, G[:, :3, 3], at)))
        out.append(("raw", score(raw, G[:, :3, 3], at)))
    return {k: np.mean([v for q, v in out if q == k], 0) for k in ("raw", "vo", "dem", "fused")}


if __name__ == "__main__":
    tag, motion = sys.argv[1:3]
    for name in sys.argv[3:]:
        data = load(FULL[name])[0]
        r = rows(name, motion, tag, data)
        print(name, tag, " | ".join(f"{k} h {v[0]:.1f} v {v[1]:.1f} 3D {v[2]:.1f}" for k, v in r.items()), flush=True)

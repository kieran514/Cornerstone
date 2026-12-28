"""Absolute trajectory error in 3D: raw odometry against odometry + map filter.

raw     placed once: rotation, position and SCALE from KITTI over the first 100 m, then never
filter  horizontal: tools/navpf.py. vertical: the odometry's own, times the filter's scale,
        with gravity from the same first 100 m. (The filter itself uses no KITTI tilt.)
No other alignment. RMSE in meters over every meter of the true path; also final drift.
python tools/ate3d.py [DRIVE...]     CPU only
"""
import sys
from pathlib import Path

from navigate import *
from maploc.data.kitti.utils import get_camera_calibration
from scipy.spatial.transform import Rotation

FULL = {**ALL, **LONG}
MAIN = ("0018", "0033", "0020", "0027")


def truth(name, xy):
    root = Path("datasets/kitti") / FULL[name][:10]
    _, R_cam_gps, t_cam_gps = get_camera_calibration(root, 2)
    ox = np.array([np.array(f.read_text().split()[:6], float) for f in sorted((root / f"{FULL[name]}_sync/oxts/data").glob("*.txt"))])
    R = Rotation.from_euler("ZYX", ox[:, [5, 4, 3]]).as_matrix()
    lever = -(R @ R_cam_gps.T) @ t_cam_gps
    T = np.tile(np.eye(4), (len(ox), 1, 1))
    T[:, :3, :3] = R @ R_cam_gps.T
    T[:, :2, 3], T[:, 2, 3] = xy, ox[:, 2] + lever[:, 2]
    return T


def score(p, g, at):
    d = (p - g)[at]
    r = lambda x: np.sqrt(np.mean(np.sum(x**2, -1)))
    return r(d[:, :2]), r(d[:, 2:]), r(d), abs(d[-1, 2]), np.linalg.norm(d[-1, :2])


def evaluate3d(name, source, seeds=range(3)):
    zs = [np.load(OUT / f"navpf_{name}_{source}_pose_{s}.npz") for s in seeds]
    P, gt, i = zs[0]["poses"], zs[0]["gt"], zs[0]["frame"][0]
    G = truth(name, gt[:, :2])
    path = np.r_[0, np.cumsum(np.linalg.norm(np.diff(gt[:, :2], axis=0), axis=1))]
    at = np.unique(np.searchsorted(path, np.arange(path[i], path[-1], 1.0)))
    first = np.arange(i, np.searchsorted(path, path[i] + 100))
    A = Rotation.from_matrix(G[first, :3, :3] @ P[first, :3, :3].transpose(0, 2, 1)).mean().as_matrix()
    length = lambda T: np.linalg.norm(np.diff(T[first, :3, 3], axis=0), axis=1).sum()
    s0 = length(G) / length(P)
    world = (P[:, :3, 3] - P[i, :3, 3]) @ A.T
    raw = s0 * world + G[i, :3, 3]
    rows = {"raw": score(raw, G[:, :3, 3], at)}
    parts = []
    for z in zs:
        full = np.full((len(gt), 3), np.nan)
        scale = np.full(len(gt), np.nan)
        for n, (a, b) in enumerate(zip(z["frame"], np.r_[z["frame"][1:], len(gt)])):
            for f in range(a, b):
                full[f, :2] = advance([z["x"][n], z["y"][n], z["yaw"][n]], planar(P, a, f)[0] * z["scale"][n])
            scale[a:b] = z["scale"][n]
        dz = np.diff(world[:, 2]) * scale[:-1]
        full[i:, 2] = G[i, 2, 3] + np.r_[0, np.cumsum(dz[i:])]
        parts.append(score(full, G[:, :3, 3], at))
    rows["filter"] = parts
    return rows, np.ptp(G[at, 2, 3]), path[-1] - path[i]


if __name__ == "__main__":
    for name in sys.argv[1:] or MAIN:
        for source in ("vo", "loopmap"):
            if not (OUT / f"navpf_{name}_{source}_pose_2.npz").exists():
                continue
            rows, relief, length = evaluate3d(name, source)
            f = lambda x: "horizontal %.1f, vertical %.1f, 3D %.1f m; at the end: vertical %.1f, horizontal %.1f" % tuple(x)
            print(f"{name} ({length:.0f} m, heights span {relief:.0f} m) {source}\n   raw       {f(rows['raw'])}")
            for s, x in enumerate(rows["filter"]):
                print(f"   filter {s}  {f(x)}")

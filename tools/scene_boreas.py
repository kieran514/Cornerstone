"""Boreas in the 3D viewer (route_map/3d.html#boreas), with every camera drawn where the system put it.
Same method as scene3d.py: LoopMap's geometry on the smoothed filter path; the run with the middle error of three.
python tools/scene_boreas.py [DRIVE]   CPU only"""
import os
import json, sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]
import numpy as np
import scenelib
from maploc.utils.geo import Projection

B, SITE, STEP = (Path(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2]))) / "boreas"), Path("route_map"), 4
seq = sys.argv[1] if len(sys.argv) > 1 else "boreas-2021-08-05-13-34"
run, gt = B / "runs" / seq, np.load(B / f"gt/{seq}.npz")
lm = np.load(run / "motion.npz")
P, parts = lm["poses"], [np.load(f) for f in sorted((run / "chunks").glob("chunk_*.npz"))]
assert parts[0]["depth"].shape[2] * STEP == parts[0]["size"][1]
L, _ = scenelib.level(P, lm["keyframes"])
path, turn = scenelib.plan(L)
zs = [np.load(run / f"smoothed_{s}.npz") for s in range(3)]
moved = [scenelib.attach(path, turn, z["frame"], np.c_[z["x"], z["y"]]) for z in zs]
rmse = [np.sqrt(np.mean(np.sum((m[0] - z["gt"][:, :2])[z["frame"][0]:] ** 2, 1))) for z, m in zip(zs, moved)]
pick = int(np.argsort(rmse)[1])
z, (xy, yaw, scale) = zs[pick], moved[pick]
start = int(z["frame"][0])
tilt = np.einsum("nji,njk->nik", L[:, :3, :3], P[:, :3, :3])  # camera to level

# height of the camera above the road just ahead of it
h = []
for k, c, s in list(zip(lm["keyframes"], lm["chunk"], lm["scale"]))[::10]:
    q = parts[c]; j = np.searchsorted(q["frames"], k); d, K = q["depth"][j] * s * scale[k], q["K"][j]
    v, u = np.mgrid[:d.shape[0], :d.shape[1]] * STEP + STEP // 2
    X = np.stack([(u - K[0, 2]) / K[0, 0] * d, (v - K[1, 2]) / K[1, 1] * d, d], -1) @ tilt[k].T
    h.append(np.median(X[..., 1][(X[..., 2] > 5) & (X[..., 2] < 14) & (abs(X[..., 0]) < 1.5)]))
camera = float(np.nanmedian(h))
print("camera above the road %.2f m (tenth to ninetieth %s)" % (camera, np.round(np.nanpercentile(h, [10, 90]), 2)))

name = "boreas"
n, length = scenelib.build(name, SITE, lm, parts, P, L, xy, yaw, scale, lambda k: B / f"photos/{seq}/{k:06}.jpg",
                           Projection(*gt["ll"][0]), start, z["gt"], camera=camera, step=STEP, fine=2, extra=dict(run=pick + 1, smooth=True))


def add_cameras(name, xy, yaw, tilt, camera, fov):
    """Position and axes of every camera, for the viewer (east, up, south)."""
    f = SITE / f"scene/{name}.json"
    meta, cams = json.loads(f.read_text()), []
    for t in meta["track"]:
        k = int(t[0]); a = np.deg2rad(yaw[k])
        W = np.array([[np.cos(a), 0, np.sin(a)], [0, -1, 0], [np.sin(a), 0, -np.cos(a)]]) @ tilt[k]
        cams.append([round(float(q), 3) for q in (xy[k, 0], camera, -xy[k, 1], *W.T.ravel())])
    meta.update(cams=cams, fov=fov)
    f.write_text(json.dumps(meta, separators=(",", ":")))
    return cams


K = parts[0]["K"][0]; H, Wd = parts[0]["size"]
cams = add_cameras(name, xy, yaw, tilt, camera, [round(float(Wd / 2 / K[0, 0]), 4), round(float(H / 2 / K[1, 1]), 4)])
# The turn-around at the start with all its photos in one LoopMap run, moved onto the same filter positions as one rigid piece
names, one = [name], B / "loop/init_200.npz"
if one.exists():
    q = np.load(one); fr = np.array([int(str(n)[:6]) for n in q["names"]]); P1 = np.linalg.inv(q["w2c"]); n1 = len(fr)
    L1, _ = scenelib.level(P1, np.arange(n1)); p1, t1 = scenelib.plan(L1)
    g1 = xy[fr, 0] + 1j * xy[fr, 1]; m = (np.conj(p1 - p1.mean()) * (g1 - g1.mean())).sum() / (abs(p1 - p1.mean()) ** 2).sum()
    e1 = m * (p1 - p1.mean()) + g1.mean(); xy1, yaw1, sc1 = np.c_[e1.real, e1.imag], (t1 - np.rad2deg(np.angle(m))) % 360, np.full(n1, abs(m))
    d1 = q["depth"].astype(np.float32); h1, w1 = d1.shape[1:]; K1 = q["K"].reshape(-1, 3, 3)[0] * np.array([[w1 / 1024], [h1 / 576], [1]])
    part = dict(frames=np.arange(n1), depth=d1[:, STEP // 2::STEP, STEP // 2::STEP], K=np.tile(K1, (n1, 1, 1)))
    tilt1 = np.einsum("nji,njk->nik", L1[:, :3, :3], P1[:, :3, :3])
    scenelib.build("boreasloop", SITE, dict(keyframes=np.arange(n1), chunk=np.zeros(n1, int), scale=np.ones(n1)), [part], P1, L1, xy1, yaw1, sc1,
                   lambda k: B / f"photos/{seq}/{fr[k]:06}.jpg", Projection(*gt["ll"][0]), 0, z["gt"][fr], camera=camera, step=STEP, fine=2, extra=dict(run=pick + 1, smooth=True))
    add_cameras("boreasloop", xy1, yaw1, tilt1, camera, [round(float(512 / q["K"].ravel()[0]), 4), round(float(288 / q["K"].ravel()[0]), 4)])
    err = np.linalg.norm(xy1 - z["gt"][fr, :2], axis=1); old = np.linalg.norm(xy[fr] - z["gt"][fr, :2], axis=1)
    print("turn-around, error against the truth: before %.2f m, in one piece %.2f m (RMSE); scale %.2f" % (np.sqrt((old**2).mean()), np.sqrt((err**2).mean()), abs(m)))
    names.append("boreasloop")
index = SITE / "scene/index.json"
index.write_text(json.dumps(names + [m for m in json.loads(index.read_text()) if m not in names]))
print(f"run {pick + 1}, viewer path error {np.round(rmse, 2)} m, {length:.0f} m, {n / 1e6:.1f} million points, {len(cams)} cameras")

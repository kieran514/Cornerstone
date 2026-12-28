"""Routes on a street map: route_map/index.html. Rerun when there are more results. CPU only.
True route, odometry alone (placed once: position, heading and scale from the first 100 m,
as in ate3d.py) and the frozen particle filter from the known pose."""
import json
import shutil

import cv2
from ate3d import *

SITE = Path("route_map")
KEEP = 4  # every 4th frame


def routes(name, source, project):
    zs = [np.load(f) for f in sorted(OUT.glob(f"navpf_{name}_{source}_pose_?.npz"))]
    if len(zs) < 3:
        return None
    P, gt, i = zs[0]["poses"], zs[0]["gt"], zs[0]["frame"][0]
    G = truth(name, gt[:, :2])
    path = np.r_[0, np.cumsum(np.linalg.norm(np.diff(gt[:, :2], axis=0), axis=1))]
    first = np.arange(i, np.searchsorted(path, path[i] + 100))
    A = Rotation.from_matrix(G[first, :3, :3] @ P[first, :3, :3].transpose(0, 2, 1)).mean().as_matrix()
    length = lambda T: np.linalg.norm(np.diff(T[first, :3, 3], axis=0), axis=1).sum()
    raw = (length(G) / length(P) * (P[:, :3, 3] - P[i, :3, 3]) @ A.T + G[i, :3, 3])[:, :2]
    at = np.arange(i, len(gt), KEEP)
    pack = lambda p: dict(p=np.round(project(p[at]), 6).tolist(), e=np.round(np.linalg.norm(p - gt[:, :2], axis=1)[at], 1).tolist())
    fix = []
    for z in zs:
        p = np.full((len(gt), 2), np.nan)
        for n, (a, b) in enumerate(zip(z["frame"], np.r_[z["frame"][1:], len(gt)])):
            for f in range(a, b):
                p[f] = advance([z["x"][n], z["y"][n], z["yaw"][n]], planar(P, a, f)[0] * z["scale"][n])
        lost = evaluate(z, P, gt)["lost"]
        fix.append(dict(**pack(p), lost=None if np.isnan(lost) else int(lost)))
    return at, gt, path[-1] - path[i], dict(raw=pack(raw), fix=fix)


data = {}
for name in ("0018", "0027", "0033", "0020"):
    projection = None
    for source in ("vo", "loopmap"):
        if projection is None:
            projection = load({**ALL, **LONG}[name])[0].tile_manager.projection
        r = routes(name, source, projection.unproject)
        if r is None:
            continue
        at, gt, length, routes_ = r
        d = data.setdefault(name, dict(frames=at.tolist(), length=int(length), true=np.round(projection.unproject(gt[at, :2]), 6).tolist(), sources={}))
        d["sources"][source] = routes_
        folder = SITE / "frames" / name
        folder.mkdir(parents=True, exist_ok=True)
        src = Path("datasets/kitti") / FULL[name][:10] / f"{FULL[name]}_sync/image_02/data"
        for f in at:
            if not (folder / f"{f}.jpg").exists():
                cv2.imwrite(str(folder / f"{f}.jpg"), cv2.resize(cv2.imread(str(src / f"{f:010}.png")), (620, 188), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 75])
SITE.mkdir(exist_ok=True)
(SITE / "data.js").write_text("const DATA=" + json.dumps(data, separators=(",", ":"), sort_keys=False))
shutil.copy("tools/route_map.html", SITE / "index.html")
print({k: list(v["sources"]) for k, v in data.items()}, f"{sum(f.stat().st_size for f in SITE.rglob('*') if f.is_file()) / 1e6:.0f} MB")

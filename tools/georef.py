"""Put a refined reconstruction on Earth: one position, heading and scale for the whole rigid model.
Every photo votes on the street map with OrienterNet; the placement with the most support wins.
georef.py POSES.npz IMAGES OUT.json --lat --lon [--radius 10] [--seed 0]
OUT has enu_from_model (4x4, meters east/north/up of lat/lon) for the cameras, points or splat."""
import argparse, json, sys, time
import run_video as rv
sys.path[:0] = [str(rv.ROOT / "tools"), str(rv.ROOT)]
from pathlib import Path
import numpy as np


def place(poses, images, lat, lon, radius=10.0, seed=0, fps=10.0, frames=None):
    import torch
    import navpf2 as nf
    import scenelib
    from navigate import planar
    from maploc.utils.geo import Projection

    z = np.load(poses)
    P = np.linalg.inv(z["w2c"])
    files = [Path(images) / str(n) for n in z["names"]]
    focal = float(z["K"][0, 0, 0] / (2 * z["K"][0, 0, 2]))
    L, up = scenelib.level(P, np.arange(len(P)))
    nav = nf.Tracker(rv.Photos(files, focal, L, P, rv.LazyMap(Projection(lat, lon), rv.ROOT / "cache")), L)
    delta, turn = zip(*[planar(L, 0, i) for i in range(len(P))])
    delta, turn = np.array(delta), np.array(turn)
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[:, :3, 3], axis=0), axis=1))]
    seconds = (len(P) - 1) / fps if frames is None else (frames[-1] - frames[0]) / fps
    lo, hi = np.log(0.3 * seconds / arc[-1]), np.log(40 * seconds / arc[-1])  # 0.3-40 m/s
    g = torch.Generator("cuda").manual_seed(seed)
    n = 4_000_000
    r = lambda: torch.rand(n, device="cuda", generator=g)
    p = torch.stack([(2 * r() - 1) * radius, (2 * r() - 1) * radius, 360 * r(), lo + r() * (hi - lo)])

    def support(p, photos):
        total = torch.zeros(p.shape[1], device="cuda")
        for i in photos:
            a, s = torch.deg2rad(p[2]), p[3].exp()
            q = torch.stack([p[0] + (torch.cos(a) * delta[i, 0] + torch.sin(a) * delta[i, 1]) * s,
                             p[1] + (-torch.sin(a) * delta[i, 0] + torch.cos(a) * delta[i, 1]) * s, (p[2] + turn[i]) % 360])
            total += nav.ratio(int(i), np.zeros(2), q, 1, 0.2).log()
        return total

    some = np.unique(np.searchsorted(arc, np.linspace(0, arc[-1], 12)).clip(max=len(P) - 1))
    jitter = [(1.0, 4.0, 0.08), (0.5, 2.0, 0.04), (0.2, 1.0, 0.015), (0.1, 0.4, 0.006)]
    score = support(p, some)
    for k, (dx, dy, ds) in enumerate(jitter):  # zoom in on the best placements, using more photos
        best = p[:, score.topk(20_000 // 4**k).indices]
        p = best[:, torch.randint(best.shape[1], (1_000_000,), device="cuda", generator=g)]
        e = torch.randn(p.shape, device="cuda", generator=g)
        p = p + e * torch.tensor([dx, dx, dy, ds], device="cuda")[:, None]
        photos = some if k < 2 else np.unique(np.linspace(0, len(P) - 1, 24).astype(int))
        score = support(p, photos)
    b = p[:, score.topk(200).indices].mean(1).cpu().numpy()
    x, y, yaw, s = b[0], b[1], np.deg2rad(b[2] % 360), np.exp(b[3])
    # model -> east, north, up: level camera 0 looks along the heading
    A = np.array([[np.cos(yaw), np.sin(yaw), 0], [-np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])  # (right, forward, up) -> ENU
    basis = np.stack([L[0, :3, 0], L[0, :3, 2], -L[0, :3, 1]])
    M = np.eye(4)
    M[:3, :3] = s * A @ basis
    M[:3, 3] = [x, y, 0] - M[:3, :3] @ P[0, :3, 3]
    return dict(lat=lat, lon=lon, enu_from_model=M.tolist(), scale=float(s), heading=float(b[2] % 360), support=float(score.max() / len(photos)))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("poses"); a.add_argument("images"); a.add_argument("out")
    a.add_argument("--lat", type=float, required=True); a.add_argument("--lon", type=float, required=True)
    a.add_argument("--radius", type=float, default=10); a.add_argument("--seed", type=int, default=0)
    a = a.parse_args()
    Path(a.out).write_text(json.dumps(place(a.poses, a.images, a.lat, a.lon, a.radius, a.seed), indent=1))

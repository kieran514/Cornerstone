"""A refined drive (whole_walk.py: right shape, but free to swing) set back on the ground: bent gently to the fused route, the street-map evidence and the laser heights.
place_drive.py TRIP REFINED.npz OUT.npz [scene folder]"""
import json, sys, types
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import numpy as np
from fuse_common import D, Drive, xy_of, ll_of


def bend(c2w, frame, node, z, h):
    """Cameras moved so that photos `node` come to z (east, north) and heights follow h, smoothly. Returns cameras and how much they were stretched."""
    import scenelib
    head = np.degrees(np.unwrap(np.arctan2(c2w[:, 0, 2], c2w[:, 1, 2]))); path = c2w[:, 0, 3] + 1j * c2w[:, 1, 3]; xy, yaw, s = scenelib.attach(path, head, np.searchsorted(frame, node), z, reach=30.0)
    a = np.radians(yaw - head); R = np.zeros((len(a), 3, 3)); R[:, 0, 0] = R[:, 1, 1] = np.cos(a); R[:, 0, 1], R[:, 1, 0], R[:, 2, 2] = np.sin(a), -np.sin(a), 1  # yaw grows clockwise
    N = c2w.copy(); N[:, :3, :3] = R @ c2w[:, :3, :3]; N[:, :2, 3] = xy; go = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]; w = np.exp(-0.5 * ((go[:, None] - go) / 40) ** 2); u = c2w[:, 2, 3] - c2w[0, 2, 3]
    N[:, 2, 3] = u + (w @ (h - u)) / w.sum(1); return N, s


if __name__ == "__main__":
    from fuse_solve import F, graph, roads_pull
    from vps.build_map import load_scene_frames
    t, src, out = int(sys.argv[1]), sys.argv[2], sys.argv[3]; N = Path(sys.argv[4]) if len(sys.argv) > 4 else D / f"map/trip{t:02d}"; fr, o = load_scene_frames(N); z = dict(np.load(src)); C, frame = z["c2w"], z["frame"]; d = Drive(t)
    q, e = np.load(F / f"trip{t:02d}.npz"), np.load(F / f"evidence_{t:02d}.npz"); m = np.isin(d.pick, frame); turn = np.degrees(np.unwrap(np.arctan2(C[:, 0, 2], C[:, 1, 2])))
    every = np.arange(frame[-1] + 1); path = np.interp(every, frame, C[:, 0, 3]) + 1j * np.interp(every, frame, C[:, 1, 3])
    one = types.SimpleNamespace(pick=d.pick[m], pxy=d.pxy[m], pyaw=d.pyaw[m], place=xy_of(q["ll"])[m], facing=q["yaw"][m], path=path, turn=np.interp(every, frame, turn), ruler=np.ones(len(path)), frame=d.frame, share=d.share, evidence=e["E"][m].astype(np.float32), grid=e["grid"], turns=e["turns"])
    p, yaw, s = graph({t: one}, np.zeros((0, 8)), road=roads_pull(), evidence=True)[t]
    la = ll_of(p); at = np.c_[(la[:, 1] - o["lon0"]) * o["kx"], (la[:, 0] - o["lat0"]) * o["ky"]]; h = np.array([f["t_c2w"][2] for f in fr]); C2, s = bend(C, frame, d.pick[m], at, h); z["c2w"], z["stretch"] = C2, z["stretch"] * s; np.savez(out, **z)
    mv = np.linalg.norm(C2[:, :3, 3] - C[:, :3, 3], axis=1); print(f"trip {t}: set back by {np.median(mv):.2f} m, at most {mv.max():.2f}; stretched {100*(s.min()-1):+.1f} to {100*(s.max()-1):+.1f}%")

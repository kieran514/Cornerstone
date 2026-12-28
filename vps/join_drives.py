"""Several drives, one map. Each drive is refined alone (whole_walk.py) and sits on Earth by its own GPS and street map, so two drives
of a street disagree by about 0.5 m. Here the new drive's photos are asked against the map so far (VPS); the answers tie the drives
together (tools/fuse_gps.py's solver, which drops answers that do not fit the movement), and the new drive joins the same S2 cells.
join_drives.py MAP_DIR SCENE_A WHOLE_A.npz SCENE_B WHOLE_B.npz ...     the first drive defines the map; each next one is bent to fit it
Writes WHOLE_joined.npz beside each later WHOLE. A drive that never meets the map is added where its own GPS and street map put it."""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
import cv2, numpy as np
EVERY, FRESH = 5.0, 25  # metres between photos asked; corners needed for a link (a wrong street reaches 20 about once in 360 photos)
head = lambda T: np.arctan2(T[..., 0, 2], T[..., 1, 2])


def ask(tiles, scene, z, every=EVERY):
    """Links (photo of the drive, x, y, yaw in the scene's metres, corners) from the map so far."""
    from vps.build_map import load_scene_frames
    fr, o = load_scene_frames(scene); by = {f["frame"]: f["path"] for f in fr}; C = z["c2w"]; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C[:, :2, 3], axis=0), axis=1))]; I = np.unique(np.searchsorted(s, np.arange(0, s[-1], every)).clip(0, len(C) - 1)); L = []; W = None
    for i in I:
        im = cv2.imread(str(by[int(z["frame"][i])])); W = im.shape[1]; g, T, n, _ = tiles.locate(im, o["lat0"] + C[i, 1, 3] / o["ky"], o["lon0"] + C[i, 0, 3] / o["kx"], np.degrees(2 * np.arctan(W / 2 / z["K"][0, 0])))
        if g is not None and n >= FRESH: L.append((i, (g[1] - o["lon0"]) * o["kx"], (g[0] - o["lat0"]) * o["ky"], head(T), g[2] - o["alt0"], n))
    return np.array(L).reshape(-1, 6), len(I)


def bend(C, L):
    """The drive's cameras moved smoothly so that they pass through the links; its own refined movement holds it stiff in between."""
    from fuse_gps import solve
    y = head(C); d = np.diff(C[:, :2, 3], axis=0); c, s = np.cos(y[:-1]), np.sin(y[:-1]); delta = np.c_[c * d[:, 0] - s * d[:, 1], s * d[:, 0] + c * d[:, 1]]; turn = (np.diff(y) + np.pi) % (2 * np.pi) - np.pi
    n = len(C); own = np.r_[[[0.0, 0]], d.cumsum(0)] + C[0, :2, 3]
    # links hang on one extra fixed photo in front: camera -1 at the scene's origin, facing north
    D, T = np.r_[[[own[0, 0], own[0, 1]]], delta], np.r_[y[0], turn]; links = np.c_[np.zeros(len(L)), L[:, 0] + 1, L[:, 1:4]]; x0 = np.c_[np.r_[[[0, 0]], own], np.r_[0, np.unwrap(y)], np.zeros(n + 1)]
    # the drive's own place on Earth, weakly (metres), so parts far from any link stay put
    x, soft = solve(D, T, np.zeros(n, bool), None, osm=np.r_[[[np.nan, np.nan]], own], links=links, x=x0, cutat=0, fixed=True); x = x[1:]; w = soft["links"]
    turned = x[:, 2] - np.unwrap(y); c, s = np.cos(turned), np.sin(turned); R = np.zeros((n, 3, 3)); R[:, 0, 0] = R[:, 1, 1] = c; R[:, 0, 1] = s; R[:, 1, 0] = -s; R[:, 2, 2] = 1; N = C.copy(); N[:, :3, :3] = R @ C[:, :3, :3]; N[:, :2, 3] = x[:, :2]
    k = np.flatnonzero(w > 0.3); i = L[k, 0].astype(int); dz = L[k, 4] - C[i, 2, 3]; far = abs(np.arange(n)[:, None] - i[None]); q = np.exp(-far / 40.0); N[:, 2, 3] += (q @ dz) / np.maximum(q.sum(1), 1e-9) * np.minimum(1, q.max(1) * 3) if len(k) else 0
    return N, np.exp(x[:, 3]), w


if __name__ == "__main__":
    import torch
    from vps.tiles import Tiles, pack
    torch.set_grad_enabled(False); out = Path(sys.argv[1]); a = [Path(p) for p in sys.argv[2:]]; assert len(a) % 2 == 0 and not (out / "index.json").exists(), "MAP_DIR must be new; give SCENE WHOLE pairs"
    for k, (scene, whole) in enumerate(zip(a[::2], a[1::2])):
        t = time.time()
        if k:
            z = dict(np.load(whole)); L, asked = ask(Tiles(out), scene, z)
            if len(L) >= 3:
                before = np.linalg.norm(z["c2w"][L[:, 0].astype(int), :2, 3] - L[:, 1:3], axis=1); N, s, w = bend(z["c2w"], L); after = np.linalg.norm(N[L[:, 0].astype(int), :2, 3] - L[:, 1:3], axis=1); ok = w > 0.3
                z["stretch"] = z["stretch"] * s; z["c2w"] = N; print(f"drive {k + 1}: {asked} photos asked, {len(L)} seen before, {(~ok).sum()} answers dropped | off from the map: {np.median(before[ok]):.2f} m -> {np.median(after[ok]):.2f} m | {time.time() - t:.0f} s", flush=True)
            else: print(f"drive {k + 1}: only {len(L)} of {asked} photos meet the map; added where its own route puts it", flush=True)
            whole = whole.with_name(whole.stem + "_joined.npz"); np.savez(whole, **z)
        pack(scene, whole, out, drive=f"d{k + 1}")

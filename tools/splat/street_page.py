"""Data for the walkable street page (tools/street.html). Everything shown is real: the stored corners, and photos the map and the splat never saw being placed.
street_page.py ask SCENE WHOLE.npz MAP POSES.npz OUT    matcher environment: corners.bin, path and queries -> OUT/street.json, OUT/q*.jpg
street_page.py splat SPLAT.pt OUT                       any torch: OUT/street.ply, metres around the street's middle"""
import json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent.parent; sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import numpy as np, torch


def ask(scene, whole, where, poses, out):
    import cv2
    from scipy.spatial import cKDTree
    from vps.build_map import load_scene_frames
    from vps.tiles import Tiles
    torch.set_grad_enabled(False); torch.cuda.set_per_process_memory_fraction(0.2); out.mkdir(parents=True, exist_ok=True); _, o = load_scene_frames(scene); z, p = np.load(whole), np.load(poses); C = np.linalg.inv(p["w2c"]); mid = C[:, :3, 3].mean(0); K = z["K"]; keys = np.array([int(str(n)[:6]) for n in p["names"]])
    tiles = Tiles(where); la, lo = o["lat0"] + mid[1] / o["ky"], o["lon0"] + mid[0] / o["kx"]; m = tiles.area(la, lo, 90.0); shift = np.array([(m.origin[1] - o["lon0"]) * o["kx"], (m.origin[0] - o["lat0"]) * o["ky"], m.origin[2] - o["alt0"]]) - mid
    X = m.X + shift; on = cKDTree(C[:, :2, 3] - mid[:2]).query(X[:, :2])[0] < 35; rows = np.full(len(X), -1); rows[on] = np.arange(on.sum()); d, i = cKDTree(p["xyz"] - mid).query(X[on]); col = np.where((d < 1.0)[:, None], p["rgb"][i], 190); np.c_[X[on]].astype("<f4").tofile(out / "corners.bin"); col.astype(np.uint8).tofile(out / "colours.bin"); Q = []
    for k in keys[np.linspace(12, len(keys) - 13, 7).astype(int)] + 2:  # between two keyframes, so in neither the map nor the splat
        f = scene / f"work/photos/{k:06d}.jpg"; im = cv2.imread(str(f)); s = time.time(); g = tiles.eyes.points(im); J = m.nearest(im); M = m.match(g, np.flatnonzero(np.isin(m.photo, J)), J[0], 1024); T, n = m.solve(g, M, K); ms = 1000 * (time.time() - s)
        if T is None: print(k, "not found"); continue
        u = g["keypoints"][0].cpu().numpy(); x = (m.X[M[:, 1]] - T[:3, 3]) @ T[:3, :3]; e = x @ K.T; ok = (np.linalg.norm(e[:, :2] / e[:, 2:] - u[M[:, 0]], axis=1) < 4) & (x[:, 2] > 0); keep = rows[M[:, 1]] >= 0; T[:3, 3] += shift; j = np.searchsorted(keys, k); near = (C[j - 1, :3, 3] + C[j, :3, 3]) / 2 - mid
        cv2.imwrite(str(out / f"q{len(Q)}.jpg"), cv2.resize(im, (960, 540), interpolation=cv2.INTER_AREA)); Q.append(dict(image=f"q{len(Q)}.jpg", ms=round(ms), agree=int(n), off=round(float(np.linalg.norm(T[:3, 3] - near)), 3), pose=T.round(5).tolist(), all=u[np.random.default_rng(0).permutation(len(u))[:500]].round(1).tolist(), uv=u[M[keep, 0]].round(1).tolist(), xyz=(m.X[M[keep, 1]] + shift).round(3).tolist(), ok=ok[keep].astype(int).tolist()))
        print(k, "corners", len(u), "matches", len(M), "agree", n, f"{ms:.0f} ms, {Q[-1]['off']*100:.0f} cm from the refined cameras either side")
    size = on.sum() * 39; (out / "street.json").write_text(json.dumps(dict(path=(C[:, :3, 3] - mid).round(3).tolist(), look=C[:, :3, 2].round(4).tolist(), views=[c.round(3).tolist() for c in (m.C[:, :3, 3] + shift) if np.linalg.norm(c[:2] - (C[:, :2, 3] - mid[:2]), axis=1).min() < 6], K=K.tolist(), corners=int(on.sum()), bytes=int(size), queries=Q))); print(int(on.sum()), "corners,", round(size / 1e6, 2), "MB")


def splat(pt, out):
    z = torch.load(pt, map_location="cpu", weights_only=False); q = {k: v.detach().numpy() for k, v in z.items() if k not in ("centre", "size")}; o = 1 / (1 + np.exp(-q["opacities"])); s = np.exp(q["scales"]) * z["size"]; keep = (o > 0.02) & (s.max(1) < 12) & np.isfinite(q["means"]).all(1); n = int(keep.sum()); x = q["means"][keep] * z["size"]
    A = np.c_[x, np.zeros((n, 3)), q["sh0"][keep, 0], q["shN"][keep].transpose(0, 2, 1).reshape(n, -1), q["opacities"][keep], np.log(s[keep]), q["quats"][keep]].astype("<f4")
    names = ["x", "y", "z", "nx", "ny", "nz", *[f"f_dc_{i}" for i in range(3)], *[f"f_rest_{i}" for i in range(45)], "opacity", *[f"scale_{i}" for i in range(3)], *[f"rot_{i}" for i in range(4)]]; assert A.shape[1] == len(names)
    with (out / "street.ply").open("wb") as f: f.write(("ply\nformat binary_little_endian 1.0\n" + f"element vertex {n}\n" + "".join(f"property float {k}\n" for k in names) + "end_header\n").encode()); f.write(A.tobytes())
    print(n, "of", len(o), "Gaussians,", round((out / "street.ply").stat().st_size / 1e6), "MB")


if __name__ == "__main__": ask(*map(Path, sys.argv[2:7])) if sys.argv[1] == "ask" else splat(Path(sys.argv[2]), Path(sys.argv[3]))

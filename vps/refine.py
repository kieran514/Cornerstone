"""Refine a walk's cameras with local search + BA (tools/splat/local_ba.py), one street block at a time, before building the VPS map.
Cameras start from the exported metric route and are softly held to it, so the result stays in the same coordinates.
python vps/refine.py SCENE OUT BLOCK...     writes OUT/block_XXX.npz: frame, c2w, K at photo size, depth correction per photo"""
import os, subprocess, sys, tempfile
from pathlib import Path
import cv2, numpy as np
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
from mapping_env import ba_python
from vps.build_map import load_scene_frames, scale_K, split_into_blocks
GAP = int(os.environ.get("GAP", 0))


def pose(f):
    T = np.eye(4); T[:3, :3], T[:3, 3] = f["R_c2w"], f["t_c2w"]; return T


def consistency(fr, c2w, Ks, stretch, gap=5, n=40):
    """Pixels between where a point should appear `gap` photos on and where optical flow finds it."""
    from vps.build_map import lift_patches_to_enu
    e = []
    for i in np.random.RandomState(0).randint(0, len(fr) - gap, n):
        j = i + gap; a, b = [cv2.imread(str(fr[k]["path"])) for k in (i, j)]; H, W = a.shape[:2]; g0, g1 = cv2.cvtColor(a, 6), cv2.cvtColor(b, 6)
        p = cv2.goodFeaturesToTrack(g0, 200, .01, 10)[:, 0]; f = dict(fr[i]); f["R_c2w"], f["t_c2w"], f["depth"] = c2w[i][:3, :3], c2w[i][:3, 3], fr[i]["depth"] * stretch[i]
        f["K_small"] = scale_K(Ks[i], (H, W), f["depth_img_hw"]); X, ok = lift_patches_to_enu(f, a, p); p, X = p[ok], X[ok]
        Y = (X - c2w[j][:3, 3]) @ c2w[j][:3, :3]; m = Y[:, 2] > 1; p, Y = p[m], Y[m]
        q = (Y[:, :2] / Y[:, 2:] * Ks[j][[0, 1], [0, 1]] + Ks[j][:2, 2]).astype(np.float32); m = (q > 5).all(1) & (q[:, 0] < W - 5) & (q[:, 1] < H - 5); p, q = p[m], q[m]
        if len(p) < 10: continue
        # flow found from the first photo alone (no help from the cameras), checked both ways
        r, s, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p[:, None], q[:, None].copy(), winSize=(31, 31), maxLevel=4, flags=4); u, t, _ = cv2.calcOpticalFlowPyrLK(g1, g0, r, None, winSize=(31, 31), maxLevel=4)
        good = (s[:, 0] == 1) & (t[:, 0] == 1) & (np.linalg.norm(u[:, 0] - p, axis=1) < 1); e += list(np.linalg.norm(r[good, 0] - q[good], axis=1))
    return (float(np.median(e)), float(np.percentile(e, 90))) if e else (0.0, 0.0)


if __name__ == "__main__":
    scene, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    frames, _ = load_scene_frames(scene); blocks = split_into_blocks(frames)
    for b in map(int, sys.argv[3:]) if len(sys.argv) > 3 else range(len(blocks)):
        fr = [frames[i] for i in blocks[b]]; mid = len(fr) // 2
        if GAP: fr = [f for i, f in enumerate(fr) if abs(i - mid) > GAP]  # for tests: these photos never help the cameras
        H, W = cv2.imread(str(fr[0]["path"])).shape[:2]
        c2w = np.stack([pose(f) for f in fr]); K = np.median([scale_K(f["K_small"], f["depth_img_hw"], (H, W)) for f in fr], 0); K[0, 0] = K[1, 1] = (K[0, 0] + K[1, 1]) / 2
        with tempfile.TemporaryDirectory(dir=out) as d:
            np.savez(f"{d}/init.npz", names=[f["path"].name for f in fr], w2c=np.linalg.inv(c2w), K=K, depth=np.stack([f["depth"] for f in fr]))
            r = subprocess.run([ba_python(), "-W", "ignore", str(ROOT / "tools/splat/local_ba.py"), str(fr[0]["path"].parent), f"{d}/init.npz", f"{d}/ba.npz"], capture_output=True, text=True)
            assert r.returncode == 0, r.stderr[-1500:]
            z = np.load(f"{d}/ba.npz"); new, K2, xyz = np.linalg.inv(z["w2c"]), z["K"][0], z["xyz"]
        s = []  # LoopMap's depth against the adjusted points in front of each camera
        for f, T in zip(fr, z["w2c"]):
            c = xyz @ T[:3, :3].T + T[:3, 3]; c = c[(c[:, 2] > 1) & (c[:, 2] < 28)]; q = c[:, :2] / c[:, 2:] * K2[0, 0] + K2[:2, 2]
            m = (q > 0).all(1) & (q[:, 0] < W) & (q[:, 1] < H); h, w = f["depth"].shape; q, c = q[m], c[m]
            v = np.log(c[:, 2] / f["depth"][(q[:, 1] * h / H).astype(int), (q[:, 0] * w / W).astype(int)]); v = v[abs(v) < .3]; s.append(np.exp(np.median(v)) if len(v) > 30 else np.nan)
        s = np.array(s); s = np.where(np.isfinite(s), s, np.nanmedian(s))
        np.savez(out / f"block_{b:03d}.npz", frame=[f["frame"] for f in fr], c2w=new, K=K2, stretch=s)
        o0, o1 = consistency(fr, c2w, [K] * len(fr), np.ones(len(fr))), consistency(fr, new, [K2] * len(fr), s)
        mv = np.linalg.norm(new[:, :3, 3] - c2w[:, :3, 3], axis=1)
        print(f"block {b:3d}: {len(fr)} photos | off by {o0[0]:.1f} -> {o1[0]:.1f} px (90%: {o0[1]:.0f} -> {o1[1]:.0f}) | cameras moved {np.median(mv):.2f} m, at most {mv.max():.2f} | focal {K[0,0]:.0f} -> {K2[0,0]:.0f} | depth x{s.min():.2f}-{s.max():.2f} | {r.stdout.strip().splitlines()[-1].split(' in ')[-1]}", flush=True)

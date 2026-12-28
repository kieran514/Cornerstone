"""LoopMap's movement between the three query photos of robust.py, from those three photos only (about 10 m apart). Up to scale.
burst_motion.py       in LoopMap's environment -> experiments/selfteach/robust/motion.npz
burst_motion.py table against the true movement"""
import os
import sys, time; sys.path[:0] = [".", "tools"]
from pathlib import Path
import cv2, numpy as np
V, OUT = (Path(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2]))) / "vps_ace/public"), Path("experiments/selfteach/robust/motion.npz")
if len(sys.argv) < 2:
    import torch
    from loopmap import LoopMapper, load_images
    mapper = LoopMapper.from_checkpoint(os.path.join(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2])), "model.safetensors"), device="cuda", accelerate="low_vram"); out = {}; ms = []
    for s in (900, 2200, 4700, 6000):
        for c in ("clear", "rain", "snow", "night", "nightlit"):
            f = sorted((V / f"boreas_{s}/test_{c}/rgb").iterdir())
            for n in range(2, len(f)):
                torch.cuda.synchronize(); t = time.time(); r = mapper.loop(load_images(f[n - 2 : n + 1]), max_steps=6, adaptive_stopping=False).primary; P = r.camera_to_world.double().cpu().numpy().reshape(-1, 4, 4); ms.append(time.time() - t); out[f"{s}_{c}_{n}"] = np.linalg.inv(P[2]) @ P
    np.savez(OUT, **out); print(len(out), "bursts, median %.2f s, %.1f GiB" % (np.median(ms), torch.cuda.max_memory_reserved() / 2**30))
else:
    z = np.load(OUT); ang = lambda R: np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    for c in ("clear", "rain", "snow", "night", "nightlit"):
        e = []
        for k in z:
            s, d, n = k.split("_"); n = int(n)
            if d != c: continue
            T = [np.loadtxt(p) for p in sorted((V / f"boreas_{s}/test_{'night' if c == 'nightlit' else c}/poses").iterdir())[n - 2 : n + 1]]; G = np.linalg.inv(T[2]) @ np.stack(T); P = z[k]; a, b = P[:2, :3, 3], G[:2, :3, 3]; m = (a * b).sum() / (a * a).sum(); e.append([max(ang(P[i, :3, :3].T @ G[i, :3, :3]) for i in (0, 1)), np.degrees(np.arccos(np.clip(a[0] @ b[0] / np.linalg.norm(a[0]) / np.linalg.norm(b[0]), -1, 1))), np.linalg.norm(m * a - b, axis=1).max(), np.linalg.norm(b[0]) / np.linalg.norm(a[0])])
        e = np.array(e); print(f"{c:9s} {len(e)} bursts | turning off {np.median(e[:,0]):.2f} deg (90%: {np.percentile(e[:,0],90):.2f}) | direction off {np.median(e[:,1]):.2f} deg (90%: {np.percentile(e[:,1],90):.2f}) | places off, best scale: {100*np.median(e[:,2]):.0f} cm (90%: {100*np.percentile(e[:,2],90):.0f}) | metres per unit {np.median(e[:,3]):.2f}, spread {100*np.std(np.log(np.maximum(e[:,3],1e-6))):.0f}%")

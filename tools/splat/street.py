"""A stretch of a refined walk as input for train.py: photos, cameras in metres and coloured starting points from LoopMap's depth.
street.py SCENE WHOLE.npz FROM_M TO_M OUT   -> OUT/images/*.jpg, OUT/poses.npz (needs PYTHONPATH=.:tools)"""
import sys
from pathlib import Path
import cv2, numpy as np
from vps.build_map import load_scene_frames, scale_K
scene, whole, a, b, out = Path(sys.argv[1]), np.load(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), Path(sys.argv[5])
C = whole["c2w"]; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C[:, :2, 3], axis=0), axis=1))]; I = np.flatnonzero((s >= a) & (s <= b)); r = np.random.default_rng(0)
frames, _ = load_scene_frames(scene); by = {int(f["frame"]): f for f in frames}; (out / "images").mkdir(parents=True, exist_ok=True); K = whole["K"]; names, w2c, X, col = [], [], [], []
for i in I:
    k = int(whole["frame"][i]); f = by[k]; im = cv2.imread(str(scene / f"work/photos/{k:06d}.jpg")); H, W = im.shape[:2]; n = f"{k:06d}.jpg"; cv2.imwrite(str(out / "images" / n), im, [cv2.IMWRITE_JPEG_QUALITY, 96])
    names.append(n); w2c.append(np.linalg.inv(C[i])); d = f["depth"] * whole["stretch"][i]; h, w = d.shape; edge = cv2.dilate(d, np.ones((3, 3))) / cv2.erode(d, np.ones((3, 3))).clip(1e-3) > 1.08
    v, u = np.nonzero(~edge & (d > 0.5) & (d < 45)); q = r.choice(len(u), min(3000, len(u)), replace=False); u, v = u[q], v[q]; p = np.c_[(u + .5) * W / w, (v + .5) * H / h, np.ones(len(u))]
    c = im[p[:, 1].astype(int).clip(0, H - 1), p[:, 0].astype(int).clip(0, W - 1), ::-1]; X.append((p @ np.linalg.inv(K).T * d[v, u, None]) @ C[i, :3, :3].T + C[i, :3, 3]); col.append(c)
X, col = np.concatenate(X), np.concatenate(col); _, one = np.unique(np.floor(X / 0.08).astype(int), axis=0, return_index=True); X, col = X[one], col[one]
np.savez(out / "poses.npz", names=names, w2c=np.stack(w2c), K=np.repeat(K[None], len(names), 0), xyz=X, rgb=col); print(len(names), "photos,", len(X), "points,", f"{s[I[-1]]-s[I[0]]:.0f} m", X.min(0).round(1), X.max(0).round(1))

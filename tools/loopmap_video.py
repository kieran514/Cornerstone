"""LoopMap over a folder of photos, in LoopMap's own environment (see run_video.py).
loopmap_video.py PHOTOS_DIR OUT_DIR CHECKPOINT STRIDE full|live"""
import os, sys, time, numpy as np, torch
from pathlib import Path
from loopmap import LoopMapper, load_images

src, out, ckpt, stride, mode = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]), sys.argv[5]
SIZE, SHARED, STEPS = (90, 20, 6) if mode == "full" else (16, 8, 2)
files = sorted(src.glob("*.jpg"))
if mode == "full":
    # KITTI's wide photos (512 x 160) fit 90 at a time on 12 GB. Taller photos have more pixels:
    # keep the pixels per window the same instead.
    h, w = load_images(files[:1]).shape[-2:]
    SIZE = min(SIZE, max(16, int(SIZE * 512 * 160 / (h * w))))
    SIZE = min(SIZE, int(os.environ.get("LOOPMAP_WINDOW", SIZE)))  # fewer at once when the GPU is shared
    SHARED = min(SHARED, max(8, round(SIZE * 20 / 90)))
    print(f"   photos {w} x {h}: windows of {SIZE}, {SHARED} shared", flush=True)
keys = np.arange(0, len(files), stride)
if keys[-1] != len(files) - 1:
    keys = np.r_[keys, len(files) - 1]
starts = list(range(0, max(len(keys) - SHARED, 1), SIZE - SHARED))
out.mkdir(parents=True, exist_ok=True)
mapper = LoopMapper.from_checkpoint(ckpt, device="cuda", accelerate="low_vram")
t0 = time.time()
for c, s in enumerate(starts):
    path = out / f"chunk_{c:03}.npz"
    if not path.exists():
        k = keys[s : s + SIZE]
        r = mapper.loop(load_images([files[i] for i in k]), max_steps=STEPS, adaptive_stopping=False).primary
        pose = r.camera_to_world.float().cpu().numpy().reshape(-1, 4, 4)
        depth = r.depth.float().cpu().numpy().reshape(len(k), *r.depth.shape[-2:])
        K = r.intrinsics.float().cpu().numpy().reshape(-1, 3, 3)
        assert np.isfinite(pose).all() and np.isfinite(depth).all()
        np.savez(path, frames=k, poses=pose, depth=depth[:, 2::4, 2::4], K=K, size=depth.shape[1:])
    print(f"   LoopMap window {c + 1} of {len(starts)}, {time.time() - t0:.0f} s", flush=True)
print(f"   peak GPU memory {torch.cuda.max_memory_reserved() / 2**30:.1f} GiB", flush=True)

"""Light LoopMap: smaller photos and 4 passes (the settings DMap uses), all at once up to 100 photos,
else in windows of 100 that share 20, joined by loopmap_chain.py,
saved as a start for local_ba.py. Needs an environment where Triton works. loopmap_light.py IMAGES CHECKPOINT OUT.npz [MODE]
MODE: balanced (fast, needs Triton) or low_vram"""
import sys, time, numpy as np, torch
from pathlib import Path
from PIL import Image
from loopmap import LoopMapper, load_images
from windows import join, windows

images, ckpt, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
files = sorted(images.glob("*.jpg"))
W, H = Image.open(files[0]).size
# about 676 patches of 16 pixels per photo, whatever its shape
side = int(round(16 * (676 * max(W, H) / min(W, H)) ** 0.5 / 16) * 16)
passes, mode = 4, sys.argv[4] if len(sys.argv) > 4 else "balanced"
import triton  # fail here rather than fall back to slow code without a word
t = time.time()
mapper = LoopMapper.from_checkpoint(ckpt, device="cuda", accelerate=mode)
assert mapper.model.accelerated_inference is not None
im = load_images(files, long_side=side); t1 = time.time()
parts, K = [], []
for a, b in windows(len(files)):
    r = mapper.loop(im[a:b], max_steps=passes, adaptive_stopping=False).primary
    parts.append((a, r.camera_to_world.float().cpu().numpy().reshape(-1, 4, 4).astype(float), r.depth.float().cpu().numpy().reshape(b - a, *r.depth.shape[-2:])))
    K.append(r.intrinsics.float().cpu().numpy().reshape(-1, 3, 3))
    del r
c2w, depth = join(parts)
K = np.concatenate(K)
assert np.isfinite(c2w).all() and np.isfinite(depth).all()
f = np.median(K[:, 0, 0]) / depth.shape[2] * W
np.savez(out, names=[p.name for p in files], w2c=np.linalg.inv(c2w), K=np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]]), depth=depth.astype(np.float16))
print(f"{len(files)} photos at {im.shape[-1]} x {im.shape[-2]}, {passes} passes, {len(parts)} windows: load {t1 - t:.0f} s, LoopMap {time.time() - t1:.0f} s, {torch.cuda.max_memory_reserved() / 2**30:.1f} GiB")

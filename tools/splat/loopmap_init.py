"""LoopMap windows (tools/loopmap_video.py, stride 1) joined into one start for local_ba.py.
loopmap_init.py IMAGES CHUNKS OUT.npz"""
import sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).parents[1]))
from loopmap_chain import chain

images, chunks, out = map(Path, sys.argv[1:4])
names = sorted(f.name for f in images.glob("*.jpg"))
motion = out.with_name(out.stem + "_motion.npz")
chain("video", chunks, motion)
m = np.load(motion)
assert len(m["keyframes"]) == len(names), "stride 1 expected"
parts = [dict(np.load(f)) for f in sorted(chunks.glob("chunk_*.npz"))]
depth, f = [], []
for i, c, s in zip(m["keyframes"], m["chunk"], m["scale"]):
    p = parts[c]; k = np.searchsorted(p["frames"], i)
    depth.append(p["depth"][k] * s); f.append(p["K"][k][0, 0] / p["size"][1])
h, w = cv2.imread(str(images / names[0])).shape[:2]
f = np.median(f) * w
np.savez(out, names=names, w2c=np.linalg.inv(m["poses"]), K=np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]]), depth=np.array(depth, np.float32))

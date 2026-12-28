"""FastForward's idea without its (unreleased) network: LoopMap sees the new photo together with N mapped photos in one pass; the known
cameras of the mapped ones turn its answer into metres. The mapped photos are the same rough-GPS picks as nearby.py's "gps" ones (spread
evenly within 25 m). python vps/joint.py WEIGHTS N BLOCK...   every 4th new photo. Run in an environment where LoopMap and Triton work."""
import sys, time, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
import numpy as np, torch, triton
from PIL import Image
from loopmap import LoopMapper, load_images
from vps.kitti_revisit import OUT, mean_rot, result
mapper = LoopMapper.from_checkpoint(sys.argv[1], device="cuda", accelerate="balanced"); N = int(sys.argv[2])
for b in sys.argv[3:]:
    D = OUT / b; t, m = np.load(D / "truth.npz"), np.load(D / "map.npz"); C = m["c2w"]; rng = np.random.default_rng(int(b[-4:])); names, poses, ms = [], [], []
    for q, n in enumerate(t["query_names"]):
        shift = rng.normal(0, 7, 2)
        if q % 4: continue
        near = np.linalg.norm(C[:, :2, 3] - t["query"][q, :2, 3] - shift, axis=1); near = np.flatnonzero(near < max(25, np.sort(near)[20])); I = np.unique(near[np.linspace(0, len(near) - 1, N + 2).round().astype(int)[1:-1]])
        files = [D / "query/rgb" / str(n)] + [D / "map/rgb" / str(t["map_names"][i]) for i in I]; W, H = Image.open(files[0]).size; side = int(round(16 * (1024 * W / H) ** 0.5 / 16) * 16)
        torch.cuda.synchronize(); s = time.time(); r = mapper.loop(load_images(files, long_side=side), max_steps=6, adaptive_stopping=False).primary; P = r.camera_to_world.float().cpu().numpy().reshape(-1, 4, 4).astype(float); ms.append(1000 * (time.time() - s))
        A, B = P[1:], C[I]; R = mean_rot(B[:, :3, :3] @ A[:, :3, :3].transpose(0, 2, 1)); a = A[:, :3, 3] @ R.T; a0, b0 = a.mean(0), B[:, :3, 3].mean(0); k = ((a - a0) * (B[:, :3, 3] - b0)).sum() / ((a - a0) ** 2).sum()
        T = np.eye(4); T[:3, :3] = R @ P[0, :3, :3]; T[:3, 3] = k * (R @ P[0, :3, 3] - a0) + b0; names.append(str(n)); poses.append(T)
    result(b, f"joint{N}", names, poses, ms, dict(mb=sum(f.stat().st_size for f in (D / "map/rgb").glob("*.jpg")) / 1e6, build=0)); print(b, len(names), "photos", round(np.median(ms)), "ms", f"{torch.cuda.max_memory_reserved() / 2**30:.1f} GiB", flush=True)

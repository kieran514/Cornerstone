"""joint.py made faster: DMap's LoopMap wrapper, fewer passes, smaller photos. python vps/joint_fast.py BLOCK...  -> pt_{easy,far}_lm{passes}x{patches}
The conditions and rough positions are those of patches.py. Every STEP-th (8) new photo. PROFILE=1: only time where a run goes."""
import os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
import numpy as np, torch
from PIL import Image
from loopmap import load_images
from dmap.matcher.backends import loopmap as backend, numerics
from vps.kitti_revisit import OUT, mean_rot, result
STEP, KINDS = int(os.environ.get("STEP", 8)), ((4, 676), (2, 676), (1, 676), (2, 300))
net = backend.LoopMap(os.path.join(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2])), "splat/weights/loopmap.safetensors"), numerics=("lean",)); assert net.fused


def run(files, passes, patches):
    W, H = Image.open(files[0]).size; side = int(round(16 * (patches * W / H) ** 0.5 / 16) * 16); backend.PASSES = passes; torch.cuda.synchronize(); s = time.time()
    im = load_images(files, long_side=side); s1 = time.time(); _, g = net.run(im); P = g.world_from_cam.float().cpu().numpy().astype(float); return P, 1000 * (time.time() - s1), 1000 * (s1 - s)


def place(P, C):
    B = np.eye(4)[None].repeat(len(P), 0); B[:, :3] = P[:, :3]; A = B[1:]; R = mean_rot(C[:, :3, :3] @ A[:, :3, :3].transpose(0, 2, 1)); a = A[:, :3, 3] @ R.T; a0, b0 = a.mean(0), C[:, :3, 3].mean(0); k = ((a - a0) * (C[:, :3, 3] - b0)).sum() / ((a - a0) ** 2).sum()
    T = np.eye(4); T[:3, :3] = R @ B[0, :3, :3]; T[:3, 3] = k * (R @ B[0, :3, 3] - a0) + b0; return T


for b in sys.argv[1:]:
    D = OUT / b; t, C = np.load(D / "truth.npz"), np.load(D / "map.npz")["c2w"]; rng = np.random.default_rng(int(b[-4:])); P, T, Q = {}, {}, {}; s0 = time.time()
    if "PROFILE" in os.environ:
        f = [D / "query/rgb" / str(t["query_names"][0])] + [D / "map/rgb" / str(t["map_names"][i]) for i in range(5, 50, 5)]; run(f, 4, 676); spent = dict(inside=0.0); old = numerics.lean_global
        def timed(*a, **k): torch.cuda.synchronize(); s = time.time(); r = old(*a, **k); torch.cuda.synchronize(); spent["inside"] += time.time() - s; return r
        numerics.lean_global = timed
        for n in (2, 4, 10):
            for p in (1, 2, 4): spent["inside"] = 0; _, ms, load = run(f[:n], p, 676); print(f"{n} photos, {p} passes: {ms:.0f} ms, between-photo attention {1000*spent['inside']:.0f} ms, reading photos {load:.0f} ms", flush=True)
        sys.exit()
    for q, n in enumerate(t["query_names"]):
        shift = rng.normal(0, 7, 2); true = np.linalg.norm(t["map"][:, :3, 3] - t["query"][q, :3, 3], axis=1)
        if q % STEP or true.min() > 5: continue
        for cond in ("easy", "far"):
            far = np.linalg.norm(C[:, :2, 3] - t["query"][q, :2, 3] - shift, axis=1); usable = true > 10 if cond == "far" else true > -1; near = np.flatnonzero(usable & (far < 25)); near = near if len(near) > 8 else np.sort(np.flatnonzero(usable)[np.argsort(far[usable])[:20]]); I = np.unique(near[np.linspace(0, len(near) - 1, 11).round().astype(int)[1:-1]])
            files = [D / "query/rgb" / str(n)] + [D / "map/rgb" / str(t["map_names"][i]) for i in I]
            for p, s in KINDS: W, ms, _ = run(files, p, s); k = f"pt_{cond}_lm{p}x{s}"; P.setdefault(k, []).append(place(W, C[I])); T.setdefault(k, []).append(ms); Q.setdefault(k, []).append(str(n))
    for k in P: result(b, k, Q[k], P[k], T[k], dict(mb=0, build=0))
    print(b, len(Q[k]), "photos", round(time.time() - s0), "s", f"{torch.cuda.max_memory_reserved() / 2**30:.1f} GiB", flush=True)

"""Relocalise held-out photos from the saved map files only, as localize.py does.
python vps/check_map.py saved SCENE MAP     the photos build_map.py held out; block picked by GPS that is 15 m off; right and assumed field of view
python vps/check_map.py gap SCENE BLOCK...  retrain a block without one 5 s stretch in its middle, test on that stretch (no neighbours seconds away)"""
import argparse, json, math, os, random, sys, tempfile
from pathlib import Path
import cv2, numpy as np, torch
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
from vps.build_map import apply_refined, load_scene_frames, pose_errors, scale_K, split_into_blocks, train_block
from vps.localize import localize_one
from vps.model import FeatureBackbone

BA = Path(os.environ["BA"]) if "BA" in os.environ else None  # refined cameras from vps/refine.py
what, scene = sys.argv[1], Path(sys.argv[2]); frames, origin = load_scene_frames(scene); blocks = split_into_blocks(frames); rng = np.random.RandomState(0)
net = FeatureBackbone("dinov2").to("cuda")
W = cv2.imread(str(frames[0]["path"])).shape[1]
true_fov = lambda f: math.degrees(2 * math.atan(f["depth_img_hw"][1] / 2 / f["K_small"][0, 0]))


def score(pick, index, folder, name, fov=None):
    t, r, ms = [], [], []
    for f in pick:
        a = rng.uniform(0, 2 * np.pi); lat, lon = f["lat"] + 15 * math.sin(a) / origin["ky"], f["lon"] + 15 * math.cos(a) / origin["kx"]
        q = localize_one(f["path"], index, folder, net, lat, lon, 60.0, fov or true_fov(f), "cuda"); ms.append(q["ms"])
        e = pose_errors(q["R_c2w"], q["t_c2w"], f["R_c2w"], f["t_c2w"]) if q["ok"] else (999, 180); t.append(e[0]); r.append(e[1])
    t, r = np.array(t), np.array(r)
    print(f"{name}: {len(t)} photos | median {np.median(t):.2f} m, {np.median(r):.1f} deg | within 0.25/0.5/1/3 m " + "/".join(f"{100*np.mean((t<d)&(r<5)):.0f}" for d in (.25, .5, 1, 3)) + f"% | failed or over 10 m {100*np.mean(t>10):.0f}% | {np.median(ms):.0f} ms", flush=True)


if what == "saved":
    folder = Path(sys.argv[3]); index = json.loads((folder / "index.json").read_text())
    held = [[b[i] for i in range(4, len(b), 8)] for b in blocks]; seen = {b[i] for b in blocks for i in range(len(b)) if i % 8 != 4}
    clean = sorted({i for h in held for i in h} - seen)  # overlapping blocks: held out of one may be training in the other
    if BA:  # judge each photo by the refined camera of a block that held it out
        for b, h in zip(range(len(blocks)), held):
            r = apply_refined([frames[i] for i in blocks[b]], BA / f"block_{b:03d}.npz")
            for n, i in enumerate(blocks[b]):
                if i in h: frames[i] = dict(r[n])
    pick = [frames[i] for i in rng.choice(clean, min(150, len(clean)), replace=False)]
    print("field of view of this video: median %.1f deg" % np.median([true_fov(f) for f in frames]))
    score(pick, index, folder, "right field of view"); score(pick, index, folder, "localize.py's default, 68 deg", 68.0)
else:
    args = argparse.Namespace(holdout=0, aug_copies=3, long_side=518, dim=256, slots=256, layers=2, lr=float(os.environ.get('LR', 3e-3)), steps=2500, batch_patches=1024)
    for b in map(int, sys.argv[3:]):
        random.seed(0); np.random.seed(0); torch.manual_seed(0)
        fr = [frames[i] for i in blocks[b]]; fr = apply_refined(fr, BA / f'block_{b:03d}.npz') if BA else fr; mid = len(fr) // 2; g = int(os.environ.get('GAP', 6)); gap = range(mid - g, mid + g + 1)
        payload, meta = train_block([f for i, f in enumerate(fr) if i not in gap], net, origin, args, "cuda")
        with tempfile.TemporaryDirectory(dir=ROOT / "out") as d:
            torch.save(payload, Path(d) / "b.pt"); meta["file"] = "b.pt"
            score([fr[i] for i in gap], dict(blocks=[meta], origin=origin), Path(d), f"block {b}, {(2 * g + 1) * .4:.0f} s stretch never seen")

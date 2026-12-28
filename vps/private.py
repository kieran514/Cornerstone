"""Two ways to make the corner map give away less, and what they cost. Lightglue environment.
python vps/private.py masks BLOCK...    find people and vehicles in the mapped photos (Mask R-CNN / Faster R-CNN, COCO) -> BLOCK/private_boxes.npz
python vps/private.py test BLOCK...     -> prv_{easy|far}_{MAP}; the map is chosen ONCE, before any new photo is seen, and nothing else is used
MAP: all every corner of every photo; d{G}k{K}: one photo every G m, its K most repeated corners spread over the view; suffix s: none inside a
person or vehicle box (5 pixels wider). Matching: up to 9 of the kept photos within 25 m, one pass."""
import os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
import cv2, numpy as np, torch
from vps.kitti_revisit import OUT, result
STEP = int(os.environ.get("STEP", 2)); MAPS = [("all", 0, 0, 0), ("alls", 0, 0, 1)] + [(f"d{g}k{k}" + "s" * s, g, k, s) for g, k in ((5, 1024), (5, 512), (5, 256), (10, 512), (10, 256), (20, 1024), (20, 512), (20, 256)) for s in (0, 1)]
HIDE = {1: "person", 2: "bicycle", 3: "car", 4: "motorcycle", 6: "bus", 8: "truck"}


def masks(names):
    from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
    net = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.COCO_V1, min_size=600, max_size=2000).eval().cuda()
    for b in names:
        D = OUT / b; t = np.load(D / "truth.npz"); rows = []
        for i, n in enumerate(t["map_names"]):
            r = net([torch.from_numpy(cv2.imread(str(D / "map/rgb" / str(n)))[..., ::-1].copy()).permute(2, 0, 1).float().cuda() / 255])[0]
            for box, l, s in zip(r["boxes"].cpu().numpy(), r["labels"].cpu().numpy(), r["scores"].cpu().numpy()):
                if l in HIDE and s > 0.3: rows.append([i, l, s, *box])
        np.savez(D / "private_boxes.npz", rows=np.array(rows).reshape(-1, 7)); print(b, len(t["map_names"]), "photos,", len(rows), "people and vehicles", flush=True)


def test(names):
    from vps.nearby import Eyes, pose
    from vps.patches import Map
    eyes = Eyes()
    for b in names:
        D = OUT / b; m = Map(D, eyes); t, C = m.t, m.C; walked = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C[:, :2, 3], axis=0), axis=1))]; rows = np.load(D / "private_boxes.npz")["rows"]; hid = []
        for i, f in enumerate(m.F):
            h = np.zeros(len(f), bool)
            for r in rows[rows[:, 0] == i]: h |= (f[:, 0] > r[3] - 5) & (f[:, 0] < r[5] + 5) & (f[:, 1] > r[4] - 5) & (f[:, 1] < r[6] + 5)
            hid.append(h)
        plain, sizes, maps = m.X, {}, {}
        for name, g, k, safe in MAPS:
            keep = np.arange(len(C)) if g == 0 else np.unique(np.searchsorted(walked, np.arange(g / 2, walked[-1], g)).clip(0, len(C) - 1)); X = {}
            for i in keep:
                x = plain[i].copy()
                if safe: x[hid[i]] = np.nan
                ok = np.flatnonzero(np.isfinite(x[:, 0]))
                if k and len(ok) > k:
                    s = (m.S[i] + m.R[i])[ok]; o = np.argsort(-s); cell = (np.floor(m.F[i][ok[o]] / 40) @ [1000, 1]).astype(int); by = np.argsort(cell, kind="stable"); at = np.r_[0, np.flatnonzero(np.diff(cell[by])) + 1]; rank = np.empty(len(o), int); rank[by] = np.arange(len(o)) - np.repeat(at, np.diff(np.r_[at, len(o)])); drop = np.setdiff1d(ok, ok[o[np.argsort(rank, kind="stable")[:k]]]); x[drop] = np.nan
                X[i] = x
            maps[name] = (keep, X); sizes[name] = sum(np.isfinite(x[:, 0]).sum() for x in X.values()) * 266 / 1e6
        P, T, Q = {}, {}, {}; rng = np.random.default_rng(int(b[-4:]))
        for q, n in enumerate(t["query_names"]):
            shift = rng.normal(0, 7, 2); true = np.linalg.norm(t["map"][:, :3, 3] - t["query"][q, :3, 3], axis=1)
            if q % STEP or true.min() > 5: continue
            im = cv2.imread(str(D / "query/rgb" / str(n))); g = eyes.points(im); kp = g["keypoints"][0].cpu().numpy(); look = (m.L @ eyes.look(im)).cpu().numpy(); d = np.linalg.norm(C[:, :2, 3] - t["query"][q, :2, 3] - shift, axis=1)
            for cond in ("easy", "far"):
                for name, (keep, X) in maps.items():
                    K = keep[true[keep] > 10] if cond == "far" else keep; near = K[d[K] < 25]; near = near if len(near) > 1 else K[np.argsort(d[K])[:2]]; near = np.sort(near); ref = near[look[near].argmax()]; I = near if len(near) <= 9 else np.unique(np.r_[ref, near[np.linspace(0, len(near) - 1, 10).round().astype(int)[1:-1]]]); m.X = X; s = time.time()
                    e, x = m.choose(I, ref, "rep", 1024, rng); M = eyes.match(g, e) if len(x) > 8 else np.zeros((0, 2), int); k = f"prv_{cond}_{name}"; P.setdefault(k, []).append(pose(kp[M[:, 0]].astype(float), x[M[:, 1]].astype(float), m.K)); T.setdefault(k, []).append(1000 * (time.time() - s)); Q.setdefault(k, []).append(str(n))
        for k in P: result(b, k, Q[k], P[k], T[k], dict(mb=sizes[k.split("_")[2]], build=0))
        print(f"{b}: {len(Q[k])} photos, {100*np.concatenate(hid).mean():.0f}% of corners on people or vehicles, map MB " + ", ".join(f"{k} {v:.2f}" for k, v in sizes.items()), flush=True)


if __name__ == "__main__": torch.set_grad_enabled(False); (masks if sys.argv[1] == "masks" else test)(sys.argv[2:])

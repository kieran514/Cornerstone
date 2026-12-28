"""Summer map against new photos in clear weather, night, rain and snow (vps/boreas_weather.py): the corner map, ACE and ACE-G.
weather.py ours SCENE...        lightglue environment (after public.py depth) -> SCENE/res_{METHOD}_{CONDITION}.npz
weather.py ace NAME SCENE...    ACE environment, NAME acec or acegc (positions centred per stretch: ACE computes in half precision), trained by tools/run_ace.sh
weather.py table SCENE...       position error in metres of the drives' shared GPS frame; "steady offset removed": one 3D shift per stretch, condition and method
nightlit: the night photos brightened (99th percentile to white, gamma 0.45), the same for everyone.
Nobody gets a rough GPS here: every method is only told which 120 m stretch it is. ours: full = every corner; small = one photo every 5 m, 256 corners each,
none on people or vehicles; "9" = nine separate passes instead of one."""
import os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
import cv2, numpy as np
from vps.public import split
CONDITIONS = ("clear", "night", "nightlit", "rain", "snow"); ACE = (Path(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2]))) / "vps_ace")
bad = np.full((4, 4), np.nan)


def ours(scenes):
    import torch
    from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
    from vps.nearby import Eyes, pose
    from vps.patches import Map, repeats
    from vps.private import HIDE
    from vps.public import part, fewer
    torch.set_grad_enabled(False); eyes = Eyes(); find = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.COCO_V1, min_size=600, max_size=2000).eval().cuda()
    for S in scenes:
        z = np.load(S / "corner_map/depth.npz"); f, P, K, wh = split(S, "train"); I = z["index"]; m = Map.__new__(Map); m.eyes, m.C, m.wh, m.K = eyes, P[I], wh, K[0]; m.G, L, m.F, full, m.S, hid = [], [], [], [], [], []; s = time.time()
        for n, i in enumerate(I):
            im = cv2.imread(str(f[i])); g = eyes.points(im); m.G.append(g); L.append(eyes.look(im)); p = g["keypoints"][0].cpu().numpy(); d = z["depth"][n]; H, W = d.shape; q = d[(p[:, 1] * H / wh[1]).astype(int).clip(0, H - 1), (p[:, 0] * W / wh[0]).astype(int).clip(0, W - 1)]
            x = (np.c_[p, np.ones(len(p))] @ np.linalg.inv(K[i]).T * q[:, None]) @ P[i][:3, :3].T + P[i][:3, 3]; x[~((q > 1) & (q < 60))] = np.nan; m.F.append(p); full.append(x); m.S.append(g["keypoint_scores"][0].cpu().numpy()); h = np.zeros(len(p), bool)
            r = find([torch.from_numpy(im[..., ::-1].copy()).permute(2, 0, 1).float().cuda() / 255])[0]
            for b, l, c in zip(r["boxes"].cpu().numpy(), r["labels"].cpu().numpy(), r["scores"].cpu().numpy()):
                if l in HIDE and c > 0.3: h |= (p[:, 0] > b[0] - 5) & (p[:, 0] < b[2] + 5) & (p[:, 1] > b[1] - 5) & (p[:, 1] < b[3] + 5)
            hid.append(h)
        m.L = torch.stack(L); m.R = repeats(m.F, [g["descriptors"][0] for g in m.G], full, m.C, m.K, wh); m.X = [np.where(h[:, None], np.nan, x) for x, h in zip(full, hid)]; small = {i: fewer(m, i, 256) for i in range(2, len(I), 5)}; mb = [sum(np.isfinite(x[:, 0]).sum() for x in X) * 266 / 1e6 for X in (full, small.values())]; made = time.time() - s; rng = np.random.default_rng(0)
        for c in CONDITIONS:
            t, T, K2, _ = split(S, f"test_{c}"); out = {k: [] for k in ("full", "full9", "small", "small9")}; ms = {k: [] for k in out}
            for n, file in enumerate(t):
                im = cv2.imread(str(file)); torch.cuda.synchronize(); s = time.time(); g = eyes.points(im); kp = g["keypoints"][0].cpu().numpy(); order = np.argsort(-(m.L @ eyes.look(im)).cpu().numpy()); base = time.time() - s
                for k in out:
                    s = time.time(); X = small if k[:5] == "small" else full; m.X, J = X, []
                    for i in order:
                        if (X is full or i in small) and all(abs(i - j) >= 3 for j in J): J.append(i)
                        if len(J) == 9: break
                    if k[-1] == "9": M = [(eyes.match(g, part(m, i)), X[i][np.isfinite(X[i][:, 0])]) for i in J]
                    else: e, x = m.choose(np.array(J), J[0], "rep", 1024, rng); M = [(eyes.match(g, e), x)] if len(x) > 8 else []
                    u = np.concatenate([np.zeros((0, 2)), *[kp[a[:, 0]] for a, _ in M]]); x = np.concatenate([np.zeros((0, 3)), *[x[a[:, 1]] for a, x in M]]); r = pose(u.astype(float), x.astype(float), K2[n]); out[k].append(bad if r is None else r); ms[k].append(1000 * (base + time.time() - s))
            for k in out: np.savez(S / f"res_{k}_{c}.npz", P=np.stack(out[k]), T=T, ms=ms[k], mb=mb[k[:5] == "small"], build=made + float(z["seconds"]))
        print(S.name, "corners built in %.0f s, LoopMap %.0f s" % (made, float(z["seconds"])), flush=True)


def ace(name, scenes):
    import json, tempfile
    from vps.ace_map import Localiser
    tmp = Path(tempfile.mkdtemp()); B = []; O = ACE / "public/ace_out"
    for i, S in enumerate(scenes):
        F = [k for k in ("head", "map") if (O / f"{name}-{S.name}_{k}.pt").exists()]; [os.symlink(O / f"{name}-{S.name}_{k}.pt", tmp / f"block_{i:03d}_{k}.pt") for k in F]; B.append(dict(id=i, files=F, center=np.load(S / "center.npy").tolist()))
    (tmp / "index.json").write_text(json.dumps(dict(blocks=B, origin={}))); L = Localiser(tmp)
    for i, S in enumerate(scenes):
        L.locate(split(S, "test_clear")[0][0], [B[i]], 80)  # loads the map, so that its time isn't counted
        mb = sum((tmp / f"block_{i:03d}_{k}.pt").stat().st_size for k in B[i]["files"]) / 1e6
        for c in ("own", *CONDITIONS):  # own: every 6th of the photos it was trained on, a check that the training worked
            f, T, K, wh = split(S, "train" if c == "own" else f"test_{c}"); P, ms = [], []
            if c == "own": f, T, K = f[::6], T[::6], K[::6]
            for n, file in enumerate(f): s = time.time(); p = L.locate(file, [B[i]], float(np.degrees(2 * np.arctan(wh[0] / 2 / K[n][0, 0]))))[2]; ms.append(1000 * (time.time() - s)); P.append(bad if p is None else p)
            np.savez(S / f"res_{name}_{c}.npz", P=np.stack(P), T=T, ms=ms, mb=mb, build=0)
        print(name, S.name, flush=True)


def table(scenes):
    for c in ("own", *CONDITIONS):
        for k in ("full", "full9", "small", "small9", "acec", "acegc"):
            F = [S / f"res_{k}_{c}.npz" for S in scenes]; F = [f for f in F if f.exists()]
            if not F: continue
            E, G, A, ms, mb = [], [], [], [], []
            for f in F:
                z = np.load(f); d = z["P"][:, :3, 3] - z["T"][:, :3, 3]; e = np.nan_to_num(np.linalg.norm(d, axis=1), nan=999); near = e < 2; o = np.median(d[near], 0) if near.sum() > 2 else 0
                r = np.einsum("nij,nij->n", z["P"][:, :3, :3], z["T"][:, :3, :3]); E.append(e); G.append(np.nan_to_num(np.linalg.norm(d - o, axis=1), nan=999)); A.append(np.nan_to_num(np.degrees(np.arccos(np.clip((r - 1) / 2, -1, 1))), nan=180)); ms += list(z["ms"]); mb.append(float(z["mb"]))
            e, g, a = map(np.concatenate, (E, G, A)); print(f"{c:9}{k:9} {len(e):3} photos {len(F)} stretches | {100*np.median(e):7.0f} cm {np.median(a):6.2f} deg | offset removed {100*np.median(g):7.0f} cm, within .25/.5/1 m " + "/".join(f"{100*np.mean(g<x):.0f}" for x in (.25, .5, 1)) + f" | lost {100*np.mean(e>5):3.0f}% | {np.median(ms):.0f} ms | {np.mean(mb):.1f} MB")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "ours": ours([Path(x) for x in a[1:]])
    if a[0] == "ace": ace(a[1], [Path(x) for x in a[2:]])
    if a[0] == "table": table([Path(x) for x in a[1:]])

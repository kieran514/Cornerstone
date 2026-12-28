"""A private map: a small network per street block that turns each corner point of a photo into its 3D position. Only weights are kept,
no photos, points or descriptors. Unlike build_map.py it looks at exact corners (SIFT, plus DINOv2 for context) instead of 14 px patches,
learns from BA-refined 3D points instead of LoopMap's depth, and minimises the error in pixels, which is what the pose needs.
python vps/point_net.py gap SCENE BA VARIANT[,VARIANT] BLOCK...   test on a hidden stretch (GAP=6: 5 s, 19: 16 s)
VARIANT = INPUT-HEAD-WIDTH-STEPS, INPUT sift | dino | both, HEAD slots | mlp. KEEP=folder saves each block's prepared corners for the next run."""
import math, os, random, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
import cv2, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from vps.match_map import block, build, features, report
from vps.build_map import load_scene_frames, pose_errors, split_into_blocks
from vps.model import FeatureBackbone, SlotCrossAttnMap, augment_bgr, preprocess_bgr


SIDE = int(os.environ.get("SIDE", 518))  # photo width DINOv2 sees


class MLP(nn.Module):
    def __init__(self, d, w, n=3):
        super().__init__(); self.a = nn.Linear(d, w); self.b = nn.ModuleList(nn.Sequential(nn.LayerNorm(w), nn.Linear(w, w), nn.GELU(), nn.Linear(w, w)) for _ in range(n)); self.o = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, 4))
    def forward(self, x):
        x = self.a(x)
        for b in self.b: x = x + b(x)
        x = self.o(x); return x[..., :3], x[..., 3]


def look(net, bgr, p=None):
    """Corners of a photo and what the network sees there: 128 SIFT + 384 DINOv2 numbers."""
    q, d = features(bgr, sky=False); H, W = bgr.shape[:2]; t, _, _ = preprocess_bgr(bgr, SIDE)
    with torch.no_grad(): f = net(t.cuda())
    g = torch.as_tensor((q + .5) / [W, H] * 2 - 1, dtype=torch.float32, device="cuda")[None, None]
    c = F.normalize(F.grid_sample(f, g, align_corners=False, padding_mode="border")[0, :, 0].T, dim=1)
    return q, torch.cat([torch.as_tensor(d, device="cuda").float(), c], 1).half()


def observations(net, fr, copies=4):
    """All corners of all map photos (clean and imitation dusk/rain), with the 3D point each one shows, or none."""
    X, O = build(fr, seen=True); feat, pix, cam, idx = [], [], [], []
    for i, f in enumerate(fr):
        o = O[O[:, 0] == i]; bgr = cv2.imread(str(f["path"]))
        for c in range(copies):
            q, v = look(net, augment_bgr(bgr) if c else bgr); k = np.full(len(q), -1)
            if len(o) and len(q):
                d = np.linalg.norm(q[:, None] - o[None, :, 2:], axis=2); j = d.argmin(1); m = d[np.arange(len(q)), j] < 1.5; k[m] = o[j[m], 1]
            feat.append(v.cpu()); pix.append(q); cam.append(np.full(len(q), i)); idx.append(k)
    return X, torch.cat(feat), np.concatenate(pix), np.concatenate(cam), np.concatenate(idx)


def train(fr, data, kind, head, width, steps, seed=0):
    torch.manual_seed(seed); X, feat, pix, cam, idx = data; dev = "cuda"; c = X.mean(0); use = {"sift": slice(0, 128), "dino": slice(128, 512), "both": slice(0, 512)}[kind]; gain = torch.ones(512, device=dev); gain[:128] = 11.3; gain[128:] = 19.6  # unit variance
    d = use.stop - use.start; model = (MLP(d, width) if head == "mlp" else SlotCrossAttnMap(in_dim=d, dim=width)).to(dev)
    f = feat.to(dev); p, cm, k = [torch.as_tensor(a, device=dev) for a in (pix, cam, idx)]; Y = torch.as_tensor(X - c, device=dev).float()
    R = torch.tensor(np.stack([q["R_c2w"].T for q in fr]), device=dev).float(); T = torch.tensor(np.stack([q["R_c2w"].T @ (c - q["t_c2w"]) for q in fr]), device=dev).float(); fx = float(fr[0]["K"][0, 0]); pp = torch.tensor(fr[0]["K"][:2, 2], device=dev).float()
    on, off = torch.where(k >= 0)[0], torch.where(k < 0)[0]; opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1.5e-3, total_steps=steps, pct_start=.05); B = 4096
    for s in range(steps):
        i = on[torch.randint(len(on), (B,), device=dev)]; o = off[torch.randint(len(off), (B // 3,), device=dev)]
        with torch.autocast("cuda", torch.bfloat16): y, a = model((f[torch.cat([i, o])].float() * gain)[None, :, use])
        y, a = y[0].float() * (1 if head == "slots" else 20), a[0].float(); g = Y[k[i]]; e3 = (y[:B] - g).norm(dim=1)
        z = torch.einsum("nij,nj->ni", R[cm[i]], y[:B]) + T[cm[i]]; depth = (torch.einsum("nij,nj->ni", R[cm[i]], g) + T[cm[i]])[:, 2].clamp(min=1)
        px = (z[:, :2] / z[:, 2:].clamp(min=.5) * fx + pp - p[i]).norm(dim=1); far = z[:, 2] < .5
        t = s / steps; soft = 50 * (1 - t) + 3 * t  # px: first everything, in the end only what is nearly right
        loss = (soft * torch.tanh(px / soft))[~far].sum() / B * .05 + (e3 / depth * fx * .05 * (1 - .8 * t)).clamp(max=1e4).mean() * .05 + F.binary_cross_entropy_with_logits(a, torch.cat([((px < 8) & ~far).float(), torch.zeros(len(o), device=dev)]).detach())
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.); opt.step(); sch.step()
    model.eval(); return dict(model=model, center=c, use=use, gain=gain, mult=1 if head == "slots" else 20, mb=sum(q.numel() for q in model.parameters()) * 2 / 1e6, px=px.median().item(), good=(px < 8).float().mean().item())


def locate(m, q, v, K):
    if len(q) < 20: return None
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16): y, a = m["model"]((v.float() * m["gain"])[None, :, m["use"]])
    y = y[0].float().cpu().numpy() * m["mult"] + m["center"]; a = a[0].float().cpu().numpy(); o = np.argsort(-a)[:1000]; x, u = y[o].astype(float), q[o].astype(float)
    ok, r, t, inl = cv2.solvePnPRansac(x, u, K, None, iterationsCount=5000, reprojectionError=8., confidence=.9999, flags=cv2.SOLVEPNP_AP3P)
    if not ok or inl is None or len(inl) < 12: return None
    inl = inl[:, 0]; r, t = cv2.solvePnPRefineLM(x[inl], u[inl], K, None, r, t); R = cv2.Rodrigues(r)[0].T; return R, (-R @ t).ravel()


if __name__ == "__main__":
    _, _, scene, ba, variants = sys.argv[:5]; frames, _ = load_scene_frames(Path(scene)); blocks = split_into_blocks(frames); net = FeatureBackbone("dinov2").cuda(); G = int(os.environ.get("GAP", 6)); every = {}
    for b in map(int, sys.argv[5:]):
        random.seed(0); np.random.seed(0); fr = block(frames, blocks[b], ba, b); mid = len(fr) // 2; gap = range(mid - G, mid + G + 1); tr = [f for i, f in enumerate(fr) if i not in gap]; t = time.time(); keep = Path(os.environ["KEEP"]) / f"obs_{b}_{G}_{SIDE}.pt" if "KEEP" in os.environ else None
        if keep and keep.exists(): data = torch.load(keep, weights_only=False)
        else:
            data = observations(net, tr)
            if keep: torch.save(data, keep)
        print(f"block {b}: {len(data[0])} points, {len(data[2])/1e6:.1f} M corners, {time.time()-t:.0f} s", flush=True)
        Q = []
        for i in gap:
            bgr = cv2.imread(str(fr[i]["path"])); Q.append([look(net, bgr), look(net, augment_bgr(bgr))])
        for v in variants.split(","):
            kind, head, w, n = v.split("-"); t = time.time(); m = train(tr, data, kind, head, int(w), int(n)); t = time.time() - t; print(f"  {v}: {m['mb']:.2f} MB, trained in {t:.0f} s, {m['px']:.1f} px off on its own photos ({100*m['good']:.0f}% within 8)", flush=True)
            for c, what in enumerate(("clear", "darkened/rain (imitation)")):
                e, ms = [], []
                for i, q in zip(gap, Q): s = time.time(); r = locate(m, *q[c], fr[i]["K"]); ms.append(1000 * (time.time() - s)); e.append(pose_errors(r[0], r[1], fr[i]["R_c2w"], fr[i]["t_c2w"]) if r else (999, 180))
                report(f"  {v} {what[:8]}", e, ms); every.setdefault((v, what), ([], [])); every[v, what][0].extend(e); every[v, what][1].extend(ms)
    for (v, what), (e, ms) in every.items(): report(f"ALL {v} {what[:8]}", e, ms)

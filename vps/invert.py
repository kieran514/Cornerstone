"""An attack on our own map: can a network turn the stored corners back into photos? (Same idea as Pittaluga et al., CVPR 2019, "Revealing Scenes by
Inverting Structure from Motion Reconstructions".) It can show a leak, never prove there is none: a stronger attacker may see more.
The attacker knows everything about the map: file format, codebook, camera positions. It learns on public Mapillary photos of other cities.
invert.py features                    SuperPoint corners of the training photos (people and vehicles are left in: the attacker sees more than the map holds)
invert.py test                        the walk's real map (another country) and photos of a city left out of training -> table, experiments/selfteach/invert/
invert.py train small|full MINUTES    small: 32-byte fingerprints as in our map; full: 256 bytes. 128 to 2,048 corners a photo, so one network fits every test
"""
import os
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
import cv2, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
DATA, TO = ROOT / "datasets/MGL", (Path(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2]))) / "invert"); SIDE, MOST, N = 256, 1024, 12000; cv2.setNumThreads(1)


def codebook(): return torch.tensor(np.load(ROOT / "experiments/selfteach/smaller/codebook_32.npy").astype(np.float32), device="cuda")


def squeeze(d, B):
    """(..., 256) unit fingerprints -> what is left of them after 32 bytes"""
    s = d.shape; p = d.reshape(-1, 32, 8); i = torch.stack([torch.cdist(p[:, k], B[k]).argmin(1) for k in range(32)], 1); return F.normalize(torch.stack([B[k][i[:, k]] for k in range(32)], 1).reshape(s), dim=-1)


def grid(p, d, ok, side=SIDE, wide=1):
    """corners p (b, n, 2) in 0..1 (x up to `wide`) with features d -> picture of features at half size, averaged where corners meet, and how many there were"""
    b, n, c = d.shape; h = side // 2; w_ = h * wide; q = (p * h).long(); ok = ok & (p >= 0).all(-1) & (q[..., 0] < w_) & (q[..., 1] < h); at = (q[..., 1].clamp(0, h - 1) * w_ + q[..., 0].clamp(0, w_ - 1)) + torch.arange(b, device=d.device)[:, None] * h * w_
    w = ok.to(d.dtype).reshape(-1); m = torch.zeros(b * h * w_, c, device=d.device, dtype=d.dtype).index_add_(0, at.reshape(-1), d.reshape(-1, c) * w[:, None]); k = torch.zeros(b * h * w_, device=d.device, dtype=d.dtype).index_add_(0, at.reshape(-1), w)
    return torch.cat([m / k.clamp(min=1)[:, None], k.clamp(max=1)[:, None]], 1).reshape(b, h, w_, c + 1).permute(0, 3, 1, 2)


class Attacker(nn.Module):
    def __init__(self, w=64):
        super().__init__(); C = lambda a, b, s=1: nn.Sequential(nn.Conv2d(a, b, 3, s, 1), nn.GroupNorm(16, b), nn.SiLU(), nn.Conv2d(b, b, 3, 1, 1), nn.GroupNorm(16, b), nn.SiLU())
        self.inp = nn.Sequential(nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 127)); W = [128, 2 * w, 4 * w, 6 * w, 8 * w, 8 * w, 8 * w]; self.first = C(128, 128); self.down = nn.ModuleList(C(a, b, 2) for a, b in zip(W, W[1:])); self.up = nn.ModuleList(C(a + b, b) for a, b in zip(W[:0:-1], W[-2::-1])); self.out = nn.Sequential(C(128, w), nn.Conv2d(w, 3, 3, 1, 1))

    def forward(self, p, d, ok, wide=1):
        x = self.first(grid(p, self.inp(d), ok, wide=wide)); S = [x]
        for f in self.down: x = f(x); S.append(x)
        S.pop()
        for f in self.up: x = f(torch.cat([F.interpolate(x, scale_factor=2.0), S.pop()], 1))
        return torch.sigmoid(self.out(F.interpolate(x, scale_factor=2.0, mode="bilinear")))


def features():
    from lightglue import SuperPoint
    from multiprocessing.pool import ThreadPool
    sp = SuperPoint(max_num_keypoints=MOST).eval().cuda(); TO.mkdir(exist_ok=True); files = sorted(f for c in ("helsinki", "milan", "montrouge") for f in (DATA / c / "images").glob("*.jpg")); files = [files[i] for i in np.random.default_rng(0).permutation(len(files))[:N]]
    P, D, C, I = (np.lib.format.open_memmap(TO / f"{k}.npy", "w+", t, s) for k, t, s in (("p", np.float32, (N, MOST, 2)), ("d", np.int8, (N, MOST, 256)), ("n", np.int32, (N,)), ("im", np.uint8, (N, SIDE, SIDE, 3)))); t = time.time()
    with torch.no_grad(), ThreadPool(6) as pool:
        for i, im in enumerate(pool.imap(lambda f: cv2.imread(str(f)), files, 16)):
            g = sp.extract(torch.from_numpy(im[..., ::-1].copy()).permute(2, 0, 1).float().cuda() / 255, resize=None); o = g["keypoint_scores"][0].argsort(descending=True); k = len(o); P[i, :k] = (g["keypoints"][0][o] / im.shape[0]).cpu().numpy(); D[i, :k] = (g["descriptors"][0][o] * 400).round().clamp(-127, 127).cpu().numpy(); C[i] = k; I[i] = cv2.resize(im, (SIDE, SIDE), interpolation=cv2.INTER_AREA)[..., ::-1]
            if i % 2000 == 1999: print(i + 1, "photos", round(time.time() - t), "s", flush=True)


class Look(nn.Module):
    """difference between two pictures as a recognition network sees them"""
    def __init__(self):
        from torchvision.models import vgg16
        super().__init__(); v = vgg16(); v.load_state_dict(torch.load(Path.home() / ".cache/torch/hub/checkpoints/vgg16-397923af.pth", map_location="cpu", weights_only=True)); f = v.features[:23].eval().requires_grad_(False); self.p = nn.ModuleList([f[:4], f[4:9], f[9:16], f[16:23]]); self.m = torch.tensor([0.485, 0.456, 0.406]).cuda()[:, None, None]; self.s = torch.tensor([0.229, 0.224, 0.225]).cuda()[:, None, None]

    def forward(self, a, b):
        x = (torch.cat([a, b]) - self.m) / self.s; e = 0
        for f in self.p: x = f(x); u, v = x.chunk(2); e = e + F.l1_loss(u, v)
        return e


def train(kind, minutes):
    torch.backends.cudnn.benchmark = True; P, D, C, I = (np.load(TO / f"{k}.npy") for k in ("p", "d", "n", "im")); net = Attacker().cuda().to(memory_format=torch.channels_last); look = Look().cuda(); opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=0.01); B = codebook(); rng = np.random.default_rng(0); t0 = time.time(); step, total = 0, []; end = minutes * 60
    while (now := time.time() - t0) < end:
        for g in opt.param_groups: g["lr"] = 4e-4 * min(1, step / 300) * (0.03 + 0.97 * 0.5 * (1 + np.cos(np.pi * now / end)))
        i = np.sort(rng.integers(0, len(I), 16)); p, d, im = torch.tensor(P[i]).cuda(), F.normalize(torch.tensor(D[i]).cuda().float(), dim=-1), torch.tensor(I[i]).cuda().permute(0, 3, 1, 2).float() / 255; ok = torch.arange(MOST, device="cuda")[None] < torch.tensor(C[i]).cuda()[:, None]
        keep = torch.tensor(np.exp(rng.uniform(np.log(128), np.log(MOST * 1.3), len(i))), device="cuda")[:, None]; score = torch.rand(ok.shape, device="cuda") + torch.linspace(0, 1, MOST, device="cuda") * torch.rand(len(i), 1, device="cuda"); ok &= score.argsort(1).argsort(1) < keep  # random corners, or the strongest
        if kind == "small": d = squeeze(d, B)
        with torch.autocast("cuda", torch.bfloat16): y = net(p, d, ok); e = F.l1_loss(y, im) * 2 + look(y.float(), im)
        opt.zero_grad(set_to_none=True); e.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); step += 1; total.append(e.detach())
        if step % 500 == 0: print(f"{kind} step {step}, {now/60:.1f} of {minutes:.0f} min, loss {torch.stack(total[-500:]).mean():.3f}", flush=True)
    torch.save(dict(net=net.state_dict(), step=step), TO / f"{kind}.pt"); print(kind, "TRAINED", step, "steps", flush=True)


def attack(net, u, d, size, B=None):
    """u in pixels, size (w, h) -> picture (256 high, RGB, 0..1)"""
    w, h = size; wide = 1 if w <= h * 1.01 else 2; d = F.normalize(torch.as_tensor(d).cuda().float(), dim=-1); d = d if B is None else squeeze(d, B)
    with torch.autocast("cuda", torch.bfloat16): y = net(torch.as_tensor(u / h, device="cuda", dtype=torch.float32)[None], d[None], torch.ones(1, len(d), dtype=torch.bool, device="cuda"), wide)
    return y[0, :, :, : round(w / h * SIDE)].float().permute(1, 2, 0).clamp(0, 1).cpu().numpy()


def walk(every):
    """(photo file, camera, {what the attacker has: (pixels, fingerprints)}) for photos the walk's real map was made from"""
    from vps.build_map import load_scene_frames
    from vps.tiles import fingerprints
    from vps.corner_map import STEP
    fr, _ = load_scene_frames(ROOT / "out/birmingham_auto"); by = {f["frame"]: f for f in fr}; Z = np.load(ROOT / "out/birmingham_mended/whole.npz"); R = Z["c2w"][:, :3, :3].reshape(-1, 9)
    for f in sorted((ROOT / "out/birmingham_mended/vps_s2").glob("4*.npz")):
        a, b = dict(np.load(f)), dict(np.load(ROOT / "out/birmingham_mended/vps_s2_full" / f.name)); assert (a["x"] == b["x"]).all(); d32, d256 = fingerprints(a, f.parent), b["d"].astype(np.float32); X = a["x"] * STEP; at = np.r_[0, np.cumsum(a["n"])]; K, (w, h) = a["K"], a["wh"]
        for i in range(every // 2, len(a["n"]), every):
            e = abs(R - a["c2w"][i, :3, :3].reshape(9)).max(1); j = int(e.argmin())
            if e[j] > 1e-4: continue
            T = np.linalg.inv(a["c2w"][i].astype(float)); c = X @ T[:3, :3].T + T[:3, 3]; u = c @ K.T; u = u[:, :2] / np.where(abs(u[:, 2:]) > 1e-6, u[:, 2:], 1); see = (c[:, 2] > 0.5) & (c[:, 2] < 60) & (u >= 0).all(1) & (u[:, 0] < w) & (u[:, 1] < h); own = np.zeros(len(X), bool); own[at[i] : at[i + 1]] = True
            yield by[int(Z["frame"][j])]["path"], (int(w), int(h)), dict(one=(u[own], d32[own]), map=(u[see], d32[see]), one256=(u[own], d256[own]))


def boxes(det, im):
    r = det.net([torch.from_numpy(im.copy()).permute(2, 0, 1).float().cuda() / 255])[0]; k = torch.isin(r["labels"], torch.tensor([1, 2, 3, 4, 6, 8], device="cuda")) & (r["scores"] > 0.5); return r["boxes"][k].cpu().numpy()


def overlap(a, b):
    if not len(a) or not len(b): return np.zeros((len(a), max(len(b), 1)))
    i = (np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2])).clip(0).prod(2); s = lambda q: (q[:, 2:] - q[:, :2]).prod(1); return i / (s(a)[:, None] + s(b)[None] - i)


def test():
    from collections import defaultdict
    from lightglue import SuperPoint
    from skimage.metrics import structural_similarity
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity as LPIPS
    from vps.corner_map import Detector, spread
    torch.set_grad_enabled(False); out = ROOT / "experiments/selfteach/invert"; out.mkdir(exist_ok=True); B = codebook(); N_ = {}; det = Detector(); sp = SuperPoint(max_num_keypoints=MOST).eval().cuda(); lp = LPIPS(net_type="alex", normalize=True).cuda()
    dino = torch.hub.load(str(Path.home() / ".cache/torch/hub/facebookresearch_dinov2_main"), "dinov2_vits14", source="local").eval().cuda(); m, sd = torch.tensor([0.485, 0.456, 0.406]).cuda()[:, None, None], torch.tensor([0.229, 0.224, 0.225]).cuda()[:, None, None]
    look = lambda y: F.normalize(dino((F.interpolate(torch.tensor(y).cuda().float().permute(2, 0, 1)[None], (224, 392), mode="bilinear") - m) / sd), dim=-1)[0].cpu().numpy()
    for k in ("small", "full"): N_[k] = Attacker().cuda().eval(); N_[k].load_state_dict(torch.load(TO / f"{k}.pt", weights_only=True)["net"])
    def fresh(im, hide):
        g = sp.extract(torch.from_numpy(im.copy()).permute(2, 0, 1).float().cuda() / 255, resize=None); p = g["keypoints"][0].cpu().numpy(); s = g["keypoint_scores"][0].cpu().numpy(); d = g["descriptors"][0]; k = np.flatnonzero(~det.hidden(im[..., ::-1], p)) if hide else np.arange(len(p)); k = k[spread(p[k], s[k], 256)]; return (p, d.cpu().numpy()), (p[k], d[torch.as_tensor(k).cuda()].cpu().numpy())
    jobs = [("walk", *q) for q in walk(6)]; F_ = sorted((DATA / "toulouse/images").glob("*_front.jpg")); jobs += [("other city", F_[i], (512, 512), {}) for i in np.random.default_rng(1).choice(len(F_), 150, replace=False)]; S, L, shown = defaultdict(list), defaultdict(list), []
    for name, f, (w, h), have in jobs:
        im = cv2.imread(str(f))[..., ::-1]; im = im if im.shape[:2] == (h, w) else cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA); true = cv2.resize(im, (round(w / h * SIDE), SIDE), interpolation=cv2.INTER_AREA).astype(np.float32) / 255; al, few = fresh(im, True); seen = fresh(im, False)[1]; J = dict(have, everything=al); J = J if have else dict(J, one=few, one256=few, unhidden=seen)
        # Add Speciale-style random-line lifting defense: perturb each 2D projection along a random unit ray direction (0..35 px)
        if "one" in J:
            rng_l = np.random.default_rng(len(shown)); u1, d1 = J["one"]; ang = rng_l.uniform(0, 2 * np.pi, len(u1)); rad = rng_l.uniform(-35, 35, len(u1))
            u_line = np.c_[np.clip(u1[:, 0] + rad * np.cos(ang), 0, w - 1), np.clip(u1[:, 1] + rad * np.sin(ang), 0, h - 1)]
            J["line_lift"] = (u_line, d1)
        real = boxes(det, (true * 255).astype(np.uint8)); real = real[(real[:, 3] - real[:, 1]) > 20]; P = {}
        for k, (u, d) in J.items():
            y = attack(N_["full" if k in ("everything", "one256") else "small"], u, d, (w, h), B if not have and k in ("one", "unhidden", "line_lift") else None); P[k] = y; q = structural_similarity(true, y, channel_axis=2, data_range=1); e = lp(torch.tensor(y).cuda().permute(2, 0, 1)[None], torch.tensor(true).cuda().permute(2, 0, 1)[None]).item(); found = overlap(real, boxes(det, (y * 255).astype(np.uint8))).max(1) if len(real) else np.zeros(0); S[name, k].append((q, e, len(u), len(real), (found > 0.5).sum())); L[name, k].append(look(y))
        L[name, "true"].append(look(true)); shown.append((name, true, P))
    for (name, k), v in S.items():
        v = np.array(v); T = np.stack(L[name, "true"]); r = (np.stack(L[name, k]) @ T.T); top = (r.argmax(1) == np.arange(len(T))).mean(); print(f"{name:11s} {k:11s} {len(v)} photos, {np.median(v[:, 2]):5.0f} corners | likeness {v[:, 0].mean():.3f}, difference {v[:, 1].mean():.3f} | right photo picked from {len(T)}: {top:.0%} | people and vehicles visible again {v[:, 4].sum():.0f} of {v[:, 3].sum():.0f}")
    import pickle; pickle.dump(shown, open(out / "shown.pkl", "wb"))


if __name__ == "__main__":
    if sys.argv[1] == "test": test()
    if sys.argv[1] == "features": features()
    if sys.argv[1] == "train": train(sys.argv[2], float(sys.argv[3]))

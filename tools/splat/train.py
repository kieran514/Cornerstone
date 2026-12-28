"""One Gaussian splat with gsplat's default strategy; same settings for every pose source.
Every 8th photo is held out from training and used only for the scores.
train.py IMAGES POSES.npz OUT [STEPS]"""
import json, os, sys, time
from pathlib import Path
import cv2, lpips, numpy as np, torch
import torch.nn.functional as F
from gsplat import DefaultStrategy, rasterization
from scipy.spatial import cKDTree
from torchmetrics.functional import structural_similarity_index_measure as ssim

images, z, out = Path(sys.argv[1]), np.load(sys.argv[2]), Path(sys.argv[3])
STEPS = int(sys.argv[4]) if len(sys.argv) > 4 else 15000
out.mkdir(parents=True, exist_ok=True)
SEED = int(os.environ.get("SEED", 0))
torch.manual_seed(SEED); np.random.seed(SEED)
every = sorted(f.name for f in images.glob("*.jpg"))
held = set(every[4::8])
names = [str(n) for n in z["names"]]
f32 = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device="cuda")
w2c = z["w2c"].copy()
c = -np.einsum("nji,nj->ni", w2c[:, :3, :3], w2c[:, :3, 3])
size = np.linalg.norm(c - c.mean(0), axis=1).max() * 1.1  # camera extent, normalised to 1
xyz = (z["xyz"] - c.mean(0)) / size
w2c[:, :3, 3] = (w2c[:, :3, 3] + np.einsum("nij,j->ni", w2c[:, :3, :3], c.mean(0))) / size
class OnDemand(dict):  # LEAN=1: photos wait in main memory and go to the GPU one at a time; the numbers are the same
    def __getitem__(self, n): return f32(super().__getitem__(n) / 255.0)


LEAN = os.environ.get("LEAN") == "1"
im = OnDemand({n: cv2.imread(str(images / n))[..., ::-1].copy() for n in names}) if LEAN else {n: f32(cv2.imread(str(images / n))[..., ::-1] / 255.0) for n in names}
H, W = im[names[0]].shape[:2]
w2c, K = f32(w2c), f32(z["K"])
d = cKDTree(xyz).query(xyz, k=4)[0][:, 1:]
s = np.sqrt((d**2).mean(1)).clip(1e-6)
n = len(xyz)
P = torch.nn.ParameterDict(dict(
    means=torch.nn.Parameter(f32(xyz)), scales=torch.nn.Parameter(f32(np.log(s))[:, None].repeat(1, 3)),
    quats=torch.nn.Parameter(torch.rand(n, 4, device="cuda")), opacities=torch.nn.Parameter(torch.full((n,), float(np.log(0.1 / 0.9)), device="cuda")),
    sh0=torch.nn.Parameter(((f32(z["rgb"]) / 255 - 0.5) / 0.28209479)[:, None]), shN=torch.nn.Parameter(torch.zeros(n, 15, 3, device="cuda"))))
LR = dict(means=1.6e-4, scales=5e-3, quats=1e-3, opacities=5e-2, sh0=2.5e-3, shN=1.25e-4)
opt = {k: torch.optim.Adam([dict(params=[P[k]], lr=v, name=k)], eps=1e-15) for k, v in LR.items()}
decay = torch.optim.lr_scheduler.ExponentialLR(opt["means"], 0.01 ** (1 / STEPS))
strategy = DefaultStrategy(refine_stop_iter=STEPS // 2, verbose=False)
strategy.check_sanity(P, opt)
state = strategy.initialize_state(scene_scale=1.0)


def render(i, degree=3):
    o, _, info = rasterization(P["means"], P["quats"], P["scales"].exp(), P["opacities"].sigmoid(), torch.cat([P["sh0"], P["shN"]], 1), w2c[i][None], K[i][None], W, H, sh_degree=degree, packed=False)
    return o[0], info


train = [i for i, q in enumerate(names) if q not in held]
test = [i for i, q in enumerate(names) if q in held]
t0 = time.time()
for step in range(STEPS):
    i = train[np.random.randint(len(train))]
    o, info = render(i, min(step // 1000, 3))
    strategy.step_pre_backward(P, opt, state, step, info)
    a, b = o.permute(2, 0, 1)[None], im[names[i]].permute(2, 0, 1)[None]
    loss = 0.8 * F.l1_loss(a, b) + 0.2 * (1 - ssim(a, b, data_range=1.0))
    loss.backward()
    for q in opt.values():
        q.step(); q.zero_grad(set_to_none=True)
    decay.step()
    strategy.step_post_backward(P, opt, state, step, info, packed=False)
    if step % 2500 == 0:
        print(f"step {step}, loss {loss.item():.3f}, {len(P['means'])} Gaussians, {time.time() - t0:.0f} s", flush=True)
net, rows = lpips.LPIPS(net="alex", verbose=False).cuda(), {}
with torch.no_grad():
    for i in test:
        o = render(i)[0].clamp(0, 1)
        a, b = o.permute(2, 0, 1)[None], im[names[i]].permute(2, 0, 1)[None]
        rows[names[i]] = (float(-10 * torch.log10(F.mse_loss(a, b))), float(ssim(a, b, data_range=1.0)), float(net(a * 2 - 1, b * 2 - 1)))
        cv2.imwrite(str(out / names[i]), (o.cpu().numpy()[..., ::-1] * 255).astype(np.uint8))
r = dict(held_out=rows, missing=sorted(held - set(names)), gaussians=len(P["means"]), train_s=time.time() - t0, peak_gib=torch.cuda.max_memory_reserved() / 2**30, mean=np.mean(list(rows.values()), 0).tolist())
(out / "scores.json").write_text(json.dumps(r, indent=1))
torch.save({**{k: v.detach().cpu() for k, v in P.items()}, "centre": torch.tensor(c.mean(0)), "size": float(size)}, out / "splat.pt")
print(out.name, "held-out PSNR %.2f SSIM %.3f LPIPS %.3f" % tuple(r["mean"]), "missing", r["missing"], f"train {r['train_s']:.0f} s, {r['peak_gib']:.1f} GiB", flush=True)

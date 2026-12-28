"""The street as film frames: a wave of light builds the splat, the camera walks it, and the same wave leaves only the corners the map keeps.
film.py SPLAT.pt PAGE_DIR OUT.mp4 [SECONDS]   (splat environment; PAGE_DIR holds street.json, corners.bin and colours.bin from street_page.py)"""
import json, subprocess, sys
from pathlib import Path
import numpy as np, torch
from gsplat import rasterization
torch.set_grad_enabled(False); f = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device="cuda"); W, H, FPS = 1920, 1080, 30
z = torch.load(sys.argv[1], map_location="cuda", weights_only=False); D = Path(sys.argv[2]); T = float(sys.argv[4]) if len(sys.argv) > 4 else 17.0; J = json.loads((D / "street.json").read_text()); size = z["size"]
x, s, q, o = z["means"] * size, z["scales"].exp() * size, z["quats"], z["opacities"].sigmoid(); ok = (o > 0.02) & (s.max(1)[0] < 12); x, s, q, o = x[ok], s[ok], q[ok], o[ok]; rgb = (z["sh0"][ok, 0] * 0.28209479 + 0.5).clamp(0, 1); noise = torch.frac(torch.sin((torch.floor(x * 3) * f([12.99, 78.23, 37.72])).sum(1)) * 43758.5453).abs()
X = f(np.fromfile(D / "corners.bin", "<f4").reshape(-1, 3)); C = f(np.fromfile(D / "colours.bin", np.uint8).reshape(-1, 3) / 255) * 0.5 + f([1, 0.82, 0.35]) * 0.5; P, L = np.array(J["path"]), np.array(J["look"]); go = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1))]
step = lambda a, b, v: ((v - a) / (b - a)).clamp(0, 1).pow(2) * (3 - 2 * ((v - a) / (b - a)).clamp(0, 1)); ease = lambda t: np.clip(t, 0, 1) ** 2 * (3 - 2 * np.clip(t, 0, 1))
soft = lambda A, m, w=2.5: (lambda k: (A * k[:, None]).sum(0) / k.sum())(np.exp(-0.5 * ((go - m) / w) ** 2))
K = f([[1150, 0, W / 2], [0, 1150, H / 2], [0, 0, 1]])[None]; ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", sys.argv[3]], stdin=subprocess.PIPE); back = f([11, 15, 19]) / 255
for n in range(int(T * FPS)):
    t = n / FPS; u = t / T; m = 6 + (go[-1] - 45) * ease(u * 0.92 + 0.04); up = ease((u - 0.62) / 0.3); e = soft(P, m) + [0, 0, 0.1 + 7 * up]; l = soft(L, m); l = l * [1, 1, 0]; l /= np.linalg.norm(l); e = e - l * 9 * up; l = l + [0, 0, -0.42 * up]; l /= np.linalg.norm(l)
    r = np.cross(l, [0, 0, 1.0]); r /= np.linalg.norm(r); R = np.stack([r, np.cross(l, r), l]); w2c = np.eye(4); w2c[:3, :3] = R; w2c[:3, 3] = -R @ e; E = f(e); far = (x - E).norm(dim=1) + 5 * noise; a, b = 2 + 9 * t * t + 6 * t, (max(0, t - 0.56 * T) ** 2) * 9
    on, off = step(0, 7, a - far), step(0, 9, b - far); k = on * (1 - off); edge = torch.maximum(on * (1 - on), off * (1 - off)) * 4
    y = x.clone(); y[:, 2] += (1 - on) * -1.5 + off**2 * 2 * (0.4 + noise); c = rgb * (1 - 0.75 * edge[:, None]) + f([1, 0.82, 0.35]) * 0.75 * edge[:, None]; vis = (o * (k + 0.25 * edge)) > 0.004
    d = (X - E).norm(dim=1); show = step(0, 9, b - d) * (0.8 + 0.2 * torch.sin(t * 3 + X[:, 0] * 5)); far_ok = d > 0.8; ball = (0.0021 * d).clamp(0.012, 0.09)
    pts, sc, qt, op, cl = torch.cat([y[vis], X[far_ok]]), torch.cat([(0.012 + (s - 0.012) * (k * k)[:, None])[vis], ball[far_ok, None].expand(-1, 3)]), torch.cat([q[vis], f([1, 0, 0, 0]).expand(int(far_ok.sum()), 4)]), torch.cat([(o * (k + 0.25 * edge))[vis], show[far_ok] * 0.95]), torch.cat([c[vis], C[far_ok]])
    im, al, _ = rasterization(pts, qt, sc, op, cl, f(w2c)[None], K, W, H, packed=True); im = im[0] + (1 - al[0]) * back; ff.stdin.write((im.clamp(0, 1) * 255).byte().cpu().numpy().tobytes())
ff.stdin.close(); ff.wait(); print("frames", n + 1)

"""Paper figure: photos from sun, rain, snow and night placed as cameras inside the 3D map of the summer drive. CPU. figure_place.py [test]"""
import sys, math, cv2, numpy as np; sys.path[:0] = [".", "tools"]
from pathlib import Path
import os
S = (Path(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2]))) / "vps_ace/public/boreas_4700"); TEST = "test" in sys.argv; W, H = (1400, 620) if TEST else (3150, 1395)
SHOW = (("night", 2, (236, 120, 255), "Night"), ("snow", 4, (120, 235, 255), "Snowstorm"), ("rain", 7, (90, 160, 255), "Rain"), ("clear", 9, (255, 176, 32), "Clear"))
BG = np.array([14, 19, 28], float)


def cloud():
    f = Path("out/figs/cloud_4700.npz")
    if f.exists(): z = np.load(f); return z["p"], z["c"]
    F = sorted((S / "train/rgb").iterdir()); P = [np.loadtxt(q) for q in sorted((S / "train/poses").iterdir())]; K = [np.loadtxt(q) for q in sorted((S / "train/calibration").iterdir())]; z = np.load(S / "corner_map/depth.npz"); X, C = [], []
    for n in range(0, len(z["index"]), 3):
        i = z["index"][n]; d = z["depth"][n].astype(np.float32); h, w = d.shape; im = cv2.imread(str(F[i]))[..., ::-1]; IH, IW = im.shape[:2]; im = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA); u, v = np.meshgrid(np.arange(w) + .5, np.arange(h) + .5); edge = cv2.dilate(d, np.ones((3, 3))) / np.maximum(cv2.erode(d, np.ones((3, 3))), .1); hsv = cv2.cvtColor(im, cv2.COLOR_RGB2HSV); white = (hsv[..., 1] < 70) & (hsv[..., 2] > 120) & (v < h * .52); haze = cv2.dilate(((hsv[..., 0] > 95) & (hsv[..., 0] < 130) & (hsv[..., 2] > 90)).astype(np.uint8), np.ones((3, 3))) > 0; sky = white | (haze & (v < h * .55)) | (hsv[..., 0] > 95) & (hsv[..., 0] < 130) & (hsv[..., 1] > 40) & (hsv[..., 2] > 90)
        ok = (d > 3) & (d < 38) & (edge < 1.12) & (v < h * .86) & ~sky; fo = K[i]; Q = fo if fo.ndim == 2 else np.array([[float(fo), 0, IW / 2], [0, float(fo), IH / 2], [0, 0, 1]]); q = np.c_[u[ok] * IW / w, v[ok] * IH / h, np.ones(ok.sum())] @ np.linalg.inv(Q).T * d[ok][:, None]; X.append(q @ P[i][:3, :3].T + P[i][:3, 3]); C.append(im[ok])
    p, c = np.concatenate(X), np.concatenate(C); k = np.floor(p / .09).astype(np.int64); k -= k.min(0); _, first, count = np.unique(k @ [1, 10**5, 10**10], return_index=True, return_counts=True); first = first[count >= 2]; p, c = p[first].astype(np.float32), c[first]; np.savez(f, p=p, c=c); return p, c


p, c = cloud(); T = np.stack([np.loadtxt(q) for q in sorted((S / "train/poses").iterdir())]); path = T[:, :3, 3]; M = [np.load(f"out/figs/match_4700_{a}_{n}.npz") for a, n, _, _ in SHOW]; print(len(p), "points", [np.round(z["pose"][:3, 3], 1).tolist() for z in M], "path", path[0].round(1), path[-1].round(1))
fw = path[-1, :2] - path[0, :2]; fw /= np.linalg.norm(fw); side = np.array([fw[1], -fw[0]]); mid = np.mean([z["pose"][:3, 3] for z in M], 0); up = np.array([0, 0, 1.])
back, right, high, look = [float(v) for v in os.environ.get("VIEW", "48,36,28,-4").split(",")]
eye = mid - np.r_[fw, 0] * back + np.r_[side, 0] * right + up * high; tgt = mid + np.r_[fw, 0] * look; z = tgt - eye; z /= np.linalg.norm(z); x = np.cross(z, up); x /= np.linalg.norm(x); R = np.stack([x, np.cross(z, x), z]); f = H / 2 / math.tan(math.radians(42) / 2); cam = lambda q: (np.asarray(q, float) - eye) @ R.T; px = lambda q: (lambda k: k[:, :2] / k[:, 2:] * f + (W / 2, H / 2))(cam(q))
im = np.empty((H, W, 3), np.uint8); im[:] = BG; k = cam(p); ok = k[:, 2] > 2; k, col = k[ok], c[ok]; u = k[:, :2] / k[:, 2:] * f + (W / 2, H / 2); ok = (u > -20).all(1) & (u < (W + 20, H + 20)).all(1); u, zz, col = u[ok], k[ok, 2].astype(np.float32), col[ok]; fade = np.exp(-(zz / 190) ** 2)[:, None]; col = (BG + (np.clip((col / 255.) ** .58 * 255 * 1.08, 0, 255) * .86 - BG) * fade).astype(np.uint8)
size = np.clip(np.ceil(f * .10 / zz), 2, 22).astype(int); buf = np.full(H * W, np.inf, np.float32); a = im.reshape(-1, 3); o = np.argsort(-zz); u, zz, col, size = u[o], zz[o], col[o], size[o]
for s in np.unique(size):
    q = size == s; x0, y0 = np.floor(u[q] - s / 2).astype(int).T; d, cc = zz[q], col[q]
    for dy in range(s):
        for dx in range(s):
            X, Y = x0 + dx, y0 + dy; g = (X >= 0) & (X < W) & (Y >= 0) & (Y < H); v = Y[g] * W + X[g]; g2 = d[g] < buf[v]; v = v[g2]; a[v] = cc[g][g2]; buf[v] = d[g][g2]
L = max(1, W // 1100)
def line(A, B, rgb, th, alpha=1.):
    global im
    q = np.round(px([A, B])).astype(int); o = im if alpha == 1 else im.copy(); cv2.line(o, tuple(map(int, q[0])), tuple(map(int, q[1])), rgb, th, cv2.LINE_AA)
    if alpha < 1: im = cv2.addWeighted(o, alpha, im, 1 - alpha, 0)
near = path[cam(path)[:, 2] > 3]; [line(A - up * 1.7, B - up * 1.7, (225, 230, 238), 2 * L) for A, B in zip(near[:-1:4], near[4::4])]
tags = []
for (a_, n, rgb, name), z_ in sorted(zip(SHOW, M), key=lambda q: -cam(q[1]["pose"][None, :3, 3])[0, 2]):
    P, K, ok = z_["pose"], z_["K"], z_["ok"]; o3 = P[:3, 3]; o_ = im.copy()
    for e in z_["x"][ok][::2]: 
        if cam(e[None])[0, 2] > 2: q = np.round(px([o3, e])).astype(int); cv2.line(o_, tuple(map(int, q[0])), tuple(map(int, q[1])), rgb, L, cv2.LINE_AA)
    im = cv2.addWeighted(o_, .38, im, .62, 0)
    for e in z_["x"][ok]:
        if cam(e[None])[0, 2] > 2: cv2.circle(im, tuple(int(v) for v in np.round(px(e[None])[0])), 2 * L, rgb, -1, cv2.LINE_AA)
    ph = cv2.imread(str(z_["photo"]))[..., ::-1]; h, w = ph.shape[:2]; t, b = int(.06 * h), int(.88 * h)
    if a_ == "night": ph = (255 * np.clip(ph / 255. * 2.2, 0, 1) ** .7).astype(np.uint8)
    D = 4.6; cor = np.array([[0, t], [w, t], [w, b], [0, b]], float); q3 = np.c_[cor, np.ones(4)] @ np.linalg.inv(K).T * D @ P[:3, :3].T + o3; q2 = px(q3).astype(np.float32); A = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, b - t], [0, b - t]]), q2); wp = cv2.warpPerspective(ph[t:b], A, (W, H), flags=cv2.INTER_AREA); mk = cv2.warpPerspective(np.full((b - t, w), 255, np.uint8), A, (W, H)).astype(float)[..., None] / 255; im = (im * (1 - mk) + wp * mk).astype(np.uint8)
    for j in range(4): line(q3[j], q3[(j + 1) % 4], rgb, 3 * L); line(o3, q3[j], rgb, 2 * L)
    e = np.linalg.norm(o3 - z_["true"][:3, 3]); tags.append((px((q3[0] + q3[1])[None] / 2)[0], name, e, int(z_["agree"]), rgb))
from PIL import Image, ImageDraw, ImageFont
I = Image.fromarray(im); d = ImageDraw.Draw(I); fs = W // 66; F = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", fs)
for q, name, e, n, rgb in tags: d.text((q[0] + (0 if name != 'Rain' else fs * 6.5 * (1 if right < 0 else -1)), q[1] - fs * .5 + (0 if name != 'Rain' else fs * 1.6)), f"{name}: {100*e:.0f} cm", font=F, fill=rgb, anchor="ms", stroke_width=max(2, fs // 8), stroke_fill=(14, 19, 28))
I.save(f"out/figs/place_test{os.environ.get('N', '')}.png" if TEST else "out/figs/fig_place.jpg", quality=90)

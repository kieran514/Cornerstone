"""The walk as a loop for the README: docs/walk.webp. The street builds up in the order it was filmed, then the view rises over the whole route.
animate_walk.py insets 0|1|2 | frame T... | render        CPU only (numpy + OpenCV); T in seconds. Reads out/birmingham_auto/scene.js and cached OpenStreetMap data."""
import base64, glob, json, math, re, sys
from multiprocessing import Pool
from pathlib import Path
import cv2, numpy as np
W, H, SS, FPS, CLOSE, RISE, HOLD = 880, 495, 2, 15, 5.0, 7.0, 2.5
SITE, TMP = Path("out/birmingham_auto"), Path("out/animation"); BG = np.array([14, 19, 28], float); TRAIL = (255, 176, 32); INK = (232, 236, 241)
ease = lambda x: (lambda x: x * x * x * (x * (6 * x - 15) + 10))(np.clip(x, 0, 1))


def load():
    s = (SITE / "scene.js").read_text(); D = json.loads(re.match(r'window\.LOCAL=\{json:(\{.*?\}),bin:"', s, re.S).group(1)); b = base64.b64decode(s[s.index(',bin:"') + 6 : s.rindex('"')]); n = D["cum"][-1]; p = np.frombuffer(b, "<u2", n * 3).reshape(-1, 3) * D["unit"] + np.array(D["offset"]); c = np.frombuffer(b, "u1", n * 3, n * 6).reshape(-1, 3)
    LAT, LON = map(float, open("out/birmingham_start.txt").read().split()); kx, ky = 111320 * math.cos(math.radians(LAT)), 110574; N, ways = {}, {}
    for q in glob.glob(f"cache/osm_{LAT:.1f}*_{LON:.1f}*.json"):
        for x in json.load(open(q))["elements"]:
            if x["type"] == "node": N[x["id"]] = ((x["lon"] - LON) * kx, (x["lat"] - LAT) * ky)
            elif x["type"] == "way": ways[x["id"]] = x
    house, road = [], []
    for x in ways.values():
        t = x.get("tags", {}); q = np.array([N[i] for i in x["nodes"] if i in N])
        if len(q) > 2 and "building" in t: house.append(np.c_[q, np.zeros(len(q))])
        elif len(q) > 1 and "highway" in t:
            w = 0.8 if t["highway"] in ("service", "footway", "path", "steps", "cycleway") else 3.2
            for a, b in zip(q[:-1], q[1:]):
                d = b - a; l = np.linalg.norm(d)
                if l > 0.01: d = d / l; m = np.array([-d[1], d[0]]) * w; road.append(np.c_[np.array([a - d * w * .5 + m, b + d * w * .5 + m, b + d * w * .5 - m, a - d * w * .5 - m]), np.zeros(4)])
    t = np.array(D["track"])[:, :4]; g = np.exp(-0.5 * (np.arange(-24, 25) / 8) ** 2); g /= g.sum(); sm = lambda v: np.convolve(np.pad(v, 24, mode="edge"), g, "valid")
    return dict(p=np.c_[p[:, 0], -p[:, 2], p[:, 1]].astype(np.float32), c=c, cum=np.r_[0, D["cum"]], frame=t[:, 0].astype(int), xy=np.c_[sm(t[:, 1]), sm(t[:, 2])], yaw=sm(np.unwrap(np.radians(t[:, 3]))), house=house, road=road)


def when(S, t):
    """Index along the track at time t: walking pace x6 at first, then faster and faster to the end."""
    walked = np.r_[0, np.cumsum(np.linalg.norm(np.diff(S["xy"], axis=0), axis=1))]; x = np.clip((t - CLOSE) / RISE, 0, 1); m = 4 + 8.5 * min(t, CLOSE + RISE * x); m = m + (walked[-1] - m) * (x * x * (3 - 2 * x)) ** 1.15; return np.interp(m, walked, np.arange(len(walked))), min(m, walked[-1]), walked[-1]


def view(S, t):
    k, m, total = when(S, t); at = np.array([np.interp(k, np.arange(len(S["yaw"])), v) for v in (S["xy"][:, 0], S["xy"][:, 1])]); yaw = np.interp(k, np.arange(len(S["yaw"])), S["yaw"]); w = ease((t - CLOSE + 1.6) / (RISE + .2)); mid = (S["xy"].min(0) + S["xy"].max(0)) / 2; h0 = S["yaw"][int(when(S, CLOSE)[0])]
    lag = yaw if t <= CLOSE - 1 else h0 + (yaw - h0) * (1 - ease((t - CLOSE + 1) / 1.5)); behind = lag + math.pi - 0.38; end = math.radians(98) + 0.05 * (t - CLOSE); az = behind + ((end - behind + math.pi) % (2 * math.pi) - math.pi) * w
    dist = math.exp(math.log(17) * (1 - w) + math.log(640) * w); el = math.radians(20 + 27 * w); ahead = at + 5 * np.array([math.sin(yaw), math.cos(yaw)]); off = np.linalg.norm(mid - ahead); v = min(w, 0.22 * dist / max(off, 1)); v += (w - v) * ease((t - CLOSE - RISE + 2.5) / 2.5); tgt = np.r_[ahead * (1 - v) + mid * v, 1.8 * (1 - w)]  # the walker stays in view while the camera climbs
    eye = tgt + dist * np.array([math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el)]); z = tgt - eye; z /= np.linalg.norm(z); x = np.cross(z, [0, 0, 1]); x /= np.linalg.norm(x); return k, m, total, at, yaw, w, eye, np.stack([x, np.cross(z, x), z]), dist


def draw(S, t):
    w_, h_ = W * SS, H * SS; k, m, total, at, yaw, w, eye, R, dist = view(S, t); f = h_ / 2 / math.tan(math.radians(46) / 2); far = 90 * (1 - w) ** 3 + 5000 * w + 40; cam = lambda q: (np.asarray(q, float) - eye) @ R.T
    im = np.empty((h_, w_, 3), np.uint8); im[:] = BG.astype(np.uint8)

    def poly(q, col, shift=3):
        c = cam(q); out = []
        for a, b in zip(c, np.roll(c, -1, 0)):  # clip at 0.5 m in front of the eye
            if a[2] > .5: out.append(a)
            if (a[2] > .5) != (b[2] > .5): out.append(a + (b - a) * (.5 - a[2]) / (b[2] - a[2]))
        if len(out) < 3: return
        c = np.array(out); u = c[:, :2] / c[:, 2:] * f + (w_ / 2, h_ / 2)
        if (u.max(0) < 0).any() or u[:, 0].min() > w_ or u[:, 1].min() > h_: return
        fade = float(np.exp(-(np.median(c[:, 2]) / far) ** 2)); cv2.fillPoly(im, [np.round(u.clip(-2e4, 2e4) * 2**shift).astype(np.int32)], (BG + (np.array(col) - BG) * fade).tolist(), cv2.LINE_AA, shift)
    for q in S["road"]: poly(q, (44, 56, 74))
    for q in S["house"]: poly(q, (29, 38, 53))
    n = S["cum"][min(int(k) + 1, len(S["cum"]) - 1)]; new = np.repeat(False, n); i0 = S["cum"][max(0, int(k) - 3)]; new[i0:] = True; c = (S["p"][:n] - eye.astype(np.float32)) @ R.T.astype(np.float32); ok = (c[:, 2] > 1.2) & (c[:, 2] < far * 3); u = c[:, :2] / np.maximum(c[:, 2:], .1) * f + (w_ / 2, h_ / 2); ok &= (u[:, 0] > -9) & (u[:, 0] < w_ + 9) & (u[:, 1] > -9) & (u[:, 1] < h_ + 9)
    j = np.flatnonzero(ok); z = c[j, 2]; o = np.argsort(-z); j, z = j[o], z[o]; fade = np.exp(-(z / far) ** 2)[:, None]; col = np.clip((S["c"][j] / 255.0) ** 0.85 * 255 * 1.08, 0, 255); col = BG + (col - BG) * fade; col[new[j]] = col[new[j]] * .9 + np.array(TRAIL) * .1 * (1 - w) + col[new[j]] * .1 * w; size = np.clip(np.ceil(f * 0.165 / z), 2, 11).astype(int); u = u[j]; a, buf = im.reshape(-1, 3), np.full(h_ * w_, np.inf, np.float32)
    for s in np.unique(size):  # far (small) to near (large); each point is a square, nearer ones win
        q = size == s; x0, y0 = (np.floor(u[q] - s / 2)).astype(int).T; zz, cc = z[q].astype(np.float32), col[q].astype(np.uint8)
        for dy in range(s):
            for dx in range(s):
                x, y = x0 + dx, y0 + dy; g = (x >= 0) & (x < w_) & (y >= 0) & (y < h_); v = y[g] * w_ + x[g]; g2 = zz[g] < buf[v]; v = v[g2]; a[v] = cc[g][g2]; buf[v] = zz[g][g2]
    path = np.r_[S["xy"][: int(k) + 1], at[None]]; path = path[:: max(1, len(path) // 700)] if len(path) > 700 else path; path = np.r_[path, at[None]]; c = cam(np.c_[path, np.full(len(path), .25)]); glow = np.zeros_like(im)
    for a_, b_ in zip(c[:-1], c[1:]):
        if min(a_[2], b_[2]) < .6: continue
        pa, pb = [tuple(int(v) for v in np.round((q[:2] / q[2] * f + (w_ / 2, h_ / 2)).clip(-9e3, 9e3))) for q in (a_, b_)]; th = max(2 * SS, int(f * .16 / a_[2])); cv2.line(im, pa, pb, TRAIL, th, cv2.LINE_AA); cv2.line(glow, pa, pb, TRAIL, th * 2, cv2.LINE_AA)
    s_, c_ = math.sin(yaw), math.cos(yaw); big = 1 + dist / 60; o3 = np.r_[at, 1.5]; q = [o3 + big * (1.3 * np.array([s_, c_, 0]) + x * .75 * np.array([c_, -s_, 0]) + y * .45 * np.array([0, 0, 1])) for x, y in ((-1, 1), (1, 1), (1, -1), (-1, -1))]; c = cam([o3, *q]); u = np.round((c[:, :2] / c[:, 2:] * f + (w_ / 2, h_ / 2))).astype(int); over = im.copy(); cv2.fillPoly(over, [u[1:]], TRAIL, cv2.LINE_AA); im = cv2.addWeighted(over, .35, im, .65, 0)
    for i in range(1, 5):
        for a_, b_ in ((u[0], u[i]), (u[i], u[i % 4 + 1])): cv2.line(im, tuple(map(int, a_)), tuple(map(int, b_)), (255, 214, 140), 2 * SS, cv2.LINE_AA)
    im = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA); glow = cv2.GaussianBlur(cv2.resize(glow, (W, H), interpolation=cv2.INTER_AREA), (0, 0), 7); im = np.clip(im + glow * np.array([.35, .22, .05]), 0, 255).astype(np.uint8)
    have = sorted(int(x.stem) for x in (TMP / "inset").glob("*.png")); e = 1 - ease((t - CLOSE - RISE) / .8); fr = S["frame"][int(k)]
    if have and e > 0: p = cv2.imread(str(TMP / "inset" / f"{min(have, key=lambda q: abs(q - fr))}.png"))[..., ::-1]; hh, ww = p.shape[:2]; r = im[16 : 16 + hh, 16 : 16 + ww]; r[:] = (r * (1 - e) + p * e).astype(np.uint8); cv2.rectangle(im, (15, 15), (16 + ww, 16 + hh), (tuple(int(v) for v in np.array(INK) * e + BG * (1 - e))), 1, cv2.LINE_AA)
    from PIL import Image, ImageDraw, ImageFont
    I = Image.fromarray(im); d = ImageDraw.Draw(I); F = lambda n, b=False: ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if b else ''}.ttf", n); sec = fr / 10
    d.text((18, H - 52), f"{int(sec // 60)}:{int(sec % 60):02d}  ·  {m:,.0f} m", font=F(19, True), fill=INK, stroke_width=2, stroke_fill=(14, 19, 28)); d.text((18, H - 26), "phone video + street map, no GPS track", font=F(12), fill=(190, 198, 208), stroke_width=2, stroke_fill=(14, 19, 28)); d.text((W - 12, H - 12), "© OpenStreetMap contributors", font=F(10), fill=(150, 160, 172), anchor="rs", stroke_width=2, stroke_fill=(14, 19, 28)); return np.array(I)


def one(i): cv2.setNumThreads(1); cv2.imwrite(str(TMP / "frames" / f"{i:04d}.png"), draw(S, i / FPS)[..., ::-1]); return i


if __name__ == "__main__":
    S = load(); TMP.mkdir(exist_ok=True); (TMP / "frames").mkdir(exist_ok=True); (TMP / "inset").mkdir(exist_ok=True); N = round((CLOSE + RISE + HOLD) * FPS)
    if sys.argv[1] == "insets":  # small stills of the video, everything the detector takes for a person or vehicle pixelated
        import torch; from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights as WT
        torch.set_num_threads(3); net = fasterrcnn_resnet50_fpn(weights=WT.COCO_V1, min_size=600, max_size=1400).eval(); count = 0
        for fr in sorted({int(S["frame"][int(when(S, i / FPS)[0])]) for i in range(0, round((CLOSE + RISE) * FPS) + 1, 2)}):
            if (TMP / "inset" / f"{fr}.png").exists() or fr % 3 != int(sys.argv[2]): continue
            im = cv2.imread(f"out/birmingham/work/photos/{fr:06d}.jpg")
            with torch.no_grad(): r = net([torch.from_numpy(im[..., ::-1].copy()).permute(2, 0, 1).float() / 255])[0]
            for b, l, s in zip(r["boxes"].numpy().round().astype(int), r["labels"].numpy(), r["scores"].numpy()):
                if l in (1, 2, 3, 4, 6, 8) and s > .2:
                    x0, y0, x1, y1 = max(b[0] - 4, 0), max(b[1] - 4, 0), b[2] + 4, b[3] + 4; q = im[y0:y1, x0:x1]; count += 1
                    if q.size: q[:] = cv2.resize(cv2.resize(q, (max(1, q.shape[1] // 26), max(1, q.shape[0] // 26)), interpolation=cv2.INTER_AREA), (q.shape[1], q.shape[0]), interpolation=cv2.INTER_NEAREST)
            cv2.imwrite(str(TMP / "inset" / f"{fr}.png"), cv2.resize(im, (232, round(232 * im.shape[0] / im.shape[1])), interpolation=cv2.INTER_AREA))
        print(len(list((TMP / "inset").glob("*.png"))), "stills,", count, "people and vehicles pixelated")
    if sys.argv[1] == "frame":
        for t in map(float, sys.argv[2:]): cv2.imwrite(str(TMP / f"test_{t:g}.png"), draw(S, t)[..., ::-1])
    if sys.argv[1] == "render":
        with Pool(6) as p: print(len(p.map(one, range(N), chunksize=3)), "frames")

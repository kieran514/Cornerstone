"""The 100 Birmingham photos the map has not seen (halfway between mapped ones), on the old 20 blocks and on the seamless S2 cells. Same photos, same rough GPS.
seam_test.py old | new | far | wrong       far: mapped photos within 10 m are not used.       wrong: GPS off by 20 / 50 / 100 m, and GPS at another part of the walk (over 200 m away)
Truth is the point between the two mapped cameras around the photo, each map in its own cameras, so this checks that a map agrees with itself, not its place on Earth."""
import json, os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
import cv2, numpy as np, torch
torch.set_grad_enabled(False); A = ROOT / "out/birmingham_auto"; W = os.path.join(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2])), "vps_ace/birmingham/")
I = json.loads(Path(W + "index.json").read_text()); o = I["origin"]; rng = np.random.default_rng(0); Q = []
for b in I["blocks"]:
    d = f"{W}block_{b['id']:03d}/map/poses/"; P = {int(f[:-4]): np.loadtxt(d + f) for f in os.listdir(d)}
    for n in rng.choice([n for n in sorted(P) if n + 4 in P], 5, replace=False): t = (P[n][:3, 3] + P[n + 4][:3, 3]) / 2 + b["center"]; Q.append((b, n, t, rng.normal(0, 10, 2)))
Q = Q[int(os.environ.get("PART", 0))::int(os.environ.get("PARTS", 1))]
geo = lambda g: (o["lat0"] + g[1] / o["ky"], o["lon0"] + g[0] / o["kx"]); photo = lambda n: cv2.imread(str(ROOT / "out/birmingham/work/photos" / f"{n+2:06d}.jpg")); how = sys.argv[1]


def show(name, e, c, k, ms):
    e, c, k = map(np.array, (e, c, k)); np.savez(ROOT / f"experiments/selfteach/seam_{how}.npz", e=e, n=np.array([q[1] for q in Q]), block=np.array([q[0]["id"] for q in Q])) if how in ("old", "new") else None; print(f"{name:26s} {len(e)} photos | median {100*np.median(e):6.1f} cm | within .1/.25/.5/1/5 m " + "/".join(f"{100*np.mean(e<d):.0f}" for d in (.1, .25, .5, 1, 5)) + f" | worst {e.max():.2f} m | not found {100*np.mean(c==0):.0f}% | wrong (over 5 m): all {100*np.mean((c>0)&(e>5)):.0f}%, sure {100*np.mean((c>=20)&(e>5)):.0f}% | nine passes {100*np.mean(k==9):.0f}%, {np.median(ms):.0f} ms", flush=True)


if how == "old":
    from vps.corner_map import Street
    S = Street(A / "vps_corners"); e, c, k, ms = [], [], [], []
    for b, n, t, g in Q: near = S.near(*geo(t[:2] + g), 3); im = photo(n); s = time.time(); a, _, T, p = S.locate(im, near, b["fov"]); ms.append(1000 * (time.time() - s)); e.append(np.linalg.norm(T[:3, 3] - t) if T is not None else 999); c.append(a); k.append(p)
    show("20 separate blocks", e, c, k, ms)
else:
    from vps.tiles import Tiles
    D = Path(os.environ.get("MAP", A)); S = Tiles(D / "vps_s2"); z = np.load(D / "whole.npz"); at = {int(n): T[:3, 3] for n, T in zip(z["frame"], z["c2w"])}; fov = 2 * np.degrees(np.arctan(z_w / 2 / z["K"][0, 0])) if (z_w := photo(Q[0][1]).shape[1]) else 0; far = np.stack(list(at.values())); rng = np.random.default_rng(1)

    def ask(name, shift, far=0):
        e, c, k, ms = [], [], [], []
        for b, n, _, g in Q:
            t = (at[n] + at[n + 4]) / 2; im = photo(n); lat, lon = geo(shift(t, g)); s = time.time(); G, _, a, p = S.locate(im, lat, lon, fov, allowed=(lambda m: np.linalg.norm(m.C[:, :2, 3] - [(o["lon0"] - m.origin[1]) * o["kx"] + t[0], (o["lat0"] - m.origin[0]) * o["ky"] + t[1]], axis=1) > far) if far else None); ms.append(1000 * (time.time() - s)); e.append(999 if G is None else np.linalg.norm([(G[1] - o["lon0"]) * o["kx"] - t[0], (G[0] - o["lat0"]) * o["ky"] - t[1], G[2] - o["alt0"] - t[2]])); c.append(a); k.append(p)
        show(name, e, c, k, ms); return np.array(e)
    if how == "new": e = ask("S2 cells, one refinement", lambda t, g: t[:2] + g); print("over 25 cm:", [(int(q[1]), round(float(x), 2)) for q, x in zip(Q, e) if x > .25])
    if how == "far": ask("mapped photos over 10 m away", lambda t, g: t[:2] + g, 10)
    if how == "wrong":
        def off(m): return lambda t, g: t[:2] + m * g / np.linalg.norm(g)
        for m in map(int, sys.argv[2:]): ask(f"GPS off by {m} m", off(m)) if m else ask("GPS at another street", lambda t, g: far[rng.choice(np.flatnonzero(np.linalg.norm(far[:, :2] - t[:2], axis=1) > 200))][:2])

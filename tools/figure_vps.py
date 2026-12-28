"""The figure of how a street is mapped and a new photo is placed, from real KITTI data: docs/how_it_works.png. Runs on the CPU."""
import sys; sys.path[:0] = [".", "tools"]
import cv2, numpy as np, torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from lightglue import LightGlue, SuperPoint
from vps.nearby import lifted, pose
from vps.kitti_revisit import OUT, errors, fit
torch.set_grad_enabled(False); torch.set_num_threads(4)
B = "0018_0524"; D = OUT / B; t, m, b, dep = (np.load(D / f) for f in ("truth.npz", "map.npz", "ba.npz", "init.npz")); K, C = m["K"], m["c2w"]
q = 12; rgb = lambda k, n: cv2.imread(str(D / k / "rgb" / str(n)))[..., ::-1]
d = np.linalg.norm(t["map"][:, :3, 3] - t["query"][q, :3, 3], axis=1); near = np.flatnonzero(d < 25); nine = near[np.linspace(0, len(near) - 1, 9).round().astype(int)]; ref = int(nine[np.abs(d[nine] - 4).argmin()])
sp, lg = SuperPoint(max_num_keypoints=2048).eval(), LightGlue(features="superpoint").eval(); T = lambda im: torch.from_numpy(im.copy()).permute(2, 0, 1).float() / 255
G = {i: sp.extract(T(rgb("map", t["map_names"][i])), resize=None) for i in nine}; F = [G[i]["keypoints"][0].numpy() if i in G else np.zeros((0, 2)) for i in range(len(C))]; X = lifted(D, F); rows = np.load(D / "private_boxes.npz")["rows"]; hid = {i: np.zeros(len(F[i]), bool) for i in nine}
for i in nine:  # as in corner_map.py: nothing on people or vehicles
    for b0 in rows[(rows[:, 0] == i) & (rows[:, 2] > 0.3)][:, 3:]: hid[i] |= (F[i] > b0[:2] - 5).all(1) & (F[i] < b0[2:] + 5).all(1)
    X[i][hid[i]] = np.nan
x = np.concatenate([X[i] for i in nine]); w = np.linalg.inv(C[ref]); c = x @ w[:3, :3].T + w[:3, 3]; u = c @ K.T; u = u[:, :2] / u[:, 2:]; im = rgb("query", t["query_names"][q]); H, W = im.shape[:2]
ok = np.flatnonzero(np.isfinite(x).all(1) & (c[:, 2] > 1) & (u > 0).all(1) & (u[:, 0] < W) & (u[:, 1] < H)); s = np.concatenate([G[i]["keypoint_scores"][0].numpy() for i in nine])[ok]; o = np.argsort(-s); cell = (np.floor(u[ok[o]] / 40) @ [1000, 1]).astype(int); by = np.argsort(cell, kind="stable"); at = np.r_[0, np.flatnonzero(np.diff(cell[by])) + 1]; rank = np.empty(len(o), int); rank[by] = np.arange(len(o)) - np.repeat(at, np.diff(np.r_[at, len(o)])); ok = ok[o[np.argsort(rank, kind="stable")[:1024]]]
E = torch.cat([G[i]["descriptors"][0] for i in nine])[ok]; g = sp.extract(T(im), resize=None); M = lg({"image0": g, "image1": dict(keypoints=torch.tensor(u[ok], dtype=torch.float32)[None], descriptors=E[None], image_size=G[ref]["image_size"])})["matches"][0].numpy()
p, y = g["keypoints"][0].numpy()[M[:, 0]].astype(float), x[ok][M[:, 1]].astype(float); P = pose(p, y, K)
v = (y - P[:3, 3]) @ P[:3, :3] @ K.T; inl = np.linalg.norm(v[:, :2] / v[:, 2:] - p, axis=1) < 4
import tempfile; from vps.kitti_revisit import result; result(B, "fig", [str(t["query_names"][q])], [P], [0.0], dict(mb=0, build=0)); err = errors(B, "fig")[0][0][0]; print("matches", len(M), "agree", inl.sum(), "error m", err.round(3)); (OUT / B / "fig.npz").unlink()

INK, SOFT, BLUE, ORANGE, BG = "#1f2328", "#5b636e", "#2a6fdb", "#d9620f", "#ffffff"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK}); fig = plt.figure(figsize=(19, 12.6), facecolor=BG)
def head(x, y, n, title, text): fig.text(x, y, f"{n}  {title}", size=15, weight="bold", va="bottom"); fig.text(x, y - 0.006, text, size=11.5, color=SOFT, va="top", linespacing=1.35)
def ax(x, y, w, h): a = fig.add_axes([x, y, w, h]); a.set_xticks([]); a.set_yticks([]); [e.set_edgecolor("#c9ced6") for e in a.spines.values()]; return a
def arrow(a, b, col=SOFT): fig.add_artist(FancyArrowPatch(a, b, transform=fig.transFigure, arrowstyle="-|>", mutation_scale=22, lw=2.2, color=col))
for y0, h, col, name in ((0.505, 0.475, "#eef4fd", "MAKE THE MAP  (once per street, first drive)"), (0.008, 0.24, "#fdf3ec", "USE THE MAP  (every new photo, second drive)")):
    fig.add_artist(FancyBboxPatch((0.012, y0), 0.976, h, boxstyle="round,pad=0,rounding_size=0.008", transform=fig.transFigure, fc=col, ec="none", zorder=-5)); fig.text(0.022, y0 + h - 0.026, name, size=13, weight="bold", color=BLUE if y0 > 0.4 else ORANGE)
L, w1, gap = 0.022, 0.296, 0.034; xs = [L + i * (w1 + gap) for i in range(3)]; h1 = w1 * H / W * 19 / 12.6
a = ax(xs[0], 0.755, w1, h1); a.imshow(rgb("map", t["map_names"][ref])); head(xs[0], 0.922, "1", "Video + rough GPS", "Only a rough start position is needed")
z = dep["depth"][ref].astype(float); a = ax(xs[1], 0.755, w1, h1); a.imshow(np.log(z.clip(*np.percentile(z, [1, 97]))), cmap="viridis_r", aspect="auto"); head(xs[1], 0.922, "2", "LoopMap", "Camera motion and depth (yellow = near), but not in metres")
def top(a, pts, col, R, s=0.35): a.scatter(*pts[:, :2].T, c=col, s=s, lw=0, rasterized=True); a.set_aspect("equal"); a.set_facecolor("#ffffff")
xb = b["xyz"]; W0 = np.linalg.inv(b["w2c"]); sc = float(m["scale"]); Rm = C[0][:3, :3] @ W0[0][:3, :3].T; pts = sc * (xb - W0[:, :3, 3].mean(0)) @ Rm.T; cam = C[:, :3, 3] - C[:, :3, 3].mean(0)
dirn = np.linalg.svd(cam[:, :2])[2][0]; Q = np.array([dirn, [-dirn[1], dirn[0]]]); pa, ca = pts[:, :2] @ Q.T, cam[:, :2] @ Q.T; keep = (abs(pa[:, 1]) < 22) & (abs(pa[:, 0]) < 62) & (pts[:, 2] < 6)
def street(a): a.set_xlim(-62, 62); a.set_ylim(-62 * h1 * 12.6 / w1 / 19, 62 * h1 * 12.6 / w1 / 19)
a = ax(xs[2], 0.755, w1, h1); top(a, pa[keep], b["rgb"][keep] / 255, None); a.plot(*ca.T, color=BLUE, lw=2.5); street(a); a.plot([42, 52], [-15, -15], color=INK, lw=2); a.text(47, -14, "10 m", ha="center", va="bottom", size=10, bbox=dict(fc="white", ec="none", pad=1)); head(xs[2], 0.922, "3", "Street map + BA", "The street map sets position and size; BA sharpens the cameras")
i1 = 0.535; a = ax(xs[0], i1, w1, h1); a.imshow(rgb("map", t["map_names"][ref])); k = F[ref][~hid[ref]][np.argsort(-G[ref]["keypoint_scores"][0].numpy()[~hid[ref]])[:256]]; a.scatter(*k.T, s=16, fc="none", ec="#ffd400", lw=1.1); a.set_xlim(0, W); a.set_ylim(H, 0); head(xs[0], i1 + h1 + 0.024, "4", "Find corners, every 5 m", "256 per photo, none on people or vehicles. Each gets a fingerprint")
sel = np.concatenate([X[i] for i in nine]); sel = sel[np.isfinite(sel).all(1)] - C[:, :3, 3].mean(0); sa = sel[:, :2] @ Q.T
a = ax(xs[1], i1, w1, h1); top(a, sa, BLUE, None, 2); a.plot(*ca.T, color="#9aa3ae", lw=1.2); a.scatter(*ca[nine].T, s=45, c=ORANGE, zorder=5, ec="white"); street(a); head(xs[1], i1 + h1 + 0.024, "5", "Give each corner its 3D position", "From BA's camera and LoopMap's depth (corners of 9 photos)")
a = ax(xs[2], i1, w1, h1); a.imshow(rgb("map", t["map_names"][ref]), alpha=0.22); a.plot([0, W], [H, 0], color="#c62828", lw=5); a.plot([0, W], [0, H], color="#c62828", lw=5); a.set_xlim(0, W); a.set_ylim(H, 0); head(xs[2], i1 + h1 + 0.024, "6", "Delete the photos", "They aren't needed again")
arrow((xs[0] + w1 + .004, .81), (xs[1] - .004, .81)); arrow((xs[1] + w1 + .004, .81), (xs[2] - .004, .81)); arrow((xs[0] + w1 + .004, .59), (xs[1] - .004, .59)); arrow((xs[1] + w1 + .004, .59), (xs[2] - .004, .59))
fig.add_artist(FancyBboxPatch((0.012, 0.258), 0.976, 0.237, boxstyle="round,pad=0,rounding_size=0.008", transform=fig.transFigure, fc="#f3f4f6", ec=INK, lw=1.8, zorder=-5)); fig.text(0.022, 0.47, "WHAT IS SAVED", size=13, weight="bold")
a = ax(xs[0], 0.27, w1, h1); a.set_facecolor("#10151c"); a.scatter(*u[ok].T, s=5, c="#7db4ff", lw=0); a.set_xlim(0, W); a.set_ylim(H, 0); fig.text(xs[0], 0.27 + h1 + 0.006, "1,024 saved corners, drawn from step 1's camera", size=11.5, color=SOFT)
fig.text(xs[1], 0.437, "For each corner", size=13, weight="bold", va="top"); fig.text(xs[1], 0.413, "•  3D position in metres (east, north, up)\n•  fingerprint (256 numbers)", size=12.5, va="top", linespacing=1.6)
fig.text(xs[1], 0.353, "For each mapped photo, without the photo", size=13, weight="bold", va="top"); fig.text(xs[1], 0.329, "•  camera position and direction\n•  short summary, to pick the most similar one", size=12.5, va="top", linespacing=1.6)
fig.text(xs[2], 0.437, "Is it private?", size=13, weight="bold", va="top"); fig.text(xs[2], 0.413, "Better than photos, but not fully private.\n\nThe dots already show the shape of the street, the\ndetector can miss people, and researchers\nhave rebuilt recognisable pictures from saved\ncorners and their fingerprints.", size=12.5, va="top", linespacing=1.5)
yb = 0.026; a = ax(xs[0], yb, w1, h1); a.imshow(im); a.scatter(*p[inl].T, s=14, fc="none", ec="#ffd400", lw=1.1); a.set_xlim(0, W); a.set_ylim(H, 0); head(xs[0], yb + h1 + 0.022, "7", "New photo: find its corners", "Near the rough GPS, load the corners of the 9 most similar views")
a = ax(xs[1], yb, w1, h1); hh = 0.5; small = cv2.resize(im, (W, H)); a.imshow(np.vstack([small, np.full((20, W, 3), 255, np.uint8), np.full((H, W, 3), (16, 21, 28), np.uint8)]), aspect="auto"); r = u[ok][M[:, 1]]; a.scatter(u[ok][:, 0], u[ok][:, 1] + H + 20, s=2, c="#4a6a94", lw=0)
for j in np.random.default_rng(1).choice(np.flatnonzero(inl), 40, replace=False): col = plt.cm.hsv((j * 37 % 180) / 180); a.plot([p[j, 0], r[j, 0]], [p[j, 1], r[j, 1] + H + 20], color=col, lw=0.9)
a.set_xlim(0, W); a.set_ylim(2 * H + 20, 0); head(xs[1], yb + h1 + 0.022, "8", "Match to the saved corners", f"{inl.sum()} matches agree; 40 are drawn")
a = ax(xs[2], yb, w1, h1); ps = (P[:3, 3] - C[:, :3, 3].mean(0))[:2] @ Q.T; f = P[:2, 2] @ Q.T; ya = (y[inl] - C[:, :3, 3].mean(0))[:, :2] @ Q.T
for e in ya[:: max(1, len(ya) // 60)]: a.plot([ps[0], e[0]], [ps[1], e[1]], color="#f0b48a", lw=0.6)
top(a, sa, BLUE, None, 2); a.scatter(*ps, s=130, c=ORANGE, zorder=6, ec="white", lw=1.5); street(a); a.annotate("", ps + 9 * f / np.linalg.norm(f), ps, arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2.5), zorder=7); head(xs[2], yb + h1 + 0.022, "9", "Solve the camera's position", f"PnP-RANSAC; this photo came out {err*100:.0f} cm from KITTI's position")
arrow((xs[0] + w1 + .004, .09), (xs[1] - .004, .09)); arrow((xs[1] + w1 + .004, .09), (xs[2] - .004, .09))
fig.savefig("docs/how_it_works.png", dpi=100)

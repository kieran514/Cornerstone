"""Paper figure: where each way of measuring distance gets lost, and which ruler the map favours along the way. CPU."""
import os
import json, sys; sys.path[:0] = [".", "tools"]
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
from maploc.osm.tiling import TileManager
from maploc.utils.geo import BoundaryBox, Projection
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 7, "pdf.fonttype": 42, "axes.linewidth": .6, "axes.spines.top": False, "axes.spines.right": False})
B, O = Path(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2]))), Path("experiments/selfteach"); W = B / "lamaria/runs/sequence_1_19"
GREY, AMBER, BLACK, TRUE = "#7b8290", "#D97706", "#18181B", "#59b37a"
SETS = (("LaMAria 1-19, unseen walk", [W / "causal_%d.npz", W / "height/causal_%d.npz", W / "both/causal_%d.npz"]), ("KITTI 09, live windows", [O / ("navpf_0033_live_%s_%%d.npz" % t) for t in ("tight", "height", "both")]))
fig = plt.figure(figsize=(7.0, 3.35), dpi=300); gs = fig.add_gridspec(2, 2, height_ratios=(2.5, 1), hspace=.24, wspace=.03, left=.078, right=.995, top=.94, bottom=.115)
for c, (name, files) in enumerate(SETS):
    Z = [[np.load(str(f) % s) for s in range(3)] for f in files]; gt = Z[0][0]["gt"]; a = fig.add_subplot(gs[0, c]); lo, hi = gt[:, :2].min(0), gt[:, :2].max(0); mid = (lo + hi) / 2; half = (hi - lo) / 2 + 45; ratio = 1.75
    turn = half[1] > half[0]; half = half[::-1] if turn else half; half = np.array([max(half[0], half[1] * ratio), max(half[1], half[0] / ratio)]); rot = (lambda q: np.c_[-(np.asarray(q)[:, 1] - mid[1]), np.asarray(q)[:, 0] - mid[0]]) if turn else (lambda q: np.asarray(q)[:, :2] - mid)
    ext = half[::-1] if turn else half
    if c == 0:
        pr = Projection(*np.load(B / "lamaria/gt/sequence_1_19.npz")["ll"][0]); N, E = {}, {}
        for f in Path("cache").glob("osm_47.3*_8.5*.json"):
            for x in json.load(open(f))["elements"]:
                if x["type"] == "node": N[x["id"]] = (x["lat"], x["lon"])
                elif x["type"] == "way": E[x["id"]] = x
        ids = [i for i, (y, x) in N.items() if 47.2 < y < 47.5 and 8.3 < x < 8.8]; xy = dict(zip(ids, pr.project(np.array([N[i] for i in ids]))))
        for x in E.values():
            t = x.get("tags", {}); q = np.array([xy[i] for i in x["nodes"] if i in xy])
            if len(q) < 2 or (abs(q - mid) > ext + 60).all(0).any() and not (abs(q - mid) < ext + 60).all(1).any(): continue
            if "building" in t: a.fill(*rot(q).T, color="#e9e4de", lw=0, zorder=1)
            elif "highway" in t: a.plot(*rot(q).T, color="#c8ccd2", lw=.45 if t["highway"] in ("service", "footway", "path", "steps", "cycleway", "track") else 1.3, zorder=2)
    else:
        tm = TileManager.load(Path("datasets/kitti/tiles.pkl")); b = BoundaryBox(mid - ext, mid + ext); r = tm.query(b).raster; r = np.asarray(r); im = np.ones((*r.shape[1:], 3)); im[r[0] == tm.groups["areas"].index("building") + 1] = (.914, .894, .87); road = np.isin(r[1], [tm.groups["ways"].index(k) + 1 for k in ("road", "path", "cycleway", "busway") if k in tm.groups["ways"]]); im[road] = (.74, .76, .79)
        im = np.rot90(im) if turn else im; a.imshow(im, extent=(-half[0], half[0], -half[1], half[1]), zorder=0, interpolation="antialiased")
    walked = np.r_[0, np.cumsum(np.linalg.norm(np.diff(gt[:, :2], axis=0), axis=1))]
    a.plot(*rot(gt).T, color=TRUE, lw=4.2, alpha=.55, solid_capstyle="round", zorder=3, label="Ground truth")
    for zs, col, lab, ls, lw in zip(Z, (GREY, AMBER, BLACK), ("LoopMap's scale only", "Camera height only", "Map chooses (ours)"), ("-", "-", "-"), (.9, .9, 1.15)):
        for s, z in enumerate(zs):
            a.plot(*rot(np.c_[z["x"], z["y"]]).T, color=col, lw=lw if s == 0 else lw * .55, ls=ls, zorder=4 + (col == BLACK), label=lab if s == 0 else None)
        z = zs[0]; e = np.hypot(z["x"][-1] - gt[z["frame"][-1], 0], z["y"][-1] - gt[z["frame"][-1], 1]); q = rot([[z["x"][-1], z["y"][-1]]])[0]
        print(name, lab, "end error %.1f m, end at %.0f of %.0f m" % (e, walked[z["frame"][-1]], walked[-1]), "inside view", (abs(q) < half).all())
        if e > 15 and (abs(q) < half).all(): a.scatter(*q, marker="x", s=18, c=col, lw=1.1, zorder=7)
    a.scatter(*rot(gt[:1])[0], s=16, c="w", ec=BLACK, lw=.9, zorder=8); a.set_xlim(-half[0], half[0]); a.set_ylim(-half[1], half[1]); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([]); [q.set_visible(True) or q.set_color("#c8ccd2") for q in a.spines.values()]
    a.set_title(f"({'ab'[c]}) {name}", size=8, pad=3); u = 100; a.plot([half[0] * .95 - u, half[0] * .95], [-half[1] * .9] * 2, color=BLACK, lw=1.4, zorder=9); a.text(half[0] * .95 - u / 2, -half[1] * .86, "100 m", ha="center", va="bottom", size=6, zorder=9)
    if c == 0: a.legend(loc="lower left", fontsize=5.8, frameon=True, framealpha=.9, edgecolor="none", borderpad=.3, handlelength=1.6)
    b = fig.add_subplot(gs[1, c])
    for s, z in enumerate(Z[2]): b.plot(walked[z["frame"]], 100 * z["ruler"], color=BLACK, lw=1.1 if s == 0 else .5, alpha=1 if s == 0 else .6)
    b.axhline(50, color="#b8bdc6", lw=.6, ls=":"); b.set_ylim(0, 100); b.set_xlim(0, walked[-1]); b.set_yticks([0, 50, 100]); b.set_xlabel("Distance travelled (m)", labelpad=1.5); b.fill_between([0, walked[-1]], 50, 100, color=AMBER, alpha=.10, lw=0); b.fill_between([0, walked[-1]], 0, 50, color=GREY, alpha=.13, lw=0)
    b.set_yticklabels(["LoopMap", "50 / 50", "Height"] if c == 0 else [], size=6); b.set_title("Which ruler the map favours", size=6.5, pad=2)
fig.savefig("out/figs/fig_ruler.pdf"); fig.savefig("out/figs/fig_ruler.png", dpi=250)

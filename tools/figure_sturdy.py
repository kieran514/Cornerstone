"""Two figures: matched corners with the current and the sturdier matching (needs tools/match_view.py), and the seams before and after (vps/seam_test.py old, new).
python tools/figure_sturdy.py -> out/figs/fig_sturdy, fig_seam (pdf, png)"""
import json, numpy as np, cv2
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"], "pdf.fonttype": 42, "font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False})
PICK = (("900", "snow", 8, "Snowstorm", ""), ("4700", "night", 4, "Night (brightened here to be seen)", "_lit")); read = lambda n: cv2.imread(f"out/matches/img/{n}.jpg")[..., ::-1]
fig, axs = plt.subplots(1, 4, figsize=(7.0, 2.42), dpi=300)
for c, (s, cond, n, title, lit) in enumerate(PICK):
    d = json.load(open(f"out/matches/{s}.json")); p = next(q for q in d["photos"] if q["name"] == f"{s}_{cond}_{n}"); h, gap = d["h"], 16; view = str(p["ways"]["sturdy"]["view"])
    for r, (w, name) in enumerate((("now", "Current"), ("sturdy", "Sturdier"))):
        a, q = axs[2 * c + r], p["ways"][w]; v = str(q["view"]); a.imshow(read(p["name"] + lit), extent=(0, 1000, h, 0)); a.imshow((read(f"{s}_map_{v}") * .7).astype(np.uint8), extent=(0, 1000, 2 * h + gap, h + gap)); k = np.array(d["views"][v]); a.scatter(k[:, 0], k[:, 1] + h + gap, s=.9, c="#5cc8ff", lw=0)
        m = np.array([x for x in q["m"] if x[4]]).reshape(-1, 5); a.add_collection(LineCollection([((x[0], x[1]), (x[2], x[3] + h + gap)) for x in m], colors="#ffd21f", lw=.45, alpha=.8)); a.scatter(np.r_[m[:, 0], m[:, 2]], np.r_[m[:, 1], m[:, 3] + h + gap], s=4, fc="none", ec="#ffd21f", lw=.5)
        lost = q["error"] is None or q["error"] > 5; a.text(.03, .985, "not found" if lost else f"{100*q['error']:.0f} cm  ·  {q['agree']} corners", transform=a.transAxes, va="top", size=5.8, weight="bold", color="w", bbox=dict(boxstyle="round,pad=.28", fc="#b3261e" if lost else "#14181f", ec="none", alpha=.9)); print(p["name"], w, q["error"], q["agree"])
        a.set_xlim(0, 1000); a.set_ylim(2 * h + gap, 0); a.set_xticks([]); a.set_yticks([]); [e.set_visible(False) for e in a.spines.values()]; a.set_xlabel(name, size=7.5, labelpad=3)
        if c + r == 0: a.text(-.03, .75, "New photo", transform=a.transAxes, rotation=90, ha="right", va="center", size=6.5); a.text(-.03, .25, "Saved map", transform=a.transAxes, rotation=90, ha="right", va="center", size=6.5)
fig.subplots_adjust(.022, .075, .998, .915, .025); [fig.text(x, .945, t[3], ha="center", size=8, weight="bold") for x, t in zip((.264, .756), PICK)]
[fig.savefig(f"out/figs/fig_sturdy.{e}", dpi=250) for e in ("pdf", "png")]
z = np.load("out/birmingham_auto/whole.npz"); at = np.r_[0, np.cumsum(np.linalg.norm(np.diff(z["c2w"][:, :2, 3], axis=0), axis=1))]; old, new = (np.load(f"experiments/selfteach/seam_{k}.npz") for k in ("old", "new")); x = np.interp(old["n"] + 2, z["frame"], at) / 1000
fig, a = plt.subplots(figsize=(3.4, 1.95), dpi=300); a.scatter(x, 100 * old["e"], s=13, marker="^", fc="white", ec="#71717A", lw=.8, label="20 blocks, refined apart"); a.scatter(x, 100 * new["e"], s=11, c="#18181B", lw=0, label="S2 cells, refined as one")
a.axhline(25, color="#71717A", lw=.6, ls=":"); a.text(.0, 27, "25 cm", size=6, ha="left", va="bottom", color="#52525B"); a.set_yscale("log"); a.set_yticks([1, 10, 100], ["1 cm", "10 cm", "1 m"]); a.set_ylim(.5, 1500); a.set_xlabel("Distance along the walk (km)"); a.set_ylabel("Position error"); a.legend(frameon=False, loc="upper left", ncol=1, handletextpad=.2, borderaxespad=0, fontsize=6.8); fig.tight_layout(pad=.3)
[fig.savefig(f"out/figs/fig_seam.{e}", dpi=250) for e in ("pdf", "png")]; print("over 25 cm:", (old["e"] > .25).sum(), (new["e"] > .25).sum(), "worst", old["e"].max().round(2), new["e"].max().round(2))

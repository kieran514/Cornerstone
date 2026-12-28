"""The Birmingham walk with LoopMap's scale only, camera height only, and the map choosing: docs/walk.png. CPU."""
import csv, glob, json, math
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; import numpy as np
LAT, LON = map(float, open("out/birmingham_start.txt").read().split()); kx, ky = 111320 * math.cos(math.radians(LAT)), 110574; N, W = {}, {}
for q in glob.glob(f"cache/osm_{LAT:.1f}*_{LON:.1f}*.json"):
    for x in json.load(open(q))["elements"]:
        if x["type"] == "node": N[x["id"]] = ((x["lon"] - LON) * kx, (x["lat"] - LAT) * ky)
        elif x["type"] == "way": W[x["id"]] = x
fig, axs = plt.subplots(1, 3, figsize=(16.5, 10.6), facecolor="white")
for ax, (d, title) in zip(axs, (("birmingham", "LoopMap's scale only\nmisses the turn at 14 minutes"), ("birmingham_fixed", "Camera height only"), ("birmingham_auto", "The map chooses the ruler"))):
    for x in W.values():
        t = x.get("tags", {}); P = np.array([N[i] for i in x["nodes"] if i in N])
        if len(P) < 2: continue
        if "building" in t: ax.fill(*P.T, color="#e6e0da", zorder=1)
        if "highway" in t: ax.plot(*P.T, color="#b9bdc3", lw=1 if t["highway"] in ("service", "footway", "path") else 3, zorder=2)
    r = np.array([[float(q[k]) for k in ("seconds", "lon", "lat", "confidence")] for q in csv.DictReader(open(f"out/{d}/track.csv"))]); x, y = (r[:, 1] - LON) * kx, (r[:, 2] - LAT) * ky; s = ax.scatter(x[::5], y[::5], c=r[::5, 3], s=9, cmap="viridis", vmin=0, vmax=1, zorder=5)
    for m in range(0, int(r[-1, 0] // 60) + 1, 2): ax.annotate(f"{m}", (np.interp(m * 60, r[:, 0], x), np.interp(m * 60, r[:, 0], y)), xytext=(6, 3), textcoords="offset points", fontsize=9, color="#1f2328", zorder=6)
    ax.set_xlim(-260, 220); ax.set_ylim(-190, 720); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=13); ax.plot([-240, -140], [-170, -170], color="#1f2328", lw=3); ax.text(-190, -160, "100 m", ha="center", fontsize=9)
    print(d, "%.0f m" % np.hypot(np.diff(x[::10]), np.diff(y[::10])).sum(), "end", round(x[-1]), round(y[-1]), "confidence below 0.5: %.0f%%" % (100 * np.mean(r[:, 3] < .5)))
fig.subplots_adjust(left=.01, right=.99, top=.93, bottom=.09, wspace=.03); c = fig.colorbar(s, cax=fig.add_axes([.35, .055, .3, .014]), orientation="horizontal"); c.set_label("share of the filter's guesses that agree   (numbers on the route: minutes; map © OpenStreetMap contributors)", fontsize=10); fig.savefig("docs/walk.png", dpi=90)

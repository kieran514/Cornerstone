"""Paper figure: held-out views of the splat, real photo against LoopMap's cameras, ours and COLMAP's; and the Boreas turn-around seen from above. CPU."""
import os
from pathlib import Path
import json, sys, cv2, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"], "pdf.fonttype": 42})
F = os.path.join(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2])), "splat/clip/"); COL = (("Held-out photo", None), ("LoopMap cameras", "loopmap"), ("Ours: + search + BA", "ours"), ("COLMAP cameras", "colmap_typical"))
ROWS = (("001624", (430, 470, 330)), ("001696", (500, 330, 330)))
fig, axs = plt.subplots(2, 4, figsize=(7.0, 2.72), dpi=300)
for r, (n, (x, y, w)) in enumerate(ROWS):
    real = cv2.imread(F + f"images/{n}.jpg"); print(real.shape)
    for c, (name, m) in enumerate(COL):
        im = real if m is None else cv2.imread(F + f"fair/splat_{m}/{n}.jpg"); im = cv2.resize(im, (1024, 1024), interpolation=cv2.INTER_AREA) if im.shape[0] != 1024 else im; h = int(w * .72); a = axs[r, c]; q = np.clip(255 * (im[y : y + h, x : x + w, ::-1] / 255.) ** .7, 0, 255).astype(np.uint8); a.imshow(q, interpolation="lanczos"); a.set_xticks([]); a.set_yticks([]); [e.set_visible(False) for e in a.spines.values()]
        if r == 0:
            t = name
            if m: s = json.load(open(F + f"fair/splat_{m}/scores.json"))["mean"]; t += f"\n{s[0]:.1f} dB, SSIM {s[1]:.2f}"
            a.set_title(t, size=6.8, pad=3, linespacing=1.25)
fig.subplots_adjust(.003, .004, .997, .885, .018, .025); fig.savefig("out/figs/fig_splat.pdf"); fig.savefig("out/figs/fig_splat.png", dpi=220)

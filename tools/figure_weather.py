"""Paper figure: one summer map, the same two places in sun, rain, snow and at night, with the corners that agree. Needs out/figs/match_*.npz (figure_matches.py)."""
import sys, cv2, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"], "pdf.fonttype": 42})
ROWS = (("6000", (6, 6, 6, 6)), ("900", (6, 6, 6, 6))); C = ("clear", "rain", "snow", "night"); NAME = ("Clear", "Rain", "Snowstorm", "Night")
fig, axs = plt.subplots(2, 4, figsize=(7.0, 1.80), dpi=300)
for r, (s, ns) in enumerate(ROWS):
    for c, (cond, n) in enumerate(zip(C, ns)):
        z = np.load(f"out/figs/match_{s}_{cond}_{n}.npz"); im = cv2.imread(str(z["photo"]))[..., ::-1]; h, w = im.shape[:2]; a = axs[r, c]; top, bot = int(h * .10), int(h * .90)
        if cond == "night":  # right half brightened, only for the reader
            q = im[:, w // 2 :].astype(float) / 255; im = im.copy(); im[:, w // 2 :] = (255 * np.clip(q * 3.2, 0, 1) ** 0.6).astype(np.uint8)
        P, K = z["pose"], z["K"]; found = np.isfinite(P).all(); err = np.linalg.norm(P[:3, 3] - z["true"][:3, 3]) if found else np.nan
        a.imshow(im[top:bot], extent=(0, w, bot, top), interpolation="lanczos")
        if cond == "night": a.axvline(w / 2, color="w", lw=0.6, ls=(0, (3, 2))); a.text(w * .5 - 14, top + 22, "as filmed", color="w", size=4.6, ha="right", va="top"); a.text(w * .5 + 14, top + 22, "brightened", color="w", size=4.6, ha="left", va="top")
        if found:
            v = (z["all"] - P[:3, 3]) @ P[:3, :3] @ K.T; u = v[:, :2] / np.where(v[:, 2:] > .1, v[:, 2:], np.nan); near = (v[:, 2] > 1) & (v[:, 2] < 60) & (u > [0, top]).all(1) & (u < [w, bot]).all(1)
            a.scatter(*u[near].T, s=.35, c="#5cc8ff", lw=0, alpha=.75, rasterized=True); k = z["u"][z["ok"]]; k = k[(k[:, 1] > top) & (k[:, 1] < bot)]; a.scatter(*k.T, s=6.5, fc="none", ec="#ffd21f", lw=.65, rasterized=True)
        t = f"{100*err:.0f} cm  ·  {z['agree']} corners agree" if found else "not found"
        a.text(0.02, 0.03, t, transform=a.transAxes, size=5.9, weight="bold", color="w", va="bottom", bbox=dict(boxstyle="round,pad=.28", fc="#14181f" if found else "#b3261e", ec="none", alpha=.88))
        a.set_xlim(0, w); a.set_ylim(bot, top); a.set_xticks([]); a.set_yticks([]); [e.set_visible(False) for e in a.spines.values()]
        if r == 0: a.set_title(NAME[c], size=8, pad=3)
fig.subplots_adjust(0.003, 0.004, 0.997, 0.925, 0.018, 0.03); fig.savefig(f"out/figs/fig_weather.pdf"); fig.savefig("out/figs/fig_weather.png", dpi=250)

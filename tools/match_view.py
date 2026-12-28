"""Data for the corner-match viewer (match_view.html): every Boreas photo of a street against the saved summer map, two ways of matching.
python tools/match_view.py STREET...      lightglue environment, STREET 900 2200 4700 6000 -> out/matches/{STREET}.json and pictures
The mapping photo is shown for the reader only: the map itself holds corners, not photos."""
import json, shutil, sys; sys.path[:0] = [".", "tools"]
from pathlib import Path
import cv2, numpy as np, torch
from vps.corner_map import CornerMap
from vps.nearby import Eyes
from vps.public import split
from vps.robust import Sturdy, agree, brighten, V
OUT, WAYS, WIDE = Path("out/matches"), dict(now="base", sturdy="lit+more"), 1000
if __name__ == "__main__":
    torch.set_grad_enabled(False); eyes = Eyes(); S = Sturdy(eyes); (OUT / "img").mkdir(parents=True, exist_ok=True); shutil.copy("tools/match_view.html", OUT / "index.html")
    for s in sys.argv[1:]:
        m = CornerMap(f"experiments/selfteach/corner/map_boreas_boreas_{s}.npz", eyes); tf, tP, _, _ = split(V / f"boreas_{s}", "train"); z = WIDE / m.wh[0]; C = m.C.copy(); C[:, :3, 3] += m.mid; own = [int(np.linalg.norm(tP[:, :3, 3] - c[:3, 3], axis=1).argmin()) for c in C]; X = m.X + m.mid; views, photos = {}, []

        def drawn(T, K, x):
            c = (x - T[:3, 3]) @ T[:3, :3]; q = c @ K.T; u = q[:, :2] / np.where(abs(q[:, 2:]) > 1e-6, q[:, 2:], 1); return u, (c[:, 2] > 0.5) & (u > 0).all(1) & (u < m.wh).all(1)
        for c in ("clear", "rain", "snow", "night"):
            f, T, K, _ = split(V / f"boreas_{s}", f"test_{c}")
            for n in range(len(f)):
                im = cv2.imread(str(f[n])); name = f"{s}_{c}_{n}"; small = cv2.resize(im, None, fx=z, fy=z, interpolation=cv2.INTER_AREA); cv2.imwrite(str(OUT / f"img/{name}.jpg"), small, [1, 82]); cv2.imwrite(str(OUT / f"img/{name}_lit.jpg"), brighten(small), [1, 82]); seen, ways = {}, {}
                for w, how in WAYS.items():
                    P, k, passes = S.locate(m, im, K[n], how, seen); u, x, _ = S.pairs; ok = agree(P, u, x, K[n], 4) if P is not None and len(u) else np.zeros(len(u), bool); J = seen["J"]; seen_in = {j: drawn(C[j], m.K, x[ok])[1].sum() for j in J}; best = min((j for j in J if seen_in[j] >= 0.75 * max(seen_in.values())), key=lambda j: np.linalg.norm(C[j][:3, 3] - P[:3, 3])) if ok.any() else J[0]
                    v, on = drawn(C[best], m.K, x); a = np.c_[u, v, ok][on]; _, i = np.unique(np.round(a[:, :4] / 3), axis=0, return_index=True); a = a[i]; views[int(best)] = 0; d = np.linalg.norm(P[:3, 3] - T[n][:3, 3]) if P is not None else None
                    ways[w] = dict(view=int(best), agree=int(k), passes=passes, error=None if d is None else round(float(d), 3), away=round(float(np.linalg.norm(C[best][:3, 3] - T[n][:3, 3])), 1), m=[[round(float(q) * z, 1) for q in r[:4]] + [int(r[4])] for r in a])
                photos.append(dict(name=name, cond=c, n=n, ways=ways))
        for j in views:
            cv2.imwrite(str(OUT / f"img/{s}_map_{j}.jpg"), cv2.resize(cv2.imread(str(tf[own[j]])), None, fx=z, fy=z, interpolation=cv2.INTER_AREA), [1, 80]); u, on = drawn(C[j], m.K, X[m.at[j] : m.at[j + 1]]); views[j] = [[round(float(q) * z, 1) for q in r] for r in u[on]]
        (OUT / f"{s}.json").write_text(json.dumps(dict(w=WIDE, h=round(m.wh[1] * z), photos=photos, views=views))); print(s, len(photos), "photos,", round((OUT / f"{s}.json").stat().st_size / 1e6, 1), "MB", flush=True)

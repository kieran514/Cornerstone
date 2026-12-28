"""The corners behind chosen Boreas answers, for the paper's figures: out/figs/match_{SCENE}_{CONDITION}_{N}.npz. The code of corner_map.py, on the CPU.
python tools/figure_matches.py SCENE:CONDITION:N ...   (lightglue environment)"""
import os
import sys; sys.path[:0] = [".", "tools"]
import numpy as np, cv2, torch
torch.Tensor.cuda = lambda s, *a, **k: s; torch.nn.Module.cuda = lambda s, *a, **k: s; make = torch.tensor; torch.tensor = lambda *a, **k: make(*a, **{q: v for q, v in k.items() if q != "device"}); as_t = torch.as_tensor; torch.as_tensor = lambda *a, **k: as_t(*a, **{q: v for q, v in k.items() if q != "device"})
torch.set_grad_enabled(False); torch.set_num_threads(3)
from vps.corner_map import CornerMap, ENOUGH
from vps.nearby import Eyes
from vps.public import split
from pathlib import Path
V = (Path(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2]))) / "vps_ace/public"); eyes = Eyes()
for a in sys.argv[1:]:
    s, c, n = a.split(":"); n = int(n); m = CornerMap(f"experiments/selfteach/corner/map_boreas_boreas_{s}.npz", eyes); z = np.load(f"experiments/selfteach/corner/boreas_boreas_{s}.npz"); i = np.flatnonzero(z["cond"] == c)[n]; f, T, K, _ = split(V / f"boreas_{s}", f"test_{c}"); assert str(f[n]) == str(z["photo"][i])
    im = cv2.imread(str(f[n])); K = K[n]; g = eyes.points(im); J = m.nearest(im); M1 = m.match(g, np.flatnonzero(np.isin(m.photo, J)), J[0], 1024); P, k = m.solve(g, M1, K); M, way = M1, 1
    if k < ENOUGH: M9 = np.concatenate([m.match(g, np.arange(m.at[j], m.at[j + 1]), j) for j in J]); P9, k9 = m.solve(g, M9, K); P, k, M, way = (P9, k9, M9, 9) if P9 is not None else (P, k, M, 9)
    p = g["keypoints"][0].numpy(); x = m.X + m.mid; ok = np.zeros(len(M), bool)
    if P is not None: v = (x[M[:, 1]] - P[:3, 3]) @ P[:3, :3] @ K.T; ok = (np.linalg.norm(v[:, :2] / v[:, 2:] - p[M[:, 0]], axis=1) < 4) & (v[:, 2] > 0)
    old = z["nine" if z["n1"][i] < ENOUGH and z["n9"][i] > 0 else "one"][i]; e = lambda A: np.nan if A is None or not np.isfinite(A).all() else np.linalg.norm(A[:3, 3] - T[n][:3, 3])
    np.savez(f"out/figs/match_{s}_{c}_{n}.npz", photo=str(f[n]), K=K, true=T[n], pose=np.full((4, 4), np.nan) if P is None else P, saved=old, u=p[M[:, 0]], x=x[M[:, 1]], ok=ok, agree=k, way=way, all=x, views=m.C[J], mid=m.mid, seen=np.array([str(q) for q in J]))
    print(a, "agree", k, "passes", way, "error %.2f m, in the scores %.2f m (%d, %d)" % (e(P), e(old), z["n1"][i], z["n9"][i]), flush=True)

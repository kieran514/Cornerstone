"""Rough GPS 60 m off (hard.py's "gps" case): pick the 9 photos by how similar they look within 100 m, not by GPS alone -> hard_gps_look"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
import cv2, numpy as np, torch
from vps.kitti_revisit import OUT, result
from vps.hard import picks
from vps.nearby import Eyes, pose
from vps.patches import Map
torch.set_grad_enabled(False); eyes = Eyes()
for b in sys.argv[1:]:
    m = Map(OUT / b, eyes); t, Q = picks(b); C = m.C[:, :2, 3]; along = np.linalg.svd(C - C.mean(0))[2][0]
    for c in ("clear", "gps"):
        P = []; rng = np.random.default_rng(int(b[-4:]))
        for q in Q:
            im = cv2.imread(str(OUT / b / "hard" / c / str(t["query_names"][q]))); g = eyes.points(im); kp = g["keypoints"][0].cpu().numpy(); look = (m.L @ eyes.look(im)).cpu().numpy(); here = t["query"][q, :2, 3] + rng.normal(0, 7, 2)
            if c == "gps": here = here + 60 * along * (1 if (C.mean(0) - here) @ along > 0 else -1)
            near = np.flatnonzero(np.linalg.norm(C - here, axis=1) < 100); near = near if len(near) > 8 else np.arange(len(C)); I = []
            for i in near[np.argsort(-look[near])]:
                if all(abs(i - j) >= 3 for j in I): I.append(i)
                if len(I) == 9: break
            e, x = m.choose(np.array(I), I[0], "rep", 1024, rng); M = eyes.match(g, e); P.append(pose(kp[M[:, 0]].astype(float), x[M[:, 1]].astype(float), m.K))
        result(b, f"hard_{c}_look", [str(t["query_names"][q]) for q in Q], P, [0.0], dict(mb=0, build=0))

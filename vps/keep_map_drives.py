"""The decision table on the real drives: the map's own views are measured from the photos that made it, then the unseen drives go past in the order they were filmed.
keep_map_drives.py   (CPU) -> out/birmingham_drives/vps_s2/{views,visits}.npz. Also a simulated change: one street's matches are blanked, to see that it alone is remapped, and when."""
import csv, json, sys
from datetime import datetime
from multiprocessing.pool import ThreadPool
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import cv2, numpy as np
from fuse_common import D, HOME, M, xy_of
from vps.keep_map import BLUR, CHANGED, SPREAD, alike, near, photo_quality, plan
MAP, ASKED = ROOT / "out/birmingham_drives/vps_s2", ROOT / "experiments/selfteach/drives_test32"; cv2.setNumThreads(1)
C, T = (json.loads((D / f"shots/{n}.json").read_text()) for n in ("clips", "trips")); day = lambda t: datetime.fromisoformat(C[T[t - 1][0] - 1]["start"]).toordinal()
photo = lambda t, k: cv2.imread(str(M / f"trip{t:02d}/work/photos/{int(k):06d}.jpg"))


def measure(jobs):
    with ThreadPool(6) as p: return np.array(p.map(lambda j: photo_quality(photo(*j)), jobs))


def views():
    f = MAP / "views.npz"
    if f.exists(): return np.load(f)["v"]
    V, jobs = [], []
    for t in sorted({int(p.name.split(".d")[1][:2]) for p in MAP.glob("*.d*.npz")}):
        R = np.array([[float(r[k]) for k in ("seconds", "lat", "lon", "heading_deg")] for r in csv.DictReader((D / f"map/trip{t:02d}/track.csv").open())]); xy = xy_of(R[:, 1:3]); go = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        for i in np.unique(np.searchsorted(go, np.arange(0, go[-1], 5.0)).clip(0, len(R) - 1)): V.append((*xy[i], R[i, 3])); jobs.append((t, round(R[i, 0] * 10)))
    v = np.c_[np.array(V), measure(jobs)]; np.savez(f, v=v, drive=[j[0] for j in jobs]); return v


def drives():
    A = {}
    for f in sorted(ASKED.glob("*.npz")):
        t = int(f.stem); r = np.load(f)["r"]; r = r[r[:, 0] == 0]; A[t] = np.c_[r[:, 6:9], measure([(t, k) for k in r[:, 1]]), np.full(len(r), t), np.full(len(r), day(t)), r[:, 2]]
    return dict(sorted(A.items(), key=lambda a: a[1][0, 6]))


def go_past(A, V, say=""):
    seen, last = np.zeros((0, 8)), {}
    for t, p in A.items():
        S = plan(p, V, seen); last[t] = S; tot = {w: sum(b - a for a, b, q in S if q == w) for w in ("skip", "watch", "remap", "replace", "map")}; seen = np.r_[seen, p]
        print(f"{say}drive {t:2d}, {datetime.fromordinal(int(p[0,6])).date()}, light {np.median(p[:,3]):3.0f}, sharpness {np.median(p[:,4]):4.0f}: " + ", ".join(f"{w} {v:.0f} m" for w, v in tot.items() if v >= 1), flush=True)
    return seen, last


if __name__ == "__main__":
    V, A = views(), drives(); print(f"map: {len(V)} views, light {np.median(V[:,3]):.0f}, sharpness {np.median(V[:,4]):.0f}"); seen, _ = go_past(A, V); np.savez(MAP / "visits.npz", v=seen)
    def judges(p, end): v = V[near(V, *p[:3])]; e = seen[near(seen, *p[:3], SPREAD) & (seen[:, 5] != end)]; return len({q[5] for q in e if len(v) and alike(q[3], np.median(v[:, 3])) and q[4] >= BLUR * np.median(v[:, 4])})
    G = {t: np.array([judges(p, t) for p in A[t]]) >= CHANGED - 1 for t in A}; end = max(G, key=lambda t: G[t].sum()); P, J = A[end], G[end]  # the drive most often passed by two others in like light goes last
    c = P[max(range(len(P)), key=lambda i: J[np.hypot(P[:, 0] - P[i, 0], P[:, 1] - P[i, 1]) < 100].sum())]
    print(f"\nsimulated change: 200 m no longer matches. {100*J.mean():.0f}% of drive {end}, taken as the last to pass, was also passed by {CHANGED-1}+ others in like light")
    B = {t: A[t].copy() for t in sorted(A, key=lambda t: (t == end, A[t][0, 6]))}; B[end][:, 6] += 99
    for p in B.values(): p[(np.hypot(p[:, 0] - c[0], p[:, 1] - c[1]) < 100) & (np.abs((p[:, 2] - c[2] + 180) % 360 - 180) < 45), 7] = 0
    _, L = go_past(B, V, "  "); P = B[end]; hit = [(round(a), round(b)) for a, b, w in L[int(P[0, 5])] if w == "remap"]; print("  asked to remap, metres along the last drive:", hit, "| changed there:", [round(float(g)) for g in (lambda go, i: go[i][[0, -1]])(np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1))], (np.hypot(P[:, 0] - c[0], P[:, 1] - c[1]) < 100))])

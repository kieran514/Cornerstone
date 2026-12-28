"""Before mapping a drive: which parts does the map already have? Needs only its photos and a rough start (or GPS), so no reconstruction is wasted on known streets.
A photo every EVERY seconds is placed in the map; the search follows the last sure place and widens with the time since. A street counts as known only from the same
direction, because photos of the other direction do not match.
seen_before.py TRIP LAT LON [MAP]   -> dashcam/seen/tripNN.npz and what to do with each stretch (keep_map.py). Run it again once refilter_anchored.py has found the route"""
import json, os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import numpy as np
EVERY, SURE, FASTEST, START, WIDEST = 2.0, 20, 25.0, 120.0, 350.0  # seconds; corners; m/s; metres: how rough the start is, widest search
GAP, COLLAR, SHORT = 16.0, 4.0, 10.0  # seconds: longest unanswered gap still taken as known, overlap for joining a new piece on, shortest piece worth mapping


def believable(t, xy, sure):
    """Sure answers a car could have driven between: the longest chain (a lone wrong answer cannot break it)."""
    I = np.flatnonzero(sure); n = len(I); best, back = np.ones(n, int), np.full(n, -1)
    for b in range(n):
        for a in range(b):
            if np.linalg.norm(xy[I[b]] - xy[I[a]]) <= FASTEST * (t[I[b]] - t[I[a]]) + 10 and best[a] + 1 > best[b]: best[b], back[b] = best[a] + 1, a
    keep = np.zeros(len(t), bool); k = int(best.argmax()) if n else -1
    while k >= 0: keep[I[k]] = True; k = back[k]
    return keep


def stretches(t, keep, gap=GAP, collar=COLLAR, short=SHORT):
    """[(from, to, known)] in seconds, end to end. A new piece reaches `collar` seconds into the known street on each side."""
    first, last = float(t[0]), float(t[-1]); known = []
    for q in t[keep]:
        if known and q - known[-1][1] <= gap: known[-1][1] = float(q)
        else: known.append([float(q), float(q)])
    known = [(first if a - first <= short else a + collar, last if last - b <= short else b - collar) for a, b in known]; out, at = [], first
    for a, b in known:
        if b - a < 2: continue  # one lucky answer is not a street
        if a > at: out.append((at, a, False))
        out.append((a, b, True)); at = b
    return out + ([(at, last, False)] if at < last else [])


def ask(photos, start, where, fov, every=EVERY, fps=10, gps=None):
    """gps: (seconds -> (lat, lon, metres of error)) if the camera has one"""
    import cv2, torch
    from vps.tiles import Tiles, scales
    torch.set_grad_enabled(False); tiles = Tiles(where); kx, ky = scales(start[0]); to = lambda la, lo: np.array([(lo - start[1]) * kx, (la - start[0]) * ky]); at, when, rows = np.array(start, float), 0.0, []; near = START
    for k in range(0, len(photos), int(every * fps)):
        s = k / fps; error = min(WIDEST, near + FASTEST * (s - when)); la, lo = at
        if gps: la, lo, error = gps(s)
        g, T, n, _ = tiles.locate(cv2.imread(str(photos[k])), la, lo, fov, error)
        rows.append((s, n, *(g if g is not None else (np.nan,) * 3), np.degrees(np.arctan2(T[0, 2], T[1, 2])) % 360 if g is not None else np.nan))
        if g is not None and n >= SURE and (np.linalg.norm(to(*g[:2]) - to(*at)) <= near + FASTEST * (s - when) + 20): at, when, near = np.array(g[:2]), s, 30.0
    r = np.array(rows); xy = np.c_[(r[:, 3] - start[1]) * kx, (r[:, 2] - start[0]) * ky]; return r, xy


def between(t, xy, yaw, keep, reach=60.0):
    """Where the photos without a sure answer were taken: on the line between placed neighbours less than `reach` metres apart, else unknown (nan)."""
    I, xy, yaw = np.flatnonzero(keep), np.where(keep[:, None], xy, np.nan), np.where(keep, yaw, np.nan)
    for a, b in zip(I[:-1], I[1:]):
        if b - a > 1 and np.linalg.norm(xy[b] - xy[a]) < reach: k = np.arange(a + 1, b); f = (t[k] - t[a]) / (t[b] - t[a]); xy[k] = xy[a] + f[:, None] * (xy[b] - xy[a]); yaw[k] = (yaw[a] + f * ((yaw[b] - yaw[a] + 180) % 360 - 180)) % 360
    return xy, yaw


if __name__ == "__main__":
    import cv2
    from fuse_common import D, M, xy_of
    from vps.keep_map import photo_quality, plan
    from vps.keep_map_drives import day
    t = int(sys.argv[1]); ph = sorted((M / f"trip{t:02d}/work/photos").glob("*.jpg")); a = time.time(); to = D / "seen"; to.mkdir(exist_ok=True); f = to / f"trip{t:02d}.npz"; where = Path(sys.argv[4] if len(sys.argv) > 4 else ROOT / "out/birmingham_drives/vps_s2")
    if f.exists(): r = np.load(f)["r"]
    else: r, _ = ask(ph, (float(sys.argv[2]), float(sys.argv[3])), where, np.degrees(2 * np.arctan(640 / 1000)))
    xy = xy_of(r[:, 2:4]); keep = believable(r[:, 0], xy, r[:, 1] >= SURE); pxy, yaw = between(r[:, 0], xy, r[:, 4 + 1], keep)
    route = M / f"trip{t:02d}/ruleranchor_0.npz"
    if route.exists():  # second look: the route between the placed photos is known now
        z = np.load(route); k = r[:, 0] * 10; on = ~np.isfinite(pxy[:, 0]) & (k >= z["frame"][0]) & (k <= z["frame"][-1]); way = xy_of(z["ll"]); pxy[on] = np.c_[[np.interp(k[on], z["frame"], way[:, j]) for j in (0, 1)]].T; yaw[on] = np.interp(k[on], z["frame"], np.unwrap(z["yaw"], period=360)) % 360
    q = np.array([photo_quality(cv2.imread(str(ph[int(round(s * 10))]))) for s in r[:, 0]]); visits = np.c_[pxy, yaw, q, np.full(len(r), t), np.full(len(r), day(t)), np.where(keep, r[:, 1], 0)]
    old = np.load(where / "visits.npz")["v"] if (where / "visits.npz").exists() else np.zeros((0, 8)); W = plan(visits, np.load(where / "views.npz")["v"], old[old[:, 5] != t], along=r[:, 0] * 8.0)  # 8 m/s: only to weigh stretches whose length is unknown
    np.savez(f, r=r, xy=xy, keep=keep, visits=visits, start=[float(sys.argv[2]), float(sys.argv[3])], pieces=np.array([(a / 8, b / 8, w in ("skip", "watch")) for a, b, w in W], float), plan=[w for _, _, w in W])
    print(f"trip {t}: {len(r)} photos, {time.time()-a:.0f} s, {keep.sum()} placed surely, light {np.median(q[:,0]):.0f}, sharpness {np.median(q[:,1]):.0f} | " + ", ".join(f"{w} {a/8:.0f}-{b/8:.0f} s" for a, b, w in W), flush=True)

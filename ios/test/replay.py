"""The app's position fusion (Fusion.swift, compiled for Linux) on the route of the Birmingham walk. The route is real; VIO, GPS and photo errors are SIMULATED:
VIO    ARKit-like: 1% length error, direction drifting 0.5 degrees per root(100 m), unknown start and direction
GPS    normal or bad ("canyon") as in tools/fuse_gps.py, one reading a second
VPS    one photo a second, 10 cm and 0.4 degrees, answered 0.2 to 1 s later; the share that is found and the share that is wrong (1 to 40 m off, yet "sure") vary by case
replay.py SWIFT_BINARY [FIRST_SEED]"""
import subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from fuse_gps import fake_gps
z = np.load(ROOT / "out/birmingham_auto/whole.npz"); T = z["c2w"]; tk = z["frame"] / 10; tk = tk - tk[0]; HZ = 10; t = np.arange(0, tk[-1], 1 / HZ); P = np.stack([np.interp(t, tk, T[:, i, 3]) for i in range(3)], 1); yaw = np.interp(t, tk, np.unwrap(np.arctan2(T[:, 0, 2], T[:, 1, 2])))
FIRST = int(sys.argv[2]) if len(sys.argv) > 2 else 0; LAT, LON, K = 50.0, 0.0, (111229.0, 71695.8)  # moved to a made-up place; metres per degree there


def case(gps, found, wrong, seed, dead=()):
    r = np.random.default_rng(seed); d = np.diff(P, axis=0); s = np.r_[0, np.cumsum(np.hypot(d[:, 0], d[:, 1]))]; turn = r.uniform(-np.pi, np.pi) + np.cumsum(np.r_[0, r.normal(size=len(d)) * np.radians(.5) * np.sqrt(np.diff(s) / 100)]); k = 1 + r.normal() * .01; c, q = np.cos(turn[:-1]), np.sin(turn[:-1])
    V = np.c_[np.cumsum(np.r_[0, k * (c * d[:, 0] - q * d[:, 1])]), np.cumsum(np.r_[0, k * (q * d[:, 0] + c * d[:, 1])]), P[:, 2] - P[0, 2]]; vy = yaw - turn
    G = fake_gps(P[::HZ, :2], t[::HZ], gps, seed); sd = np.full(len(G), 5.0 if gps == 'normal' else 12.0); ev = []; geo = lambda p: f"{LAT + p[1] / K[0]:.9f} {LON + p[0] / K[1]:.9f}"; first = 1 if found else 2; ok = True
    for i in range(len(t)):
        ev.append((t[i], 1, f"V {t[i]} {V[i,0]} {V[i,1]} {V[i,2]} {vy[i]}"))
        if i % HZ == 0:
            j = i // HZ
            if np.isfinite(G[j]).all(): ev.append((t[i], 2, f"G {geo(G[j])} {sd[j]}"))
            ok = r.random() < (found + .75 * (1 - found) if ok else .25 * found) if found else False  # found and not found come in stretches
            if ok and not any(a <= s[i] <= b for a, b in dead):
                e = np.r_[r.normal(0, .07, 2), r.normal(0, .1)]; y = np.degrees(yaw[i]) + r.normal(0, .4)
                if r.random() < wrong: e[:2] = r.uniform(1, 40) * np.array([np.cos(a := r.uniform(0, 7)), np.sin(a)]); y += r.uniform(-30, 30)
                p = P[i] + e; ev.append((t[i] + r.uniform(.2, 1), 3, f"P {geo(p)} {p[2]} {y} 90 {V[i,0]} {V[i,1]} {V[i,2]} {vy[i]}"))
    ev.sort(key=lambda e: e[:2]); o = np.array([l.split() for l in subprocess.run([sys.argv[1]], input="\n".join(e[2] for e in ev), capture_output=True, text=True, check=True).stdout.splitlines()], float)
    i = np.round(o[:, 0] * HZ).astype(int); e = np.hypot((o[:, 2] - LON) * K[1] - P[i, 0], (o[:, 1] - LAT) * K[0] - P[i, 1]); y = abs((o[:, 4] - np.degrees(yaw[i]) + 180) % 360 - 180); g = np.linalg.norm(G - P[::HZ, :2], axis=1); return e, y, o[:, 6], g[np.isfinite(g)], o[:, 5]


D = ((400, 500), (900, 1000))
C = [("normal", 0, 0, ()), ("canyon", 0, 0, ()), ("normal", .9, .003, ()), ("normal", .5, .03, ()), ("canyon", .5, .03, ()), ("canyon", .3, .15, ()), ("canyon", .7, .03, D)]
with ThreadPoolExecutor(6) as ex: R = list(ex.map(lambda a: case(*a[0][:3], a[1], a[0][3]), [(c, s) for c in C for s in range(FIRST, FIRST + 3)]))
print(f"{P.shape[0]/HZ/60:.0f} min walk, 3 runs a case, errors in metres (median / worst 5% / worst)")
for n, c in enumerate(C):
    q = R[3 * n:3 * n + 3]; e, y, m, g, b = [np.concatenate([x[i] for x in q]) for i in range(5)]; v = m == 2; f = lambda e: f"{np.median(e):5.2f} / {np.percentile(e, 95):5.2f} / {e.max():5.1f}"
    print(f"GPS {c[0]:7} photos found {100*c[1]:3.0f}%, wrong {100*c[2]:4.1f}%{' + two 100 m gaps' if c[3] else '':18}| GPS alone {f(g)} | app {f(e)} | heading {np.nanmedian(y):.1f} deg" + (f" | while it says VPS ({100*v.mean():.0f}%): {f(e[v])}, off by over twice what it says {100*np.mean(e[v] > 2*b[v]):.1f}%" if v.any() else ""))

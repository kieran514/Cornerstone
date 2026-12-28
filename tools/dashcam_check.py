"""Did a mapped dashcam trip end where it should? dashcam_check.py TRIP_FOLDER TRIP. Times and places from the walk's map (vps/dashcam.py), and the house itself."""
import csv, sys, numpy as np
from pathlib import Path
from local_anchors import load_anchors
R = list(csv.DictReader(open(sys.argv[1] + "/track.csv"))); T, la, lo, cf = [np.array([float(r[k]) for r in R]) for k in ("seconds", "lat", "lon", "confidence")]; k = 111320 * np.cos(np.radians(la.mean())); H = next(iter(load_anchors().values()), (float(la[0]), float(lo[0])))
e, n = (lo - H[1]) * k, (la - H[0]) * 111250; v = np.hypot(np.interp(T + 2, T, e) - e, np.interp(T + 2, T, n) - n) / 2 * 2.237; print("length %.0f m | over 40 mph %.0f%% of the time, top %.0f mph | unsure %.0f%% | last point %.0f m from the house" % (np.hypot(np.diff(e), np.diff(n)).sum(), 100 * np.mean(v > 40), np.percentile(v, 99), 100 * np.mean(cf < .5), np.hypot(e[-1], n[-1])))
z = np.load(f"experiments/selfteach/dashcam/{int(sys.argv[2]):02d}_arrives.npz")["r"]; a = T[-1] + 0.1 - 80
for q in z[z[:, 1] >= 12]: i = np.argmin(abs(T - a - q[0])); print("  %.0f s: route is %.0f m from the photo match (%d corners)" % (T[i], np.hypot(e[i] - (q[3] - H[1]) * k, n[i] - (q[2] - H[0]) * 111250), q[1]))

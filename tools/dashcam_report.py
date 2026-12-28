"""Where a mapped trip went, every 30 seconds, with the nearest named road. dashcam_report.py TRIP..."""
import os
from pathlib import Path
import csv, sys, json, numpy as np
M = os.path.join(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2])), "dashcam/maps/"); k = 67700
E = json.load(open("/tmp/claude-1000/s/071867100151/scratchpad/osm/area.json"))["elements"]; W = [(w["tags"]["name"], w["center"]["lat"], w["center"]["lon"]) for w in E if w["type"] == "way" and "highway" in w["tags"]]
for t in sys.argv[1:]:
    R = list(csv.DictReader(open(f"{M}trip{int(t):02d}/track.csv"))); T, la, lo, cf = [np.array([float(r[c]) for r in R]) for c in ("seconds", "lat", "lon", "confidence")]
    e, n = lo * k, la * 111250; v = np.hypot(np.interp(T + 2, T, e) - e, np.interp(T + 2, T, n) - n) / 2 * 2.237; s = np.r_[0, np.cumsum(np.hypot(np.diff(e), np.diff(n)))]
    print(f"== trip {t}: {s[-1]/1000:.1f} km, top {np.percentile(v,99):.0f} mph, over 40 mph {100*np.mean(v>40):.0f}%, unsure {100*np.mean(cf<.5):.0f}%")
    for q in np.arange(0, T[-1] + 1, 30):
        i = np.argmin(abs(T - q)); d = [np.hypot((w[1] - la[i]) * 111250, (w[2] - lo[i]) * k) for w in W]; print("%4.0f s %5.0f m %3.0f mph c%.2f %.5f,%.5f %s" % (q, s[i], v[i], cf[i], la[i], lo[i], W[int(np.argmin(d))][0] if min(d) < 250 else "-"))

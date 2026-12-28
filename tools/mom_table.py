"""All ten sequences with MoM's metric, against its Table 12 (sequence 03 is not available)."""
import sys
from mom_metrics import *

NAMES = {"00": "0027", "01": "s01", "02": "s02", "04": "s04", "05": "0018", "06": "0020", "07": "s07", "08": "s08", "09": "0033", "10": "s10"}
PAPER = {  # 2D ATE, position R@1/3/5, yaw R@1/3/5: MoM, then AutoCompass + VGGT-Omega
    "00": ((1.29, 60.5, 95.9, 100, 84.9, 99.5, 99.6), (1.63, 39.7, 96.1, 100, 73.2, 96.8, 99.7)),
    "01": ((100.78, 0.7, 18.9, 23.9, 50.8, 83.2, 83.5), (282.51, 7.0, 19.6, 21.4, 28.1, 48.2, 68.1)),
    "02": ((2.07, 33.8, 85.0, 98.1, 76.8, 99.6, 100), (1423.43, 0, 0, 0, 0, 0, 0)),
    "04": ((2.68, 0, 73.9, 98.1, 100, 100, 100), (2.96, 16.3, 65.5, 90.5, 100, 100, 100)),
    "05": ((0.93, 69.8, 100, 100, 93.3, 100, 100), (309.01, 0, 0.2, 0.4, 0, 0, 0)),
    "06": ((1.62, 34.6, 100, 100, 91.9, 99.0, 100), (1.76, 24.7, 96.2, 100, 87.1, 99.7, 100)),
    "07": ((1.22, 42.7, 100, 100, 83.8, 100, 100), (1.29, 41.5, 100, 100, 72.9, 99.1, 100)),
    "08": ((1.84, 37.7, 90.7, 100, 82.6, 100, 100), (2.25, 21.9, 85.5, 98.1, 69.8, 99.6, 100)),
    "09": ((1.93, 17.9, 91.0, 100, 69.6, 100, 100), (2.45, 15.2, 82.3, 96.0, 45.8, 89.6, 97.2)),
    "10": ((1.55, 37.8, 97.1, 100, 90.9, 99.5, 100), (2.12, 20.3, 83.3, 100, 61.3, 100, 100)),
}


def block(motion, start):
    rows = {}
    for q, d in NAMES.items():
        zs = [np.load(f) for f in sorted(OUT.glob(f"navpf_{d}_{motion}_{start}_?.npz"))]
        if zs:
            kept = sum(np.isnan(evaluate(z, z["poses"], z["gt"])["lost"]) for z in zs)
            rows[q] = np.mean([metric(z) for z in zs], 0), f"{kept}/{len(zs)}"
    return rows


fmt = lambda x: "ATE %7.1f | %5.1f %5.1f %5.1f | %5.1f %5.1f %5.1f" % tuple(x)
print("MoM"); [print(" ", q, fmt(PAPER[q][0])) for q in PAPER]
for i, n in enumerate(("MoM", "AC+VGGT")):
    print(f"{n:22} mean of 10  ", fmt(np.mean([PAPER[q][i] for q in PAPER], 0)), "| median ATE %.2f" % np.median([PAPER[q][i][0] for q in PAPER]))
for a in sys.argv[1:] or ("loopmap pose", "loopmap mom", "rtk pose", "vo pose"):
    rows = block(*a.split())
    print(a)
    for q, (x, kept) in rows.items():
        print(" ", q, fmt(x), "never lost", kept)
    if rows:
        print(f"  mean of {len(rows)}: ", fmt(np.mean([r[0] for r in rows.values()], 0)), "| median ATE %.2f" % np.median([r[0][0] for r in rows.values()]))

"""The new start (navpf4) and the road rule on dashcam trips, one seed each, against the routes in use. Changes no route: it prints a verdict.
road_test.py run|show TRIP...   run waits for dashcam_all.py, then adds trips 12, 10, 13 if they fit poorly or leave the road at speed.
Rule, fixed before the first run: better if the fit rises by 0.05 or the off-road time falls by 1 s, and neither the other of the two nor a known end (by over 10 m) gets worse."""
import json, os, subprocess, sys, time
from dashcam_all import AT, ENV, OUT, PY, ROOT, W, begin, info
import numpy as np
from fuse_common import xy_of
from offroad import Roads, moving_off


def facts(t, name, R):
    z = np.load(OUT / f"trip{t:02d}/{name}"); xy = xy_of(z["ll"]); g = AT.get(W[str(t)][1]) if not info(t).get("back") else None
    return float(z["fit"]), moving_off(z["frame"], xy, R)[0], float(np.linalg.norm(xy[-1] - xy_of([g])[0])) if g else None, xy[-1]


def better(a, b):
    """a: now, b: new; (fit, off-road seconds, end error or None)"""
    if b[0] < a[0] - 0.05 or b[1] > a[1] + 1 or b[0] < 1 or (a[2] is not None and b[2] > a[2] + 10): return False
    return b[0] >= a[0] + 0.05 or b[1] <= a[1] - 1


def show(trips):
    R = Roads(); ends = {}
    for t in trips:
        a, b = facts(t, info(t)["file"], R), facts(t, "rulerroad_0.npz", R); ends[t] = b[3]; say = lambda x: "  -  " if x is None else f"{x:3.0f} m"
        print(f"trip {t:2d}: fit {a[0]:.2f} -> {b[0]:.2f} | off-road at speed {a[1]:4.1f} -> {b[1]:4.1f} s | end off by {say(a[2])} -> {say(b[2])} | end moved {np.linalg.norm(a[3]-b[3]):.0f} m | {'BETTER' if better(a, b) else 'keep the old one'}", flush=True)
    same = {t: ends[t] if t in ends else xy_of(np.load(OUT / f"trip{t:02d}/{info(t)['file']}")["ll"][-1:])[0] for t in map(int, W) if W[str(t)][1] == W["14"][1] and (info(t).get("ok") or t in ends)}
    print("should end in one place: " + ", ".join(f"trips {a} and {b} {np.linalg.norm(same[a]-same[b]):.0f} m apart" for a in same for b in same if a < b), flush=True)


if __name__ == "__main__":
    trips = [int(t) for t in sys.argv[2:]]
    if sys.argv[1] == "run":
        while subprocess.run(["pgrep", "-f", "tools/dashcam_all.py"], capture_output=True).stdout: time.sleep(5)
        R = Roads(); trips += [t for t in (12, 10, 13) if info(t) and t not in trips and (not info(t)["ok"] or facts(t, info(t)["file"], R)[1] > 0)]; print("trips", trips, flush=True)
        for t in trips:
            at, radius, back, start = begin(t); o = subprocess.run([PY, "-W", "ignore", "tools/refilter_next.py", str(t), *map(str, at), str(radius)], cwd=ROOT, env={**ENV, "ROADS": "1", "SEEDS": "0", "TAG": "road", **({"BACK": "1"} if back else {})}, capture_output=True, text=True)
            print("\n".join(l[:260] for l in (o.stdout + o.stderr).splitlines() if l.startswith("trip") or "direction" in l or "Error" in l), flush=True)
            if o.returncode: print(f"trip {t} FAILED", o.stderr[-900:], flush=True); break
        else: show(trips); print("ROADTESTDONE", flush=True)
    else: show(trips)

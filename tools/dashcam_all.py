"""Maps the dashcam's trips one after another: straightened video, LoopMap's movement, then the street map with refilter.py's fixed rules. The known end only reports the error.
A trip without a known start begins where an earlier trusted trip parked, or runs backwards from its known end. dashcam_all.py TRIP...   finished stages are kept."""
import csv, json, os, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; D = (Path(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2]))) / "dashcam"); OUT = D / "maps"; PY = str(ROOT / ".venv/bin/python")
sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
import numpy as np
from local_anchors import load_anchors
AT = load_anchors(D); W = json.loads((D / "places.json").read_text())["trips"] if (D / "places.json").exists() else {}
ENV = {**os.environ, "PYTHONPATH": ".:tools", "LOOPMAP_WINDOW": "48", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
KEPT = {2: "flip0", 3: "fixed_0.004_0", 8: "fixed_0.004_1", 9: "n1.2c3_0.004_0", 22: "fixed_0.004_0"}  # already run with the same rules


def info(t): f = OUT / f"trip{t:02d}/info.json"; return json.loads(f.read_text()) if f.exists() else {}


def begin(t):
    a, b = W[str(t)]
    if a in AT: return AT[a], 25, False, a
    for s in range(1, 23):  # another trusted trip that parked there; its last point has drifted a little
        if a and W[str(s)][1] == a and info(s).get("ok") and not info(s).get("back"): z = np.load(OUT / f"trip{s:02d}/{info(s)['file']}"); return tuple(z["ll"][-1]), 60, False, f"where trip {s} parked"
    return AT[b], 25, True, f"backwards from {b}"


def finish(t, name, back, start, say=print):
    d = OUT / f"trip{t:02d}"; z = np.load(d / name); fit, end = float(z["fit"]), AT.get(W[str(t)][1]); ll, T = z["ll"], z["frame"] / 10
    miss = float(np.hypot((ll[-1, 0] - end[0]) * 111250, (ll[-1, 1] - end[1]) * 67700)) if end and not back else None
    with (d / "track.csv").open("w") as f: w = csv.writer(f); w.writerow("seconds lat lon height_m heading_deg confidence".split()); w.writerows([f"{a:.1f}", f"{b[0]:.7f}", f"{b[1]:.7f}", 0, f"{c:.1f}", f"{s:.2f}"] for a, b, c, s in zip(T, ll, z["yaw"], z["share"]))
    ok = fit > 1; (d / "info.json").write_text(json.dumps(dict(trip=t, back=back, start=W[str(t)][0], end=W[str(t)][1], miss=miss, fit=fit, ok=ok, file=name)))
    say(time.strftime("%H:%M"), f"trip {t} (from {start}): fit {fit:.2f} {'ok' if ok else 'POOR, not trusted'}, " + (f"ends {miss:.0f} m from {W[str(t)][1]}" if miss is not None else "no known end to check"), flush=True)


def run(*c, log): subprocess.run([str(x) for x in c], check=True, cwd=ROOT, env=ENV, stdout=log, stderr=subprocess.STDOUT)


if __name__ == "__main__":
    from loopmap_chain import chain
    for t in map(int, sys.argv[1:]):
        d = OUT / f"trip{t:02d}"; work = d / "work"; work.mkdir(parents=True, exist_ok=True)
        try:
            if t in KEPT:
                if not (d / "track_first.csv").exists() and (d / "track.csv").exists(): (d / "track.csv").rename(d / "track_first.csv")
                finish(t, KEPT[t], False, W[str(t)][0]) if (d / KEPT[t]).exists() else finish(t, f"ruler{KEPT[t]}.npz", False, W[str(t)][0]); continue
            at, radius, back, start = begin(t); f = D / f"trips/trip{t:02d}{'_back' if back else ''}.mp4"
            with (OUT / f"trip{t:02d}.log").open("a") as log:
                if not f.exists(): tmp = f.with_suffix(".part.mp4"); run(PY, "tools/dashcam_video.py", t, tmp, *["reverse"] * back, log=log); tmp.rename(f)
                if not (work / "photos/done").exists(): (work / "photos").mkdir(exist_ok=True); run("ffmpeg", "-v", "error", "-y", "-i", f, "-q:v", "3", "-start_number", "0", work / "photos/%06d.jpg", log=log); (work / "photos/done").touch()
                if not (work / "motion.npz").exists():
                    run(os.path.join(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2])), "loopmap/venv/bin/python"), "-W", "ignore", "tools/loopmap_video.py", work / "photos", work / "chunks", ROOT.parent / "model.safetensors", 4, "full", log=log); chain("video", work / "chunks", work / "motion.npz")
                subprocess.run([PY, "-W", "ignore", "tools/refilter.py", str(t), str(at[0]), str(at[1]), str(radius)], check=True, cwd=ROOT, env={**ENV, "TAG": "final", **({"BACK": "1"} if back else {})}, stdout=log, stderr=subprocess.STDOUT)
            finish(t, "rulerfinal.npz", back, start)
        except Exception as e: print(time.strftime("%H:%M"), f"trip {t} FAILED: {str(e)[-300:]}", flush=True)
    print("ALLDONE", flush=True)

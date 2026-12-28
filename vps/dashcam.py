"""Does the map from the walk recognise its streets from the dashcam, on other days and at night? The drives that leave or reach the house beside the walk.
dashcam.py ask PART PARTS | table         lightglue environment. No true position exists: a right answer shows as a smooth drive, a wrong one as a jump.
Lens measured with COLMAP on two clips (61 degrees across, strong barrel bend); the bonnet and date stamp are cut off."""
import json, os, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
import cv2, numpy as np
D, CARD, TO = (Path(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2]))) / "dashcam"), (Path(os.environ.get("DATA_ROOT", "/data")) / "NEXTBASE/DCIM"), ROOT / "experiments/selfteach/dashcam"
K0, BEND = np.array([[1080.8, 0, 640], [0, 1050.2, 360], [0, 0, 1]]), np.array([-0.4236, 0.1484, -0.0039, -0.0033]); K = np.array([[1000.0, 0, 640], [0, 1000.0, 360], [0, 0, 1]]); LOW, EACH, LONG = 590, 2.0, 80.0
MAPX = cv2.initUndistortRectifyMap(K0, BEND, None, K, (1280, 720), cv2.CV_32FC1)


def straight(im): return cv2.remap(im, *MAPX, cv2.INTER_LINEAR)[:LOW]


def windows():
    """(trip, "leaves" or "arrives", [(clip file, seconds into the clip, seconds since the window's start)])"""
    C, T, W = json.loads((D / "shots/clips.json").read_text()), json.loads((D / "shots/trips.json").read_text()), json.loads((D / "places.json").read_text())["trips"]; out = []
    for t, g in enumerate(T, 1):
        S = [(C[n - 1]["clip"], C[n - 1]["seconds"]) for n in g]; whole = sum(s for _, s in S)
        home_tag = os.environ.get("CORNERSTONE_HOME_TAG", "origin")
        for way, ok in (("leaves", W[str(t)][0] == home_tag), ("arrives", W[str(t)][1] == home_tag)):
            if not ok: continue
            a = 0 if way == "leaves" else max(0, whole - LONG); q, at = [], 0
            for f, s in S: q += [(f, x - at, x - a) for x in np.arange(a, min(a + LONG, whole), EACH) if at <= x < at + s - 1.2]; at += s
            out.append((t, way, q))
    return out


def ask(part, parts):
    import torch
    from vps.finder import polite
    from vps.nearby import Eyes
    from vps.robust import Sturdy
    from vps.tiles import Area
    torch.set_grad_enabled(False); eyes = Eyes(); S = Sturdy(eyes); m = Area(sorted((ROOT / "out/birmingham_mended/vps_s2").glob("*.npz")), eyes); TO.mkdir(exist_ok=True)
    for t, way, q in windows()[part::parts]:
        rows = []
        for f, s, at in q:
            r = f.replace("_", "/") + ".AVI"; p = D / "DCIM" / r; src = CARD / r; p = p if p.exists() else src
            raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{s:.2f}", "-i", str(p), "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True).stdout
            if len(raw) != 1280 * 720 * 3: continue
            polite(); im = np.frombuffer(raw, np.uint8).reshape(720, 1280, 3); g = straight(im); a = time.time(); T, n, _ = S.locate(m, g, K, "lit+more", {}); la, lo, up = m.place(T) if T is not None else (np.nan,) * 3
            rows.append((at, n, la, lo, up, np.degrees(np.arctan2(T[0, 2], T[1, 2])) % 360 if T is not None else np.nan, im.mean(), 1000 * (time.time() - a), s))
        R = np.array(rows); np.savez(TO / f"{t:02d}_{way}.npz", r=R, clip=[c for c, _, _ in q][:len(R)]); print(f"trip {t} {way}: {len(R)} photos, brightness {np.median(R[:,6]):.0f}, found {np.sum(R[:,1]>=12)}, sure {np.sum(R[:,1]>=20)}, most corners {R[:,1].max():.0f}, {np.median(R[:,7]):.0f} ms", flush=True)


if __name__ == "__main__": ask(int(sys.argv[2]), int(sys.argv[3]))

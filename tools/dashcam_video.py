"""One trip of the dashcam as one straightened video: its clips joined, the lens bend removed, the bonnet and date stamp cut off, the lens centre kept in the middle.
dashcam_video.py TRIP OUT.mp4 [reverse: last photo first, for a trip whose end is known but not its start]      10 photos a second, 1280 x 460, 65.2 degrees across (run_video.py --fov 65.2)"""
import json, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
import cv2, numpy as np
from vps.dashcam import D, LOW, MAPX

C, T = [json.loads((D / f"shots/{n}.json").read_text()) for n in ("clips", "trips")]; N = 1280 * 720 * 3; top = 720 - LOW; n = 0
w = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"1280x{LOW - top}", "-r", "10", "-i", "-", "-c:v", "libx264", "-crf", "16", "-preset", "fast", "-pix_fmt", "yuv420p", sys.argv[2]], stdin=subprocess.PIPE)
back = "reverse" in sys.argv
for c in T[int(sys.argv[1]) - 1][:: -1 if back else 1]:
    r = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(D / "DCIM" / (C[c - 1]["clip"].replace("_", "/") + ".AVI")), "-vf", "fps=10", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    photos = iter(lambda: r.stdout.read(N), b""); photos = reversed(list(photos)) if back else photos
    for b in photos:
        if len(b) != N: continue
        w.stdin.write(cv2.remap(np.frombuffer(b, np.uint8).reshape(720, 1280, 3), *MAPX, cv2.INTER_LINEAR)[top:LOW].tobytes()); n += 1
w.stdin.close(); w.wait(); print("trip", sys.argv[1], n, "photos,", n / 10, "s")

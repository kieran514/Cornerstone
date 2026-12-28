"""Boreas drive -> 16:9 photos at 10 Hz from its video, plus true position and heading per photo.
boreas_extract.py ROOT DRIVE [SECONDS]   the first SECONDS after the car moves off (fixed before any score)"""
import subprocess, sys
from pathlib import Path
import cv2, numpy as np

root, drive, limit = Path(sys.argv[1]), sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 300
src, out = root / drive, root / "photos" / drive
out.mkdir(parents=True, exist_ok=True); (root / "gt").mkdir(exist_ok=True)
g = np.genfromtxt(src / "camera_poses.csv", delimiter=",", skip_header=1)
t, C = g[:, 0] / 1e6, g[:, 1:4]
# reference point of the East-North frame, from the lat/lon (radians) next to the first position
r = np.genfromtxt(src / "origin.csv", delimiter=",", skip_header=1)[0]
lat, lon, alt = r[16], r[17], 0
a, e2 = 6378137.0, 6.69437999014e-3
s = 1 - e2 * np.sin(lat) ** 2
M, N = a * (1 - e2) / s**1.5, a / np.sqrt(s)
ll = np.rad2deg(np.c_[lat + (C[:, 1] - r[2]) / M, lon + (C[:, 0] - r[1]) / (N * np.cos(lat))])

def turn(axis, x):
    c, k = np.cos(x), np.sin(x); o, z = np.ones_like(c), np.zeros_like(c)
    m = dict(x=[[o, z, z], [z, c, k], [z, -k, c]], y=[[c, z, -k], [z, o, z], [k, z, c]], z=[[c, k, z], [-k, c, z], [z, z, o]])[axis]
    return np.moveaxis(np.array(m), -1, 0)

R = turn("x", g[:, 7]) @ turn("y", g[:, 8]) @ turn("z", g[:, 9])
v = g[:, 4:7]; fast = np.linalg.norm(v[:, :2], axis=1) > 5
fit = lambda Q: np.mean((Q[fast, :, 2] * v[fast]).sum(1) / np.linalg.norm(v[fast], axis=1)) - Q[fast, 2, 1].mean()
R = max((R, R.transpose(0, 2, 1)), key=fit)  # camera z forward and y down: 2 if the convention is right
print("axes check (2 is perfect): %.3f" % fit(R))
yaw = np.rad2deg(np.arctan2(R[:, 0, 2], R[:, 1, 2])) % 360
pitch = np.rad2deg(np.arcsin(R[:, 2, 2]))
err = (yaw[fast] - np.rad2deg(np.arctan2(v[fast, 0], v[fast, 1])) + 180) % 360 - 180
print("camera heading minus driving direction: median %.2f deg, 90%% within %.1f; pitch median %.1f" % (np.median(err), np.percentile(abs(err), 90), np.median(pitch)))
frames = int(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-count_packets", "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(src / "raw_video.mp4")], capture_output=True, text=True).stdout.strip().strip(","))
cap = cv2.VideoCapture(str(src / "raw_video.mp4"))
w, h = int(cap.get(3)), int(cap.get(4))
print(f"video {w} x {h}, {frames} frames; {len(g)} positions")
assert abs(frames - len(g)) <= 2, "video frames and positions do not correspond"
P = np.loadtxt(src / "P_camera.txt")
first = int(np.flatnonzero(np.linalg.norm(v[:, :2], axis=1) > 1)[0]) - 20
keep = np.arange(first, min(first + int(limit * 10), len(g)))
W, fx = 1024, P[0, 0] / 2448; H = 576
band = w * H / W; cy = P[1, 2] / 2048 * h; top = int(round(np.clip(cy - band / 2, 0, h - band)))
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
for _ in range(first): cap.grab()
for n, k in enumerate(keep):
    ok, im = cap.read(); assert ok, k
    cv2.imwrite(str(out / f"{n:06}.jpg"), cv2.resize(im[top : top + int(round(band))], (W, H), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 93])
np.savez(root / "gt" / f"{drive}.npz", t=t[keep], ll=ll[keep], z=C[keep, 2], yaw=yaw[keep], pitch=pitch[keep], enu=C[keep], focal=fx)
print("DONE", drive, len(keep), "photos, focal/width %.4f," % fx, "%.0f m" % np.linalg.norm(np.diff(C[keep, :2], axis=0), axis=1).sum())

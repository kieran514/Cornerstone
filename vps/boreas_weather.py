"""One road, five drives: mapped in summer daylight (5 Aug 2021), tested on another clear day and in real night, rain and snow.
Four stretches of 120 m, fixed before any score -> public/boreas_{START}/train, and test_{clear,night,rain,snow} (ACE's layout, positions in metres).
Night, rain and snow are single photos fetched from the public Boreas bucket (about 0.4 GB)."""
import os
import subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2, numpy as np
R = (Path(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2]))) / "boreas"); OUT = (Path(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2]))) / "vps_ace/public"); STARTS, LONG = (900, 2200, 4700, 6000), 120
MAP, NEW = "2021-08-05-13-34", dict(clear="2021-09-02-11-42", night="2021-09-14-20-00", rain="2021-04-29-15-55", snow="2021-01-26-11-22")


def turn(axis, x):
    c, k = np.cos(x), np.sin(x); o, z = np.ones_like(c), np.zeros_like(c); m = dict(x=[[o, z, z], [z, c, k], [z, -k, c]], y=[[c, z, -k], [z, o, z], [k, z, c]], z=[[c, k, z], [-k, c, z], [z, z, o]])[axis]; return np.moveaxis(np.array(m), -1, 0)


def drive(d):
    g = np.genfromtxt(R / f"boreas-{d}/camera_poses.csv", delimiter=",", skip_header=1); v = g[:, 4:7]; q = turn("x", g[:, 7]) @ turn("y", g[:, 8]) @ turn("z", g[:, 9]); f = np.linalg.norm(v[:, :2], axis=1) > 5
    fit = lambda Q: np.mean((Q[f, :, 2] * v[f]).sum(1) / np.linalg.norm(v[f], axis=1)) - Q[f, 2, 1].mean(); q = max((q, q.transpose(0, 2, 1)), key=fit); assert fit(q) > 1.9; T = np.tile(np.eye(4), (len(g), 1, 1)); T[:, :3, :3] = q; T[:, :3, 3] = g[:, 1:4]; return g[:, 0], T, v


def crop(im):  # the 1024 x 576 band boreas_extract.py uses
    h, w = im.shape[:2]; P = np.loadtxt(R / f"boreas-{MAP}/P_camera.txt"); b = w * 576 / 1024; t = int(round(np.clip(P[1, 2] / 2048 * h - b / 2, 0, h - b))); return cv2.resize(im[t : t + int(round(b))], (1024, 576), interpolation=cv2.INTER_AREA), P[0, 0] / 2448 * 1024


def video(d, rows):
    c = cv2.VideoCapture(str(R / f"boreas-{d}/raw_video.mp4")); out = {}; want = set(rows); 
    for n in range(max(rows) + 1):
        if n in want: ok, im = c.read(); assert ok; out[n] = im
        else: c.grab()
    return out


def bucket(d, stamps):
    to = R / f"boreas-{d}/camera"; to.mkdir(exist_ok=True)
    def one(t):
        p = to / f"{t}.png"
        if not p.exists() or cv2.imread(str(p)) is None: subprocess.run(["curl", "-fsS", "--retry", "3", "-m", "60", "-o", str(p), f"https://boreas.s3.amazonaws.com/boreas-{d}/camera/{t}.png"], check=True)
        return cv2.imread(str(p))
    with ThreadPoolExecutor(8) as e: return list(e.map(one, stamps))


def save(D, n, im, T, f):
    for k in ("rgb", "poses", "calibration"): (D / k).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(D / f"rgb/{n:05}.jpg"), im, [1, 95]); np.savetxt(D / f"poses/{n:05}.txt", T); (D / f"calibration/{n:05}.txt").write_text(str(f))


if __name__ == "__main__":
    t, T, v = drive(MAP); walked = np.r_[0, np.cumsum(np.linalg.norm(np.diff(T[:, :2, 3], axis=0), axis=1))]
    if "check" in sys.argv:  # is the video the same picture as the single photos?
        k = int(np.searchsorted(walked, STARTS[0])); a, b = crop(video(MAP, [k])[k])[0], crop(bucket(MAP, [int(t[k])])[0])[0]; s, _ = cv2.phaseCorrelate(cv2.cvtColor(a, 6).astype(np.float32), cv2.cvtColor(b, 6).astype(np.float32)); print("video against photo, shift in pixels:", np.round(s, 2)); cv2.imwrite("/tmp/claude-1000/s/071867100151/scratchpad/bcheck.jpg", np.vstack([a, b])); sys.exit()
    only = sys.argv[1].split(",") if len(sys.argv) > 1 else ["map", *NEW]
    rows = {s: np.unique(np.searchsorted(walked, np.arange(s, s + LONG))) for s in STARTS}; V = video(MAP, [int(i) for r in rows.values() for i in r]) if "map" in only else None
    for s, r in rows.items() if V else ():
        for n, i in enumerate(r): im, f = crop(V[int(i)]); save(OUT / f"boreas_{s}/train", n, im, T[i], f)
    for c, d in NEW.items():
        if c not in only: continue
        t2, T2, v2 = drive(d); moving = np.flatnonzero(np.linalg.norm(v2[:, :2], axis=1) > 0.5); pick = {}
        for s in STARTS:
            q = T[np.searchsorted(walked, np.arange(s + 5, s + LONG, 10))]; e = np.linalg.norm(T2[moving][None, :, :2, 3] - q[:, None, :2, 3], axis=2) + 100 * (np.einsum("nk,mk->mn", T2[moving][:, :3, 2], q[:, :3, 2]) < 0.9); pick[s] = moving[e.argmin(1)]; assert e.min(1).max() < 3, (c, s, e.min(1))
        A = np.concatenate(list(pick.values())); I = [video(d, [int(a) for a in A])] if c == "clear" else [dict(zip(map(int, A), bucket(d, [int(t2[a]) for a in A])))]
        for s, r in pick.items():
            for n, i in enumerate(r): im, f = crop(I[0][int(i)]); save(OUT / f"boreas_{s}/test_{c}", n, im, T2[i], f)
        print(c, d, len(A), "photos", flush=True)

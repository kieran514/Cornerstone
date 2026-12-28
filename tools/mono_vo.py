"""Plain monocular visual odometry: KLT tracks, essential matrix, and scale propagated
from the depth of shared points. No GPS, IMU, stereo, bundle adjustment or loop closure.
The scale is arbitrary and drifts. Positions of KITTI are only used to report the error.

python tools/mono_vo.py DATE DRIVE      (e.g. 2011_10_03 0027)
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).parent.parent
date, number = sys.argv[1:3]  # an optional third argument names the output
name = f"{date}_drive_{number}_sync"
drive = ROOT / "datasets/kitti" / date / name
calib = next((ROOT / "datasets/kitti" / date).rglob("calib_cam_to_cam.txt"))
K = [l for l in calib.read_text().split("\n") if l.startswith("P_rect_02")][0]
K = np.array(K.split()[1:], float).reshape(3, 4)[:, :3]
files = sorted((drive / "image_02/data").glob("*.png"))
cv2.setNumThreads(4)
cv2.setRNGSeed(0)
LK = dict(winSize=(21, 21), maxLevel=4)
read = lambda f: cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)


def detect(im, pts):
    mask = np.full(im.shape, 255, np.uint8)
    for p in pts:
        cv2.circle(mask, tuple(int(x) for x in p), 10, 0, -1)
    new = cv2.goodFeaturesToTrack(im, max(2000 - len(pts), 1), 0.005, 10, mask=mask)
    return np.zeros((0, 2), np.float32) if new is None else new[:, 0]


def triangulate(R, t, a, b):
    X = cv2.triangulatePoints(K @ np.eye(3, 4), K @ np.c_[R, t], a.T.astype(float), b.T.astype(float))
    X = (X[:3] / X[3]).T
    return X, (X @ R.T + t.ravel())


start, step = time.time(), 1.0
prev = read(files[0])
pts = detect(prev, np.zeros((0, 2)))
key, ids, n_ids = pts.copy(), np.arange(len(pts)), len(pts)
depth = {}  # depth of the points in the last keyframe, by track
T = np.eye(4)  # last keyframe to world
poses, valid, fails = [T.copy()], [True], 0
pending = [0]
frames_key = [0]
for f in range(1, len(files)):
    im = read(files[f])
    nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, im, pts, None, **LK)
    back, st2, _ = cv2.calcOpticalFlowPyrLK(im, prev, nxt, None, **LK)
    h, w = im.shape
    ok = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm(back - pts, axis=1) < 0.7)
    ok &= (nxt > 1).all(1) & (nxt[:, 0] < w - 2) & (nxt[:, 1] < h - 2)
    pts, key, ids, prev = nxt[ok], key[ok], ids[ok], im
    flow = np.median(np.linalg.norm(pts - key, axis=1)) if len(pts) else 1e3
    last = f == len(files) - 1
    if flow < 12 and len(pts) > 600 and not last:
        continue
    inl = np.zeros(len(pts), bool)
    if len(pts) >= 20 and not (last and flow < 2):
        a, b = key.astype(np.float64), pts.astype(np.float64)
        Em, m = cv2.findEssentialMat(a, b, K, cv2.RANSAC, 0.9999, 0.7)
        assert Em is not None and np.isfinite(Em).all(), (f, len(pts), flow)
        _, R, t, m = cv2.recoverPose(Em[:3], a, b, K, mask=m)
        inl = m.ravel() > 0
    if not inl.any():  # lost, or standing still: no motion
        R, t, scale = np.eye(3), np.zeros((3, 1)), 0
        fails += not last
    else:
        X, Y = triangulate(R, t, key[inl], pts[inl])
        good = (X[:, 2] > 0) & (Y[:, 2] > 0) & (X[:, 2] < 60)  # in units of the baseline
        track, old = ids[inl], []
        for i, z, g in zip(track, X[:, 2], good):
            if g and i in depth:
                old.append(depth[i] / z)
        if len(old) >= 10:
            scale = np.median(old)
        else:
            scale = step  # keep the last one
            fails += len(frames_key) > 1
        step = scale
        depth = {i: y * scale for i, y, g in zip(track, Y[:, 2], good) if g}
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R, (t * scale).ravel()
    new = T @ np.linalg.inv(M)
    # interpolate the frames between the keyframes
    k0 = frames_key[-1]
    rvec = cv2.Rodrigues(T[:3, :3].T @ new[:3, :3])[0]
    for g in range(k0 + 1, f + 1):
        a = (g - k0) / (f - k0)
        P = np.eye(4)
        P[:3, :3] = T[:3, :3] @ cv2.Rodrigues(rvec * a)[0]
        P[:3, 3] = (1 - a) * T[:3, 3] + a * new[:3, 3]
        poses.append(P)
    T = new
    frames_key.append(f)
    fresh = detect(im, pts)
    pts = np.r_[pts, fresh].astype(np.float32)
    ids = np.r_[ids, np.arange(n_ids, n_ids + len(fresh))]
    n_ids += len(fresh)
    key = pts.copy()
poses = np.array(poses)
assert len(poses) == len(files)
out = ROOT / "experiments/selfteach" / f"vo_{sys.argv[3] if len(sys.argv) > 3 else number}.npz"
np.savez(out, poses=poses, keyframes=frames_key)

# error against KITTI, for information
ox = np.array([np.fromstring((drive / "oxts/data" / f"{x.stem}.txt").read_text(), sep=" ")[:6] for x in files])
r = 6378137 * np.cos(np.deg2rad(ox[0, 0]))
g = np.c_[r * np.deg2rad(ox[:, 1]), r * np.log(np.tan(np.pi * (90 + ox[:, 0]) / 360))]
path = np.r_[0, np.cumsum(np.linalg.norm(np.diff(g, axis=0), axis=1))]
p = poses[:, :3, 3][:, [0, 2]]
vp = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
head = np.unwrap(np.arctan2(poses[:, 0, 2], poses[:, 2, 2]))
gh = -np.unwrap(ox[:, 5])
S, turn = [], []
for s in np.arange(0, path[-1] - 30, 30):
    a, b = np.searchsorted(path, [s, s + 30])
    S.append((vp[b] - vp[a]) / (path[b] - path[a]))
    turn.append(np.rad2deg((head[b] - head[a]) - (gh[b] - gh[a])))
S = np.array(S)
print(f"{number}: {len(files)} frames, {path[-1]:.0f} m, {len(frames_key)} keyframes, {fails} failures, {time.time() - start:.0f} s")
print("   heading error over 30 m: median %.2f, 90th pct %.2f deg" % (np.median(np.abs(turn)), np.percentile(np.abs(turn), 90)))
print("   scale every ~300 m:", (S / S[0])[::10].round(2))
q = np.abs(np.log(S[1:] / S[:-1]))
print("   scale change between neighbouring 30 m stretches: median %.0f%%, 90th pct %.0f%%, worst %.0f%%" % tuple(100 * np.expm1([np.median(q), np.percentile(q, 90), q.max()])))

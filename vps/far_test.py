"""How bad may the GPS be before a new photo is no longer found, and does a longer fingerprint help then? The unseen dashcam photos of drives_test.py,
told a place 20 m wrong (the usual case), 500 m wrong, or nothing at all (the whole map is searched); each with 32- and 256-byte fingerprints.
far_test.py ask      far_test.py table"""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import cv2, numpy as np
from fuse_common import F, Drive, ll_of, xy_of
OUT, MAPS, REACH, SURE = ROOT / "experiments/selfteach/far_test.npz", dict(b32="vps_s2", b256="vps_s2_full"), dict(near=(20, 40), far=(500, 550), all=(0, None)), 20


def ask():
    import torch
    from vps.tiles import Area, Tiles
    torch.set_grad_enabled(False); rows = []; fov = np.degrees(2 * np.arctan(640 / 1000)); Q = []
    for t in (6, 9, 21, 22, 7):
        d = Drive(t); q = np.load(F / f"trip{t:02d}.npz"); xy = xy_of(q["ll"]); go = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]; Q += [(t, d.photos[int(q["frame"][n])], xy[n]) for n in np.unique(np.searchsorted(go, np.arange(0, go[-1], 48.0)))]
    for m, (name, folder) in enumerate(MAPS.items()):
        T = Tiles(ROOT / "out/birmingham_drives" / folder); whole = Area(sorted(f for f in T.dir.glob("*.npz") if f.name[0] == "4"), T.eyes); rng = np.random.default_rng(0); s0 = time.time()
        for k, (t, f, p) in enumerate(Q):
            im = cv2.imread(str(f)); h, w = im.shape[:2]; f_ = w / 2 / np.tan(np.radians(fov / 2)); K = np.array([[f_, 0, w / 2], [0, f_, h / 2], [0, 0, 1]]); a = rng.uniform(0, 2 * np.pi)
            for r, (off, err) in enumerate(REACH.values()):
                C = xy_of([whole.place(c)[:2] for c in whole.C]) if not hasattr(whole, "xy") else whole.xy; whole.xy = C; told = p + off * np.array([np.cos(a), np.sin(a)]); may = np.ones(len(C), bool) if err is None else (abs(C - told) < err + 60).all(1)  # as the cells around the told place
                J = whole.nearest(im, may); c, n, passes = whole.locate(im, K, may); at = xy_of([whole.place(c)[:2]])[0] if c is not None else (np.nan, np.nan); rows.append((m, t, r, n, np.linalg.norm(np.array(at) - p), np.linalg.norm(C[J] - p, axis=1).min() if J else 1e9, may.sum(), np.linalg.norm(C - p, axis=1).min()))
        print(name, len(Q), "photos", round(time.time() - s0), "s", flush=True)
    np.savez(OUT, r=np.array(rows, float))


def table():
    R = np.load(OUT)["r"]; print("GPS error  fingerprint | views searched | a right view among the 9 | sure  not found | sure and over 25 m out | typical error")
    for r, k in enumerate(REACH):
        for m, name in enumerate(MAPS): q = R[(R[:, 0] == m) & (R[:, 2] == r)]; ok = q[:, 3] >= SURE; print(f"{k:5s} {name:5s} | {np.median(q[:,6]):6.0f} | {100*np.mean(q[:,5]<25):3.0f}% | {100*ok.mean():3.0f}% {100*np.mean(q[:,3]<12):3.0f}% | {np.sum(q[ok,4]>25)} of {ok.sum()} | {np.nanmedian(q[ok,4]):.2f} m")


if __name__ == "__main__": ask() if sys.argv[1] == "ask" else table()

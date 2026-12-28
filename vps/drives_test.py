"""The drives' S2 map asked with photos from drives it never saw (other days, other light).
drives_test.py ask TRIP [MAP]   every EACH metres, told a place 20 m wrong; also a control, told a place at least 400 m away on a mapped street, where any sure answer is wrong
drives_test.py table
Judged two ways: against the fused position (which used links to the mapped drives, so not independent) and, between neighbouring answers, against the car's own movement (independent of the map)."""
import json, os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import cv2, numpy as np
from fuse_common import F, Drive, ll_of, wrap, xy_of
TO, EACH, SURE = ROOT / "experiments/selfteach" / os.environ.get("INTO", "drives_test"), 24.0, 20


def ask(t, where):
    import torch
    from vps.tiles import Tiles
    torch.set_grad_enabled(False); torch.cuda.set_per_process_memory_fraction(0.25); tiles = Tiles(where); d = Drive(t); q = np.load(F / f"trip{t:02d}.npz"); xy = xy_of(q["ll"]); go = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    I = np.unique(np.searchsorted(go, np.arange(0, go[-1], EACH))); rng = np.random.default_rng(t); allp = np.concatenate([xy_of(np.load(f)["ll"]) for f in F.glob("trip*.npz")]); rows = []; fov = np.degrees(2 * np.arctan(640 / 1000)); go = time.time()
    for n in I:
        im = cv2.imread(str(d.photos[int(q["frame"][n])])); a = rng.uniform(0, 2 * np.pi); far = allp[rng.choice(np.flatnonzero(np.linalg.norm(allp - xy[n], axis=1) > 400))]
        for wrong, at in ((0, xy[n] + 20 * np.array([np.cos(a), np.sin(a)])), (1, far)):
            la, lo = ll_of(at[None])[0]; s = time.time(); g, T, c, k = tiles.locate(im, la, lo, fov); ms = 1000 * (time.time() - s); p = xy_of([g[:2]])[0] if g is not None else (np.nan, np.nan)
            rows.append((wrong, q["frame"][n], c, *p, np.degrees(np.arctan2(T[0, 2], T[1, 2])) % 360 if g is not None else np.nan, *xy[n], q["yaw"][n], ms, k, im.mean()))
    TO.mkdir(exist_ok=True); np.savez(TO / f"{t:02d}.npz", map=str(where), r=np.array(rows, float)); print(f"trip {t}: {len(I)} photos, {time.time()-go:.0f} s", flush=True)


def steps(d, r):
    """Between neighbouring sure answers: how far the answered movement is from the car's own (LoopMap's shape, camera-height distances), metres."""
    o = []; m = np.r_[0, np.cumsum(np.diff(d.path) * d.ruler[:-1])]
    for a, b in zip(r[:-1], r[1:]):
        i, j = int(a[1]), int(b[1])
        if a[2] < SURE or b[2] < SURE: continue
        own = (m[j] - m[i]) * np.exp(1j * np.radians(d.turn[i])); g = ((b[3] - a[3]) + 1j * (b[4] - a[4])) * np.exp(1j * np.radians(a[5])); o.append((abs(own - g), abs(own)))
    return np.array(o).reshape(-1, 2)


def table():
    print("trip  photos  brightness | not found  answered  sure | from the fused place: typical, 90% | sure answers over 10 m out | movement between answers off by (24 m apart) | wrong place: sure"); A = []
    for f in sorted(TO.glob("*.npz")):
        t = int(f.stem); r = np.load(f)["r"]; w, r = r[r[:, 0] == 1], r[r[:, 0] == 0]; ok = r[:, 2] >= SURE; e = np.linalg.norm(r[:, 3:5] - r[:, 6:8], axis=1); s = steps(Drive(t), r); A.append((r, w, s, e, ok))
        print(f"{t:4d}  {len(r):6d}  {np.median(r[:,11]):10.0f} | {100*np.mean(r[:,2]<12):8.0f}%  {100*np.mean(r[:,2]>=12):7.0f}%  {100*ok.mean():3.0f}% | " + (f"{np.median(e[ok]):.2f} m, {np.percentile(e[ok],90):.1f} m | {np.sum(e[ok]>10)} of {ok.sum()} | {np.median(s[:,0]) if len(s) else np.nan:.2f} m, over 3 m: {np.sum(s[:,0]>3)} of {len(s)}" if ok.any() else "-") + f" | {np.sum(w[:,2]>=SURE)} of {len(w)}")
    r, w = (np.concatenate([a[i] for a in A]) for i in (0, 1)); e, ok, s = np.concatenate([a[3] for a in A]), np.concatenate([a[4] for a in A]), np.concatenate([a[2] for a in A])
    print(f"all: {len(r)} photos | not found {100*np.mean(r[:,2]<12):.0f}%, sure {100*ok.mean():.0f}% | {np.median(e[ok]):.2f} m, 90% {np.percentile(e[ok],90):.1f} m | over 10 m: {np.sum(e[ok]>10)} of {ok.sum()} | movement {np.median(s[:,0]):.2f} m | wrong place: {np.sum(w[:,2]>=SURE)} sure of {len(w)} | {np.median(r[:,9]):.0f} ms a photo")


if __name__ == "__main__": ask(int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else ROOT / "out/birmingham_drives/vps_s2") if sys.argv[1] == "ask" else table()

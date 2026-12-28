"""Why do the LaMAria walks fail: camera motion, tilt or map matching? Diagnosis only: uses ground truth.
diagnose_walk.py partial SEQ SEED...      frozen system on the LoopMap windows done so far
diagnose_walk.py true SEQ loopmap|true SEED...   true motion, with LoopMap's or the true camera tilt
diagnose_walk.py single SEQ               each photo alone, by how far down the camera looks
diagnose_walk.py mix SEQ turning|length SEED...  only that part of the motion from LoopMap, the rest true
diagnose_walk.py turns SEQ                LoopMap's heading error by how fast the camera turns
diagnose_walk.py motion SEQ               LoopMap's scale, turning and tilt against the truth"""
import os
import json, shutil, sys
import run_video as rv
sys.path[:0] = [str(rv.ROOT / "tools"), str(rv.ROOT)]
from pathlib import Path
import numpy as np

ROOT = (Path(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2]))) / "lamaria")
what, seq = sys.argv[1:3]
work, diag = ROOT / "runs" / seq, ROOT / "diagnosis" / seq
diag.mkdir(parents=True, exist_ok=True)
import scenelib
from loopmap_chain import chain
from maploc.utils.geo import Projection

motion = work / "motion.npz"
if what == "partial":
    motion = diag / "motion_partial.npz"
    if not motion.exists():
        chain("video", work / "chunks", motion)
lm, gt = np.load(motion), np.load(ROOT / "gt" / f"{seq}.npz")
P, keys = lm["poses"], lm["keyframes"]
n = len(P)
files = sorted((ROOT / "photos" / seq).glob("*.jpg"))[:n]
L, _ = scenelib.level(P, keys)
projection = Projection(*gt["ll"][0])
truth = np.c_[projection.project(gt["ll"]), gt["yaw"]][:n]
pitch = gt["pitch"][:n]


class Photos(rv.Photos):
    """True pitch and no roll instead of LoopMap's estimate."""
    def __getitem__(self, k):
        a = np.deg2rad(pitch[k])
        self.L, self.P = {}, {}
        R, G = np.eye(4), np.eye(4)
        G[:3, 1] = [0, np.cos(a), -np.sin(a)]
        self.P, self.L = _At(R), _At(G)
        return super().__getitem__(k)


class _At:
    def __init__(self, M): self.M = M
    def __getitem__(self, q): return self.M[q[1:]]


def tracker(tilt, poses):
    import navpf2 as nf
    nf.SPEED, nf.PRIOR = (0.5, 40), 2
    tiles = rv.LazyMap(projection, rv.ROOT / "cache")
    photos = Photos(files, 0.5, None, None, tiles) if tilt == "true" else rv.Photos(files, 0.5, L, P, tiles)
    nav = nf.Tracker(photos, poses)
    cfg = json.loads((nf.LOG / "navpf2_config.json").read_text())
    nav.sigma, nav.join = cfg["sigma"], cfg["join"]
    nav.chunks = lm["chunk"][(np.searchsorted(keys, np.arange(n), "right") - 1).clip(0)]
    moving = np.flatnonzero(nav.step > 0.1 * np.percentile(nav.step, 90))[:61]
    nav.start_frame = lambda: (int(moving[0]), moving)
    return nf, nav, moving


def mixed(part):
    """Level poses with LoopMap's turning and direction but true step lengths, or the reverse."""
    from navigate import advance, planar, true_poses
    T = true_poses(truth[:, :2], truth[:, 2])
    pose = [truth[0].copy()]
    for i in range(n - 1):
        (dl, tl), (dt, tt) = planar(L, i, i + 1), planar(T, i, i + 1)
        a, b = np.linalg.norm(dl), np.linalg.norm(dt)
        d, t = (dl * b / max(a, 1e-9), tl) if part == "turning" else (dt * a / max(b, 1e-9), tt)
        q = pose[-1]
        pose.append(np.r_[advance(q, d), q[2] + t])
    pose = np.array(pose)
    return true_poses(pose[:, :2], pose[:, 2])


if what == "mix":
    from navigate import evaluate, show
    part = sys.argv[3]
    poses = mixed(part)
    nf, nav, moving = tracker("loopmap", poses)
    for s in map(int, sys.argv[4:]):
        at = truth[moving[0], :2] + np.random.RandomState(s).uniform(-1, 1, 2) * nf.PRIOR
        z = nav.track(at, None, part == "turning", seed=s, **json.loads(nf.CONFIG.read_text()))
        print(f"{seq} only {part} from LoopMap, seed {s}:", show(evaluate(z, poses, truth)), flush=True)
elif what == "turns":
    from navigate import planar
    w = 10  # one second
    i = np.arange(0, n - w, w)
    est = np.array([planar(L, a, a + w)[1] for a in i])
    tru = (truth[i + w, 2] - truth[i, 2] + 180) % 360 - 180
    err, fast = np.abs((est - tru + 180) % 360 - 180), np.abs(tru)
    signed = (est - tru + 180) % 360 - 180
    joins = np.flatnonzero(np.diff(lm["chunk"])) + 1
    near = np.array([(np.abs(keys[joins] - (a + w / 2)) < w).any() for a in i])
    down = pitch[i + w // 2] < -40
    print(f"{seq}: {len(i)} seconds, total heading drift {signed.sum():.0f} deg")
    for name, m in [(f"turning {a}-{b} deg/s", (fast >= a) & (fast < b)) for a, b in ((0, 5), (5, 15), (15, 30), (30, 60), (60, 999))] + [("near a window join", near), ("not near a join", ~near), ("looking >40 deg down", down), ("not looking down", ~down), ("level, under 30 deg/s", ~down & (fast < 30)), ("level, over 30 deg/s", ~down & (fast >= 30)), ("down, under 30 deg/s", down & (fast < 30)), ("down, over 30 deg/s", down & (fast >= 30))]:
        if m.any():
            print(f"   {name:22} {100 * m.mean():4.0f}% of time | error per s: median {np.median(err[m]):.2f}, 90% {np.percentile(err[m], 90):.1f} deg | share of squared error {100 * (err[m] ** 2).sum() / (err ** 2).sum():.0f}%")
if what in ("partial", "true"):
    from navigate import evaluate, show, true_poses
    tilt = "loopmap" if what == "partial" else sys.argv[3]
    poses = L if what == "partial" else true_poses(truth[:, :2], truth[:, 2])
    nf, nav, moving = tracker(tilt, poses)
    for s in map(int, sys.argv[3 if what == "partial" else 4:]):
        at = truth[moving[0], :2] + np.random.RandomState(s).uniform(-1, 1, 2) * nf.PRIOR
        z = nav.track(at, None, what == "true", seed=s, **json.loads(nf.CONFIG.read_text()))
        for tag, q in (("causal", z), ("smoothed", nav.smoothed)):
            print(seq, what, tilt, "tilt seed", s, tag, show(evaluate(q, poses, truth)), flush=True)
            np.savez(diag / f"{what}_{tilt}_{tag}_{s}.npz", poses=poses, gt=truth, **q)
elif what == "single":
    import torch
    from navpf2 import get_tile, PPM
    from navigate import true_poses
    _, nav, _ = tracker("true", true_poses(truth[:, :2], truth[:, 2]))
    speed = np.linalg.norm(np.roll(truth[:, :2], -5, 0) - np.roll(truth[:, :2], 5, 0), axis=1)
    rng = np.random.RandomState(0)
    for name, m in (("level to 15 deg down", pitch > -15), ("15-40 deg down", (pitch <= -15) & (pitch > -40)), ("over 40 deg down", pitch <= -40)):
        pick = np.flatnonzero(m & (speed > 0.5) & (np.arange(n) > 10) & (np.arange(n) < n - 10))
        pick = rng.choice(pick, min(150, len(pick)), replace=False)
        rows = []
        for j in pick:
            c = truth[j, :2] + rng.uniform(-20, 20, 2)
            raster, canvas = get_tile(nav.data, c, 64)
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                lp = nav.model(*nav.encoded(int(j)), raster[None].cuda())[0].float()
            u0, v0 = canvas.to_uv(np.asarray(c, float))
            h, w, r = lp.shape
            v, u = torch.meshgrid(torch.arange(h, device="cuda"), torch.arange(w, device="cuda"), indexing="ij")
            out = ((u - u0).abs() > 25 * PPM) | ((v - v0).abs() > 25 * PPM)
            lp[out] = -1e9
            k = lp.argmax().item()
            xy = c + np.array([(k // r % w - u0) / PPM, -(k // r // w - v0) / PPM])
            rows.append((np.linalg.norm(xy - truth[j, :2]), abs((k % r * 360 / r - truth[j, 2] + 180) % 360 - 180)))
        e, a = np.array(rows).T
        print(f"{seq} {name:22} {len(e)} photos ({100 * m.mean():.0f}% of the walk): within 3/5/10 m {'/'.join(f'{100 * np.mean(e < t):.0f}' for t in (3, 5, 10))}%, heading within 10 deg {100 * np.mean(a < 10):.0f}%", flush=True)
elif what == "motion":
    down = np.einsum("nji,nj->ni", P[:, :3, :3], L[:, :3, 1])
    err = np.rad2deg(np.arcsin(np.clip(down[:, 2], -1, 1))) + pitch
    print(f"{seq} tilt error of LoopMap + levelling: bias {np.median(err):.1f}, median size {np.median(abs(err)):.1f}, 90% within {np.percentile(abs(err), 90):.1f} deg")
    # similarity-free: length and turn over 30 m stretches of the true path
    from navpf2 import planar
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(truth[::5, :2], axis=0), axis=1))]
    i = np.searchsorted(arc, np.arange(0, arc[-1], 30)) * 5
    sc, tu = [], []
    for a, b in zip(i, i[1:]):
        f = np.arange(a, b + 1, 5)
        ll = np.linalg.norm(np.diff(np.array([planar(L, a, k)[0] for k in f]), axis=0), axis=1).sum()
        tl = np.linalg.norm(np.diff(truth[f, :2], axis=0), axis=1).sum()
        sc.append(tl / ll)
        tu.append((planar(L, a, b)[1] - (truth[b, 2] - truth[a, 2]) + 180) % 360 - 180)
    print("meters per LoopMap unit, every 30 m:", np.round(sc, 1))
    print("heading error per 30 m (deg): median %.1f, 90%% within %.1f, worst %.0f" % (np.median(np.abs(tu)), np.percentile(np.abs(tu), 90), np.abs(tu).max()))

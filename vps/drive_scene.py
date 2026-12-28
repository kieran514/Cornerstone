"""The pieces of the fused dashcam drives that the map needs (fuse_cover.py), as scenes for whole_walk.py and tiles.py: the fused route on every photo, real heights, LoopMap's movement.
drive_scene.py [TRIP ...]   -> dashcam/map/tripNN/{track.csv, work/}. drive_scene.py TRIP whole: all of that drive (for tests)."""
import csv, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import numpy as np
from fuse_common import D, F, Drive, ll_of, wrap, xy_of


def on_photos(d, z, yaw, frames):
    """The fused route at any photos: the drive's own smooth route, moved by what the fusion changed at its nodes."""
    at = lambda f, v: np.interp(frames, f, v); m = z - d.pxy
    return np.c_[[at(d.frame, d.xy[:, i]) + at(d.pick, m[:, i]) for i in (0, 1)]].T, (at(d.frame, np.unwrap(d.yaw, period=360)) + at(d.pick, wrap(yaw - d.pyaw))) % 360


def scene(t, piece=None, to=None):
    import lidar, scenelib
    from demfuse import fuse
    d, q = Drive(t), np.load(F / f"trip{t:02d}.npz"); assert str(q["source"]) == d.info["file"], f"trip {t} was fused with another route"
    a, b = piece or (int(d.pick[0]), int(d.pick[-1])); to = to or D / f"map/trip{t:02d}"; work = to / "work"; work.mkdir(parents=True, exist_ok=True)
    f = np.arange(a, b + 1); xy, yaw = on_photos(d, xy_of(q["ll"]), q["yaw"], f); ll = ll_of(xy); step = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    _, _, s = scenelib.attach(d.path, d.turn, f[::5], xy[::5]); up = -np.einsum("nji,nj->ni", d.L[a:b, :3, :3], np.diff(d.P[a : b + 1, :3, 3], axis=0))[:, 1] * s[a:b]
    h = lidar.heights(ll[:, 0], ll[:, 1], ROOT / "cache"); ok = np.isfinite(h); assert ok.mean() > 0.95, 'no laser heights here'; h = np.interp(np.arange(len(h)), np.flatnonzero(ok), h[ok]); z = fuse(up, step, h, sd=0.3, corr=5.0); h = z + np.median(h - z)
    with (to / "track.csv").open("w") as g: w = csv.writer(g); w.writerow("seconds lat lon height_m heading_deg confidence".split()); w.writerows([f"{k/10:.1f}", f"{p[0]:.8f}", f"{p[1]:.8f}", f"{e:.3f}", f"{y:.2f}", 1] for k, p, e, y in zip(f, ll, h, yaw))
    m = np.load(d.d / "work/motion.npz"); keep = (m["keyframes"] >= a) & (m["keyframes"] <= b); np.savez(work / "motion.npz", **{k: m[k][: b + 1] if k == "poses" else m[k][keep] if k in ("keyframes", "chunk", "scale") else m[k] for k in m.files})
    (work / "settings.json").write_text(json.dumps(dict(start=0)))
    for n in ("photos", "chunks"):
        if not (work / n).exists(): (work / n).symlink_to(d.d / "work" / n)
    print(f"trip {t}: photos {a}-{b}, {keep.sum()} for the map, {step.sum():.0f} m, height {h.min():.0f} to {h.max():.0f} m, steepest 20 m {100*np.abs(np.interp(np.r_[0,step.cumsum()][:-1]+20,np.r_[0,step.cumsum()],h)-h[:-1]).max()/20:.0f}%", flush=True); return to


if __name__ == "__main__":
    C = json.loads((F / "cover.json").read_text()); a = [x for x in sys.argv[1:] if x != "whole"]
    for t in map(int, a or C):
        if "whole" in sys.argv: scene(t, to=D / f"map/whole{t:02d}")
        else: assert len(C[str(t)]) == 1, "one piece per drive expected"; scene(t, C[str(t)][0])

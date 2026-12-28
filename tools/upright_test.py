"""How much is lost with the phone upright? An upright photo sees less to the sides: about 49 degrees in 4:3, 38 in 16:9, against 63 sideways. Real walk photos cut to those widths
(so without the extra ground and sky a real upright photo has) are asked against the S2 map of the same walk.
upright_test.py locate SCENE WHOLE.npz MAP [N]        unseen photos; then again with every saved view within 10 m hidden, which stands in for walking a different line
upright_test.py routes REFERENCE.csv FIRST_SECOND SITE...   routes mapped from cut videos (run_video.py) against the route from the full one"""
import sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
WIDTHS = (("sideways, 63 deg", 1280), ("upright 4:3, 49 deg", 952), ("upright 16:9, 38 deg", 720))


def locate(scene, whole, folder, N=100):
    import cv2, torch
    from vps.build_map import load_scene_frames
    from vps.tiles import SURE, Tiles
    torch.set_grad_enabled(False); S = Tiles(folder); z = np.load(whole); o = load_scene_frames(Path(scene))[1]; at = dict(zip(z["frame"].tolist(), z["c2w"])); r = np.random.default_rng(3); F = r.choice([n for n in at if n + 4 in at], N, replace=False); noise = r.normal(0, 5, (N, 2)); f = z["K"][0, 0]
    for hide in (0, 10):
        for name, w in WIDTHS:
            E, k, ms = [], 0, []
            for n, g in zip(F, noise):
                im = cv2.imread(str(Path(scene) / f"work/photos/{n + 2:06d}.jpg")); W = im.shape[1]; im = im[:, (W - w) // 2 : (W + w) // 2]; c = (at[n][:3, 3] + at[n + 4][:3, 3]) / 2; lat, lon = o["lat0"] + (c[1] + g[1]) / o["ky"], o["lon0"] + (c[0] + g[0]) / o["kx"]
                far = lambda m: np.hypot(m.C[:, 0, 3] - ((o["lon0"] + c[0] / o["kx"]) - m.origin[1]) * m.kx, m.C[:, 1, 3] - ((o["lat0"] + c[1] / o["ky"]) - m.origin[0]) * m.ky) > hide
                t = time.time(); p, T, s, _ = S.locate(im, lat, lon, np.degrees(2 * np.arctan(w / 2 / f)), 40.0, far if hide else None); ms.append(1000 * (time.time() - t))
                e = np.inf if p is None else np.hypot((p[1] - o["lon0"]) * o["kx"] - c[0], (p[0] - o["lat0"]) * o["ky"] - c[1]); E.append(e); k += s >= SURE
            E = np.array(E); ok = np.isfinite(E); print(f"{'views within 10 m hidden' if hide else 'all views'} | {name:20} | within 25 cm {100 * np.mean(E < .25):3.0f}%, 1 m {100 * np.mean(E < 1):3.0f}% | not found or over 5 m {100 * np.mean(E > 5):3.0f}% | sure {100 * k / N:3.0f}% | median {100 * np.median(E[ok]):.0f} cm | {np.median(ms):.0f} ms", flush=True)


def routes(reference, first, *sites):
    R = np.genfromtxt(reference, delimiter=",", names=True)
    for s in sites:
        T = np.genfromtxt(Path(s) / "track.csv", delimiter=",", names=True); q = T["seconds"] + float(first); la, lo = (np.interp(q, R["seconds"], R[k]) for k in ("lat", "lon")); kx = 111320 * np.cos(np.radians(la[0])); A = np.c_[(T["lon"] - lo[0]) * kx, (T["lat"] - la[0]) * 111250]; B = np.c_[(lo - lo[0]) * kx, (la - la[0]) * 111250]
        e = np.hypot(*(A - B).T); a, b = A - A.mean(0), B - B.mean(0); U, _, V = np.linalg.svd(a.T @ b); shape = np.linalg.norm(a @ (U @ V) - b, axis=1); L = lambda X: np.linalg.norm(np.diff(X[::10], axis=0), axis=1).sum(); print(f"{Path(s).name}: from the full video's route: median {np.median(e):.2f} m, worst {e.max():.2f} m | shape alone {np.median(shape):.2f} m | length {L(A):.1f} against {L(B):.1f} m")


if __name__ == "__main__": dict(locate=lambda a, b, c, n=100: locate(a, b, c, int(n)), routes=routes)[sys.argv[1]](*sys.argv[2:])

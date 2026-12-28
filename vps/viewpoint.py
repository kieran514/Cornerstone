"""Corners against ACE and ACE-G as the new photo gets further from every mapped photo: Wayspots (the map and the new photos are two separate walks).
Written before any ACE-G result on these scenes existed (26 December 2026).
ACE-G was then stopped before it finished a scene, so only ours against ACE has been scored: viewpoint.py aceup
SCENES Cut from ten to five the same day, still before any ACE-G result, to save time: the five with many new views that are not hopeless for everyone (Statue, Winter Sign) or nearly all familiar (Bears, The Rock, Map).
RULES  Same new photos for all (every third), all upright. Ours: the 3.4 MB map, nine passes. ACE: its published settings. ACE-G: Niantic's 5-minute settings, photo buffer in main memory, because 21 GB do not fit on a 3060.
       Ours maps from about 150 photos a scene, ACE and ACE-G from all (about 580), which favours them.
PASS   Main score: share within 10 cm and 5 degrees, averaged over scenes. A difference counts if it is at least 3 points and its 90% range over resampled scenes leaves out zero.
VIEWS  "new" = nearest mapped view over 1 m or over 30 degrees away, counting distance / 1 m + angle / 30 degrees to choose the nearest. ACE-G wins on new views by the same rule there, whatever the main score says.
viewpoint.py [NAME...]   names of ACE runs in wayspots_up/ace_out (default: aceup acegup)"""
import os
import sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
B = (Path(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2]))) / "vps_ace/public/wayspots_up"); names = sys.argv[1:] or ["aceup", "acegup"]; R = {}


def off(P, T): t = np.linalg.norm(P[:, :3, 3] - T[:, :3, 3], axis=1); a = np.degrees(np.arccos(np.clip((np.einsum("nij,nij->n", P[:, :3, :3], T[:, :3, :3]) - 1) / 2, -1, 1))); bad = ~np.isfinite(t); return np.where(bad, 999, t), np.where(bad, 180, a)


for S in sorted(B.glob("wayspots_*")):
    if S.name[9:] not in ("cubes", "lawn", "squarebench", "tendrils", "inscription"): continue
    F = sorted((S / "query/poses").iterdir()); T = np.stack([np.loadtxt(f) for f in F]); M = np.stack([np.loadtxt(f) for f in sorted((S / "map/poses").iterdir())]); ok = np.isfinite(T).all((1, 2)); F, T, M = [f for f, o in zip(F, ok) if o], T[ok], M[np.isfinite(M).all((1, 2))]; use = np.arange(0, len(F), 3)
    z = np.load(S / "corner_map/poses.npz"); assert len(z["truth"]) == len(use) and np.allclose(z["truth"], T[use]); d = np.linalg.norm(T[use][:, None, :3, 3] - M[None, :, :3, 3], axis=-1); a = np.degrees(np.arccos(np.clip(T[use][:, :3, 2] @ M[:, :3, 2].T, -1, 1))); i = np.argmin(d + a / 30, 1); r = np.arange(len(use)); got = {"ours": off(z["smallsep"], T[use])}
    for n in names:
        f = B / "ace_out" / f"{n}-{S.name}_registered_poses.txt"
        if not f.exists() or not f.with_name(f"{n}-{S.name}.done").exists(): continue
        P = np.full((len(F), 4, 4), np.nan); at = {f.stem[-5:]: k for k, f in enumerate(F)}
        for l in f.read_text().splitlines():
            q = l.split(); k = at.get(Path(q[0]).stem[-5:]); v = np.array(q[1:8], float)
            if k is not None: m = Rotation.from_quat(v[[1, 2, 3, 0]]).as_matrix(); P[k] = np.eye(4); P[k, :3, :3] = m.T; P[k, :3, 3] = -m.T @ v[4:]
        got[n] = off(P[use], T[use])
    R[S.name[9:]] = (got, d[r, i], a[r, i])
good = lambda e: (e[0] < .1) & (e[1] < 5); rough = lambda e: (e[0] < .5) & (e[1] < 10); done = [s for s in R if all(n in R[s][0] for n in names)]; who = ["ours"] + names
print(f"{len(done)} scenes finished by all"); print(f"{'':12} photos  new | within 10 cm 5 deg: " + "  ".join(f"{w:>7}" for w in who))
for s in R: g, d, a = R[s]; print(f"{s:12} {len(d):6} {100*np.mean((d>1)|(a>30)):3.0f}% | {'':20}" + "  ".join(f"{100*good(g[w]).mean():7.1f}" if w in g else "      -" for w in who))
if done:
    for title, pick in (("all photos", lambda d, a: d < 99), ("familiar views", lambda d, a: (d <= 1) & (a <= 30)), ("new views", lambda d, a: (d > 1) | (a > 30)), ("  over 1 m away", lambda d, a: d > 1), ("  over 30 deg turned", lambda d, a: a > 30)):
        for t, f in (("10 cm 5 deg", good), ("50 cm 10 deg", rough)):
            Q = [(s, pick(*R[s][1:])) for s in done]; Q = [(s, p) for s, p in Q if p.sum() >= 5]; X = np.array([[100 * f([e[p] for e in R[s][0][w]]).mean() for w in who] for s, p in Q])
            if not len(X): continue
            b = X[np.random.default_rng(0).integers(0, len(X), (4000, len(X)))].mean(1); print(f"{title:22}{t:13}{len(X):2} scenes {sum(p.sum() for _, p in Q):5} photos | " + "  ".join(f"{w} {v:.1f}" for w, v in zip(who, X.mean(0))) + " | minus ours: " + ", ".join(f"{w} {X[:, k].mean()-X[:, 0].mean():+.1f} ({np.percentile(b[:, k]-b[:, 0], 5):+.1f} to {np.percentile(b[:, k]-b[:, 0], 95):+.1f})" for k, w in enumerate(who) if k))

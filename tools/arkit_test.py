"""Does the app's real distance help? The street-map filter on LoopMap's motion, with ARKit SIMULATED from the KITTI truth (errors below are assumptions, not measured on a phone).
arkit_test.py ruler DRIVE...              no filter: metres per unit against the truth
arkit_test.py run DRIVE:QUALITY:USE...    USE vio (ARKit's distances only) or both (the map chooses between them and the camera's height)
QUALITY walk: 1% length error, wandering by another 1%, 2 cm jitter;  car: 4% and 4%, tracking lost for 15 s in every 100 s, a 3 m jump after each loss"""
import json, os, sys, time
import numpy as np
import height_test as ht, scenelib
from phone_recording import rescale, stretch


def fake(truth, quality, seed=0):
    r = np.random.default_rng(100 + seed); n = len(truth); size = 0.01 if quality == "walk" else 0.04; slow = np.interp(np.arange(n), np.arange(0, n + 300, 300), r.normal(size=n // 300 + 2)); k = np.exp(size * r.normal() + size * slow)
    V = np.r_[[[0, 0]], np.cumsum(np.diff(truth[:, :2], axis=0) * k[1:, None], 0)]; V = np.c_[V[:, 0], 0 * V[:, 0], -V[:, 1]] + r.normal(0, 0.02 if quality == "walk" else 0.05, (n, 3)); good = np.ones(n, bool)
    if quality == "car":
        for a in range(600, n, 1000): good[a : a + 150] = False; V[a : a + 150] = V[a]; V[a + 150 :] += r.normal(0, 2, 3)
    return V, good


def prepared(d, quality, seed=0):
    kind, d, lm, P, L, Q, height, truth = ht.item(f"loopmap:{d}"); f = stretch(P[:, :3, 3], *fake(truth, quality, seed)); return lm, P, height, truth, f


def ruler(d):
    for quality in ("walk", "car"):
        lm, P, height, truth, f = prepared(d, quality); t, c = (np.r_[0, np.cumsum(np.linalg.norm(np.diff(X[::5], axis=0), axis=1))] for X in (truth[:, :2], P[:, :3, 3])); i = np.unique(np.searchsorted(t, np.arange(0, t[-1], 50)))
        a = np.r_[0, np.cumsum(np.linalg.norm(np.diff(rescale(P, f)[::5, :3, 3], axis=0), axis=1))]; h = np.r_[0, np.cumsum(np.linalg.norm(np.diff(rescale(P, height)[::5, :3, 3], axis=0), axis=1))]; w = lambda x: np.log(np.diff(t[i]) / np.diff(x[i])); s = lambda x: 100 * np.std(w(x))
        print(f"{d} {quality}: spread of the distance unit over 50 m stretches: LoopMap {s(c):.1f}%, camera height {s(h):.1f}%, ARKit {s(a):.1f}% | ARKit's total length off by {100 * (a[-1] / t[-1] - 1):+.1f}%", flush=True)


def run(job):
    import torch, navpf3 as nf
    from navigate import evaluate, show
    d, quality, use = job.split(":"); lm, P, height, truth, f = prepared(d, quality); torch.cuda.set_per_process_memory_fraction(float(os.environ.get("SHARE", 0.38))); cfg = json.loads((nf.LOG / "navpf2_config.json").read_text()); nf.PRIOR = 2
    D = nf.Drive(d); D.poses["loopmap"] = P = rescale(P, f); nav = D.nav; nav.sigma, nav.join = cfg["sigma"], cfg["join"]; nav.chunks = lm["chunk"][(np.searchsorted(lm["keyframes"], np.arange(len(P)), "right") - 1).clip(0)]; nav.height = height / f if use == "both" else None
    s = np.linalg.norm(np.diff(P[:, :3, 3], axis=0), axis=1); m = np.flatnonzero(s > 0.1 * np.percentile(s, 90))[:61]; v = s[m[0] : m[-1]].sum() * nf.HZ / (len(m) - 1); nf.SPEED = (v / 1.1, v * 1.1)  # as run_video.py does
    for seed in map(int, os.environ.get("SEEDS", "0").split(",")):
        t = time.time(); z, _ = D.run("loopmap", "noisy", seed, **json.loads(nf.CONFIG.read_text()))
        for tag, q in (("live", z), ("smoothed", nav.smoothed)): print(f"ARKIT {job} seed {seed} {tag}: {show(evaluate(q, nav.P, truth))} | camera height trusted {100 * np.mean(q['ruler']):.0f}% | {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    for j in sys.argv[2:]: dict(ruler=ruler, run=run)[sys.argv[1]](j)

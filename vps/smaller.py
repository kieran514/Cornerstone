"""How small can the corner map get before finding new photos suffers? Boreas: clear, rain, snow, night, and photos of the wrong street (right reply "not found").
The fingerprint codebooks are learned on the KITTI maps only, so Boreas streets and weather are new to them.
pqN      each 256-byte fingerprint becomes N bytes: cut in N pieces, each piece replaced by the nearest of 256 learned examples
vR       corners of different photos less than R m apart that look alike (cosine > ALIKE) are stored once; photos keep a 2-byte reference to them
half     a photo every 10 m instead of 5 m
smaller.py size                            sizes and codebook quality (CPU)
smaller.py run SCENE [wrong]               lightglue environment -> experiments/selfteach/smaller/{SCENE}[_wrong].npz
smaller.py table"""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
import numpy as np
C, TO = ROOT / "experiments/selfteach/corner", ROOT / "experiments/selfteach/smaller"; ALL = ("boreas_900", "boreas_2200", "boreas_4700", "boreas_6000"); STEP, ALIKE = 0.004, 0.7
WAYS = ("base", "pq64", "pq32", "pq16", "v0.25", "v0.5", "half", "pq32+v0.25", "pq32+half")


def unit(d): d = d.astype(np.float32); return d / np.linalg.norm(d, axis=1, keepdims=True).clip(1e-6)


def codebook(n, seed=0):
    """(n, 256, 256/n) examples from the KITTI maps, kept on disk"""
    from scipy.cluster.vq import kmeans2
    f = TO / f"codebook_{n}.npy"
    if f.exists(): return np.load(f)
    d = np.concatenate([np.load(p)["d"] for p in sorted(C.glob("map_kitti_*.npz"))]); d = unit(d[np.random.default_rng(seed).choice(len(d), min(40000, len(d)), replace=False)]).reshape(-1, n, 256 // n)
    from multiprocessing.pool import ThreadPool
    with ThreadPool(6) as pool: B = np.stack(pool.map(lambda i: kmeans2(d[:, i], 256, iter=15, minit="points", seed=seed)[0], range(n))).astype(np.float32); TO.mkdir(parents=True, exist_ok=True); np.save(f, B); return B


def codes(d, B):
    """each fingerprint as len(B) numbers under 256: which example each piece is nearest to"""
    n = len(B); p = unit(d).reshape(len(d), n, -1); return np.stack([(-2 * p[:, i] @ B[i].T + (B[i] ** 2).sum(1)).argmin(1) for i in range(n)], 1).astype(np.uint8)


def squeeze(d, B):
    """what a fingerprint looks like after being stored as len(B) bytes"""
    c = codes(d, B); return unit(np.concatenate([B[i][c[:, i]] for i in range(len(B))], 1))


def same(x, d, r, photo, reach):
    """for every corner, the row of the corner that stands for it; best rank first, never two of one photo together"""
    from scipy.spatial import cKDTree
    T = cKDTree(x); u = unit(d); rep = np.full(len(x), -1)
    for i in np.argsort(-r.astype(float), kind="stable"):
        if rep[i] >= 0: continue
        rep[i] = i; used = {photo[i]}; J = np.array([j for j in T.query_ball_point(x[i], reach) if rep[j] < 0], int)
        for j in J[np.argsort(-(u[J] @ u[i]))] if len(J) else ():
            if u[j] @ u[i] > ALIKE and photo[j] not in used: rep[j] = i; used.add(photo[j])
    return rep


def variant(file, way):
    """arrays of the changed map, which corners stand for which, and its size in bytes"""
    z = dict(np.load(file)); W = way.split("+"); n = z["n"]; photo = np.repeat(np.arange(len(n)), n)
    if "half" in W: keep = np.arange(0, len(n), 2); ok = np.isin(photo, keep); z.update(x=z["x"][ok], d=z["d"][ok], r=z["r"][ok], n=n[keep], c2w=z["c2w"][keep], look=z["look"][keep]); photo = np.repeat(np.arange(len(keep)), z["n"])
    rep = np.arange(len(z["x"])); D = unit(z["d"]); fp = 256
    for w in W:
        if w[0] == "v": rep = same(z["x"] * STEP, z["d"], z["r"], photo, float(w[1:]))
        if w[:2] == "pq": fp = int(w[2:]); D = squeeze(z["d"], codebook(fp))
    one = len(np.unique(rep)); z["x"], D = z["x"][rep], D[rep]; return z, D, rep, one * (7 + fp) + (2 * len(rep) if one < len(rep) else 0) + z["look"].nbytes + z["c2w"].nbytes


def scenes_apart():
    return {n: [str(p) for p in np.load(C / f"boreas_{n}.npz")["photo"]] for n in ALL}


def run(name, wrong):
    import cv2, torch
    from vps.corner_map import CornerMap
    from vps.nearby import Eyes
    torch.set_grad_enabled(False); torch.cuda.set_per_process_memory_fraction(0.25); eyes = Eyes(); file = C / f"map_boreas_{name}.npz"

    class Small(CornerMap):
        def __init__(self, way): z, D, self.rep, self.bytes = variant(file, way); tmp = TO / f"tmp_{name}_{wrong}.npz"; np.savez(tmp, **z); super().__init__(tmp, eyes); tmp.unlink(); self.D = torch.tensor(D, device="cuda")

        def match(self, g, rows, ref, pool=None): _, i = np.unique(self.rep[rows], return_index=True); return super().match(g, rows[np.sort(i)], ref, pool)
    q = np.load(C / f"boreas_{name}.npz"); jobs = [(str(c), str(p), T) for c, p, T in zip(q["cond"], q["photo"], q["true"]) if c != "nightlit"]
    if wrong:
        jobs = [(str(c), str(p), T) for o in ALL if o != name for c, p, T in zip(*(np.load(C / f"boreas_{o}.npz")[k] for k in ("cond", "photo", "true"))) if c != "nightlit"][:: 2]
        P = np.load(file); P = P["c2w"][:, :3, 3] + P["mid"]; jobs = [j for j in jobs if np.linalg.norm(P - j[2][:3, 3], axis=1).min() > 150]
    import os; jobs = jobs[:: max(1, len(jobs) // int(os.environ["FEW"]))] if "FEW" in os.environ else jobs; M = {w: Small(w) for w in WAYS}; out = []; s = time.time()
    for k, (c, p, T) in enumerate(jobs):
        im = cv2.imread(p); g = eyes.points(im)
        for w, m in M.items():
            cv2.setRNGSeed(0); t = time.time(); E, n, _ = m.locate(im, m.K, g=g); ms = 1000 * (time.time() - t); d = np.full(3, np.nan) if E is None else E[:3, 3] - T[:3, 3]; out.append((name, w, c, k, *d, n if E is not None else 0, ms, m.bytes))
        if k % 12 == 11: print(f"{name}{' wrong' * wrong}: {k+1}/{len(jobs)} photos, {time.time()-s:.0f} s", flush=True)
    a = list(zip(*out)); np.savez(TO / f"{name}{'_wrong' * wrong}.npz", street=a[0], way=a[1], cond=a[2], k=a[3], d=np.array(a[4:7]).T, n=a[7], ms=a[8], bytes=a[9]); print(name, "done", flush=True)


def table():
    R = [np.load(TO / f"{n}.npz") for n in ALL]; W = [np.load(f) for f in sorted(TO.glob("*_wrong.npz"))]
    print("steady offset between map and truth: median of the full-size map's clear, rain and snow answers per street, taken off for every version\n")
    print(f"{'map':12} {'MB/street':>9} " + " ".join(f"{c:>21}" for c in ("clear", "rain", "snow", "night")) + "   wrong street sure (20+) / answered\n" + " " * 23 + "      lost  sure  typical" * 4)
    for w in WAYS:
        line = f"{w:12} {np.mean([z['bytes'][z['way'] == w][0] for z in R])/1e6:9.2f} "
        for c in ("clear", "rain", "snow", "night"):
            e, n = [], []
            for z in R: b = (z["way"] == "base") & (z["cond"] != "night") & (z["n"] > 0); o = np.median(z["d"][b], 0); i = (z["way"] == w) & (z["cond"] == c); e.append(np.linalg.norm(z["d"][i] - o, axis=1)); n.append(z["n"][i])
            e, n = np.nan_to_num(np.concatenate(e), nan=999), np.concatenate(n); good = (n > 0) & (e < 5); line += f"  {100*np.mean(~good):4.0f}% {100*np.mean(good & (n >= 20)):4.0f}% {100*np.median(e[good]) if good.any() else np.nan:5.0f} cm"
        v = np.concatenate([z["n"][z["way"] == w] for z in W]) if W else np.zeros(0); print(line + (f"   {(v >= 20).sum()} / {(v > 0).sum()} of {len(v)}" if len(v) else ""))


def size():
    for w in WAYS:
        s, q = [], []
        for n in ALL: z, D, rep, b = variant(C / f"map_boreas_{n}.npz", w); s.append(b); q.append((D * unit(z["d"])).sum(1).mean()); u = len(np.unique(rep)) / len(rep)
        print(f"{w:12} {np.mean(s)/1e6:.3f} MB, fingerprint likeness {np.mean(q):.3f}, distinct corners {100*u:.0f}%", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]; {"size": size, "table": table}[a[0]]() if a[0] in ("size", "table") else run(a[1], "wrong" in a)

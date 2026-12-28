"""VPS test on KITTI streets driven twice: maps from the first pass with our own cameras, photos from the second, KITTI's positions only to score.
Map cameras: LoopMap (light) + local search + BA on every first-pass photo of a ~100 m block, placed on our route (LoopMap + street map
+ height, the map chooses the ruler; tools/navpf3.py). No KITTI position, scale or lens is used for the maps or by the localisers.
kitti_revisit.py list                      the blocks
kitti_revisit.py photos                    copy photos, write truth
kitti_revisit.py place                     after LoopMap + BA (tools/run_revisit.sh): cameras in metres, files for ACE / ACE-G
kitti_revisit.py sift                      feature matching (match_map.py) on every block
kitti_revisit.py score NAME...             NAME = result files BLOCK/NAME.npz (names, c2w, ok, ms)
Three errors. near: against the first-pass cameras within 10 m, lined up rigidly with the truth: what the localiser and local map add.
steady offset removed: near, minus one shift per street and method. KITTI's GPS drifts between the passes (0027: up to ~0.8 m, a constant
for the street, which feature matching shows too), so near cannot go below that; a method's own constant error is hidden by it.
absolute: horizontal, in the world, nothing lined up: includes how well our route sits on Earth."""
import os
import json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
import cv2, numpy as np
from scipy.spatial.transform import Rotation
OUT = (Path(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2]))) / "vps_ace/revisit"); S = ROOT / "experiments/selfteach"
DRIVES = ("0027", "0018")


def truth_all(d):
    from ate3d import truth
    z = np.load(S / f"navpf_{d}_loopmap_bothsm_0.npz"); return z, truth(d, z["gt"][:, :2])


def blocks():
    out = []
    for d in DRIVES:
        z, G = truth_all(d); xy, yaw = z["gt"][:, :2], z["gt"][:, 2]; n = len(xy); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]; back = np.full(n, -1)
        for i in range(n):
            c = np.flatnonzero(s[: i + 1] < s[i] - 100)
            if len(c):
                D = np.where(abs((yaw[c] - yaw[i] + 180) % 360 - 180) < 30, np.linalg.norm(xy[c] - xy[i], axis=1), 99); k = D.argmin()
                if D[k] < 6: back[i] = c[k]
        ok = np.flatnonzero(back >= 0); cut = np.flatnonzero((np.diff(ok) > 15) | (abs(np.diff(back[ok])) > 30)) + 1
        for q in np.split(ok, cut):
            L = s[q[-1]] - s[q[0]]
            if L < 45: continue
            for p in np.array_split(q, max(1, round(L / 100))):
                a, b = back[p].min(), back[p].max(); a, b = max(int(z["frame"][0]), np.searchsorted(s, s[a] - 8)), min(n - 1, np.searchsorted(s, s[b] + 8))
                out.append(dict(name=f"{d}_{a:04d}", drive=d, map=[int(a), int(b)], query=[int(p[0]), int(p[-1])], metres=round(float(s[b] - s[a])), later=round(float(p[0] - back[p[0]]) / 10)))
    return out


def photo(d, i):
    from ate3d import FULL
    return ROOT / f"datasets/kitti/{FULL[d][:10]}/{FULL[d]}_sync/image_02/data/{i:010d}.png"


def route(d):
    """Our camera poses for the whole drive in metres (east, north, up): the filter's, map-choosing, smoothed."""
    import scenelib
    z, lm = np.load(S / f"navpf_{d}_loopmap_bothsm_0.npz"), np.load(S / f"loopmap_{d}.npz"); P = lm["poses"]; L, up = scenelib.level(P, lm["keyframes"]); path, turn = scenelib.plan(L)
    xy, yaw, scale = scenelib.attach(path, turn, z["frame"], np.c_[z["x"], z["y"]]); h = np.r_[0, np.cumsum((np.diff(P[:, :3, 3], axis=0) * up[:-1]).sum(1) * scale[:-1])]
    a = np.deg2rad(yaw); o = np.zeros(len(a)); E = np.stack([np.stack([np.cos(a), o, np.sin(a)], 1), np.stack([-np.sin(a), o, np.cos(a)], 1), np.stack([o, o - 1, o], 1)], 1)
    T = np.tile(np.eye(4), (len(a), 1, 1)); T[:, :3, :3] = E @ L[:, :3, :3].transpose(0, 2, 1) @ P[:, :3, :3]; T[:, :3, 3] = np.c_[xy, h]; return T


mean_rot = lambda A: Rotation.from_matrix(A).mean().as_matrix()


def result(b, name, names, poses, ms, extra=None):
    ok = [p is not None for p in poses]; np.savez(OUT / b / f"{name}.npz", names=names, ok=ok, c2w=np.stack([p if p is not None else np.eye(4) for p in poses]), ms=ms, **(extra or {}))


def fit(m, g):
    """World turn R, constant camera turn B, size: g = R m B. KITTI's lens centre is ~12 px off the middle of the photo, our maps assume the
    middle, so all our cameras, map and query alike, look ~1 degree to the side. Fitted on first-pass cameras only."""
    from scipy.optimize import least_squares
    G, M, q, p = g[:, :3, :3], m[:, :3, :3], g[:, :3, 3] - g[:, :3, 3].mean(0), m[:, :3, 3] - m[:, :3, 3].mean(0); E = lambda x: Rotation.from_rotvec(x).as_matrix()
    f = lambda x: np.r_[((np.exp(x[6]) * p @ E(x[:3]).T - q) / 0.1).ravel(), (Rotation.from_matrix(np.swapaxes(G, 1, 2) @ E(x[:3]) @ M @ E(x[3:6])).as_rotvec() / 0.005).ravel(), x[3:6] / 0.03]
    x = least_squares(f, np.zeros(7), loss="soft_l1").x; return E(x[:3]), E(x[3:6]), np.exp(x[6]), np.linalg.norm(np.exp(x[6]) * p @ E(x[:3]).T - q, axis=1)


def errors(b, name):
    z, t = np.load(OUT / b / f"{name}.npz"), np.load(OUT / b / "truth.npz"); M = np.load(OUT / b / "map.npz")["c2w"]; e, V = [], []; B = fit(M, t["map"])[1]
    order = {n: i for i, n in enumerate(t["query_names"])}
    for n, ok, E in zip(z["names"], z["ok"], z["c2w"]):
        G = t["query"][order[str(n)]]
        if not ok: e.append((999, 180, 999)); V.append([np.nan] * 3); continue
        near = np.linalg.norm(t["map"][:, :3, 3] - G[:3, 3], axis=1); near = near < max(10, np.sort(near)[8]); g, m = t["map"][near], M[near]
        R = mean_rot(g[:, :3, :3] @ B.T @ m[:, :3, :3].transpose(0, 2, 1)); p = R @ (E[:3, 3] - m[:, :3, 3].mean(0)) + g[:, :3, 3].mean(0)
        V.append(p - G[:3, 3]); c = (np.trace((R @ E[:3, :3] @ B).T @ G[:3, :3]) - 1) / 2; e.append((np.linalg.norm(p - G[:3, 3]), np.degrees(np.arccos(np.clip(c, -1, 1))), np.linalg.norm(E[:2, 3] - G[:2, 3])))
    V = np.array(V); left = np.linalg.norm(V - np.nanmedian(np.where(np.linalg.norm(V, axis=1, keepdims=True) < 5, V, np.nan), 0), axis=1)
    return np.c_[np.array(e), np.where(np.isfinite(left), left, 999)], z["ms"]


def show(name, e, ms, mb=None):
    t, r, a, q = e.T; w = lambda d: 100 * np.mean((q < d) & (r < 5))
    print(f"{name:24} {len(t):3} photos | against KITTI {np.median(t)*100:4.0f} cm {np.median(r):5.2f} deg | steady offset removed {np.median(q)*100:4.0f} cm, within 0.1/0.25/0.5/1 m {w(.1):.0f}/{w(.25):.0f}/{w(.5):.0f}/{w(1):.0f}% | none or over 5 m {100*np.mean(t>5):.0f}% | absolute {np.median(a):.2f} m | {np.median(ms):.0f} ms" + (f" | {mb:.2f} MB" if mb else ""), flush=True)


if __name__ == "__main__":
    what = sys.argv[1]; B = json.loads((OUT / "blocks.json").read_text()) if (OUT / "blocks.json").exists() else None
    if what in ("list", "photos"):
        B = blocks()
        for b in B: print(b)
        if what == "photos":
            OUT.mkdir(parents=True, exist_ok=True); (OUT / "blocks.json").write_text(json.dumps(B))
            for b in B:
                _, G = truth_all(b["drive"]); m, q = list(range(b["map"][0], b["map"][1] + 1)), list(range(b["query"][0], b["query"][1] + 1, 3)); D = OUT / b["name"]
                for kind, I in (("map", m), ("query", q)):
                    (D / kind / "rgb").mkdir(parents=True, exist_ok=True)
                    for i in I: cv2.imwrite(str(D / kind / f"rgb/{i:06d}.jpg"), cv2.imread(str(photo(b["drive"], i))), [1, 95])
                np.savez(D / "truth.npz", map=G[m], query=G[q], map_names=[f"{i:06d}.jpg" for i in m], query_names=[f"{i:06d}.jpg" for i in q])
    if what == "place":
        T = {d: route(d) for d in DRIVES}
        for b in B:
            D = OUT / b["name"]
            if not (D / "ba.npz").exists(): print(b["name"], "NOT BUILT"); continue
            z = np.load(D / "ba.npz"); C = np.linalg.inv(z["w2c"]); K = z["K"][0]; t = np.load(D / "truth.npz"); assert [str(n) for n in z["names"]] == t["map_names"].tolist()
            W = T[b["drive"]][b["map"][0] : b["map"][1] + 1]; R = mean_rot(W[:, :3, :3] @ C[:, :3, :3].transpose(0, 2, 1)); c = C[:, :3, 3] @ R.T; c0, w0 = c.mean(0), W[:, :3, 3].mean(0); s = ((c - c0) * (W[:, :3, 3] - w0)).sum() / ((c - c0) ** 2).sum()
            M = C.copy(); M[:, :3, :3] = R @ C[:, :3, :3]; M[:, :3, 3] = s * (c - c0) + w0; np.savez(D / "map.npz", c2w=M, K=K, scale=s, center=w0)
            g, m = t["map"][:, :3, 3], M[:, :3, 3]; _, turn, ratio, left = fit(M, t["map"])
            print(f"{b['name']}: {len(M)} photos over {b['metres']} m, second pass {b['later']} s later | map scale off by {100*(1/ratio-1):+.1f}% | shape off by {np.median(left)*100:.0f} cm | place on Earth off by {np.median(np.linalg.norm(m[:, :2]-g[:, :2],axis=1)):.2f} m | focal {K[0,0]:.0f} (KITTI {718.9 if b['drive'] == '0027' else 707.1:.0f})", flush=True)
            for kind, names in (("map", t["map_names"]), ("query", t["query_names"])):
                for sub in ("poses", "calibration"): (D / kind / sub).mkdir(exist_ok=True)
                for i, n in enumerate(names):
                    np.savetxt(D / kind / f"calibration/{n[:-4]}.txt", K)
                    if kind == "map": np.savetxt(D / kind / f"poses/{n[:-4]}.txt", M[i] - np.pad(w0[:, None], ((0, 1), (3, 0))))  # ACE works around zero
    if what == "sift":
        from vps.match_map import build, locate
        for b in B:
            D = OUT / b["name"]; z, t = np.load(D / "map.npz"), np.load(D / "truth.npz"); K = z["K"]; t0 = time.time()
            X, E = build([dict(path=D / "map/rgb" / str(n), R_c2w=T[:3, :3], t_c2w=T[:3, 3], K=K) for n, T in zip(t["map_names"], z["c2w"])]); t0 = time.time() - t0; poses, ms = [], []
            np.savez(D / "points.npz", xyz=X, desc=E)
            for n in t["query_names"]:
                s = time.time(); q = locate(cv2.imread(str(D / "query/rgb" / str(n))), K, X, E); ms.append(1000 * (time.time() - s)); poses.append(None if q is None else np.vstack([np.c_[q[0], q[1]], [0, 0, 0, 1]]))
            result(b["name"], "sift", t["query_names"], poses, ms, dict(mb=(D / "points.npz").stat().st_size / 1e6, build=t0)); show(b["name"] + " sift", *errors(b["name"], "sift"), (D / "points.npz").stat().st_size / 1e6)
    if what == "ace":  # ACE's pose files -> results
        name = sys.argv[2]
        for b in B:
            D = OUT / b["name"]; f = OUT / f"ace_out/{name}-{b['name']}_registered_poses.txt"
            if not f.exists(): continue
            c, t = np.load(D / "map.npz")["center"], np.load(D / "truth.npz"); P = {}
            for l in f.read_text().split("\n"):
                w = l.split()
                if len(w) < 8: continue
                q = np.array(w[1:8], float); T = np.eye(4); T[:3, :3] = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix(); T[:3, 3] = q[4:]; T = np.linalg.inv(T); T[:3, 3] += c; P[Path(w[0]).name] = T if np.isfinite(T).all() else None
            log = (OUT / f"ace_out/{name}-{b['name']}.log").read_text(); g = OUT / f"ace_out/{name}-{b['name']}"; files = [Path(f"{g}_{k}.pt") for k in ("head", "map")]
            import re
            result(b["name"], name, t["query_names"], [P.get(str(n)) for n in t["query_names"]], [float(re.findall(r"Avg. processing time:\s*([\d.]+)", log)[-1])], dict(mb=sum(q.stat().st_size for q in files if q.exists()) / 1e6, build=float(re.findall(r"Total time: ([\d.]+)", log)[-1])))
    if what == "score":
        for name in sys.argv[2:]:
            e, ms, mb, tm, dr = [], [], [], [], []
            for b in B:
                f = OUT / b["name"] / f"{name}.npz"
                if not f.exists(): continue
                x, m = errors(b["name"], name); z = np.load(f); e.append(x); ms.append(m); mb.append(float(z["mb"])); tm.append(float(z["build"])); show(f"  {b['name']} {name}", x, m, mb[-1])
                dr.append(b["drive"])
            for d in DRIVES:
                I = [i for i, x in enumerate(dr) if x == d]
                if I: show(f"{d} {name} ({len(I)} blocks)", np.concatenate([e[i] for i in I]), np.concatenate([ms[i] for i in I]), np.mean(mb))
            if e: show(f"ALL {name} ({len(e)} blocks)", np.concatenate(e), np.concatenate(ms), np.mean(mb)); print(f"    map built in {np.median(tm):.0f} s per block")

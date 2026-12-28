"""LoopMap only, height only, and the map choosing: MoM's metric (every frame, no alignment), mean of the finished runs. Scores are cached."""
import json, os
from concurrent.futures import ProcessPoolExecutor
os.environ["OMP_NUM_THREADS"] = "1"
from height_table import *
C = OUT / "logs/both_table.json"
def paths(kind, d, how, sm):
    if how != "both": return files(kind, d, how == "height", sm)
    if kind in ("loopmap", "live"): return sorted(OUT.glob(f"navpf_{d}_{kind}_both{'sm' if sm else ''}_?.npz"))
    return sorted((B / kind / "runs" / d / "both").glob(f"{'smoothed' if sm else 'causal'}_?.npz"))
if __name__ == "__main__":
    rows = [("loopmap", d) for d in sorted(N, key=N.get)] + [("live", d) for d in ("0027","0018","0020","0033")] + [("lamaria","sequence_1_19"),("lamaria","R_12_10cp"),("lamaria","R_11_5cp"),("boreas","boreas-2021-08-05-13-34")]
    done = json.loads(C.read_text()) if C.exists() else {}; H = ("old", "height", "both")
    P = {(k, d, h, s): [str(f) for f in paths(k, d, h, s)] for k, d in rows for h in H for s in (0, 1)}
    key = lambda f: f"{f}@{os.path.getmtime(f):.0f}"
    todo = sorted({f for v in P.values() for f in v if key(f) not in done}, key=os.path.getsize, reverse=True)
    with ProcessPoolExecutor(9) as ex:
        for f, r in zip(todo, ex.map(one, todo)): done[key(f)] = [[float(x) for x in r[0]], bool(r[1])]
    C.write_text(json.dumps(done)); M = {}
    for s in (0, 1):
        print("SMOOTHED" if s else "LIVE FILTER", "error m, within 1/3/5 m, runs kept")
        for k, d in rows:
            t = f"{k:8}{N.get(d, d)[:13]:14}"
            for h in H:
                r = [done[key(f)] for f in P[k, d, h, s]]
                if r: m = np.mean([x[0] for x in r], 0); M[k, d, h, s] = m; t += f"| {h:6} {m[0]:6.2f} {m[1]:3.0f}/{m[2]:3.0f}/{m[3]:3.0f} {sum(x[1] for x in r)}/{len(r)} "
                else: t += f"| {h:6} " + " " * 23
            print(t)
        for h in H:
            v = [M.get(("loopmap", d, h, s)) for d in N]
            if all(x is not None for x in v): v = np.array(v); print(f"   ten KITTI, {h}: mean {v[:,0].mean():.2f} median {np.median(v[:,0]):.2f} m, within 1/3/5 m {v[:,1].mean():.1f}/{v[:,2].mean():.1f}/{v[:,3].mean():.1f}")

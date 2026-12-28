"""The height fix against the same filter without it, in MoM's metric (every frame, no alignment): mean of 3 runs."""
import os
from mom_metrics import *
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
B = Path(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2]))); N = {"s01":"01","s02":"02","s04":"04","0018":"05","0020":"06","s07":"07","s08":"08","0033":"09","s10":"10","0027":"00"}
def files(kind, d, new, sm):
    if kind in ("loopmap", "live"): return sorted(OUT.glob(f"navpf_{d}_{kind}_{'height' if new else 'tight'}{'sm' if sm else ''}_?.npz"))
    r = B / kind / "runs" / d / ("height" if new else ""); return sorted(r.glob(f"{'smoothed' if sm else 'causal'}_?.npz")) or sorted((B / kind / "diagnosis" / d).glob(f"partial_loopmap_{'smoothed' if sm else 'causal'}_?.npz")) * (not new)
def one(f):
    z = np.load(f); return metric(z), np.isnan(evaluate(z, z["poses"], z["gt"])["lost"])
if __name__ == "__main__":
    rows = [("loopmap", d) for d in sorted(N, key=N.get)] + [("live", d) for d in ("0027","0018","0020","0033")] + [("lamaria","sequence_1_19"),("lamaria","R_12_10cp"),("lamaria","R_11_5cp"),("boreas","boreas-2021-08-05-13-34")]
    with ProcessPoolExecutor(4) as ex:
        jobs = {(k, d, n, s): [ex.submit(one, f) for f in files(k, d, n, s)] for k, d in rows for s in (0, 1) for n in (0, 1)}
        for k, d in rows:
            t = f"{k:8}{N.get(d, d)[:14]:15}"
            for s in (0, 1):
                for n in (0, 1):
                    r = [j.result() for j in jobs[k, d, n, s]]
                    t += f"| {('smooth' if s else 'causal') + (' NEW' if n else ' old')} " + (f"{np.mean([x[0][0] for x in r]):6.1f} m, 1/3/5 m {'/'.join('%.0f' % v for v in np.mean([x[0][1:4] for x in r], 0))}, kept {sum(x[1] for x in r)}/{len(r)} " if r else "  -  ")
            print(t, flush=True)

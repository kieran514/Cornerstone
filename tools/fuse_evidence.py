"""How well the street map explains each photo a drive's fusion uses, everywhere within REACH metres of the drive's own route and for small turns.
fuse_evidence.py [TRIP ...]   -> fused/evidence_TT.npz: E[photo, turn, north, east], log of how much better than chance; 0 = says nothing."""
import time
from fuse_common import *
REACH, STEP, TURNS = 40, 2, (-6, -3, 0, 3, 6)  # metres, metres, degrees
ALPHA = 0.2  # as the map filter: a photo can never count as less than a fifth of chance

if __name__ == "__main__":
    import torch, navpf3 as nf
    from dashcam_all import begin
    from maploc.utils.geo import Projection
    from run_video import LazyMap, Photos
    torch.cuda.set_per_process_memory_fraction(0.3); focal = 0.5 / np.tan(np.deg2rad(65.2) / 2); g = np.arange(-REACH, REACH + 1, STEP, float); n = len(g)
    T = [int(a) for a in sys.argv[1:]] or [int(f.parent.name[4:]) for f in sorted(M.glob("trip*/info.json")) if json.loads(f.read_text())["ok"]]
    for t in T:
        d = Drive(t); out = F / f"evidence_{t:02d}.npz"; key = f"{d.info['file']} {len(d.pick)}"
        if out.exists() and str(np.load(out)["key"]) == key: continue
        at = begin(t)[0]; proj = Projection(*at); nav = nf.Tracker(Photos(d.photos, focal, d.L, d.P, LazyMap(proj, ROOT / "cache")), d.L); E = np.zeros((len(d.pick), len(TURNS), n, n), np.float16); go = time.time(); xy = proj.project(ll_of(d.pxy))
        a, y, x = np.meshgrid(TURNS, g, g, indexing="ij")
        for i, k in enumerate(d.pick):
            p = nf.f32(np.stack([x.ravel(), y.ravel(), (d.pyaw[i] + a.ravel()) % 360])); E[i] = torch.log(nav.ratio(int(k), xy[i], p, 1.0, ALPHA)).cpu().numpy().reshape(E[i].shape); nav.keep.clear()
        np.savez(out, E=E, key=key, frame=d.pick, turns=TURNS, grid=g); c = n // 2; own = E[:, 2, c, c]
        print(f"trip {t}: {len(E)} photos, {time.time()-go:.0f} s | on the route itself: mean {own.mean():.2f}, better than chance {100*np.mean(own>0):.0f}%", flush=True)
    print("EVIDENCEDONE", flush=True)

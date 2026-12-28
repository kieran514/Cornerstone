"""Ways of fusing, compared on what they do not see: hidden links, off-road time; known ends are printed as a check only. fuse_try.py WAY"""
from fuse_solve import *
from offroad import Roads, moving_off
WAYS = {"route": dict(), "map": dict(evidence=True), "map_only": dict(evidence=True, loose=50.0), "map_tight": dict(evidence=True, loose=1.0)}

if __name__ == "__main__":
    w = sys.argv[1]; Ds, L = load(); road, R = roads_pull(), Roads(); from dashcam_all import AT
    places = json.loads((D / "places.json").read_text())["trips"]; go = {t: np.r_[0, np.cumsum(np.linalg.norm(np.diff(d.pxy, axis=0), axis=1))] for t, d in Ds.items()}; H = []
    for turn in range(4): hide = np.array([int(go[int(r[0])][int(r[1])] // 200) % 4 == turn for r in L]); H.append(gaps(graph(Ds, L[~hide], road=road, **WAYS[w]), L[hide]))
    print(f"\n### {w}: {len(Ds)} drives, {len(L)} links"); say("hidden, before", gaps({t: (d.pxy, d.pyaw, None) for t, d in Ds.items()}, L)); say("hidden, fused ", np.concatenate(H)); P = graph(Ds, L, road=road, **WAYS[w])

    def fit(d, z):  # how well the street map explains the photos there
        from scipy.ndimage import map_coordinates
        o = (z - d.pxy) / 2 + 20; return map_coordinates(d.evidence, [np.arange(len(z)), np.full(len(z), 2.0), o[:, 1], o[:, 0]], order=1).mean()
    for t, d in Ds.items():
        g = None if d.info.get("back") else AT.get(places[str(t)][1]); e = lambda z: "  -" if g is None else f"{np.linalg.norm(z[-1] - xy_of([g])[0]):3.0f}"; z, _, s = P[t]; m = np.linalg.norm(z - d.pxy, axis=1); a, b = moving_off(d.pick, d.pxy, R), moving_off(d.pick, z, R)
        print(f"trip {t:2d}: end off {e(d.pxy)} -> {e(z)} m | off-road at speed {a[0]:4.1f} -> {b[0]:4.1f} s | map support {fit(d, d.pxy):.2f} -> {fit(d, z):.2f} | moved {np.median(m):.0f}, most {m.max():.0f} m | stretch {100*s.min():+.0f}..{100*s.max():+.0f}%")

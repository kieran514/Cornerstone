"""Is a mapped drive on a road whenever it moves? Distance to the nearest road a car can use, from the OpenStreetMap squares already downloaded.
offroad.py [TRIP ...]"""
import glob
from fuse_common import *
CARS = {"motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential", "living_street", "service"}; CARS |= {c + "_link" for c in CARS}


class Roads:
    def __init__(self, files=None, home=None):
        lat, lon = HOME if home is None else home
        nodes, ways = {}, {}
        for f in files or glob.glob(str(ROOT / "cache/osm_*.json")):
            try: E = json.load(open(f))["elements"]
            except Exception: continue
            for e in E:
                if e["type"] == "node" and abs(e["lat"] - lat) < 0.1 and abs(e["lon"] - lon) < 0.15: nodes[e["id"]] = (e["lat"], e["lon"])
                elif e["type"] == "way" and e.get("tags", {}).get("highway") in CARS: ways[e["id"]] = e["nodes"]
        A, B = [], []
        for w in ways.values():
            p = [nodes[n] for n in w if n in nodes]
            if len(p) > 1: q = xy_of(p); A.append(q[:-1]); B.append(q[1:])
        if not A: raise ValueError("no roads in the downloaded street maps near here")
        self.A = np.concatenate(A); self.D = np.concatenate(B) - self.A; self.n = np.maximum((self.D**2).sum(1), 1e-9)

    def away(self, xy): return np.array([np.sqrt((((self.A + np.clip(((p - self.A) * self.D).sum(1) / self.n, 0, 1)[:, None] * self.D) - p) ** 2).sum(1).min()) for p in np.atleast_2d(xy)])


def moving_off(frame, xy, roads, fps=10, far=12.0, fast=4.5):
    """(seconds, metres, top mph) of the longest stretch more than `far` m from every road while faster than `fast` m/s (10 mph)."""
    d = np.linalg.norm(np.diff(xy, axis=0), axis=1); v = np.r_[d / np.maximum(np.diff(frame) / fps, 1e-3), 0]; v = np.convolve(np.pad(v, 2, mode="edge"), np.ones(5) / 5, "valid"); away = roads.away(xy); bad = (away > far) & (v > fast); best, i = (0, 0, 0, 0), 0
    while i < len(bad):
        j = i
        while j < len(bad) and bad[j]: j += 1
        if j > i: best = max(best, ((frame[min(j, len(bad) - 1)] - frame[i]) / fps, d[i:j].sum(), v[i:j].max() * 2.237, away[i:j].max()))
        i = max(j, i + 1)
    return best


if __name__ == "__main__":
    R = Roads()
    for f in sorted(M.glob("trip*/info.json")):
        I = json.loads(f.read_text()); 
        if len(sys.argv) > 1 and str(I["trip"]) not in sys.argv[1:]: continue
        for g in sorted(f.parent.glob("ruler*.npz")): z = np.load(g); s, m, v, a = moving_off(z["frame"], xy_of(z["ll"]), R); print(f"trip {I['trip']:2d} {g.stem:28s} fit {float(z['fit']):5.2f}{' KEPT' if g.name == I['file'] else '     '} | longest off-road stretch while over 10 mph: {s:5.1f} s, {m:4.0f} m, up to {v:3.0f} mph, {a:4.0f} m from a road")

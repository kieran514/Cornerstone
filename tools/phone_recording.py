"""A street recorded with the iPhone app (ios/, "Record a street"): video plus ARKit's movement, lens and GPS on one clock.
A recording is a folder: video.mov; frames.csv (t,x,y,z,qx,qy,qz,qw,fx,fy,good per video frame, metres, y up, t from the first frame);
gps.csv (t,lat,lon,alt,accuracy,vertical_accuracy,speed,course); info.json (written last: sensor width and height, sideways, start).

LoopMap has no metres and its unit drifts on long routes; ARKit has metres. stretch() gives metres per LoopMap unit along the route."""
import json
from pathlib import Path
import numpy as np
import schemas


def table(path, width):
    """Rows of a csv after its header; a last line cut off by a crash is left out."""
    rows = [q.split(",") for q in path.read_text().splitlines()[1:]]; T = np.array([q for q in rows if len(q) == width and all(q)], float).reshape(-1, width); return T[np.isfinite(T).all(1)]


class Recording:
    def __init__(self, folder):
        self.folder = Path(folder); self.video = self.folder / "video.mov"
        bad, warn = schemas.recording(self.folder)
        if bad: raise SystemExit(f"{self.folder} cannot be mapped:\n   " + "\n   ".join(bad))
        for w in warn: print("   recording: " + w, flush=True)
        self.info = json.loads((self.folder / "info.json").read_text()); F = table(self.folder / "frames.csv", 11)
        G = table(self.folder / "gps.csv", 8); self.gps = G[G[:, 4] > 0]
        self.t, self.xyz, self.good = F[:, 0], F[:, 1:4], F[:, 10] > 0; w, h, side = self.info["width"], self.info["height"], self.info["sideways"]
        self.fov = float(np.degrees(2 * np.arctan((h / np.median(F[:, 9]) if side else w / np.median(F[:, 8])) / 2)))  # across the upright photo

    def at(self, times):
        """ARKit's position at these seconds of video, and whether it was tracking there."""
        P = np.stack([np.interp(times, self.t, self.xyz[:, i]) for i in range(3)], 1); k = np.searchsorted(self.t, times).clip(1, len(self.t) - 1)
        return P, self.good[k] & self.good[k - 1] & (self.t[k] - self.t[k - 1] < 0.5) & (times <= self.t[-1] + 0.1)

    def start(self, second=0.0):
        """lat, lon and error of the GPS reading that says most about where the video starts."""
        if not len(self.gps): return None
        G = self.gps; k = np.argmin(G[:, 4] + 1.5 * abs(G[:, 0] - second)); return float(G[k, 1]), float(G[k, 2]), float(G[k, 4] + 1.5 * abs(G[k, 0] - second))


def unjump(V):
    """ARKit sometimes corrects itself by metres in one frame: such steps are taken out."""
    d = np.diff(V, axis=0); s = np.linalg.norm(d, axis=1); n = 10; usual = np.array([np.median(s[max(0, i - n) : i + n + 1]) for i in range(len(s))]); bad = s > np.maximum(0.5, 3 * usual); d[bad] = 0
    return np.r_[V[:1], V[:1] + np.cumsum(d, 0)], np.r_[False, bad] | np.r_[bad, False]


def stretch(C, V, good, half=50, spread=2.0):
    """Metres per unit of path C (LoopMap) from path V (ARKit, metres), photo by photo: how far both paths spread out over the same ~10 s, more where the phone stood still.
    Nothing is compared across a loss of tracking or a jump: ARKit does not know how far it moved there."""
    V, bad = unjump(V); n = len(C); ok = good & ~bad; piece = np.cumsum(~ok); every = np.arange(0, n, 5); out = np.full(len(every), np.nan)
    if ok.mean() < 0.3: return None
    for j, i in enumerate(every):
        r = half
        while r <= 16 * half:
            k = np.arange(max(0, i - r), min(n, i + r + 1)); q = k[ok[k]]
            if len(q) > r / 2:
                _, g = np.unique(piece[q], return_inverse=True); own = lambda X: X[q] - np.stack([np.bincount(g, X[q, i]) for i in range(3)], 1)[g] / np.bincount(g)[g, None]; v, c = own(V), own(C); a, b = (v**2).sum(), (c**2).sum()
                if np.sqrt(a / len(q)) > spread and b > 0: out[j] = np.log(a / b) / 2; break
            r *= 2
    m = np.isfinite(out)
    return np.exp(np.interp(np.arange(n), every[m], out[m])) if m.sum() > 1 else None


def rescale(P, f):
    """Poses with step i made f[i] times longer."""
    Q = P.copy(); Q[1:, :3, 3] = P[0, :3, 3] + np.cumsum(np.diff(P[:, :3, 3], axis=0) * f[:-1, None], 0); return Q

"""A mapped dashcam drive as level, metric positions: LoopMap's movement x the camera-height ruler, and the map filter's route."""
import os
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
import numpy as np
D = (Path(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2]))) / "dashcam"); M, F = D / "maps", D / "fused"
HOME = np.array(json.loads((D / "home.json").read_text())); FLAT = np.array([111250.0, 111320 * np.cos(np.radians(HOME[0]))]); EACH = 6.0
xy_of = lambda ll: ((np.asarray(ll) - HOME) * FLAT)[:, ::-1]; ll_of = lambda xy: np.asarray(xy)[:, ::-1] / FLAT + HOME
wrap = lambda a: (np.asarray(a) + 180) % 360 - 180


class Drive:
    def __init__(self, t):
        import scenelib, schemas
        self.t, self.d = t, M / f"trip{t:02d}"; self.info = json.loads((self.d / "info.json").read_text()); z = np.load(self.d / self.info["file"]); m = schemas.Motion.load(self.d / "work/motion.npz").model_dump()
        self.P, self.keys, self.chunk, self.scale = m["poses"], m["keyframes"], m["chunk"], m["scale"]; self.L, _ = scenelib.level(self.P, self.keys); self.parts = [schemas.Chunk.load(f).model_dump() for f in sorted((self.d / "work/chunks").glob("chunk_*.npz"))]
        self.ruler = scenelib.height_scale(self.P, self.L, self.keys, self.chunk, self.scale, self.parts, camera=1.10); self.path, self.turn = scenelib.plan(self.L); self.photos = sorted((self.d / "work/photos").glob("*.jpg"))
        self.frame, self.xy, self.yaw, self.share, self.z = z["frame"], xy_of(z["ll"]), z["yaw"], z["share"], z
        k = self.keys[(self.keys >= self.frame[0]) & (self.keys <= self.frame[-1])]; self.kxy = np.c_[[np.interp(k, self.frame, self.xy[:, i]) for i in (0, 1)]].T; self.kyaw = np.interp(k, self.frame, np.unwrap(self.yaw, period=360)) % 360
        go = np.r_[0, np.cumsum(np.linalg.norm(np.diff(self.kxy, axis=0), axis=1))]; i = np.unique(np.searchsorted(go, np.arange(0, go[-1], EACH)).clip(0, len(k) - 1)); self.pick, self.pxy, self.pyaw = k[i], self.kxy[i], self.kyaw[i]  # one photo every EACH metres

    def lens(self, k):
        n = np.searchsorted(self.keys, k); p = self.parts[self.chunk[n]]; j = np.searchsorted(p["frames"], k); return p, j, n

    def depth(self, k, u, wh):
        """Pixels of photo k -> 3D in its camera, metres; and that photo's lens for wh pixels."""
        p, j, n = self.lens(k); d, K = p["depth"][j], p["K"][j].astype(float); s = np.array([wh[0] / p["size"][1], wh[1] / p["size"][0]]); K = np.diag([*s, 1]) @ K; H, W = d.shape
        z = d[(u[:, 1] * H / wh[1]).astype(int).clip(0, H - 1), (u[:, 0] * W / wh[0]).astype(int).clip(0, W - 1)] * self.scale[n] * self.ruler[k]; return np.c_[u, np.ones(len(u))] @ np.linalg.inv(K).T * z[:, None], K

    def flat(self, k): return self.L[k, :3, :3].T @ self.P[k, :3, :3]  # camera -> level (right, down, forward)

"""Cars at speed are on roads. A map filter whose guesses lose belief while they are more than FAR metres from every road a car can use and the
car does more than FAST m/s. Slow driving (parking, drives, car parks) and walking never trigger it. The numbers were set before any run.
on_roads(Base): Base needs nav.speed (metres per second per photo) and nav.roads (Roads in the filter's own coordinates)."""
import numpy as np
FAR, SURELY, FAST, KEEP = 12.0, 20.0, 4.5, 0.2  # from FAR to SURELY metres off, the belief kept per photo falls from all to KEEP


class Away:
    """Distance to the nearest road as a 2 m grid around a place, made on demand."""
    HALF, CELL = 480, 2.0  # guesses reach 170 m from the centre, and the grid is remade before the centre is 150 m off its middle

    def __init__(self, segments): self.segments, self.grid, self.at = segments, None, None

    def __call__(self, x, y, center):
        import torch
        if self.grid is None or np.abs(np.asarray(center) - self.at).max() > 150:
            from scipy.ndimage import distance_transform_edt
            import cv2
            self.at = np.asarray(center, float).copy(); n = int(2 * self.HALF / self.CELL); A, B = self.segments(); m = np.ones((n, n), np.uint8); a, b = ((q - self.at + self.HALF) / self.CELL for q in (A, B)); ok = (np.maximum(a, b) > -5).all(1) & (np.minimum(a, b) < n + 5).all(1)
            for p, q in zip(a[ok], b[ok]): cv2.line(m, tuple(int(v * 16) for v in p), tuple(int(v * 16) for v in q), 0, 1, cv2.LINE_8, 4)
            self.grid = torch.as_tensor(distance_transform_edt(m) * self.CELL if (m == 0).any() else np.full((n, n), 1e3), dtype=torch.float32, device=x.device); self.any = bool((m == 0).any())
        n = len(self.grid); i, j = (((v + float(c - o) + self.HALF) / self.CELL).round().long().clamp(0, n - 1) for v, c, o in ((x, center[0], self.at[0]), (y, center[1], self.at[1]))); return self.grid[j, i]


def on_roads(Base):
    assert not hasattr(Base, "attempt"), "use choosing(on_roads(Tracker)): the other way round, the fit would not count the road"

    class OnRoads(Base):
        def ratio(self, j, center, p, T, alpha):
            r = super().ratio(j, center, p, T, alpha)
            if self.speed[j] < FAST: return r
            d = self.roads(p[0], p[1], center); return r * (1 - (1 - KEEP) * ((d - FAR) / (SURELY - FAR)).clamp(0, 1)) if self.roads.any else r  # no road for half a kilometre: the map is missing, not the car lost
    return OnRoads

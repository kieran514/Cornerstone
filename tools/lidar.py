"""Ground heights from England's 1 m laser survey (Environment Agency, Open Government Licence v3), fetched in 500 m squares where the route goes.
heights(lat, lon, cache) -> metres above sea level (Newlyn), nan where the survey has no data or outside England. Position on the British grid is good to about 5 m."""
import math, sys; from pathlib import Path
import numpy as np
ID = "13787b9a-26a4-4775-8523-806d13af58fc"; URL = f"https://environment.data.gov.uk/spatialdata/lidar-composite-digital-terrain-model-dtm-1m/wcs?service=WCS&version=2.0.1&request=GetCoverage&coverageId={ID}__Lidar_Composite_Elevation_DTM_1m&format=image/tiff"; SQUARE = 500


def grid(lat, lon, shift=True):
    """WGS84 degrees -> British National Grid metres (Ordnance Survey's published formulas; shift = the 7-number change from WGS84)."""
    p, l = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float)); A, B = 6377563.396, 6356256.909; e2 = 1 - B**2 / A**2
    if shift:
        a, b = 6378137.0, 6356752.3142; g = 1 - b * b / a / a; v = a / np.sqrt(1 - g * np.sin(p) ** 2); x, y, z = v * np.cos(p) * np.cos(l), v * np.cos(p) * np.sin(l), v * (1 - g) * np.sin(p); s = 1 + 20.4894e-6; rx, ry, rz = np.radians(np.array([-0.1502, -0.2470, -0.8421]) / 3600)
        x, y, z = -446.448 + s * x - rz * y + ry * z, 125.157 + rz * x + s * y - rx * z, -542.060 - ry * x + rx * y + s * z; l = np.arctan2(y, x); r = np.hypot(x, y); p = np.arctan2(z, r * (1 - e2))
        for _ in range(6): v = A / np.sqrt(1 - e2 * np.sin(p) ** 2); p = np.arctan2(z + e2 * v * np.sin(p), r)
    F, p0, l0, E0, N0 = 0.9996012717, math.radians(49), math.radians(-2), 400000, -100000; n = (A - B) / (A + B); S, C, T = np.sin(p), np.cos(p), np.tan(p); v = A * F / np.sqrt(1 - e2 * S**2); r = A * F * (1 - e2) / (1 - e2 * S**2) ** 1.5; h = v / r - 1; d, q = p - p0, p + p0
    M = B * F * ((1 + n + 1.25 * n**2 + 1.25 * n**3) * d - (3 * n + 3 * n**2 + 21 / 8 * n**3) * np.sin(d) * np.cos(q) + (15 / 8 * n**2 + 15 / 8 * n**3) * np.sin(2 * d) * np.cos(2 * q) - 35 / 24 * n**3 * np.sin(3 * d) * np.cos(3 * q)); w = l - l0
    N = M + N0 + v / 2 * S * C * w**2 + v / 24 * S * C**3 * (5 - T**2 + 9 * h) * w**4 + v / 720 * S * C**5 * (61 - 58 * T**2 + T**4) * w**6; E = E0 + v * C * w + v / 6 * C**3 * (v / r - T**2) * w**3 + v / 120 * C**5 * (5 - 18 * T**2 + T**4 + 14 * h - 58 * T**2 * h) * w**5; return E, N


def heights(lat, lon, cache, fetch=None):
    from PIL import Image
    from scipy.ndimage import map_coordinates
    if fetch is None: from run_video import download as fetch
    E, N = grid(lat, lon); out = np.full(len(E), np.nan)
    if not ((E > 80000) & (E < 656000) & (N > 4000) & (N < 657000)).all(): return out
    sq = np.floor(np.c_[E, N] / SQUARE).astype(int)
    for e, n in np.unique(sq, axis=0):
        a, b = e * SQUARE, n * SQUARE; f = Path(cache) / f"lidar_{a}_{b}.tif"
        if not f.exists():
            try:
                ok = fetch(f"{URL}&subset=E({a - 2},{a + SQUARE + 2})&subset=N({b - 2},{b + SQUARE + 2})", f)
            except (SystemExit, Exception) as exc:
                print(f"   England lidar unavailable ({exc}); falling back to Copernicus 30m DEM", flush=True)
                return out
            if not ok:
                continue
        H = np.array(Image.open(f)).astype(float); assert H.shape == (SQUARE + 4, SQUARE + 4), H.shape; H[(H < -50) | (H > 1500)] = np.nan; m = (sq == (e, n)).all(1); out[m] = map_coordinates(H, [H.shape[0] - 2 - (N[m] - b) - 0.5, E[m] - a + 2 - 0.5], order=1, mode="nearest")
    return out


if __name__ == "__main__":  # Ordnance Survey's worked example, already on its own datum: 651409.903, 313177.270
    print("OS example off by (m):", np.round(np.array(grid(52 + 39 / 60 + 27.2531 / 3600, 1 + 43 / 60 + 4.5177 / 3600, shift=False)) - [651409.903, 313177.270], 3))

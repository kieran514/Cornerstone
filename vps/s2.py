"""Google's S2 grid in a few lines: the cell a place falls in, and that cell's corners. Same numbers and tokens as the S2 library."""
import math
import numpy as np
SWAP, FLIP = 1, 2
POS = ((0, 1, 3, 2), (0, 3, 1, 2), (2, 3, 1, 0), (2, 1, 3, 0))  # [orientation][2 i + j] -> place along the curve
IJ = tuple(tuple(p.index(k) for k in range(4)) for p in POS)
TURN = (SWAP, 0, 0, SWAP | FLIP)


def st(u): return 0.5 * math.sqrt(1 + 3 * u) if u >= 0 else 1 - 0.5 * math.sqrt(1 - 3 * u)
def uv(s): return (4 * s * s - 1) / 3 if s >= 0.5 else (1 - 4 * (1 - s) ** 2) / 3


def cell(lat, lon, level=30):
    a, b = math.radians(lat), math.radians(lon); p = (math.cos(a) * math.cos(b), math.cos(a) * math.sin(b), math.sin(a)); k = max(range(3), key=lambda n: abs(p[n])); f = k + 3 * (p[k] < 0); x, y, z = p
    a, b = ((y, z), (-x, z), (-x, -y), (z, y), (z, -x), (-y, -x))[f]; u, v = a / p[k], b / p[k]; i, j = (min(max(int(st(w) * 2**30), 0), 2**30 - 1) for w in (u, v)); o, d = f & SWAP, f
    for n in range(29, 29 - level, -1): q = POS[o][2 * (i >> n & 1) + (j >> n & 1)]; d = d * 4 + q; o ^= TURN[q]
    return (2 * d + 1) << (2 * (30 - level))


def token(c): return f"{c:016x}".rstrip("0") or "X"
def number(t): return int(t.ljust(16, "0"), 16)
def level(c): return 30 - ((c & -c).bit_length() - 1) // 2


def corners(c):
    """Latitude and longitude of the cell's four corners, in order round it."""
    n = level(c); d = c >> (2 * (30 - n) + 1); f = d >> 2 * n; o, i, j = f & SWAP, 0, 0
    for k in range(n - 1, -1, -1): q = d >> 2 * k & 3; w = IJ[o][q]; i, j = 2 * i + (w >> 1), 2 * j + (w & 1); o ^= TURN[q]
    r = []
    for a, b in ((0, 0), (1, 0), (1, 1), (0, 1)):
        u, v = uv((i + a) / 2**n), uv((j + b) / 2**n); x, y, z = ((1, u, v), (-u, 1, v), (-u, -v, 1), (-1, -v, -u), (v, -1, -u), (v, u, -1))[f]; r.append((math.degrees(math.atan2(z, math.hypot(x, y))), math.degrees(math.atan2(y, x))))
    return r


def around(lat, lon, metres, lev):
    """Every cell of this level within some metres of a place (antimeridian- and high-latitude-safe)."""
    r = np.linspace(-metres, metres, max(3, int(metres / 15) * 2 + 1))
    kx = 111320 * max(abs(math.cos(math.radians(lat))), 1e-4)
    wrap_lon = lambda lo: ((lo + 180.0) % 360.0) - 180.0
    clamp_lat = lambda la: min(max(la, -89.999), 89.999)
    return sorted({cell(clamp_lat(lat + y / 111320), wrap_lon(lon + x / kx), lev) for x in r for y in r if x * x + y * y <= metres * metres * 1.001})


if __name__ == "__main__":  # published test values of the S2 library
    for t, a, b in ((0x47a1cbd595522b39, 49.703498679, 11.770681595), (0x46525318b63be0f9, 55.685376759, 12.588490937), (0x52b30b71698e729d, 45.486546517, -93.449700022), (0x46ed8886cfadda85, 58.299984854, 23.049300056), (0x3663f18a24cbe857, 34.364439040, 108.330699969), (0x10a06c0a948cf5d, -30.694551352, -30.048758753), (0x2b2bfd076787c5df, -25.285264027, 133.823116966)):
        c = cell(a, b); x = c ^ t; print(hex(c), "same to level", next((n for n in range(30, -1, -1) if cell(a, b, n) >> (2 * (30 - n)) == t >> (2 * (30 - n)) or n == 0)), hex(t))

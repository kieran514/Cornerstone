"""Move misplaced open-photo `.cbin` tiles onto their source photos' GPS without re-mapping.

Splits a recording wherever its 3D trajectory breaks or jumps vertically, aligns each sound stretch
onto its matched source photos' GPS via `fuse_gps.fuse()`, and writes verified S2 level-16 `.cbin`
tiles with exact SO(3) poses and scaled 3D corners.
"""
from __future__ import annotations

import argparse
import collections
import math
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import fuse_gps as F
from vps import s2

HEADER_FMT = "<4s5I6dfI"
HEADER_SIZE = 96


def load_cbin(path: Path) -> dict:
    """Parse a CS2B v1 `.cbin` tile into camera poses, look vectors, and 3D corners."""
    raw = Path(path).read_bytes()
    magic, ver, nv, n, desc_dim, pq_m, lat, lon, alt, mx, my, mz, step, look_dim = struct.unpack_from(HEADER_FMT, raw, 0)
    if magic != b"CS2B" or ver != 1:
        raise ValueError(f"{path}: unsupported header {magic!r} v{ver}")
    off = HEADER_SIZE
    c = np.frombuffer(raw, "<f4", nv * 16, off).reshape(nv, 4, 4).astype(np.float64); off += nv * 64
    look = np.frombuffer(raw, "<f4", nv * look_dim, off).reshape(nv, look_dim).astype(np.float32); off += nv * look_dim * 4
    counts = np.frombuffer(raw, "<u4", nv, off).astype(int); off += nv * 4
    xyz = np.frombuffer(raw, "<i2", n * 3, off).reshape(n, 3).astype(np.float64) * step; off += n * 6
    pq = np.frombuffer(raw, "u1", n * pq_m, off).reshape(n, pq_m).copy()
    kx = 111320.0 * math.cos(math.radians(lat))
    t = c[:, :3, 3]
    return dict(
        name=Path(path).name,
        lat=lat, lon=lon, alt=alt,
        mid=np.array([mx, my, mz], dtype=np.float64),
        step=step, c=c, look=look, n=counts, x=xyz, q=pq, kx=kx,
        view=np.repeat(np.arange(nv), counts),
        la=lat + (t[:, 1] + my) / 110574.0,
        lo=lon + (t[:, 0] + mx) / kx,
        up=alt + mz + t[:, 2],
    )


def match_recording(tile_paths: list[Path], src_look: np.ndarray, src_ll: np.ndarray, src_raw: np.ndarray | None = None):
    """Match every stored tile view to its source photo by DINOv2 look-vector cosine similarity."""
    tiles = [load_cbin(p) for p in sorted(tile_paths)]
    la0, lo0 = tiles[0]["lat"], tiles[0]["lon"]
    k = np.array([111320.0 * math.cos(math.radians(la0)), 110574.0])
    views = []
    for t in tiles:
        for i in range(len(t["n"])):
            m = t["view"] == i
            c = t["c"][i]
            views.append(dict(
                xy=np.array([(t["lo"][i] - lo0) * k[0], (t["la"][i] - la0) * k[1]]),
                up=float(t["up"][i]),
                look=t["look"][i],
                yaw=math.atan2(c[0, 2], c[1, 2]),
                X=t["x"][m] - c[:3, 3],
                q=t["q"][m],
                R=c[:3, :3],
            ))
    q_norm = src_look / np.maximum(np.linalg.norm(src_look, axis=1, keepdims=True), 1e-9)
    v_norm = np.stack([v["look"] / max(float(np.linalg.norm(v["look"])), 1e-9) for v in views])
    sim_mat = v_norm @ q_norm.T
    best_j = sim_mat.argmax(axis=1)
    best_s = sim_mat.max(axis=1)
    for v, j, s in zip(views, best_j, best_s):
        v["j"], v["sim"] = int(j), float(s)
    views.sort(key=lambda v: v["j"])
    seen = set()
    views = [v for v in views if not (v["j"] in seen or seen.add(v["j"]))]
    G = (src_ll[:, ::-1] - np.array([lo0, la0])) * k
    GR = (src_raw[:, ::-1] - np.array([lo0, la0])) * k if src_raw is not None else G
    return views, G, GR, (la0, lo0, k)


def _sim2(a: np.ndarray, b: np.ndarray):
    ac, bc = a @ np.array([1.0, 1j]), b @ np.array([1.0, 1j])
    w = np.ones(len(ac))
    for _ in range(4):
        u, v = (w * ac).sum() / w.sum(), (w * bc).sum() / w.sum()
        m = (w * np.conj(ac - u) * (bc - v)).sum() / max((w * np.abs(ac - u) ** 2).sum(), 1e-9)
        r = np.abs(m * (ac - u) + v - bc)
        w = 1.0 / np.maximum(r, 1.0)
    return r, m


def find_sound_stretches(
    xy: np.ndarray,
    T: np.ndarray,
    up: np.ndarray,
    tol: float = 4.0,
    least: int = 5,
    min_span_m: float = 35.0,
    max_z_jump: float = 10.0,
) -> list[tuple[int, int]]:
    """Split a recording into sound stretches with consistent 2D similarity and no vertical Z jumps."""
    n = len(xy)
    out: list[tuple[int, int]] = []
    a = 0
    while a <= n - least:
        b = a + least
        best = None
        while b <= n:
            if b > a + 1 and np.abs(np.diff(up[a:b])).max() > max_z_jump:
                break
            r, m = _sim2(xy[a:b], T[a:b])
            if np.percentile(r, 90) > tol or r.max() > 2.0 * tol or not (0.1 < abs(m) < 12.0):
                if best is None or b > best + 3:
                    break
            else:
                best = b
            b += 1
        if best is not None and np.linalg.norm(T[a:best].max(0) - T[a:best].min(0)) > min_span_m:
            out.append((a, best))
            a = best
        else:
            a += 1
    return out


def place_stretch(views: list[dict], G: np.ndarray, hold: bool = False, spread: float = 3.0):
    xy = np.array([v["xy"] for v in views])
    yaw = np.unwrap([v["yaw"] for v in views])
    d = np.diff(xy, axis=0)
    c, s = np.cos(yaw[:-1]), np.sin(yaw[:-1])
    delta = np.c_[c * d[:, 0] - s * d[:, 1], s * d[:, 0] + c * d[:, 1]]
    T = G[[v["j"] for v in views]].copy()
    g = T.copy()
    if hold:
        g[1::2] = np.nan
    x, _ = F.fuse(delta, np.diff(yaw), np.zeros(len(d), dtype=bool), g, spread=spread)
    err = np.linalg.norm(x[:, :2] - T, axis=1)
    return x, err


def repair_views(
    views: list[dict],
    G: np.ndarray,
    hold: bool = False,
    max_z_jump: float = 10.0,
) -> list[tuple[int, np.ndarray, float, bool]]:
    """Repair a recording's views onto GPS `G`, dropping broken stretches and >max_z_jump vertical discontinuities."""
    if len(views) < 5:
        return []
    xy = np.array([v["xy"] for v in views])
    T = G[[v["j"] for v in views]]
    up = np.array([v["up"] for v in views])
    keep = []
    for a, b in find_sound_stretches(xy, T, up, max_z_jump=max_z_jump):
        x, e = place_stretch(views[a:b], G, hold=hold)
        if np.percentile(e, 95) > 5.0 or np.median(e) > 3.0:
            continue
        keep += [(a + i, x[i], float(e[i]), bool(hold and i % 2 == 1)) for i in range(b - a) if e[i] <= 6.0 or hold]
    return keep


def write_repaired_tiles(
    views: list[dict],
    keep: list[tuple[int, np.ndarray, float, bool]],
    frame: tuple[float, float, np.ndarray],
    tag: str,
    out_dir: Path,
    max_z_jump: float = 10.0,
) -> list[Path]:
    """Pack repaired views into verified S2 level-16 `.cbin` tiles."""
    out_dir.mkdir(parents=True, exist_ok=True)
    la0, lo0, k = frame
    cells: dict[str, list] = collections.defaultdict(list)
    for i, x, _, _ in keep:
        la = la0 + float(x[1]) / float(k[1])
        lo = lo0 + float(x[0]) / float(k[0])
        cells[s2.token(s2.cell(la, lo, 16))].append((i, x, la, lo))

    written: list[Path] = []
    for tok, vs in sorted(cells.items()):
        # Ensure no >max_z_jump discontinuity when two stretches land in the same S2 cell
        ups = [views[i]["up"] for i, _, _, _ in vs]
        breaks = [0] + [i for i in range(1, len(ups)) if abs(ups[i] - ups[i - 1]) > max_z_jump] + [len(ups)]
        a, b = max(zip(breaks, breaks[1:]), key=lambda r: r[1] - r[0])  # the longest run without a jump
        vs = vs[a:b]
        if not vs:
            continue

        la = float(np.mean([q[2] for q in vs]))
        lo = float(np.mean([q[3] for q in vs]))
        kx = 111320.0 * math.cos(math.radians(la))
        C, X, Q, N, K = [], [], [], [], []
        for i, x, a, b in vs:
            v = views[i]
            th = float(x[2]) - v["yaw"]
            c, s = math.cos(th), math.sin(th)
            Rz = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
            f = math.exp(float(x[3]))
            p = np.array([(b - lo) * kx, (a - la) * 110574.0, v["up"]], dtype=np.float64)
            m = np.eye(4, dtype=np.float64)
            m[:3, :3] = Rz @ v["R"]
            m[:3, 3] = p
            z = v["X"] * f
            near = np.linalg.norm(z, axis=1) < 200.0
            if int(near.sum()) < 20:
                continue
            C.append(m)
            X.append(z[near] @ Rz.T + p)
            Q.append(v["q"][near])
            N.append(int(near.sum()))
            K.append(v["look"])
        if not C:
            continue

        alt = float(np.median([cm[2, 3] for cm in C]))
        X_all = np.concatenate(X)
        X_all[:, 2] -= alt
        mid = (X_all.min(0) + X_all.max(0)) / 2.0
        mid[:2] = 0.0
        C_arr = np.array(C, dtype=np.float64)
        C_arr[:, 2, 3] -= alt
        C_arr[:, :3, 3] -= mid
        X_all = X_all - mid
        step = max(0.004, float(np.abs(X_all).max()) / 32000.0)
        nv, npts = len(C_arr), len(X_all)
        L_arr = np.array(K, dtype="<f4")
        header = struct.pack(
            HEADER_FMT, b"CS2B", 1, nv, npts, 128, 32, la, lo, alt, *mid, step, L_arr.shape[1]
        ).ljust(HEADER_SIZE, b"\0")
        body = (
            C_arr.astype("<f4").tobytes()
            + L_arr.tobytes()
            + np.array(N, "<u4").tobytes()
            + np.round(X_all / step).astype("<i2").tobytes()
            + np.concatenate(Q).astype("u1").tobytes()
        )
        dst = out_dir / f"{tok}.{tag}.cbin"
        dst.write_bytes(header + body)
        written.append(dst)
    return written


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tag", help="recording to repair, as in <cell>.<tag>.cbin")
    ap.add_argument("tiles", type=Path, help="folder holding its tiles")
    ap.add_argument("photos", type=Path, help=".npz of the source photos, in the order taken: q (n, 384) look vectors made as vps/nearby.py makes them, "
                                              "ll (n, 2) latitude and longitude, and optionally raw (n, 2), a second GPS to try")
    ap.add_argument("out", type=Path, help="folder for the repaired tiles, named <cell>.<tag>_p.cbin")
    a = ap.parse_args()
    found = sorted(a.tiles.rglob(f"*.{a.tag}.cbin"))
    if not found:
        ap.error(f"no {a.tag} tiles in {a.tiles}")
    src = np.load(a.photos)
    views, G, GR, frame = match_recording(found, src["q"], src["ll"], src["raw"] if "raw" in src else None)
    keep = max((repair_views(views, g) for g in (G, GR)), key=lambda k: (len(k), -np.median([v[2] for v in k]) if k else 0))
    if not keep:
        print(f"{a.tag}: no stretch follows its photos' GPS, so it needs mapping again")
        return 1
    made = write_repaired_tiles(views, keep, frame, a.tag + "_p", a.out)
    print(f"{a.tag}: kept {len(keep)} of {len(views)} photos in {len(made)} tiles, typically {np.median([v[2] for v in keep]):.1f} m from their GPS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

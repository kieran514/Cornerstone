"""The corner map cut into Google S2 cells: one small file per cell, named by its token, in the cell's own local east-north-up metres.
Rough GPS gives the cells to load; loaded cells are searched as ONE map, so a photo near an edge uses corners from both sides.
S2 only files the map. What removes the seams is refining the whole walk as one piece first (whole_walk.py).

tiles.py pack SCENE WHOLE.npz OUT [LEVEL 16, about 147 x 106 m in Birmingham] [DRIVE]   a second DRIVE name adds to the same cells (join_drives.py)
tiles.py shrink OUT                             an older map to 32-byte fingerprints, now the default (FULL=1 keeps 256)
tiles.py locate OUT PHOTO... --lat --lon [--error 40] [--fov 63] [--sturdy]
--sturdy: also a brightened copy of the photo and 20 saved views instead of 9 (robust.py), for rain, snow and night.
A photo with under 12 agreeing corners is "not found"; 12 to SURE - 1 is an answer to double-check (refuse.py)."""
import argparse, collections, hashlib, json, math, os, secrets, struct, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
import cv2, numpy as np, torch
import schemas
from vps import s2
from warm import kept
from vps.corner_map import CornerMap, Detector, ENOUGH, STEP, build
BOOK = "fingerprints.npy"  # the 32 x 256 example pieces that 32-byte fingerprints point to
SURE = 20  # chosen on KITTI: 1 in 360 photos of a wrong street reaches it


def scales(lat):
    from vps.build_map import enu_projection_scales
    return enu_projection_scales(lat)


def load_codebook_file(path: Path) -> np.ndarray:
    """Load PQ-32 codebook from either fingerprints.npy or mobile CDN codebook.bin (3x uint32 header + float32)."""
    path = Path(path)
    if path.suffix == ".bin":
        raw = path.read_bytes()
        M, K, sub = struct.unpack_from("<3I", raw, 0)
        return np.frombuffer(raw, dtype="<f4", offset=12, count=M * K * sub).reshape(M, K, sub).copy()
    return np.load(path).astype(np.float32)


def shrink(folder, book=None):
    """256-byte fingerprints -> 32 bytes: cut in 32 pieces, each replaced by the number of the nearest of 256 examples (learned on KITTI). 6x smaller;
    on Boreas as good in clear weather and rain, a little worse in snow (smaller.py). Cells already small are left alone."""
    from vps.smaller import codebook, codes
    folder = Path(folder); f = folder / BOOK; cb_bin = folder / "codebook.bin"
    if f.exists():
        B = load_codebook_file(f)
    elif cb_bin.exists():
        B = load_codebook_file(cb_bin)
    else:
        B = (codebook(32) if book is None else book).astype(np.float16).astype(np.float32)
    np.save(f, B.astype(np.float16)); n = 0
    for c in sorted(folder.glob("*.npz")):
        z = dict(np.load(c))
        if "d" in z: z["p"] = codes(z.pop("d"), B); t = c.with_suffix(".tmp"); np.savez(t.open("wb"), **z); t.replace(c); n += 1
    return n


def fingerprints(z, folder, books={}):
    """(corners, 256) whatever size they were stored at"""
    if z.get("p") is None: return z["d"].astype(np.float32)
    f = Path(folder) / BOOK
    if not f.exists() and (Path(folder) / "codebook.bin").exists():
        f = Path(folder) / "codebook.bin"
    B = books.setdefault((str(f), f.stat().st_mtime), load_codebook_file(f)); return np.concatenate([B[i][z["p"][:, i]] for i in range(len(B))], 1)


def load_privacy_zones(path, rng=None, lock=True):
    """Load privacy exclusion zones JSON (never committed to git).
    Supports two shapes so residential boundaries cannot be inferred from circular edges:
      1. Box cut (recommended — cut cleanly at irregular road junctions):
         {"kind": "box", "min_lat": ..., "max_lat": ..., "min_lon": ..., "max_lon": ...}
      2. Irregular CSPRNG-jittered ellipse:
         {"lat": ..., "lon": ..., "radius_m": 250, "jitter_m": 120}
         Uses OS CSPRNG (secrets.SystemRandom) — NEVER a public fixed seed — and defaults `jitter_m`
         to `max(80, 0.35 * radius_m)` if omitted so a plain centered circle is never emitted.
         When `lock=True` (default CLI), EACH randomized zone is locked individually in
         `<path>.locked.json` keyed by the SHA-256 of its input specification:
           - Unchanged zones reuse their exact locked off-center hole across rebuilds (preventing averaging).
           - Adding a new address or editing an existing address/radius immediately generates a fresh
             lock for that zone so edits are NEVER silently ignored."""
    if not path:
        return []
    src = Path(path)
    raw = json.loads(src.read_text())
    lock_path = src.with_suffix(src.suffix + ".locked.json")
    existing_locks: dict[str, dict] = {}
    if lock and rng is None and lock_path.exists():
        loaded = json.loads(lock_path.read_text())
        if isinstance(loaded, dict):
            existing_locks = loaded
    sys_rng = rng if rng is not None else secrets.SystemRandom()
    zones = []
    updated_locks: dict[str, dict] = {}
    locks_changed = False
    for z in raw:
        if z.get("kind") == "box":
            if not (float(z["min_lat"]) < float(z["max_lat"]) and float(z["min_lon"]) < float(z["max_lon"])):  # also catches NaN
                raise ValueError("a privacy box would hide nothing: min_lat must be below max_lat, and min_lon below max_lon (-1.90 is below -1.89)")
            zones.append({
                "kind": "box",
                "min_lat": float(z["min_lat"]), "max_lat": float(z["max_lat"]),
                "min_lon": float(z["min_lon"]), "max_lon": float(z["max_lon"]),
            })
            continue
        if z.get("kind") == "ellipse" and "rx_m" in z and "ry_m" in z and "angle_deg" in z:
            zones.append({
                "kind": "ellipse", "lat": float(z["lat"]), "lon": float(z["lon"]),
                "rx_m": float(z["rx_m"]), "ry_m": float(z["ry_m"]),
                "angle_rad": math.radians(float(z["angle_deg"])),
            })
            continue

        # Key each zone individually by SHA-256 of its canonical input spec (raw coords are never saved in lock file)
        z_key = hashlib.sha256(json.dumps(z, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        if lock and rng is None and z_key in existing_locks:
            lz = existing_locks[z_key]
            zones.append({
                "kind": "ellipse", "lat": float(lz["lat"]), "lon": float(lz["lon"]),
                "rx_m": float(lz["rx_m"]), "ry_m": float(lz["ry_m"]),
                "angle_rad": math.radians(float(lz["angle_deg"])),
            })
            updated_locks[z_key] = lz
            continue

        lat, lon, rad = float(z["lat"]), float(z["lon"]), float(z["radius_m"])
        kx, ky = scales(lat)
        if "offset_e_m" in z or "offset_n_m" in z:
            oe, on = float(z.get("offset_e_m", 0.0)), float(z.get("offset_n_m", 0.0))
        else:
            # Always default to an off-center jitter even if the contributor omitted `jitter_m`
            jit = float(z["jitter_m"]) if "jitter_m" in z else max(80.0, 0.35 * rad)
            if jit > 0:
                ang = sys_rng.uniform(0.0, 2.0 * math.pi)
                dist = sys_rng.uniform(0.35 * jit, jit)
                oe, on = dist * math.cos(ang), dist * math.sin(ang)
            else:
                oe, on = 0.0, 0.0
        lat += on / ky
        lon += oe / kx
        # Mathematically guarantee the original `rad` disk stays 100% inside the rotated asymmetric ellipse
        shift_r = math.hypot(oe, on)
        jit_pad_x = sys_rng.uniform(25.0, 100.0) if (shift_r > 0 or float(z.get("jitter_m", 1.0)) > 0) else 0.0
        jit_pad_y = sys_rng.uniform(25.0, 100.0) if (shift_r > 0 or float(z.get("jitter_m", 1.0)) > 0) else 0.0
        extra_x = float(z.get("rx_m", rad + shift_r + jit_pad_x))
        extra_y = float(z.get("ry_m", rad + shift_r + jit_pad_y))
        ang_deg = float(z.get("angle_deg", sys_rng.uniform(0.0, 180.0)))
        zones.append({"kind": "ellipse", "lat": lat, "lon": lon, "rx_m": extra_x, "ry_m": extra_y, "angle_rad": math.radians(ang_deg)})
        updated_locks[z_key] = {"kind": "ellipse", "lat": lat, "lon": lon, "rx_m": extra_x, "ry_m": extra_y, "angle_deg": ang_deg}
        locks_changed = True

    if lock and rng is None and (locks_changed or (updated_locks and set(updated_locks.keys()) != set(existing_locks.keys()))):
        lock_path.write_text(json.dumps(updated_locks, indent=2))
    return zones


def mask_privacy_points(lat_arr, lon_arr, zones, margin_m=0.5):
    """Return boolean mask (True = INSIDE a privacy zone -> excluded; +0.5 m absorbs int16 quantization)."""
    inside = np.zeros(len(lat_arr), dtype=bool)
    if not zones or len(lat_arr) == 0:
        return inside
    for z in zones:
        if isinstance(z, tuple):  # backwards compat with (lat, lon, rad) tuples in existing unit tests
            zlat, zlon, zrad = z
            kx, ky = scales(zlat)
            d = np.hypot((lon_arr - zlon) * kx, (lat_arr - zlat) * ky)
            inside |= (d < (zrad + margin_m))
        elif z["kind"] == "box":
            kx, ky = scales(0.5 * (z["min_lat"] + z["max_lat"]))
            m_lat, m_lon = margin_m / ky, margin_m / kx
            inside |= (
                (lat_arr >= z["min_lat"] - m_lat) & (lat_arr <= z["max_lat"] + m_lat) &
                (lon_arr >= z["min_lon"] - m_lon) & (lon_arr <= z["max_lon"] + m_lon)
            )
        else:
            kx, ky = scales(z["lat"])
            dx = (lon_arr - z["lon"]) * kx
            dy = (lat_arr - z["lat"]) * ky
            c, s = math.cos(z["angle_rad"]), math.sin(z["angle_rad"])
            u = dx * c + dy * s
            v = -dx * s + dy * c
            rx, ry = z["rx_m"] + margin_m, z["ry_m"] + margin_m
            inside |= ((u / rx) ** 2 + (v / ry) ** 2) < 1.0
    return inside


def existing_map_views(out_dir, exclude_drive=""):
    """Collect (lat, lon, yaw_deg) of already-packed camera views in `out_dir` for same-direction deduplication."""
    out_dir = Path(out_dir)
    if not out_dir.exists():
        return np.zeros((0, 3), dtype=np.float64)
    rows = []
    for f in sorted(out_dir.glob("*.npz")):
        parts = f.stem.split(".", 1)
        f_drive = parts[1] if len(parts) > 1 else ""
        if exclude_drive and f_drive == exclude_drive:
            continue
        z = np.load(f)
        if "c2w" not in z or "origin" not in z:
            continue
        orig = z["origin"].astype(np.float64)
        kx, ky = scales(orig[0])
        c2w = z["c2w"].astype(np.float64)
        mid = z["mid"].astype(np.float64) if "mid" in z else np.zeros(3)
        pos = c2w[:, :3, 3] + mid
        lat = orig[0] + pos[:, 1] / ky
        lon = orig[1] + pos[:, 0] / kx
        yaw = np.degrees(np.arctan2(c2w[:, 0, 2], c2w[:, 1, 2])) % 360.0
        rows.append(np.c_[lat, lon, yaw])
    return np.concatenate(rows, axis=0) if rows else np.zeros((0, 3), dtype=np.float64)


def filter_views_privacy_and_dedup(C, o, out_dir, drive="", privacy_zones=None, trim_ends_m=0.0, dedup_m=0.0, dedup_deg=45.0):
    """Filter camera views by endpoint trimming, privacy geofences, and same-direction overlap deduplication."""
    N = len(C)
    keep = np.ones(N, dtype=bool)
    stats = {"total": N, "dropped_trim": 0, "dropped_privacy": 0, "dropped_dedup": 0, "kept": N}
    if N == 0:
        return keep, stats

    # 1. Trim start/end route stubs (e.g. driveway entries)
    if trim_ends_m > 0.0 and N > 1:
        arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(C[:, :2, 3], axis=0), axis=1))]
        in_trim = (arc < trim_ends_m) | (arc > max(0.0, arc[-1] - trim_ends_m))
        stats["dropped_trim"] = int(in_trim.sum())
        keep &= ~in_trim

    lat = o["lat0"] + C[:, 1, 3] / o["ky"]
    lon = o["lon0"] + C[:, 0, 3] / o["kx"]
    yaw = np.degrees(np.arctan2(C[:, 0, 2], C[:, 1, 2])) % 360.0

    # 2. Hard privacy-zone geofence exclusion
    if privacy_zones:
        in_priv = mask_privacy_points(lat, lon, privacy_zones)
        stats["dropped_privacy"] = int((keep & in_priv).sum())
        if not in_priv.any():
            print("WARNING: your privacy zones hide none of this recording. Check their coordinates if it passes a place you want hidden.", flush=True)
        keep &= ~in_priv

    # 3. Same-direction overlap deduplication against already-packed cells (never drops opposite directions!)
    if dedup_m > 0.0:
        ex = existing_map_views(out_dir, exclude_drive=drive)
        if len(ex) > 0:
            from scipy.spatial import cKDTree
            ex_xy = np.c_[(ex[:, 1] - o["lon0"]) * o["kx"], (ex[:, 0] - o["lat0"]) * o["ky"]]
            cur_xy = C[:, :2, 3]
            tree = cKDTree(ex_xy)
            cand_lists = tree.query_ball_point(cur_xy, r=dedup_m)
            dup = np.zeros(N, dtype=bool)
            for i, cands in enumerate(cand_lists):
                if not keep[i] or not cands:
                    continue
                dyaw = np.abs(((ex[cands, 2] - yaw[i] + 180.0) % 360.0) - 180.0)
                if np.any(dyaw < dedup_deg):
                    dup[i] = True
            stats["dropped_dedup"] = int(dup.sum())
            keep &= ~dup

    stats["kept"] = int(keep.sum())
    return keep, stats


def forget(out, drive=""):
    """Remove the cells an earlier run of the same drive left here. Without this, cells wholly inside a privacy zone added since would stay."""
    old = [f for f in out.glob("*.npz") if f.stem.partition(".")[2] == drive]
    for f in old: f.unlink()
    return len(old)


def pack(scene, whole, out, level=16, drive="", small=True, extractor="superpoint", aspect_look=True, keep=None, privacy_zones=None, trim_ends_m=0.0, dedup_m=0.0, dedup_deg=45.0):
    from vps.build_map import load_scene_frames
    from vps.nearby import Eyes
    from vps.corner_map import KEEP
    keep = (500 if extractor == "aliked" else KEEP) if keep is None else int(keep)
    fr, o = load_scene_frames(scene); by = {f["frame"]: f for f in fr}; z = schemas.Whole.load(whole).model_dump(); K, C, S = z["K"], z["c2w"], z["stretch"]; F = [by[int(n)] for n in z["frame"]]; out.mkdir(parents=True, exist_ok=True)
    view_keep, fstats = filter_views_privacy_and_dedup(C, o, out, drive=drive, privacy_zones=privacy_zones, trim_ends_m=trim_ends_m, dedup_m=dedup_m, dedup_deg=dedup_deg)
    if fstats["dropped_trim"] or fstats["dropped_privacy"] or fstats["dropped_dedup"]:
        print(f"filter [{drive or 'main'}]: kept {fstats['kept']}/{fstats['total']} views (trim={fstats['dropped_trim']}, privacy={fstats['dropped_privacy']}, dedup={fstats['dropped_dedup']})", flush=True)
    eyes = kept(f"eyes {extractor} {aspect_look}", lambda: Eyes(preserve_aspect=aspect_look, extractor=extractor)); det = kept("detector", Detector); cells, s = {}, time.time()
    for i, T in enumerate(C):
        if view_keep[i]:
            cells.setdefault(s2.cell(o["lat0"] + T[1, 3] / o["ky"], o["lon0"] + T[0, 3] / o["kx"], level), []).append(i)
    forget(out, drive)
    for c, I in cells.items():
        q = np.mean(s2.corners(c), 0); at = np.array([(q[1] - o["lon0"]) * o["kx"], (q[0] - o["lat0"]) * o["ky"], round(C[I, 2, 3].mean())]); P = C[I].copy(); P[:, :3, 3] -= at; H, W = cv2.imread(str(F[0]["path"])).shape[:2]

        def points(n, p):
            d = F[I[n]]["depth"]; h, w = d.shape; v = d[(p[:, 1] * h / H).astype(int).clip(0, h - 1), (p[:, 0] * w / W).astype(int).clip(0, w - 1)] * S[I[n]]; x = (np.c_[p, np.ones(len(p))] @ np.linalg.inv(K).T * v[:, None]) @ P[n][:3, :3].T + P[n][:3, 3]; x[~((v > 1) & (v < 60))] = np.nan
            if privacy_zones:
                ok_p = np.isfinite(x[:, 0])
                if ok_p.any():
                    p_lat = q[0] + x[ok_p, 1] / o["ky"]
                    p_lon = q[1] + x[ok_p, 0] / o["kx"]
                    in_p = mask_privacy_points(p_lat, p_lon, privacy_zones)
                    if in_p.any():
                        idx_p = np.flatnonzero(ok_p)[in_p]
                        x[idx_p] = np.nan
            return x
        f = out / f"{s2.token(c)}{'.' + drive if drive else ''}.npz"; n = build(eyes, det, [F[i]["path"] for i in I], P, K, points, f, keep=keep); extra = dict(extractor=extractor) if extractor != "superpoint" else {}; np.savez(f, **np.load(f), origin=[q[0], q[1], o["alt0"] + at[2]], **extra); print(f"cell {f.stem}: {len(I)} photos, {len(n)} kept, {f.stat().st_size/1e6:.2f} MB", flush=True)
    old = json.loads((out / "index.json").read_text()) if drive and (out / "index.json").exists() else dict(level=level, cells=[]); assert old["level"] == level
    (out / "index.json").write_text(json.dumps(dict(kind="corners in S2 cells", level=level, extractor=extractor, aspect_look=bool(aspect_look), cells=sorted({f.stem.partition(".")[0] for f in out.glob("*.npz")}))))
    if small:
        book = None
        if extractor == "aliked":
            al_book = ROOT / "experiments/selfteach/commercial/aliked_pq32.npy"
            if al_book.exists():
                book = np.load(al_book).astype(np.float32)
        shrink(out, book=book)
    print(len(cells), "cells,", round(sum(f.stat().st_size for f in out.iterdir()) / 1e6, 1), f"MB, {time.time()-s:.0f} s [{extractor}, aspect_look={aspect_look}]")


class Area(CornerMap):
    """Several cells as one map, in metres around the first cell's centre. Preserves per-view K and wh across mixed devices."""
    def __init__(self, files, eyes):
        Z = [schemas.MapCell.load(f).model_dump() for f in files]; Z = [dict(z, d=fingerprints(z, Path(f).parent)) for z, f in zip(Z, files)]; self.eyes, self.origin = eyes, Z[0]["origin"]; self.kx, self.ky = scales(self.origin[0]); self.K, self.wh = Z[0]["K"], tuple(int(v) for v in Z[0]["wh"]); self.mid = np.zeros(3); C, X, Ks, whs = [], [], [], []
        for z in Z: d = z["origin"] - self.origin; move = z["mid"] + [d[1] * self.kx, d[0] * self.ky, d[2]]; c = z["c2w"].astype(float); c[:, :3, 3] += move; C.append(c); X.append(z["x"].astype(float) * STEP + move); Ks.append(np.repeat(z["K"][None].astype(float), len(c), axis=0)); whs.append(np.repeat(np.asarray(z["wh"], int)[None], len(c), axis=0))
        cat = lambda k: np.concatenate([z[k] for z in Z]); self.C, self.X, self.r = np.concatenate(C), np.concatenate(X), cat("r").astype(float); self.Ks, self.whs = np.concatenate(Ks), np.concatenate(whs); d = torch.tensor(cat("d"), device="cuda").float(); self.D = d / d.norm(dim=1, keepdim=True).clamp(min=1); n = cat("n"); self.at = np.r_[0, np.cumsum(n)]; self.L = torch.tensor(cat("look"), device="cuda").float(); self.W = np.linalg.inv(self.C); self.photo = np.repeat(np.arange(len(self.C)), n); self.size = torch.tensor([self.wh], device="cuda").float()

    def place(self, T): return self.origin[0] + T[1, 3] / self.ky, self.origin[1] + T[0, 3] / self.kx, self.origin[2] + T[2, 3]


class Tiles:
    def __init__(self, folder, sturdy=False, max_areas=None):
        from vps.nearby import Eyes
        from vps.robust import Sturdy
        self.dir = Path(folder); self.I = schemas.MapIndex.model_validate_json((self.dir / "index.json").read_text()).model_dump(); self.have = set(self.I["cells"]); self.extractor = self.I.get("extractor", "superpoint"); self.aspect_look = bool(self.I.get("aspect_look", False)); self.eyes = Eyes(preserve_aspect=self.aspect_look, extractor=self.extractor); self.kept = collections.OrderedDict(); self.max_areas = int(os.environ.get("CORNERSTONE_MAX_AREAS", "16")) if max_areas is None else max_areas; self.sturdy = Sturdy(self.eyes) if sturdy else None

    def area(self, lat, lon, error):
        k = tuple(t for t in map(s2.token, s2.around(lat, lon, error, self.I["level"])) if t in self.have)
        if not k: return None
        if k in self.kept:
            self.kept.move_to_end(k); return self.kept[k]
        while len(self.kept) >= self.max_areas:
            self.kept.popitem(last=False)
            if torch.cuda.is_available(): torch.cuda.empty_cache()
        self.kept[k] = Area([f for t in k for f in sorted(self.dir.glob(f"{t}*.npz"))], self.eyes)
        return self.kept[k]

    def locate(self, im, lat, lon, fov, error=40.0, allowed=None, g_cam=None):
        """(lat, lon, height) or None, camera-to-world, corners that agree, passes"""
        m = self.area(lat, lon, error); h, w = im.shape[:2]; f = w / 2 / np.tan(np.radians(fov / 2))
        if m is None: return None, None, 0, 0
        q_xy = np.array([(lon - m.origin[1]) * m.kx, (lat - m.origin[0]) * m.ky], float)
        K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]]); T, n, k = self.sturdy.locate(m, im, K, "lit+more", {}, g_cam=g_cam) if self.sturdy else m.locate(im, K, None if allowed is None else allowed(m), g_cam=g_cam, q_xy=q_xy, sure_min=SURE); return (None, None, 0, k) if T is None else (m.place(T), T, n, k)


if __name__ == "__main__":
    torch.set_grad_enabled(False); a = sys.argv[1:]
    if a[0] == "pack":
        p = argparse.ArgumentParser()
        p.add_argument("scene", type=Path); p.add_argument("whole", type=Path); p.add_argument("out", type=Path)
        p.add_argument("level", nargs="?", type=int, default=16); p.add_argument("drive", nargs="?", default="")
        p.add_argument("--stack", choices=["research", "commercial"], default="research")
        p.add_argument("--features", choices=["superpoint", "aliked"], default=None)
        p.add_argument("--aspect-look", action="store_true", default=True, help="Use aspect-preserving DINOv2 retrieval (now default on both stacks)")
        p.add_argument("--legacy-look", action="store_true", help="Use legacy (560, 168) DINOv2 resize instead of aspect-preserving")
        p.add_argument("--keep", type=int, default=None)
        p.add_argument("--full", action="store_true", help="Keep uncompressed descriptors instead of 32-byte PQ")
        p.add_argument("--privacy-zones", type=Path, default=None, help="JSON list of {lat, lon, radius_m, jitter_m?} exclusion zones")
        p.add_argument("--trim-ends-m", type=float, default=0.0, help="Trim start and end metres of each route (e.g. driveway stubs)")
        p.add_argument("--dedup-m", type=float, default=0.0, help="Skip views within this radius (m) of already-packed same-direction views")
        p.add_argument("--dedup-deg", type=float, default=45.0, help="Heading window (deg) for same-direction deduplication")
        q = p.parse_args(a[1:])
        ext = q.features or ("aliked" if q.stack == "commercial" else "superpoint")
        asp = not q.legacy_look
        pzones = load_privacy_zones(q.privacy_zones) if q.privacy_zones else None
        pack(q.scene, q.whole, q.out, q.level, q.drive, small=not (q.full or os.environ.get("FULL")), extractor=ext, aspect_look=asp, keep=q.keep, privacy_zones=pzones, trim_ends_m=q.trim_ends_m, dedup_m=q.dedup_m, dedup_deg=q.dedup_deg)
    if a[0] == "shrink": print(shrink(a[1]), "cells now have 32-byte fingerprints")
    if a[0] == "locate":
        p = argparse.ArgumentParser(); p.add_argument("map"); p.add_argument("photos", nargs="+"); p.add_argument("--lat", type=float, required=True); p.add_argument("--lon", type=float, required=True); p.add_argument("--error", type=float, default=40.0); p.add_argument("--fov", type=float, default=63.0); p.add_argument("--sturdy", action="store_true"); q = p.parse_args(a[1:]); S = Tiles(q.map, q.sturdy)
        for f in q.photos:
            t = time.time(); g, T, n, k = S.locate(cv2.imread(f), q.lat, q.lon, q.fov, q.error); ms = 1000 * (time.time() - t)
            print(f"{Path(f).name}: " + ("not found" if g is None else f"{g[0]:.7f}, {g[1]:.7f}, {g[2]:.1f} m, facing {np.degrees(np.arctan2(T[0,2], T[1,2])) % 360:.0f} deg | {n} corners agree{'' if n >= SURE else ', UNSURE'}") + f", {ms:.0f} ms", flush=True)

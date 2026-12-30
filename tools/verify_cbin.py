"""Strict deterministic validator for community-submitted Cornerstone mobile `.cbin` tiles.
Runs in CI (GitHub Actions, always checked out from trusted `main`) before any PR is merged.

Checks every `.cbin` file for:
  1. Hard file-size cap (<= 5 MB) and per-submission total cap (<= 100 MB).
  2. Exact `CS2B` v1 binary header, all-zero padding bytes [80:96], and exact byte-length match.
  3. Strict dimensions: M=32, desc_dim=128, look_dim=384 (matching Swift engine & shared PQ-32 codebook).
  4. Finite values, valid SO(3) camera rotations (R^T R ~= I, det ~= +1, bottom row [0,0,0,1]),
     and near-unit L2-norm DINOv2 global descriptors.
  5. Valid WGS-84 coordinates AND filename S2 level-16 cell token matching the tile's actual location
     (prevents e.g. Tokyo coordinates inside a Birmingham-named tile).
  6. Disallows extra/unexpected file types, filename collisions against existing live tiles,
     and optionally enforces contributor subfolder naming (`<contributor>/<cell>.<tag>.cbin`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from vps import s2

MAGIC = b"CS2B"
HEADER_FMT = "<4s5I6dfI"
HEADER_SIZE = 96
MAX_TILE_BYTES = 5 * 1024 * 1024
MAX_TOTAL_BYTES = 100 * 1024 * 1024
MAX_VIEWS_PER_FILE = 250
MAX_CORNERS_PER_VIEW = 550
TOKEN_RE = re.compile(r"^[0-9a-f]{4,16}\.[a-z0-9][a-z0-9_-]{0,47}\.cbin$")
HANDLE_RE = re.compile(r"[A-Za-z0-9](-?[A-Za-z0-9]){0,38}\Z")  # as GitHub allows; it is shown on the website and in the app


def verify_codebook(path: Path) -> tuple[int, int, int]:
    raw = path.read_bytes()
    if len(raw) < 12 or len(raw) > MAX_TILE_BYTES:
        raise ValueError(f"{path.name}: invalid codebook size {len(raw)} bytes")
    M, K, sub = struct.unpack_from("<3I", raw, 0)
    if (M, K, sub) != (32, 256, 4):
        raise ValueError(f"{path.name}: unexpected codebook dims ({M}, {K}, {sub}), expected (32, 256, 4)")
    expected = 12 + M * K * sub * 4
    if len(raw) != expected:
        raise ValueError(f"{path.name}: size {len(raw)} != expected {expected}")
    arr = np.frombuffer(raw, dtype="<f4", offset=12)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{path.name}: contains NaN/Inf")
    return M, K, sub


def verify_cbin(path: Path) -> dict:
    raw = path.read_bytes()
    if len(raw) < HEADER_SIZE:
        raise ValueError(f"{path.name}: truncated ({len(raw)} < {HEADER_SIZE} bytes)")
    if len(raw) > MAX_TILE_BYTES:
        raise ValueError(f"{path.name}: exceeds {MAX_TILE_BYTES} byte cap ({len(raw)} bytes)")
    if raw[80:96] != b"\x00" * 16:
        raise ValueError(f"{path.name}: non-zero header padding bytes")

    magic, ver, n_views, n_pts, desc_dim, M, lat, lon, alt, mx, my, mz, step, look_dim = struct.unpack_from(
        HEADER_FMT, raw, 0
    )
    if magic != MAGIC or ver != 1:
        raise ValueError(f"{path.name}: bad magic/version ({magic!r}, v{ver})")
    if (M, desc_dim, look_dim) != (32, 128, 384):
        raise ValueError(f"{path.name}: unsupported dims (M={M}, desc_dim={desc_dim}, look_dim={look_dim}); must be (32, 128, 384)")
    if n_views == 0 or n_views > MAX_VIEWS_PER_FILE:
        raise ValueError(f"{path.name}: n_views={n_views} out of [1, {MAX_VIEWS_PER_FILE}]")
    if n_pts == 0 or n_pts > n_views * MAX_CORNERS_PER_VIEW:
        raise ValueError(f"{path.name}: n_pts={n_pts} out of range for {n_views} views")
    if not all(math.isfinite(v) for v in (lat, lon, alt, mx, my, mz, step)):
        raise ValueError(f"{path.name}: non-finite header values")
    if not (-85.0 <= lat <= 85.0 and -180.0 <= lon <= 180.0 and -500.0 <= alt <= 9000.0):
        raise ValueError(f"{path.name}: invalid origin ({lat}, {lon}, {alt})")
    if not (0.0 < step <= 1.0):
        raise ValueError(f"{path.name}: invalid quantization step {step}")

    # Verify filename S2 token matches the tile's actual geographic location
    file_tok = path.stem.split(".", 1)[0].lower()
    kx = 111320.0 * math.cos(math.radians(lat))
    ky = 110574.0
    lat_mid = lat + my / ky
    lon_mid = lon + mx / max(kx, 1e-6)
    if not (-85.0 <= lat_mid <= 85.0 and -180.0 <= lon_mid <= 180.0):
        raise ValueError(f"{path.name}: shifted mid coordinates out of bounds ({lat_mid}, {lon_mid})")
    valid_tokens = {s2.token(c) for c in s2.around(lat_mid, lon_mid, 180.0, 16)}
    if file_tok not in valid_tokens:
        actual_tok = s2.token(s2.cell(lat_mid, lon_mid, 16))
        raise ValueError(
            f"{path.name}: filename S2 cell '{file_tok}' does not match coordinates ({lat_mid:.4f}, {lon_mid:.4f} -> '{actual_tok}')"
        )

    c2w_b = n_views * 16 * 4
    look_b = n_views * look_dim * 4
    cnt_b = n_views * 4
    xyz_b = n_pts * 3 * 2
    pq_b = n_pts * M
    expected = HEADER_SIZE + c2w_b + look_b + cnt_b + xyz_b + pq_b
    if len(raw) != expected:
        raise ValueError(f"{path.name}: exact size mismatch ({len(raw)} != {expected} — trailing/missing bytes)")

    off = HEADER_SIZE
    c2w = np.frombuffer(raw, dtype="<f4", count=n_views * 16, offset=off).reshape(n_views, 4, 4)
    off += c2w_b
    look = np.frombuffer(raw, dtype="<f4", count=n_views * look_dim, offset=off).reshape(n_views, look_dim)
    off += look_b
    counts = np.frombuffer(raw, dtype="<u4", count=n_views, offset=off)
    off += cnt_b
    xyz_q = np.frombuffer(raw, dtype="<i2", count=n_pts * 3, offset=off).reshape(n_pts, 3)

    if not np.all(np.isfinite(c2w)) or not np.all(np.isfinite(look)):
        raise ValueError(f"{path.name}: NaN/Inf in poses or DINOv2 descriptors")

    # Verify valid SO(3) camera rotations & homogeneous bottom row
    R = c2w[:, :3, :3].astype(np.float64)
    I3 = np.eye(3, dtype=np.float64)[None, :, :]
    ortho_err = float(np.max(np.abs(np.matmul(np.transpose(R, (0, 2, 1)), R) - I3)))
    dets = np.linalg.det(R)
    det_err = float(np.max(np.abs(dets - 1.0)))
    bot_err = float(np.max(np.abs(c2w[:, 3, :] - np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32))))
    if ortho_err > 1e-2 or det_err > 1e-2 or bot_err > 1e-3:
        raise ValueError(f"{path.name}: invalid SE(3) pose matrix (ortho_err={ortho_err:.4f}, det_err={det_err:.4f}, bot_err={bot_err:.4f})")

    # Verify every camera pose lies within 500 m of the tile's geographic origin+mid
    cam_t = c2w[:, :3, 3].astype(np.float64)
    cam_dist_m = np.linalg.norm(cam_t, axis=1)
    if float(cam_dist_m.max()) > 500.0:
        raise ValueError(f"{path.name}: camera pose {cam_dist_m.max():.1f} m from tile center (> 500 m cap)")

    # Verify every 3D corner lies within 250 m of the tile's camera bounding box (blocks e.g. 32 km fake corners!)
    xyz_m = xyz_q.astype(np.float64) * float(step)
    cam_lo = cam_t.min(axis=0)
    cam_hi = cam_t.max(axis=0)
    excess = np.maximum(0.0, np.maximum(cam_lo - xyz_m, xyz_m - cam_hi))
    corner_box_dist = np.linalg.norm(excess, axis=1)
    if float(corner_box_dist.max()) > 250.0:
        raise ValueError(f"{path.name}: 3D corner {corner_box_dist.max():.1f} m outside camera bounds (> 250 m cap)")

    # Verify near-unit L2-norm DINOv2 vectors
    look_norms = np.linalg.norm(look.astype(np.float64), axis=1)
    if float(look_norms.min()) < 0.90 or float(look_norms.max()) > 1.10:
        raise ValueError(f"{path.name}: DINOv2 look norms out of [0.90, 1.10] (range [{look_norms.min():.3f}, {look_norms.max():.3f}])")

    if int(counts.sum()) != n_pts:
        raise ValueError(f"{path.name}: sum(counts)={int(counts.sum())} != n_pts={n_pts}")
    if int(counts.max()) > 1000:
        raise ValueError(f"{path.name}: single view has {int(counts.max())} corners (> 1000 cap)")

    return {
        "file": path.name,
        "cell": file_tok,
        "bytes": len(raw),
        "views": n_views,
        "points": n_pts,
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def verify_directory(
    tile_dir: Path,
    max_total_bytes: int = MAX_TOTAL_BYTES,
    only_files: list[Path] | None = None,
    existing_index: Path | None = None,
    require_prefix: bool = False,
    existing_dir: Path | None = None,
) -> int:
    if not tile_dir.is_dir():
        raise SystemExit(f"Not a directory: {tile_dir}")

    allowed_special = {"README.md"}
    allowed_suffixes = {".cbin", ".bin", ".json"}

    scan_paths = [Path(p) for p in only_files] if only_files is not None else sorted(tile_dir.rglob("*"))
    for p in scan_paths:
        if p.is_symlink():
            raise ValueError(f"{p.name}: links are not allowed")
        if not p.is_file():
            continue
        if p.name == "takedowns.txt":
            raise ValueError("takedowns.txt is maintainer-only (.github/takedowns.txt) and forbidden inside community_tiles/")
        if p.name in allowed_special:
            continue
        if p.suffix not in allowed_suffixes:
            raise ValueError(f"Disallowed file type in tile bundle: {p.relative_to(tile_dir) if p.is_relative_to(tile_dir) else p.name}")
        if require_prefix and p.suffix != ".cbin":
            raise ValueError(f"Contributor PRs may only add .cbin files (got {p.name})")

    existing_names: set[str] = set()
    if existing_index is not None and existing_index.exists():
        ex_idx = json.loads(existing_index.read_text())
        for flist in ex_idx.get("files", {}).values():
            existing_names.update(flist)

    if existing_dir is not None:  # merged, but perhaps not live yet
        existing_names.update(p.name for p in existing_dir.rglob("*.cbin"))

    cb = tile_dir / "codebook.bin"
    if only_files is None and cb.exists():
        verify_codebook(cb)

    cbin_files = [p for p in scan_paths if p.is_file() and p.suffix == ".cbin"]
    if not cbin_files:
        if only_files is not None or (tile_dir / "README.md").exists():
            print(f"PASS: no new .cbin submissions to validate (0 errors).")
            return 0
        raise ValueError(f"No .cbin files found in {tile_dir}")

    total_bytes = cb.stat().st_size if (only_files is None and cb.exists()) else 0
    total_views = 0
    total_pts = 0
    digests: dict[str, str] = {}
    if only_files is None and cb.exists():
        digests["codebook.bin"] = hashlib.sha256(cb.read_bytes()).hexdigest()

    seen_names: set[str] = set()
    for p in cbin_files:
        if require_prefix:
            rel = p.relative_to(tile_dir)
            if len(rel.parts) < 2:
                raise ValueError(f"{rel}: contributor tiles must live in community_tiles/<contributor>/<cell>.<tag>.cbin")
            if not HANDLE_RE.match(rel.parts[0]):
                raise ValueError(f"{rel.parts[0]!r}: the folder must be a GitHub username (letters, digits and single hyphens)")
            if not TOKEN_RE.match(p.name):
                raise ValueError(f"{p.name}: invalid contributor filename (expected <s2token>.<tag>.cbin)")
            if p.name in existing_names:
                raise ValueError(f"{p.name}: filename already exists on the map (use a new TAG for every recording)")
        if p.name in seen_names:
            raise ValueError(f"{p.name}: duplicate tile filename in submission")
        seen_names.add(p.name)

        info = verify_cbin(p)
        total_bytes += info["bytes"]
        total_views += info["views"]
        total_pts += info["points"]
        digests[p.name] = info["sha256"]

    if total_bytes > max_total_bytes:
        raise ValueError(f"Total bundle size {total_bytes / 1e6:.2f} MB exceeds {max_total_bytes / 1e6:.0f} MB cap")

    idx_p = tile_dir / "index.json"
    if only_files is None and idx_p.exists():
        idx = json.loads(idx_p.read_text())
        if "sha256" in idx:
            for fname, expected_hex in idx["sha256"].items():
                if fname not in digests:
                    raise ValueError(f"index.json references missing file {fname}")
                if digests[fname] != expected_hex:
                    raise ValueError(f"SHA-256 mismatch for {fname}")

    print(
        f"PASS: {len(cbin_files)} .cbin files verified in {tile_dir} "
        f"({total_views} views, {total_pts:,} 3D corners, {total_bytes / 1e6:.2f} MB, 0 errors)."
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify Cornerstone mobile .cbin tiles for community PRs.")
    ap.add_argument("tile_dir", type=Path, help="Directory containing .cbin tiles")
    ap.add_argument("--max-mb", type=float, default=100.0, help="Max total submission size in MB")
    ap.add_argument("--existing-index", type=Path, default=None, help="Live R2 index.json to prevent filename overwrites")
    ap.add_argument("--existing-dir", type=Path, default=None, help="Tiles already merged, whose names cannot be used again")
    ap.add_argument("--require-prefix", action="store_true", help="Enforce contributor subfolder & strict filename rules")
    ap.add_argument("--files", nargs="*", type=Path, default=None, help="Validate only these changed files (per-PR cap)")
    ap.add_argument("--files-from-stdin-nul", action="store_true", help="Read NUL-delimited changed file paths from stdin (immune to spaces, accents, and flag injection)")
    args = ap.parse_args()
    files = args.files
    if args.files_from_stdin_nul:
        raw_in = sys.stdin.buffer.read()
        files = [Path(chunk.decode("utf-8")) for chunk in raw_in.split(b"\x00") if chunk]
    try:
        return verify_directory(
            args.tile_dir,
            max_total_bytes=int(args.max_mb * 1024 * 1024),
            only_files=files,
            existing_index=args.existing_index,
            require_prefix=args.require_prefix,
            existing_dir=args.existing_dir,
        )
    except Exception as e:
        print(f"FAIL: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

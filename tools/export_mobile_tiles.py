"""Export packed S2 corner map (vps_s2_comm/*.npz) to zero-dependency flat binary .cbin tiles
for on-device iOS localization from a free static host (Cloudflare R2 / HuggingFace Datasets / S3).

Usage:
  python tools/export_mobile_tiles.py out/birmingham_all_comm/vps_s2_comm_public out/mobile_cdn
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
from vps.corner_map import STEP
from vps.tiles import BOOK

MAGIC = b"CS2B"
HEADER_FMT = "<4s5I6dfI"  # 4 + 20 + 48 + 4 + 4 = 80 bytes -> pad to 96 bytes
HEADER_SIZE = 96


def export_dir(src_dir: Path, dst_dir: Path) -> dict:
    dst_dir.mkdir(parents=True, exist_ok=True)
    idx = json.loads((src_dir / "index.json").read_text())
    book_p = src_dir / BOOK
    if not book_p.exists():
        raise FileNotFoundError(f"Missing PQ codebook {book_p} — run tiles.py shrink first")
    book = np.load(book_p).astype(np.float32)  # (M=32, K=256, sub=4)
    M, K, sub = book.shape
    desc_dim = M * sub
    # Write codebook.bin: <3I header (M, K, sub) + raw float32 array
    cb_bytes = struct.pack("<3I", M, K, sub) + np.ascontiguousarray(book, dtype="<f4").tobytes()
    (dst_dir / "codebook.bin").write_bytes(cb_bytes)

    # Tiles an earlier export of the same drives left here, which may lie inside a privacy zone added since
    drives = {p.stem.partition(".")[2] for p in src_dir.glob("*.npz")}
    for old in dst_dir.glob("*.cbin"):
        if old.stem.partition(".")[2] in drives:
            old.unlink()

    files_by_cell: dict[str, list[str]] = {}
    sha256_map: dict[str, str] = {"codebook.bin": hashlib.sha256(cb_bytes).hexdigest()}
    total_views = 0
    total_pts = 0
    total_bytes = len(cb_bytes)

    for npz_p in sorted(src_dir.glob("*.npz")):
        z = np.load(npz_p)
        if "p" not in z or "c2w" not in z:
            continue
        c2w = np.ascontiguousarray(z["c2w"], dtype="<f4")        # (V, 4, 4)
        look = np.ascontiguousarray(z["look"], dtype="<f4")      # (V, L)
        norms = np.linalg.norm(look, axis=1, keepdims=True)
        look = look / np.maximum(norms, 1e-6)
        counts = np.ascontiguousarray(z["n"], dtype="<u4")       # (V,)
        xyz_q = np.ascontiguousarray(z["x"], dtype="<i2")        # (N, 3)
        pq = np.ascontiguousarray(z["p"], dtype=np.uint8)        # (N, M)
        origin = np.asarray(z["origin"], dtype=np.float64)       # (3,)
        mid = np.asarray(z["mid"], dtype=np.float64)             # (3,)

        n_views = int(c2w.shape[0])
        n_pts = int(xyz_q.shape[0])
        look_dim = int(look.shape[1])
        if n_views == 0 or n_pts == 0:
            continue

        hdr = struct.pack(
            HEADER_FMT,
            MAGIC, 1, n_views, n_pts, desc_dim, M,
            float(origin[0]), float(origin[1]), float(origin[2]),
            float(mid[0]), float(mid[1]), float(mid[2]),
            float(STEP), look_dim,
        )
        hdr = hdr.ljust(HEADER_SIZE, b"\x00")
        blob = hdr + c2w.tobytes() + look.tobytes() + counts.tobytes() + xyz_q.tobytes() + pq.tobytes()
        out_name = npz_p.stem + ".cbin"
        (dst_dir / out_name).write_bytes(blob)
        sha256_map[out_name] = hashlib.sha256(blob).hexdigest()

        cell_tok = npz_p.stem.split(".", 1)[0]
        files_by_cell.setdefault(cell_tok, []).append(out_name)
        total_views += n_views
        total_pts += n_pts
        total_bytes += len(blob)

    manifest = {
        "kind": "cornerstone-mobile-s2-v1",
        "level": int(idx.get("level", 16)),
        "extractor": idx.get("extractor", "aliked"),
        "aspect_look": bool(idx.get("aspect_look", True)),
        "codebook": "codebook.bin",
        "cells": sorted(files_by_cell.keys()),
        "files": {k: sorted(v) for k, v in sorted(files_by_cell.items())},
        "sha256": sha256_map,
        "total_views": total_views,
        "total_points": total_pts,
        "total_mb": round(total_bytes / 1e6, 2),
    }
    (dst_dir / "index.json").write_text(json.dumps(manifest, indent=2))
    print(
        f"Exported mobile CDN pack to {dst_dir}: {len(manifest['cells'])} S2 cells, "
        f"{sum(len(v) for v in files_by_cell.values())} .cbin files, {total_views} views, "
        f"{total_pts:,} 3D corners, {manifest['total_mb']} MB total.",
        flush=True,
    )
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path, help="Input vps_s2_comm directory")
    ap.add_argument("dst", type=Path, help="Output static CDN directory (upload to R2 / HF)")
    args = ap.parse_args()
    export_dir(args.src, args.dst)

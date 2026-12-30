"""Build `contributors.json` (Map Pioneers leaderboard) strictly from merged `.cbin` tiles.

Counts ONLY verified S2 level-16 cells present in the live `index.json` / CDN directory
(never unmapped raw recordings). Views and points come from `tile_stats` in `index.json`, or from the tiles in the CDN directory.
A contributor with a tile that has neither gets no `views` and `points`, rather than a total that is too low.

Usage:
  python tools/build_contributors.py out/mobile_cdn_public --out out/mobile_cdn_public/contributors.json
  python tools/build_contributors.py --index /tmp/r2_stage/index.json --community community_tiles --out /tmp/r2_stage/contributors.json
"""
from __future__ import annotations

import argparse
import json
import struct
from datetime import datetime, timezone
from pathlib import Path

HEADER_FMT = "<4s5I6dfI"
HEADER_SIZE = 96
# Approximate street coverage per unique S2 level-16 cell (~150 m across).
KM_PER_CELL = 0.16


def _tag_to_handle(filename: str, community_owners: dict[str, str]) -> str:
    """Resolve a tile filename (`<cell>.<tag>.cbin`) to the GitHub Pioneer who processed & submitted the PR."""
    if filename in community_owners:
        owner = community_owners[filename]
        return owner if owner.startswith("@") else f"@{owner}"

    parts = filename.split(".")
    tag = parts[1] if len(parts) >= 3 else "core"
    if tag.startswith("walk") or tag.startswith("d") or tag.startswith("mly") or tag in ("core", "comm"):
        return "@kieran514"
    prefix = tag.split("_", 1)[0]
    return f"@{prefix}" if prefix else "@community"


def owners_by_folder(community_dir: Path | None) -> dict[str, str]:
    """Tile name -> GitHub handle, from `community_tiles/<handle>/*.cbin`."""
    rels = [p.relative_to(community_dir) for p in sorted(community_dir.rglob("*.cbin"))] if community_dir and community_dir.is_dir() else []
    return {r.name: r.parts[0] for r in rels if len(r.parts) >= 2}


def _peek_cbin_counts(path: Path) -> tuple[int, int, int]:
    """Read (n_views, n_pts, file size) from a `.cbin` header without parsing full descriptors. Zeros if it is not a tile."""
    if not path.exists() or path.stat().st_size < HEADER_SIZE:
        return 0, 0, 0
    raw = path.read_bytes()
    magic, ver, n_views, n_pts = struct.unpack_from("<4s3I", raw, 0)
    if magic != b"CS2B" or ver != 1:
        return 0, 0, 0
    return int(n_views), int(n_pts), len(raw)


def build_contributors(
    index_path: Path,
    tiles_dir: Path | None = None,
    community_dir: Path | None = None,
) -> dict:
    manifest = json.loads(index_path.read_text())
    files_by_cell: dict[str, list[str]] = manifest.get("files", {})

    stats: dict[str, dict] = manifest.get("tile_stats", {})
    community_owners = owners_by_folder(community_dir)

    by_handle: dict[str, dict] = {}
    for cell, names in files_by_cell.items():
        for name in names:
            s = stats.get(name, {})
            handle = s.get("by") or _tag_to_handle(name, community_owners)
            rec = by_handle.setdefault(
                handle,
                {"handle": handle, "cells_set": set(), "tiles": 0, "views": 0, "points": 0, "uncounted": 0},
            )
            rec["cells_set"].add(cell)
            rec["tiles"] += 1
            v, pts = s.get("views", 0), s.get("points", 0)
            if not v and tiles_dir:
                v, pts, _ = _peek_cbin_counts(tiles_dir / name)
            rec["views"] += v
            rec["points"] += pts
            rec["uncounted"] += not v

    pioneers = []
    for rec in by_handle.values():
        n_cells = len(rec["cells_set"])
        if rec["uncounted"]:
            print(f"::warning::{rec['handle']}: no counts for {rec['uncounted']} tiles, so their views and points are left out")
        pioneers.append(
            {
                "handle": rec["handle"],
                "cells": n_cells,
                "km": round(n_cells * KM_PER_CELL, 2),
                "tiles": rec["tiles"],
                **({} if rec["uncounted"] else {"views": rec["views"], "points": rec["points"]}),
            }
        )

    pioneers.sort(key=lambda r: (-r["cells"], -r.get("views", 0), r["handle"]))
    return {
        "kind": "cornerstone-pioneers-v1",
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_cells": len(manifest.get("cells", list(files_by_cell.keys()))),
        "total_pioneers": len(pioneers),
        "pioneers": pioneers,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build verified Map Pioneers contributors.json from live CDN index")
    ap.add_argument("cdn_dir", nargs="?", type=Path, help="CDN directory containing index.json and *.cbin")
    ap.add_argument("--index", type=Path, default=None, help="Explicit path to index.json")
    ap.add_argument("--community", type=Path, default=Path("community_tiles"), help="community_tiles/ folder for handle lookup")
    ap.add_argument("--out", type=Path, default=None, help="Output JSON path (defaults to <cdn_dir>/contributors.json)")
    args = ap.parse_args()

    index_path = args.index or (args.cdn_dir / "index.json" if args.cdn_dir else None)
    if not index_path or not index_path.exists():
        raise SystemExit(f"index.json not found: {index_path}")
    tiles_dir = args.cdn_dir if args.cdn_dir and args.cdn_dir.is_dir() else index_path.parent
    out_path = args.out or (tiles_dir / "contributors.json")

    payload = build_contributors(index_path, tiles_dir=tiles_dir, community_dir=args.community)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    summary = ", ".join(f"{p['handle']}: {p['cells']}" for p in payload["pioneers"])
    print(
        f"Wrote {out_path}: {payload['total_pioneers']} pioneers across {payload['total_cells']} merged S2 cells ({summary})."
    )


if __name__ == "__main__":
    main()

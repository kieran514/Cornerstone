"""Merge newly validated community `.cbin` tiles into the live R2 `index.json` manifest.
Hardened against accidental wipes:
  - Fails hard if base `index.json` is missing or invalid (never starts from empty manifest).
  - Refuses to overwrite existing live filenames with different bytes.
  - Refuses to publish fewer S2 cells than currently live (unless explicitly listed in takedowns.txt).
  - Supports explicit revocations via `.github/takedowns.txt`: one tile name a line, `#` starts a comment.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))
from verify_cbin import TOKEN_RE, verify_cbin


def read_takedowns(path: Path) -> set[str]:
    """Tile names to remove. A line that cannot be a tile stops the run: skipping it would leave the tile public without a word."""
    names: set[str] = set()
    for n, line in enumerate(path.read_text().splitlines() if path.exists() else [], 1):
        name = line.split("#", 1)[0].strip().rsplit("/", 1)[-1].lower()
        if name and not TOKEN_RE.match(name):
            raise RuntimeError(f"{path.name} line {n}: {name!r} is not a tile name (<cell>.<tag>.cbin)")
        if name:
            names.add(name)
    return names


def merge_into_staging(community_dir: Path, base_index_path: Path, stage_dir: Path, takedown_file: Path | None = None) -> dict:
    if not base_index_path.exists() or base_index_path.stat().st_size < 10:
        raise RuntimeError(f"Refusing to merge: missing or empty live base index at {base_index_path}")
    manifest = json.loads(base_index_path.read_text())
    if "files" not in manifest or not isinstance(manifest["files"], dict):
        raise RuntimeError(f"Refusing to merge: malformed base index at {base_index_path}")

    old_cell_count = len(manifest.get("cells", list(manifest["files"].keys())))
    files_map: dict[str, list[str]] = {k: list(v) for k, v in manifest["files"].items()}
    sha_map: dict[str, str] = dict(manifest.get("sha256", {}))

    # 1. Process explicit maintainer-only takedowns (.github/takedowns.txt, protected by CODEOWNERS)
    td_path = takedown_file if takedown_file is not None else (ROOT / ".github/takedowns.txt")
    takedowns = read_takedowns(td_path)

    removed_tiles = []
    if takedowns:
        for tok in list(files_map.keys()):
            kept = [f for f in files_map[tok] if f not in takedowns]
            for f in files_map[tok]:
                if f in takedowns:
                    removed_tiles.append(f)
                    sha_map.pop(f, None)
            if kept:
                files_map[tok] = kept
            else:
                del files_map[tok]

    # 2. Add newly validated community tiles (never overwrite an existing different tile!)
    stage_dir.mkdir(parents=True, exist_ok=True)
    added = 0
    for cbin in sorted(community_dir.rglob("*.cbin")):
        if cbin.name in takedowns:
            continue
        info = verify_cbin(cbin)
        if cbin.name in sha_map and sha_map[cbin.name] != info["sha256"]:
            raise RuntimeError(f"Refusing to overwrite existing tile {cbin.name} with different content")
        tok = info["cell"]
        lst = files_map.setdefault(tok, [])
        if cbin.name not in lst:
            shutil.copy2(cbin, stage_dir / cbin.name)
            lst.append(cbin.name)
            lst.sort()
            manifest["total_views"] = int(manifest.get("total_views", 0)) + info["views"]
            manifest["total_points"] = int(manifest.get("total_points", 0)) + info["points"]
            manifest["total_mb"] = round(float(manifest.get("total_mb", 0.0)) + info["bytes"] / 1e6, 2)
            added += 1
        elif cbin.name not in sha_map:
            shutil.copy2(cbin, stage_dir / cbin.name)
        sha_map[cbin.name] = info["sha256"]

    new_cells = sorted(files_map.keys())
    gone = {k for k in manifest["files"] if k not in files_map}
    if len(new_cells) < old_cell_count - len(gone):
        raise RuntimeError(f"Refusing to publish: cell count dropped {old_cell_count} -> {len(new_cells)} without takedowns.txt")

    manifest["cells"] = new_cells
    manifest["files"] = {k: sorted(v) for k, v in sorted(files_map.items())}
    manifest["sha256"] = sha_map
    (stage_dir / "index.json").write_text(json.dumps(manifest, indent=2))
    # Every name, every time: a deletion that failed last time is then tried again
    if takedowns:
        (stage_dir / ".takedowns_applied").write_text("\n".join(sorted(takedowns)) + "\n")
    print(f"Merged +{added} new tiles (-{len(removed_tiles)} takedowns) -> {len(new_cells)} total S2 cells in {stage_dir / 'index.json'}")
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("community_dir", type=Path)
    ap.add_argument("base_index", type=Path)
    ap.add_argument("stage_dir", type=Path)
    args = ap.parse_args()
    merge_into_staging(args.community_dir, args.base_index, args.stage_dir)

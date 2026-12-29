"""Render live auto-updating README assets (`stats_card.svg` and `map_growth_live.gif`)
straight from the merged CDN `index.json` + `contributors.json`.

Designed to run inside GitHub Actions (`verify-and-sync-tiles.yml` -> `sync-r2`) with
minimal dependencies (`numpy`, `Pillow`) and upload directly to Cloudflare R2 so the
GitHub README refreshes automatically on every merged tile PR with zero git bloat.

Usage:
  python tools/render_live_readme_assets.py /tmp/r2_stage/index.json /tmp/r2_stage/contributors.json /tmp/r2_stage
"""
from __future__ import annotations

import argparse
import io
import json
import math
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFont

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from vps import s2

KM_PER_CELL = 0.16

UK_CITIES = [
    ("Birmingham", 52.4862, -1.8904),
    ("London", 51.5074, -0.1278),
    ("Manchester", 53.4808, -2.2426),
    ("Bristol", 51.4545, -2.5879),
    ("Leeds", 53.8008, -1.5491),
    ("Liverpool", 53.4084, -2.9916),
    ("Sheffield", 53.3811, -1.4701),
    ("Oxford", 51.7520, -1.2577),
    ("Cambridge", 52.2053, 0.1218),
    ("Edinburgh", 55.9533, -3.1883),
    ("Glasgow", 55.8642, -4.2518),
    ("Cardiff", 51.4816, -3.1791),
]


def _cell_center_and_corners(tok: str) -> tuple[tuple[float, float], list[tuple[float, float]]]:
    cid = s2.number(tok)
    pts = s2.corners(cid)
    clat = sum(p[0] for p in pts) / len(pts)
    clon = sum(p[1] for p in pts) / len(pts)
    return (clat, clon), pts


def _region_summary(cells: list[str]) -> str:
    counts: dict[str, int] = {}
    for tok in cells:
        (lat, lon), _ = _cell_center_and_corners(tok)
        best_city, best_d = "Other", 1e9
        for name, clat, clon in UK_CITIES:
            d = math.hypot((lat - clat) * 111.2, (lon - clon) * 111.2 * math.cos(math.radians(clat)))
            if d < best_d:
                best_city, best_d = name, d
        label = best_city if best_d < 35.0 else f"{lat:.1f}°, {lon:.1f}°"
        counts[label] = counts.get(label, 0) + 1
    top = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:4]
    return " · ".join(f"{name} ({n})" for name, n in top) if top else "Awaiting first tiles"


def render_stats_svg(manifest: dict, contrib: dict) -> str:
    cells = manifest.get("cells", list(manifest.get("files", {}).keys()))
    n_cells = len(cells)
    est_km = n_cells * KM_PER_CELL
    n_pts = int(manifest.get("total_points", 0))
    mb = float(manifest.get("total_mb", 0.0))
    pioneers = contrib.get("pioneers", [])[:4]
    regions = _region_summary(cells)
    updated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    if n_pts >= 1_000_000:
        pts_str = f"{n_pts / 1e6:.2f}M"
    elif n_pts >= 1_000:
        pts_str = f"{n_pts / 1e3:.0f}k"
    else:
        pts_str = str(n_pts)

    pioneer_str = "   ·   ".join(
        f"#{i + 1} {p['handle']} ({p['cells']} cells)" for i, p in enumerate(pioneers)
    ) or "Open a PR to become #1 Map Pioneer"

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="880" height="218" viewBox="0 0 880 218" role="img" aria-label="Cornerstone Live Community Coverage Stats">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#0e1217"/>
      <stop offset="100%" stop-color="#141b22"/>
    </linearGradient>
    <linearGradient id="accent" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#e06236"/>
      <stop offset="100%" stop-color="#f4c35a"/>
    </linearGradient>
  </defs>
  <rect x="0.5" y="0.5" width="879" height="217" rx="16" fill="url(#bg)" stroke="#26303d"/>
  <rect x="0" y="0" width="880" height="4" rx="2" fill="url(#accent)"/>

  <!-- Header -->
  <circle cx="28" cy="32" r="5" fill="#34d399"/>
  <text x="42" y="37" fill="#f3f4f6" font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Inter,sans-serif" font-size="16" font-weight="700">Cornerstone · Live Static S2 Coverage</text>
  <rect x="690" y="19" width="166" height="24" rx="12" fill="#0f2922" stroke="#1f5c4a"/>
  <text x="773" y="35" text-anchor="middle" fill="#34d399" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="11.5" font-weight="700">0 PHOTOS STORED</text>

  <!-- 4 KPI Cards -->
  <g font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Inter,sans-serif">
    <rect x="22" y="56" width="198" height="76" rx="12" fill="#18202a" stroke="#283342"/>
    <text x="38" y="92" fill="#f4c35a" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="28" font-weight="800">{n_cells:,}</text>
    <text x="38" y="116" fill="#94a3b8" font-size="12" font-weight="600">Live S2 Level-16 Cells</text>

    <rect x="234" y="56" width="198" height="76" rx="12" fill="#18202a" stroke="#283342"/>
    <text x="250" y="92" fill="#e06236" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="28" font-weight="800">{est_km:.1f} km</text>
    <text x="250" y="116" fill="#94a3b8" font-size="12" font-weight="600">Estimated Mapped Streets</text>

    <rect x="446" y="56" width="198" height="76" rx="12" fill="#18202a" stroke="#283342"/>
    <text x="462" y="92" fill="#f3f4f6" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="28" font-weight="800">{escape(pts_str)}</text>
    <text x="462" y="116" fill="#94a3b8" font-size="12" font-weight="600">3D Architectural Corners</text>

    <rect x="658" y="56" width="198" height="76" rx="12" fill="#18202a" stroke="#283342"/>
    <text x="674" y="92" fill="#38bdf8" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="28" font-weight="800">{mb:.1f} MB</text>
    <text x="674" y="116" fill="#94a3b8" font-size="12" font-weight="600">Total Static CDN Size</text>
  </g>

  <!-- Footer Pioneers & Regions -->
  <text x="24" y="160" fill="#94a3b8" font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Inter,sans-serif" font-size="12" font-weight="700">VERIFIED MAP PIONEERS:</text>
  <text x="186" y="160" fill="#f3f4f6" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="12" font-weight="600">{escape(pioneer_str)}</text>

  <text x="24" y="184" fill="#94a3b8" font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Inter,sans-serif" font-size="12" font-weight="700">MAPPED REGIONS:</text>
  <text x="148" y="184" fill="#cbd5e1" font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Inter,sans-serif" font-size="12">{escape(regions)}</text>

  <text x="856" y="204" text-anchor="end" fill="#64748b" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="10.5">Auto-updated from live R2 manifest · {escape(updated)}</text>
</svg>
"""


def _latlon_to_tile_xy(lat: float, lon: float, zoom: int) -> tuple[float, float]:
    n = 2.0 ** zoom
    x = (lon + 180.0) / 360.0 * n
    lat_r = math.radians(lat)
    y = (1.0 - math.log(math.tan(lat_r) + 1.0 / math.cos(lat_r)) / math.pi) / 2.0 * n
    return x, y


def _fetch_osm_basemap(
    min_lat: float, max_lat: float, min_lon: float, max_lon: float, width: int, height: int, allow_net: bool = True
) -> tuple[Image.Image, int, float, float]:
    # Pick zoom so bbox fits nicely inside ~70% of canvas
    zoom = 13
    for z in range(15, 4, -1):
        x0, y0 = _latlon_to_tile_xy(max_lat, min_lon, z)
        x1, y1 = _latlon_to_tile_xy(min_lat, max_lon, z)
        if (x1 - x0) * 256 <= width * 0.72 and (y1 - y0) * 256 <= height * 0.72:
            zoom = z
            break

    cx, cy = _latlon_to_tile_xy(0.5 * (min_lat + max_lat), 0.5 * (min_lon + max_lon), zoom)
    px_left = cx * 256.0 - width / 2.0
    px_top = cy * 256.0 - height / 2.0

    canvas = Image.new("RGB", (width, height), (14, 18, 23))
    if allow_net:
        tx0, tx1 = int(math.floor(px_left / 256.0)), int(math.floor((px_left + width) / 256.0))
        ty0, ty1 = int(math.floor(px_top / 256.0)), int(math.floor((px_top + height) / 256.0))
        n_tiles = 1 << zoom
        for tx in range(tx0, tx1 + 1):
            for ty in range(ty0, ty1 + 1):
                if ty < 0 or ty >= n_tiles:
                    continue
                url = f"https://tile.openstreetmap.org/{zoom}/{tx % n_tiles}/{ty}.png"
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": "Cornerstone-README-Bot/1.0 (https://github.com/kieran514/Cornerstone)"})
                    with urllib.request.urlopen(req, timeout=6) as r:
                        tile = Image.open(io.BytesIO(r.read())).convert("RGB")
                    ox = int(round(tx * 256.0 - px_left))
                    oy = int(round(ty * 256.0 - px_top))
                    canvas.paste(tile, (ox, oy))
                except Exception:
                    pass
    else:
        draw = ImageDraw.Draw(canvas)
        for gx in range(0, width, 40):
            draw.line([(gx, 0), (gx, height)], fill=(24, 31, 40), width=1)
        for gy in range(0, height, 40):
            draw.line([(0, gy), (width, gy)], fill=(24, 31, 40), width=1)

    # Desaturate & dim to moody greyscale (grey-to-colour aesthetic)
    grey = canvas.convert("L").convert("RGB")
    grey = ImageEnhance.Brightness(grey).enhance(0.46)
    grey = ImageEnhance.Contrast(grey).enhance(1.18)
    return grey, zoom, px_left, px_top


def render_growth_gif(manifest: dict, out_path: Path, allow_net: bool = True) -> None:
    files_by_cell: dict[str, list[str]] = manifest.get("files", {})
    cells = sorted(files_by_cell.keys())
    if not cells:
        return

    # Group cells by tag (route) so the GIF grows route-by-route!
    cell_meta = []
    all_lats, all_lons = [], []
    for tok in cells:
        (clat, clon), corners = _cell_center_and_corners(tok)
        all_lats.append(clat)
        all_lons.append(clon)
        fnames = files_by_cell[tok]
        is_mly = any(".mly_" in f for f in fnames)
        tag = fnames[0].split(".")[1] if len(fnames[0].split(".")) >= 3 else "core"
        cell_meta.append({"tok": tok, "tag": tag, "is_mly": is_mly, "corners": corners, "clat": clat, "clon": clon})

    # Order routes cleanly: core routes first, then community/Mapillary routes
    cell_meta.sort(key=lambda c: (1 if c["is_mly"] else 0, c["tag"], c["clat"], c["clon"]))

    W, H = 860, 420
    pad_lat = max(0.005, (max(all_lats) - min(all_lats)) * 0.12)
    pad_lon = max(0.008, (max(all_lons) - min(all_lons)) * 0.12)
    base, zoom, px_left, px_top = _fetch_osm_basemap(
        min(all_lats) - pad_lat, max(all_lats) + pad_lat, min(all_lons) - pad_lon, max(all_lons) + pad_lon, W, H, allow_net=allow_net
    )

    def to_px(lat: float, lon: float) -> tuple[float, float]:
        tx, ty = _latlon_to_tile_xy(lat, lon, zoom)
        return tx * 256.0 - px_left, ty * 256.0 - px_top

    try:
        font_lg = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
        font_sm = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 12)
    except Exception:
        font_lg = ImageFont.load_default()
        font_sm = ImageFont.load_default()

    n_steps = min(18, max(4, len(cell_meta)))
    frames: list[Image.Image] = []
    durations: list[int] = []

    for step in range(1, n_steps + 1):
        count = int(round(len(cell_meta) * step / n_steps))
        img = base.convert("RGBA")
        overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        odraw = ImageDraw.Draw(overlay)

        for idx, c in enumerate(cell_meta[:count]):
            poly = [to_px(la, lo) for la, lo in c["corners"]]
            fresh = idx >= int(round(len(cell_meta) * (step - 1) / n_steps))
            if c["is_mly"]:
                fill = (244, 195, 90, 185 if fresh else 125)
                outline = (244, 195, 90, 255)
            else:
                fill = (224, 98, 54, 185 if fresh else 125)
                outline = (224, 98, 54, 255)
            odraw.polygon(poly, fill=fill, outline=outline)

        # HUD pill bottom-left
        odraw.rounded_rectangle([16, H - 72, 340, H - 16], radius=12, fill=(14, 18, 23, 220), outline=(45, 58, 74, 255))
        odraw.text((30, H - 62), f"{count} S2 Cells  ·  {count * KM_PER_CELL:.1f} km Mapped", fill=(243, 244, 246, 255), font=font_lg)
        odraw.text((30, H - 36), "Photo-free 3D street map · live from R2 CDN", fill=(244, 195, 90, 255), font=font_sm)

        # Top-left title badge
        odraw.rounded_rectangle([16, 16, 272, 46], radius=10, fill=(14, 18, 23, 210), outline=(45, 58, 74, 255))
        odraw.text((28, 24), "CORNERSTONE · LIVE COVERAGE", fill=(224, 98, 54, 255), font=font_sm)

        comp = Image.alpha_composite(img, overlay).convert("RGB").quantize(colors=128, method=Image.Quantize.MEDIANCUT)
        frames.append(comp)
        durations.append(2400 if step == n_steps else 160)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Render live README stats_card.svg and map_growth_live.gif from CDN manifest")
    ap.add_argument("index_json", type=Path)
    ap.add_argument("contributors_json", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--offline", action="store_true", help="Skip OSM tile fetch (draw dark grid instead)")
    args = ap.parse_args()

    manifest = json.loads(args.index_json.read_text())
    contrib = json.loads(args.contributors_json.read_text()) if args.contributors_json.exists() else {"pioneers": []}
    args.out_dir.mkdir(parents=True, exist_ok=True)

    svg_path = args.out_dir / "stats_card.svg"
    svg_path.write_text(render_stats_svg(manifest, contrib))

    gif_path = args.out_dir / "map_growth_live.gif"
    render_growth_gif(manifest, gif_path, allow_net=not args.offline)
    print(f"Rendered {svg_path} ({svg_path.stat().st_size / 1024:.1f} KB) and {gif_path} ({gif_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()

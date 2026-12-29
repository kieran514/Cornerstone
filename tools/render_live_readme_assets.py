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
    ("Newcastle", 54.9783, -1.6178),
    ("Nottingham", 52.9548, -1.1581),
    ("Brighton", 50.8225, -0.1372),
    ("Bath", 51.3758, -2.3599),
    ("York", 53.9591, -1.0815),
    ("Coventry", 52.4068, -1.5197),
    ("Leicester", 52.6369, -1.1398),
    ("Reading", 51.4543, -0.9781),
    ("Southampton", 50.9097, -1.4044),
    ("Exeter", 50.7184, -3.5339),
    ("Norwich", 52.6309, 1.2974),
    ("Belfast", 54.5973, -5.9301),
]


def _cell_center_and_corners(tok: str) -> tuple[tuple[float, float], list[tuple[float, float]]]:
    cid = s2.number(tok)
    pts = s2.corners(cid)
    clat = sum(p[0] for p in pts) / len(pts)
    clon = sum(p[1] for p in pts) / len(pts)
    return (clat, clon), pts


def _nearest_city(lat: float, lon: float) -> str:
    best_city, best_d = "Other", 1e9
    for name, clat, clon in UK_CITIES:
        d = math.hypot((lat - clat) * 111.2, (lon - clon) * 111.2 * math.cos(math.radians(clat)))
        if d < best_d:
            best_city, best_d = name, d
    return best_city if best_d < 35.0 else f"{lat:.1f}°, {lon:.1f}°"


def _region_summary(cells: list[str]) -> str:
    counts: dict[str, int] = {}
    for tok in cells:
        (lat, lon), _ = _cell_center_and_corners(tok)
        label = _nearest_city(lat, lon)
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


def _text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return int(bbox[2] - bbox[0]), int(bbox[3] - bbox[1])


def render_growth_gif(manifest: dict, out_path: Path, allow_net: bool = True) -> None:
    files_by_cell: dict[str, list[str]] = manifest.get("files", {})
    cells = sorted(files_by_cell.keys())
    if not cells:
        return

    # Group cells by city so multi-city maps (e.g. Birmingham + London) zoom into each
    # city tightly instead of zooming out to the whole UK where cells look like tiny dots.
    by_city: dict[str, list[dict]] = {}
    for tok in cells:
        (clat, clon), corners = _cell_center_and_corners(tok)
        fnames = files_by_cell[tok]
        is_open = any((".mly_" in f or ".pmx_" in f or ".kv_" in f) for f in fnames)
        tag = fnames[0].split(".")[1] if len(fnames[0].split(".")) >= 3 else "core"
        city = _nearest_city(clat, clon)
        by_city.setdefault(city, []).append(
            {"tok": tok, "tag": tag, "is_mly": is_open, "corners": corners, "clat": clat, "clon": clon}
        )

    # Sort cities by cell count descending; cap tour at top 5 cities to keep GIF compact
    city_groups = sorted(by_city.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:5]
    total_cells_all = len(cells)
    total_km_all = total_cells_all * KM_PER_CELL

    W, H = 860, 420
    try:
        font_lg = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
        font_sm = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 12)
        font_badge = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 12)
    except Exception:
        font_lg = font_sm = font_badge = ImageFont.load_default()

    frames: list[Image.Image] = []
    durations: list[int] = []

    for ci, (city_name, city_cells) in enumerate(city_groups):
        city_cells.sort(key=lambda c: (1 if c["is_mly"] else 0, c["tag"], c["clat"], c["clon"]))
        lats = [c["clat"] for c in city_cells]
        lons = [c["clon"] for c in city_cells]

        # Tight city-level bbox so streets fill the frame cleanly
        lat_span = max(lats) - min(lats)
        lon_span = max(lons) - min(lons)
        pad_lat = max(0.0022, lat_span * 0.14)
        pad_lon = max(0.0035, lon_span * 0.14)
        base, zoom, px_left, px_top = _fetch_osm_basemap(
            min(lats) - pad_lat, max(lats) + pad_lat, min(lons) - pad_lon, max(lons) + pad_lon, W, H, allow_net=allow_net
        )

        def to_px(lat: float, lon: float) -> tuple[float, float]:
            tx, ty = _latlon_to_tile_xy(lat, lon, zoom)
            return tx * 256.0 - px_left, ty * 256.0 - px_top

        n_steps = min(10 if len(city_groups) > 1 else 16, max(4, len(city_cells)))
        for step in range(1, n_steps + 1):
            count = int(round(len(city_cells) * step / n_steps))
            prev_count = int(round(len(city_cells) * (step - 1) / n_steps))
            img = base.convert("RGBA")
            overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            odraw = ImageDraw.Draw(overlay)

            for idx, c in enumerate(city_cells[:count]):
                poly = [to_px(la, lo) for la, lo in c["corners"]]
                fresh = idx >= prev_count
                if c["is_mly"]:
                    fill = (244, 195, 90, 210 if fresh else 155)
                    outline = (255, 224, 130, 255)
                else:
                    fill = (224, 98, 54, 215 if fresh else 160)
                    outline = (255, 145, 102, 255)

                # Ensure every mapped cell stays bold & visible even on metro-wide zooms
                xs = [p[0] for p in poly]
                ys = [p[1] for p in poly]
                if (max(xs) - min(xs)) < 6.0 or (max(ys) - min(ys)) < 6.0:
                    mx, my = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys))
                    r = 4.5 if fresh else 3.5
                    odraw.rounded_rectangle([mx - r, my - r, mx + r, my + r], radius=2, fill=fill, outline=outline)
                else:
                    odraw.polygon(poly, fill=fill, outline=outline)

            # Bottom-left HUD pill — dynamically sized so text NEVER overflows!
            line1 = f"{count:,} S2 Cells  ·  {count * KM_PER_CELL:.1f} km Mapped"
            if len(city_groups) > 1:
                line2 = f"{city_name} · Total network: {total_cells_all:,} cells ({total_km_all:.1f} km)"
            else:
                line2 = "Photo-free 3D street map · live from R2 CDN"
            w1, _ = _text_size(odraw, line1, font_lg)
            w2, _ = _text_size(odraw, line2, font_sm)
            box_w = min(W - 32, max(w1, w2) + 32)
            odraw.rounded_rectangle([16, H - 74, 16 + box_w, H - 14], radius=12, fill=(14, 18, 23, 228), outline=(52, 66, 84, 255))
            odraw.text((32, H - 64), line1, fill=(243, 244, 246, 255), font=font_lg)
            odraw.text((32, H - 36), line2, fill=(244, 195, 90, 255), font=font_sm)

            # Top-left city badge — also dynamically sized
            if len(city_groups) > 1:
                badge = f"CITY {ci + 1}/{len(city_groups)} · {city_name.upper()} ({len(city_cells):,} CELLS)"
            else:
                badge = f"CORNERSTONE · {city_name.upper()} LIVE COVERAGE"
            bw, _ = _text_size(odraw, badge, font_badge)
            odraw.rounded_rectangle([16, 16, 16 + bw + 26, 46], radius=10, fill=(14, 18, 23, 220), outline=(52, 66, 84, 255))
            odraw.text((29, 24), badge, fill=(238, 106, 58, 255), font=font_badge)

            comp = Image.alpha_composite(img, overlay).convert("RGB").quantize(colors=128, method=Image.Quantize.MEDIANCUT)
            frames.append(comp)
            durations.append(2200 if step == n_steps else 150)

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

"""Render the GIF at the top of the README (`mapped_so_far.gif`) from the merged CDN `index.json`.

The walk and the map under it never change, so they are stored in `docs/mapped_so_far/`:
`base.gif` (the frames) and `base.json` (where the map sits in each one). This script draws
what does change: the mapped squares, how many there are, and a small map for every area
outside the main view. A new city gets its own small map without any change here.

Usage:
  python tools/render_mapped_so_far.py /tmp/r2_stage/index.json /tmp/r2_stage/mapped_so_far.gif
"""
from __future__ import annotations

import argparse
import io
import json
import math
import sys
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageSequence

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from render_live_readme_assets import _cell_center_and_corners, _latlon_to_tile_xy, _nearest_city

BASE = ROOT / "docs/mapped_so_far"
W, H = 960, 540
ORANGE, RUST, INK, CREAM, GOLD = (238, 106, 58), (200, 74, 32), (18, 54, 47), (246, 241, 228), (255, 209, 102)
WHITE, PALE = (255, 255, 255), (222, 226, 224)
MAIN_VIEW = (12, 12, 586, 520)  # squares that end up in here are drawn on the main map, the rest on small maps
CARDS = (604, 128, 330, 232)  # x, y, width and height of the space for the small maps
MAX_BYTES = 5_000_000  # GitHub's image proxy is reported to refuse files over 5 MB
M_LAT, M_LON = 110_574.0, 111_320.0 * math.cos(math.radians(52.4862))
SPREAD, COUNT, SMALL_MAPS, GOAL, MOVING_ENDS = (4.1, 7.0), (5.7, 6.1), (7.0, 7.5), (7.8, 8.2), 8.3  # seconds
HOLD_MS = 3200


def ramp(t: float, a: float, b: float) -> float:
    q = min(1.0, max(0.0, (t - a) / (b - a)))
    return q * q * (3 - 2 * q)


def font(size: int, weight: str) -> ImageFont.FreeTypeFont:
    for name in (f"/usr/share/fonts/truetype/lato/Lato-{weight}.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        if Path(name).exists():
            return ImageFont.truetype(name, size)
    return ImageFont.load_default(size)


def blend(im: Image.Image, colour, mask: Image.Image, alpha: float) -> None:
    im.paste(colour, (0, 0), mask.point(lambda v: round(v * alpha)))


def box(im: Image.Image, lines, x: float, y: float, alpha: float = 1.0, anchor: str = "l", bg=INK, pad=(18, 13), radius=12, max_w=None) -> None:
    """Lines of (text, size, colour, weight) in a box that fits them; the text shrinks if it would not fit in max_w."""
    if alpha <= 0:
        return
    max_w = max_w or W - 16
    while True:
        fonts = [font(z, w) for _, z, _, w in lines]
        widths = [f.getlength(t) for f, (t, *_) in zip(fonts, lines)]
        if max(widths) + 2 * pad[0] <= max_w or min(z for _, z, _, _ in lines) <= 8:
            break
        lines = [(t, z - 1, c, w) for t, z, c, w in lines]
    bw = math.ceil(max(widths)) + 2 * pad[0]
    ups = [round(z * 0.73) for _, z, _, _ in lines]
    bh = sum(ups) + 14 * (len(lines) - 1) + 2 * pad[1] + 2
    x0 = round({"l": x, "m": x - bw / 2, "r": x - bw}[anchor])
    over = im.copy()
    d = ImageDraw.Draw(over)
    d.rounded_rectangle([x0, y, x0 + bw, y + bh], radius, fill=bg)
    base = y + pad[1]
    for (text, _, colour, _), f, width, up in zip(lines, fonts, widths, ups):
        base += up
        d.text((x0 + pad[0] if anchor != "m" else x0 + (bw - width) / 2, base), text, font=f, fill=colour, anchor="ls")
        base += 14
    im.paste(Image.blend(im, over, alpha))


def draw_squares(im: Image.Image, polys: list[np.ndarray], alpha: float, line: float) -> None:
    """Smooth-edged squares: drawn three times too big, then scaled down."""
    if not polys:
        return
    k = 3
    fill, edge = (Image.new("L", (im.width * k, im.height * k)) for _ in range(2))
    f, e = ImageDraw.Draw(fill), ImageDraw.Draw(edge)
    for q in polys:
        pts = [(float(x) * k, float(y) * k) for x, y in q]
        f.polygon(pts, fill=255)
        if line:
            e.line(pts + pts[:1], fill=255, width=round(line * k))
    blend(im, ORANGE, fill.resize(im.size, Image.Resampling.BOX), alpha)
    if line:
        blend(im, RUST, edge.resize(im.size, Image.Resampling.BOX), 1.0)


def grow(q: np.ndarray, least: float) -> np.ndarray:
    """Keep a square at least `least` pixels across, so it still shows when zoomed out."""
    mid = q.mean(0)
    return mid + (q - mid) * max(1.0, least / max(1e-6, float(np.ptp(q, axis=0).max())))


def draw_arrow(im: Image.Image, x: float, y: float, deg: float) -> None:
    t, k = math.radians(deg), 4
    turn = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    q = np.array([(0, -17), (12, 13), (0, 6), (-12, 13)]) * 1.35 @ turn.T + 40
    pts = [tuple(p) for p in (q * k).tolist()]
    layer = Image.new("RGBA", (80 * k, 80 * k), (*WHITE, 0))
    d = ImageDraw.Draw(layer)
    d.line(pts + pts[:2], fill=(*WHITE, 255), width=8 * k, joint="curve")
    d.polygon(pts, fill=(*ORANGE, 255))
    layer = layer.resize((80, 80), Image.Resampling.BOX)
    im.paste(layer, (round(x) - 40, round(y) - 40), layer)


def osm_picture(clat: float, clon: float, zoom: float, w: int, h: int, net: bool) -> Image.Image:
    """A pale OpenStreetMap picture around a point; plain green where a tile can't be fetched."""
    z = min(18, math.ceil(zoom))
    k = 2 ** (z - zoom)  # tile pixels per picture pixel, 1 to 2
    bw, bh = math.ceil(w * k), math.ceil(h * k)
    cx, cy = (v * 256 for v in _latlon_to_tile_xy(clat, clon, z))
    left, top = cx - bw / 2, cy - bh / 2
    out = Image.new("RGB", (bw, bh), (220, 235, 203))
    if net:
        for tx in range(int(left // 256), int((left + bw) // 256) + 1):
            for ty in range(max(0, int(top // 256)), min(2**z - 1, int((top + bh) // 256)) + 1):
                url = f"https://tile.openstreetmap.org/{z}/{tx % 2**z}/{ty}.png"
                req = urllib.request.Request(url, headers={"User-Agent": "Cornerstone-README-Bot/1.0 (https://github.com/kieran514/Cornerstone)"})
                try:
                    with urllib.request.urlopen(req, timeout=6) as r:
                        out.paste(Image.open(io.BytesIO(r.read())).convert("RGB"), (round(tx * 256 - left), round(ty * 256 - top)))
                except (OSError, ValueError) as err:
                    print(f"No map tile {url}: {err}", file=sys.stderr)
    out = out.resize((w, h), Image.Resampling.LANCZOS)
    return Image.blend(out, Image.new("RGB", (w, h), WHITE), 0.35)


def small_map(name: str, squares: list[np.ndarray], w: int, h: int, net: bool, more: int = 0) -> Image.Image:
    """One area with its squares; squares are (lat, lon) corners."""
    world = [np.array([_latlon_to_tile_xy(la, lo, 0) for la, lo in q]) for q in squares]
    pts = np.concatenate(world)
    lo, hi = pts.min(0), pts.max(0)
    span = np.maximum(hi - lo, 1e-9)
    zoom = min(15.0, math.log2(min(w * 0.86 / span[0], h * 0.80 / span[1]) / 256))
    mid = (lo + hi) / 2
    lat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * mid[1]))))
    card = osm_picture(lat, mid[0] * 360 - 180, zoom, w, h, net)
    scale = 256 * 2**zoom
    draw_squares(card, [grow((q - mid) * scale + [w / 2, h / 2], 4.0) for q in world], 0.75, 1 if scale * np.ptp(world[0], axis=0).max() > 5 else 0)
    size = 18 if h > 150 else 14
    box(card, [(name, size, INK, "Heavy")], 8, 8, bg=CREAM, pad=(9, 7), radius=8, max_w=w - 16)
    if more:
        box(card, [(f"+ {more} more area{'s' * (more > 1)}", 14, WHITE, "Heavy")], w - 8, h - 34, anchor="r", pad=(9, 7), radius=8, max_w=w - 16)
    return card


def small_maps(areas: list[tuple[str, list[np.ndarray]]], net: bool) -> list[tuple[Image.Image, int, int]]:
    """Up to four small maps that share the space on the right, biggest area first."""
    x, y, w, h = CARDS
    gap, shown = 12, areas[:4]
    cols, rows = (1, len(shown)) if len(shown) < 3 else (2, 2)
    cw, ch = (w - gap * (cols - 1)) // cols, (h - gap * (rows - 1)) // rows if shown else 0
    out = []
    for i, (name, squares) in enumerate(shown):
        wide = w if len(shown) == 3 and i == 2 else cw  # three maps: the last one fills the row
        more = len(areas) - 4 if i == 3 else 0
        out.append((small_map(name, squares, wide, ch, net, more), x + (i % cols) * (cw + gap), y + (i // cols) * (ch + gap)))
    return out


def group_areas(squares: list[np.ndarray]) -> list[tuple[str, list[np.ndarray]]]:
    """Squares by nearest city, or by who is within 35 km where no known city is near; biggest first."""
    areas: dict[str, list[np.ndarray]] = {}
    unnamed: dict[str, np.ndarray] = {}
    for q in squares:
        mid = q.mean(0)
        name = _nearest_city(*mid)
        if "°" in name:
            km = [111.2, 111.2 * math.cos(math.radians(mid[0]))]
            name = next((n for n, first in unnamed.items() if np.linalg.norm((mid - first) * km) < 35), name)
            unnamed.setdefault(name, mid)
        areas.setdefault("Near Birmingham" if name == "Birmingham" else name, []).append(q)
    return sorted(areas.items(), key=lambda kv: (-len(kv[1]), kv[0]))


def compose(manifest: dict, base: list[Image.Image], meta: dict, net: bool = True) -> tuple[list[Image.Image], list[int]]:
    """Every frame as RGB, and how long each one shows, in milliseconds."""
    squares = [np.array(_cell_center_and_corners(tok)[1]) for tok in sorted(manifest["cells"])]
    if not squares:
        raise ValueError("the index lists no mapped squares")
    ref, frames, ms, live = np.array(meta["ref"]), meta["frames"], meta["frame_ms"], meta["first_live"]
    metres = [(q - ref)[:, ::-1] * [M_LON, M_LAT] for q in squares]  # east, north of the end of the walk

    def pixels(q: np.ndarray, frame) -> np.ndarray:
        return q * [frame[0], -frame[0]] + [frame[1], frame[2]]

    x0, y0, x1, y1 = MAIN_VIEW
    main, outside = [], []
    for latlon, q in zip(squares, metres):
        x, y = pixels(q, frames[-1]).mean(0)
        if x0 <= x <= x1 and y0 <= y <= y1:
            main.append(q)
        else:
            outside.append(latlon)
    cards = small_maps(group_areas(outside), net)
    away = [float(np.linalg.norm(q.mean(0))) for q in main]
    furthest = max(away, default=0.0) + 1

    out, times = [f.copy() for f in base[:live]], [ms] * live
    for i in range(live, math.ceil(MOVING_ENDS * 1000 / ms) + 1):
        t = i * ms / 1000
        s, _, _, ax, ay, deg = frame = frames[min(i, len(frames) - 1)]
        im = base[min(i, len(base) - 1)].copy()
        reach = 90 + furthest * ramp(t, *SPREAD) ** 3
        on = [pixels(q, frame) for q, d in zip(main, away) if d < reach]
        seen = [q for q in on if q[:, 0].max() > 0 and q[:, 0].min() < W and q[:, 1].max() > 0 and q[:, 1].min() < H]
        zoomed_out = ramp(-math.log(s), -math.log(1.5), -math.log(0.1))
        draw_squares(im, [grow(q, 5.0) for q in seen], 0.16 + 0.74 * zoomed_out, 2 if s > 0.6 else 1 if s > 0.06 else 0)
        if s > 0.05:
            draw_arrow(im, ax, ay, deg)
        a = ramp(t, *SMALL_MAPS)
        n = len(on) + round(len(outside) * a)
        plural = "square" if n == 1 else "squares"
        box(im, [(f"{n:,} {plural} mapped so far", 27, WHITE, "Heavy"), ("Each one is about 130 m across", 17, PALE, "Semibold")], 586, 24, ramp(t, *COUNT), max_w=W - 586 - 12)
        if a > 0:
            over = im.copy()
            for card, x, y in cards:
                mask = Image.new("L", (card.width * 4, card.height * 4))
                ImageDraw.Draw(mask).rounded_rectangle([0, 0, mask.width - 1, mask.height - 1], 48, fill=255)
                ImageDraw.Draw(over).rounded_rectangle([x - 4, y - 4, x + card.width + 3, y + card.height + 3], 15, fill=WHITE)
                over.paste(card, (x, y), mask.resize(card.size, Image.Resampling.BOX))
            im.paste(Image.blend(im, over, a))
            if main and cards:
                box(im, [("Birmingham", 18, INK, "Heavy")], 24, 24, a, bg=CREAM, pad=(10, 8), radius=8)
        goal = [("The goal: every street, mapped by", 21, INK, "Heavy"), ("the people who walk it", 21, INK, "Heavy")]
        box(im, goal, 769, 392, ramp(t, *GOAL), "m", GOLD, max_w=W - 586 - 12)
        box(im, [("Replay of a real recording. Map © OpenStreetMap contributors", 12, (70, 80, 76), "Semibold")], W - 8, H - 26, 0.9, "r", (240, 242, 236), (7, 5), 5)
        out.append(im)
        times.append(ms)
    times[-1] = HOLD_MS
    return out, times


def to_gif(frames: list[Image.Image], times: list[int]) -> bytes:
    data = io.BytesIO()
    frames[0].save(data, "GIF", save_all=True, append_images=frames[1:], duration=times, loop=0, optimize=False)
    return data.getvalue()


def render(manifest: dict, out_path: Path, net: bool = True) -> None:
    with Image.open(BASE / "base.gif") as gif:
        palette = gif.copy()  # every frame uses the colours of the first one
        base = [f.convert("RGB") for f in ImageSequence.Iterator(gif)]
    meta = json.loads((BASE / "base.json").read_text())
    if len(base) != len(meta["frames"]):
        raise ValueError(f"base.gif has {len(base)} frames, base.json describes {len(meta['frames'])}")
    frames, times = compose(manifest, base, meta, net)
    small = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    data = to_gif(small, times)
    if len(data) > MAX_BYTES:  # a very full map: show every other frame after the walk, for twice as long
        live = meta["first_live"]
        keep = list(range(live)) + list(range(live, len(small) - 1, 2)) + [len(small) - 1]
        data = to_gif([small[i] for i in keep], [times[i] * (1 if i < live or i == keep[-1] else 2) for i in keep])
    if len(data) > MAX_BYTES:
        raise ValueError(f"the GIF is {len(data):,} bytes, over the {MAX_BYTES:,} GitHub may show")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(data)
    print(f"Rendered {out_path} ({len(manifest['cells']):,} squares, {len(data) / 1e6:.2f} MB)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Render the README's mapped_so_far.gif from the CDN manifest")
    ap.add_argument("index_json", type=Path)
    ap.add_argument("out_gif", type=Path)
    ap.add_argument("--offline", action="store_true", help="Skip the OpenStreetMap tiles (plain green instead)")
    args = ap.parse_args()
    render(json.loads(args.index_json.read_text()), args.out_gif, net=not args.offline)


if __name__ == "__main__":
    main()

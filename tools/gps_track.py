"""The source's own GPS for a street made from open photos: given to the mapper, then used to check the finished map.

A Mapillary, Panoramax or KartaView photo has its own position. Placing a street from the first photo alone can put it hundreds of
metres off, or give it the wrong length, so run_video.py gets all of them (--gps FILE --gps-same-clock) and a street that still
disagrees with them is refused."""
from bisect import bisect_left
import csv
import math
import struct
from datetime import datetime, timedelta, timezone
from pathlib import Path

START = datetime(2020, 1, 1, tzinfo=timezone.utc)  # any time will do: the video gets the same one, so both clocks agree
FFMPEG = ["-metadata", "creation_time=" + START.strftime("%Y-%m-%dT%H:%M:%SZ")]


def write(points, fps, path):
    """points: (lat, lon) of every photo of the video, in order."""
    rows = "".join(f'<trkpt lat="{la:.7f}" lon="{lo:.7f}"><time>{(START + timedelta(seconds=i / fps)).isoformat()}</time></trkpt>' for i, (la, lo) in enumerate(points))
    Path(path).write_text(f'<gpx version="1.1"><trk><trkseg>{rows}</trkseg></trk></gpx>')


def errors(track, points, fps):
    """Metres between the map's camera path (track.csv) and each photo's GPS, and map length / GPS length."""
    rows = [(float(r["seconds"]), float(r["lat"]), float(r["lon"])) for r in csv.DictReader(Path(track).open())]
    if not rows:
        raise ValueError("map refused, track.csv is empty")
    times = [r[0] for r in rows]
    # Match each photo i (at time i / fps) by its timestamp: run_video.py may drop leading stationary frames ([first:]).
    pairs = []
    for i, pt in enumerate(points):
        t = i / fps
        if t < times[0] - 0.15 or t > times[-1] + 0.15:
            continue
        idx = bisect_left(times, t)
        if idx >= len(rows):
            idx = len(rows) - 1
        elif idx > 0 and abs(times[idx - 1] - t) < abs(times[idx] - t):
            idx -= 1
        pairs.append(((rows[idx][1], rows[idx][2]), pt))
    if len(pairs) < max(5, len(points) // 2):
        raise ValueError(f"map refused, track.csv covers only {len(pairs)} of {len(points)} photos")
    kx = 111195 * math.cos(math.radians(points[0][0]))
    flat = lambda q: [(la * 111195, lo * kx) for la, lo in q]
    ours, gps = flat([a for a, _ in pairs]), flat([b for _, b in pairs])
    length = lambda q: sum(math.dist(a, b) for a, b in zip(q[::5], q[5::5]))  # every fifth photo, so GPS jitter adds little
    return sorted(math.dist(a, b) for a, b in zip(ours, gps)), length(ours) / max(length(gps), 1e-9)


def check(track, points, fps, typical=6.0, worst=15.0):
    """Raise if the map is not where its photos were taken. Returns a line to print."""
    d, ratio = errors(track, points, fps)
    mid, high = d[len(d) // 2], d[int(0.95 * (len(d) - 1))]
    said = f"{mid:.1f} m from its own GPS (95% within {high:.1f} m), length {ratio:.2f} of the GPS track"
    if mid > typical or high > worst or not 0.85 < ratio < 1.15:
        raise ValueError("map refused, it does not follow its photos' GPS: " + said)
    return said


def can_salvage(track, points, fps, typical=8.0):
    """True when the overall scale & median are sound even if a broken stretch failed check(); safe to salvage clean tiles."""
    try:
        d, ratio = errors(track, points, fps)
    except ValueError:
        return False
    mid = d[len(d) // 2]
    return mid <= typical and 0.85 < ratio < 1.15


def _gps_line_fn(points, gap=60.0):
    kx = 111320 * math.cos(math.radians(points[0][0]))
    flat = [(lo * kx, la * 110574) for la, lo in points]
    segs = [(a, b) for a, b in zip(flat, flat[1:]) if math.dist(a, b) < gap]
    segs += [(p, p) for p in flat]

    def off_line(x, y):
        best = float("inf")
        for (ax, ay), (bx, by) in segs:
            dx, dy = bx - ax, by - ay
            denom = dx * dx + dy * dy
            t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / denom)) if denom > 1e-9 else 0.0
            best = min(best, math.hypot(ax + t * dx - x, ay + t * dy - y))
        return best

    return kx, off_line


def _tile_metrics(path, kx, off_line):
    raw = path.read_bytes()
    n = struct.unpack_from("<I", raw, 8)[0]
    lat, lon, _, mx, my, _ = struct.unpack_from("<6d", raw, 24)
    ckx = 111320 * math.cos(math.radians(lat))
    dists, zs = [], []
    for i in range(n):
        tx, ty, tz = struct.unpack_from("<f12xf12xf", raw, 96 + i * 64 + 12)
        cla = lat + (ty + my) / 110574
        clo = lon + (tx + mx) / ckx
        dists.append(off_line(clo * kx, cla * 110574))
        zs.append(tz)
    worst_dz = max((abs(b - a) for a, b in zip(zs, zs[1:])), default=0.0)
    return dists, worst_dz


def salvage_tiles(tile_dir, points, typical=6.0, max_err=15.0, max_z_jump=10.0, gap=60.0):
    """Per-tile strict filter for partially drifted drives: drop any .cbin tile whose median > typical, max view > max_err, or Z jump > max_z_jump."""
    tiles = sorted(Path(tile_dir).glob("*.cbin"))
    if not tiles:
        raise ValueError("map refused, no .cbin tiles were exported")
    kx, off_line = _gps_line_fn(points, gap=gap)
    kept, dropped = 0, 0
    for path in tiles:
        dists, worst_dz = _tile_metrics(path, kx, off_line)
        if not dists:
            path.unlink()
            dropped += 1
            continue
        sd = sorted(dists)
        if sd[len(sd) // 2] <= typical and sd[-1] <= max_err and worst_dz <= max_z_jump:
            kept += 1
        else:
            path.unlink()
            dropped += 1
    if kept == 0:
        raise ValueError(f"tiles refused after salvage: all {dropped} tiles drifted or jumped")
    return f"salvaged {kept}/{kept + dropped} clean tiles (dropped {dropped} drifted/jumpy)"


def check_tiles(tile_dir, points, typical=8.0, worst=20.0, max_z_jump=10.0, gap=60.0):
    """Final gate on the exported .cbin tiles (after BA & packing): refuse if cameras drifted off the GPS track or jumped vertically."""
    tiles = sorted(Path(tile_dir).glob("*.cbin"))
    if not tiles:
        raise ValueError("map refused, no .cbin tiles were exported")
    kx, off_line = _gps_line_fn(points, gap=gap)

    dists, worst_dz = [], 0.0
    for path in tiles:
        td, dz = _tile_metrics(path, kx, off_line)
        dists.extend(td)
        worst_dz = max(worst_dz, dz)

    if not dists:
        raise ValueError("tiles refused after packing: tiles hold no views")
    dists.sort()
    mid, high = dists[len(dists) // 2], dists[int(0.95 * (len(dists) - 1))]
    said = f"{len(tiles)} tiles ({len(dists)} views), {mid:.1f} m from GPS line (95% within {high:.1f} m, max Z jump {worst_dz:.1f} m)"
    if mid > typical or high > worst or worst_dz > max_z_jump:
        raise ValueError("tiles refused after packing: " + said)
    return said

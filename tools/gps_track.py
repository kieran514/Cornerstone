"""The source's own GPS for a street made from open photos: given to the mapper, then used to check the finished map.

A Mapillary, Panoramax or KartaView photo has its own position. Placing a street from the first photo alone can put it hundreds of
metres off, or give it the wrong length, so run_video.py gets all of them (--gps FILE --gps-same-clock) and a street that still
disagrees with them is refused."""
import csv
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

START = datetime(2020, 1, 1, tzinfo=timezone.utc)  # any time will do: the video gets the same one, so both clocks agree
FFMPEG = ["-metadata", "creation_time=" + START.strftime("%Y-%m-%dT%H:%M:%SZ")]


def write(points, fps, path):
    """points: (lat, lon) of every photo of the video, in order."""
    rows = "".join(f'<trkpt lat="{la:.7f}" lon="{lo:.7f}"><time>{(START + timedelta(seconds=i / fps)).isoformat()}</time></trkpt>' for i, (la, lo) in enumerate(points))
    Path(path).write_text(f'<gpx version="1.1"><trk><trkseg>{rows}</trkseg></trk></gpx>')


def errors(track, points, fps):
    """Metres between the map's camera path (track.csv, 10 rows a second) and each photo's GPS, and map length / GPS length."""
    rows = [(float(r["lat"]), float(r["lon"])) for r in csv.DictReader(Path(track).open())]
    kx = 111195 * math.cos(math.radians(points[0][0]))
    flat = lambda q: [(la * 111195, lo * kx) for la, lo in q]
    ours, gps = flat([rows[min(round(i * 10 / fps), len(rows) - 1)] for i in range(len(points))]), flat(points)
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

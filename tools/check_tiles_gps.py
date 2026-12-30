"""Are the public tiles where their photos were taken? Compares every tile made from open photos with the GPS of its source.

    MAPILLARY_TOKEN=... python tools/check_tiles_gps.py --out checked.csv [--tag mly_ab] [--takedowns names.txt]

The sources come from the credits in community_tiles/README.md. Panoramax and KartaView need no token; without one, Mapillary tiles are
skipped and counted. The token goes in a request header, so it is never in an address or an error message.
A tile is `wrong` when its cameras are typically more than --limit metres from the line its source drove. A map that is too short
but on the right road is not noticed, so `ok` means no error was found."""
import argparse
import concurrent.futures as cf
import csv
import json
import math
import os
import re
import struct
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CDN = "https://tiles.kieransaunders.com/"


def get(url, token=None, tries=5):
    h = {"User-Agent": "cornerstone-check/1.0"} | ({"Authorization": f"OAuth {token}"} if token else {})
    for n in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=40) as r: return r.read()
        except (urllib.error.URLError, TimeoutError) as e:
            if getattr(e, "code", 0) in (400, 401, 403, 404) or n == tries - 1: raise
            time.sleep(2 ** (n + 1))


def credits(text):
    """tag -> link, from the table in community_tiles/README.md"""
    return {m[1]: m[2] for m in re.finditer(r"^\| `\*\.([a-z0-9_-]+)\.cbin` .*\]\((https?://[^)\s]+)\) \|\s*$", text, re.M)}


def source_track(link, token=None, ask=get):
    """(lat, lon) of every photo of the sequence that a credit links to, in the order taken."""
    j = lambda u, t=None: json.loads(ask(u, t))
    if m := re.search(r"mapillary\.com/.*pKey=(\d+)", link):
        g = "https://graph.mapillary.com/"; seq = j(f"{g}{m[1]}?fields=sequence", token)["sequence"]
        ids = [x["id"] for x in j(f"{g}image_ids?sequence_id={seq}", token)["data"]]; rows = []
        for k in range(0, len(ids), 50): rows += j(f"{g}images?image_ids={','.join(ids[k:k + 50])}&fields=captured_at,computed_geometry,geometry", token)["data"]
        q = [(x.get("captured_at", 0), (x.get("computed_geometry") or x.get("geometry") or {}).get("coordinates")) for x in rows]
        return [(c[1], c[0]) for _, c in sorted(q, key=lambda v: v[0]) if c]
    if m := re.search(r"pic=([0-9a-f-]{36})", link):
        g = "https://api.panoramax.xyz/api/"; col = j(f'{g}search?ids={m[1]}')["features"][0]["collection"]; url, rows = f"{g}collections/{col}/items?limit=1000", []
        while url and len(rows) < 20000: d = j(url); rows += d["features"]; url = next((x["href"] for x in d.get("links", []) if x.get("rel") == "next"), None)
        rows.sort(key=lambda x: x["properties"]["datetime"]); return [tuple(x["geometry"]["coordinates"][1::-1]) for x in rows]
    if m := re.search(r"kartaview\.org/details/(\d+)", link):
        from fetch_open_streets import kartaview_photos
        rows = sorted(kartaview_photos(m[1], lambda u: json.loads(ask(u))), key=lambda p: int(p["sequenceIndex"])); return [(float(p["lat"]), float(p["lng"])) for p in rows]
    raise ValueError(f"unknown source {link}")


def cameras(raw):
    """(lat, lon) of a tile's cameras."""
    n = struct.unpack_from("<I", raw, 8)[0]; lat, lon, _, mx, my, _ = struct.unpack_from("<6d", raw, 24)
    c = np.frombuffer(raw, "<f4", n * 16, 96).reshape(n, 4, 4)[:, :2, 3]
    return np.c_[lat + (c[:, 1] + my) / 110574, lon + (c[:, 0] + mx) / (111320 * math.cos(math.radians(lat)))]


def off_line(cams, track, gap=60.0):
    """Metres from each camera to the line through the source's photos. Gaps in the source are not bridged."""
    k = np.array([110574, 111320 * math.cos(math.radians(cams[0, 0]))]); a, p = cams * k, np.array(track, float) * k; u, v = p[:-1], p[1:]
    keep = np.linalg.norm(v - u, axis=1) < gap; u, v = np.r_[u[keep], p], np.r_[v[keep], p]; d = v - u; n = np.maximum((d**2).sum(1), 1e-9)
    return np.array([np.linalg.norm(u + np.clip(((q - u) * d).sum(1) / n, 0, 1)[:, None] * d - q, axis=1).min() for q in a])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--credits", type=Path, default=ROOT / "community_tiles/README.md"); ap.add_argument("--tag", default="", help="only tags that start with this")
    ap.add_argument("--tiles", type=Path, help="a folder of .cbin files to check instead of the live ones"); ap.add_argument("--limit", type=float, default=8.0)
    ap.add_argument("--out", type=Path, default=Path("checked.csv")); ap.add_argument("--takedowns", type=Path, help="write the wrong tiles' names here, in the form .github/takedowns.txt uses")
    a = ap.parse_args(); token = os.environ.get("MAPILLARY_TOKEN"); links = credits(a.credits.read_text())
    if a.tiles: found = {p.name: p for p in a.tiles.rglob("*.cbin")}; read = lambda n: found[n].read_bytes()
    else: found = [f for v in json.loads(get(CDN + "index.json"))["files"].values() for f in v]; read = lambda n: get(CDN + n)
    tags = {}
    for n in sorted(found):
        if (t := n.split(".")[1]).startswith(a.tag): tags.setdefault(t, []).append(n)
    rows, skipped = [], {}

    def one(t):
        if t not in links: return "no credit row"
        if "mapillary" in links[t] and not token: return "needs MAPILLARY_TOKEN"
        try: track = source_track(links[t], token)
        except Exception as e: return f"source not answered ({type(e).__name__})"
        if len(track) < 2: return "source has no photos now"
        out = []
        for n in tags[t]: d = off_line(cameras(read(n)), track); out.append((n, "wrong" if np.median(d) > a.limit else "ok", round(float(np.median(d)), 1), round(float(d.max()), 1), len(d)))
        return out
    with cf.ThreadPoolExecutor(6) as ex:
        for t, got in zip(tags, ex.map(one, tags)):
            if isinstance(got, str): skipped[t] = got; continue
            rows += got; print(f"{t}: {sum(r[1] == 'wrong' for r in got)} of {len(got)} tiles wrong", flush=True)
    with a.out.open("w", newline="") as f: w = csv.writer(f); w.writerow(["tile", "verdict", "typical_m", "worst_m", "views"]); w.writerows(rows)
    bad = [r[0] for r in rows if r[1] == "wrong"]
    if a.takedowns: a.takedowns.write_text("".join(n + "\n" for n in bad))
    print(f"{len(rows)} tiles checked, {len(bad)} wrong. Not checked: {sum(len(tags[t]) for t in skipped)} tiles of {len(skipped)} recordings", {r: sum(v == r for v in skipped.values()) for r in set(skipped.values())})


if __name__ == "__main__":
    sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]; main()

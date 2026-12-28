"""How much of a city is on Mapillary, how much was filmed from a car, and how long it would take to map here.
mapillary_count.py [WEST SOUTH EAST NORTH]    asks for your Mapillary token without showing or storing it. Default box: Birmingham.
It then downloads one stretch filmed from a car (at most SCENE photos, about 200 MB) to SAVE, for a test reconstruction."""
import os
import getpass, json, math, sys, time, urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
SAVE, SCENE = (Path(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2]))) / "mapillary_birmingham"), 300
MIN_PER_KM = 7.0  # measured on the 3060: rebuild and locate 4.7, refine and pack 2, join 0.5


def varint(b, i):
    v = s = 0
    while True:
        c = b[i]; i += 1; v |= (c & 127) << s; s += 7
        if c < 128: return v, i


def fields(b):
    i = 0
    while i < len(b):
        k, i = varint(b, i); w = k & 7
        if w == 0: v, i = varint(b, i)
        elif w == 2: n, i = varint(b, i); v = b[i : i + n]; i += n
        else: n = 8 if w == 1 else 4; v = b[i : i + n]; i += n
        yield k >> 3, v


def packed(b):
    i, out = 0, []
    while i < len(b): v, i = varint(b, i); out.append(v)
    return out


def layers(tile):
    """vector tile -> {layer: (extent, [(attributes, first point)])}"""
    out = {}
    for k, v in fields(tile):
        if k != 3: continue
        name, ext, keys, vals, feats = "", 4096, [], [], []
        for a, q in fields(v):
            if a == 1: name = q.decode()
            elif a == 3: keys.append(q.decode())
            elif a == 4: f, x = next(iter(fields(q)), (0, None)); vals.append(x.decode() if f == 1 else bool(x) if f == 7 else (x >> 1) ^ -(x & 1) if f == 6 else x)
            elif a == 5: ext = q
            elif a == 2: feats.append(dict(fields(q)))
        z = lambda n: (n >> 1) ^ -(n & 1); rows = []
        for f in feats: t, g = packed(f.get(2, b"")), packed(f.get(4, b"")); rows.append(({keys[a]: vals[b] for a, b in zip(t[::2], t[1::2])}, (z(g[1]), z(g[2]))))
        out[name] = ext, rows
    return out


def summary(photos):
    """photos: {id: (sequence, milliseconds, lon, lat, pano)} -> kilometres by kind of travel, photos, and unique 25 m road squares by kind"""
    seq = defaultdict(list); km, n, cells, years = defaultdict(float), defaultdict(int), defaultdict(set), defaultdict(int)
    for s, t, x, y, p in photos.values(): seq[s].append((t, x, y, p))
    for q in seq.values():
        q.sort(); kx = 111320 * math.cos(math.radians(q[0][2])); d = [math.hypot((b[1] - a[1]) * kx, (b[2] - a[2]) * 111320) for a, b in zip(q, q[1:])]; dt = [(b[0] - a[0]) / 1000 for a, b in zip(q, q[1:])]; ok = [(a, b) for a, b in zip(d, dt) if a < 60 and 0 < b < 60]
        v = sorted(a / b for a, b in ok); v = v[int(len(v) * 0.75)] if v else 0; kind = "car" if v > 7 else "bicycle or slow car" if v > 2.5 else "walk"; n[kind] += len(q); km[kind] += sum(a for a, _ in ok) / 1000; years[time.gmtime(q[0][0] / 1000).tm_year] += len(q)
        for _, x, y, _ in q: cells[kind].add((int(x * kx // 25), int(y * 111320 // 25)))
    return km, n, cells, years, len(seq)


def stretches(photos, most=SCENE, least=80):
    """The best unbroken car stretches: [(score, sequence, [ids in order], metres, typical gap, year)]. Close together and recent is better; no 360 photos."""
    seq, out = defaultdict(list), []
    for i, (s, t, x, y, p) in photos.items():
        if not p: seq[s].append((t, x, y, i))
    for s, q in seq.items():
        q.sort(); run = [q[0]]
        for a, b in zip(q, q[1:] + [None]):
            d = math.hypot((b[1] - a[1]) * 111320 * math.cos(math.radians(a[2])), (b[2] - a[2]) * 111320) if b else 1e9; dt = (b[0] - a[0]) / 1000 if b else 1
            if d < 12 and 0 <= dt < 30: run.append(b); continue
            for k in range(0, len(run), most):
                r = run[k : k + most]
                if len(r) < least: continue
                g = [math.hypot((v[1] - u[1]) * 111320 * math.cos(math.radians(u[2])), (v[2] - u[2]) * 111320) for u, v in zip(r, r[1:])]; m, sec = sum(g), (r[-1][0] - r[0][0]) / 1000
                if m < 200 or sec <= 0 or m / sec < 4: continue
                gap = sorted(g)[len(g) // 2]; year = time.gmtime(r[0][0] / 1000).tm_year; out.append((len(r) / most + min(year - 2014, 12) / 12 - gap / 6, s, [v[3] for v in r], m, gap, year))
            run = [b]
    return sorted(out, reverse=True)


def fetch(ids, key, to):
    """photos (2,048 pixels wide) as 000000.jpg ... and what Mapillary knows about each"""
    (to / "photos").mkdir(parents=True, exist_ok=True); want = "id,captured_at,sequence,geometry,computed_geometry,computed_altitude,computed_rotation,camera_type,camera_parameters,make,model,width,height,thumb_2048_url"

    def one(a):
        n, i = a
        for k in range(4):
            try:
                r = json.loads(urllib.request.urlopen(urllib.request.Request(f"https://graph.mapillary.com/{i}?fields={want}", headers={"Authorization": f"OAuth {key}"}), timeout=60).read()); b = urllib.request.urlopen(r.pop("thumb_2048_url"), timeout=60).read(); (to / "photos" / f"{n:06d}.jpg").write_bytes(b); return dict(r, file=f"{n:06d}.jpg"), len(b)
            except Exception as err: why = getattr(err, "code", type(err).__name__); time.sleep(2 * k + 1)
        return dict(id=i, failed=str(why)), 0
    with ThreadPoolExecutor(6) as pool: R = list(pool.map(one, enumerate(ids)))
    (to / "info.json").write_text(json.dumps([r for r, _ in R])); return sum(b > 0 for _, b in R), sum(b for _, b in R)


if __name__ == "__main__":
    w, s, e, n = map(float, sys.argv[1:5]) if len(sys.argv) > 4 else (-2.034, 52.381, -1.729, 52.609); Z = 14; tx = lambda lon: int((lon + 180) / 360 * 2**Z); ty = lambda lat: int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * 2**Z)
    T = [(x, y) for x in range(tx(w), tx(e) + 1) for y in range(ty(n), ty(s) + 1)]; key = getpass.getpass("Mapillary token (hidden): ").strip(); photos = {}

    def get(xy):
        for k in range(4):
            try: return xy, urllib.request.urlopen(f"https://tiles.mapillary.com/maps/vtp/mly1_public/2/{Z}/{xy[0]}/{xy[1]}?access_token={key}", timeout=60).read()
            except Exception as err: why = getattr(err, "code", type(err).__name__); time.sleep(2 * k + 1)
        return xy, why
    with ThreadPoolExecutor(6) as pool:
        for i, ((x, y), b) in enumerate(pool.map(get, T)):
            print(f"\r{i + 1} of {len(T)} tiles, {len(photos):,} photos", end="", flush=True)
            if not isinstance(b, bytes): print(f"\ntile failed: {b}"); continue
            ext, rows = layers(b).get("image", (4096, []))
            for a, (u, v) in rows: lon = (x + u / ext) / 2**Z * 360 - 180; lat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * (y + v / ext) / 2**Z)))); photos[a["id"]] = a.get("sequence_id"), a.get("captured_at", 0), lon, lat, a.get("is_pano", False)
    print(); km, num, cells, years, ns = summary(photos); print(f"{len(photos):,} photos in {ns:,} recordings")
    for k in sorted(num, key=num.get, reverse=True): u = len(cells[k]) * 0.025; print(f"{k:20s} {num[k]:9,} photos, {km[k]:7,.0f} km filmed, roughly {u:5,.0f} km of different road, about {u * MIN_PER_KM / 60 / 24:.1f} days on the 3060")
    print("by year:", dict(sorted(years.items())))
    best = stretches(photos)
    if not best: sys.exit("no unbroken car stretch long enough to test")
    print(f"{len(best)} car stretches could be tried"); _, s, ids, m, gap, year = best[0]; to = SAVE / str(s); print(f"downloading the best: {len(ids)} photos over {m:.0f} m, {gap:.1f} m apart, {year}", flush=True); (SAVE).mkdir(parents=True, exist_ok=True); (SAVE / "stretches.json").write_text(json.dumps(best[:200])); n, b = fetch(ids, key, to); print(f"{n} of {len(ids)} photos, {b/1e6:.0f} MB, in {to}" + ("" if n == len(ids) else "  (some failed)"))

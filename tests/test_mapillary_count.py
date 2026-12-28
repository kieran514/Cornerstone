import sys; sys.path.insert(0, "tools")
from mapillary_count import layers, stretches, summary


def num(v):
    o = b""
    while v > 127: o += bytes([v & 127 | 128]); v >>= 7
    return o + bytes([v])


def part(k, b): return num(k << 3 | 2) + num(len(b)) + b


def test_tile_is_read_back():
    zig = lambda n: n * 2 if n >= 0 else -n * 2 - 1
    feat = part(2, num(0) + num(0) + num(1) + num(1)) + num(3 << 3) + num(1) + part(4, num(9) + num(zig(2000)) + num(zig(-30)))
    lay = part(1, b"image") + part(2, feat) + part(3, b"id") + part(3, b"sequence_id") + part(4, num(4 << 3) + num(123456789012)) + part(4, part(1, b"abc")) + num(5 << 3) + num(4096)
    assert layers(part(3, lay)) == {"image": (4096, [({"id": 123456789012, "sequence_id": "abc"}, (2000, -30))])}


def test_car_and_walk_are_told_apart():
    step = lambda m: m / 111320
    P = {i: ("car", i * 1000, 0.0, i * step(12), False) for i in range(101)} | {1000 + i: ("walk", i * 1000, 1.0, i * step(1.3), False) for i in range(101)}
    km, n, cells, years, ns = summary(P); assert ns == 2 and n == {"car": 101, "walk": 101} and abs(km["car"] - 1.2) < 0.01 and abs(km["walk"] - 0.13) < 0.01 and 47 <= len(cells["car"]) <= 50


def test_two_drives_on_one_road_count_once():
    P = {(k, i): (k, i * 1000, 0.0, i * 12 / 111320, False) for k in "ab" for i in range(101)}
    km, _, cells, _, _ = summary(P); assert abs(km["car"] - 2.4) < 0.01 and len(cells["car"]) <= 50


def test_best_stretch_is_a_close_unbroken_car_drive():
    m = 1 / 111320; drive = lambda k, gap, n, sec=0.5, t0=1.6e12, pano=False: {(k, i): (k, t0 + i * sec * 1000, 0.0, i * gap * m, pano) for i in range(n)}
    P = drive("close", 4, 200) | drive("sparse", 11, 200, 1) | drive("walk", 1.3, 200, 1) | drive("pano", 4, 200, pano=True) | drive("short", 4, 40)
    got = stretches(P); assert [g[1] for g in got] == ["close", "sparse"] and [i for _, i in got[0][2]] == list(range(200))


def test_a_gap_splits_a_drive():
    m = 1 / 111320; P = {i: ("a", 1.6e12 + i * 500, 0.0, (i * 4 + (300 if i >= 100 else 0)) * m, False) for i in range(220)}
    assert sorted(len(g[2]) for g in stretches(P)) == [100, 120]

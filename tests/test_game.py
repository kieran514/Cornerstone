"""The rules of the game (Game.swift), compiled for Linux, and the word list. Skipped without a Swift compiler (SWIFTC)."""
import json, math, os, shutil, struct, subprocess, sys
from pathlib import Path
import numpy as np, pytest
from conftest import ROOT
sys.path += [str(ROOT / "tools"), str(ROOT / "vps")]
import s2, strings
C = os.environ.get("SWIFTC") or shutil.which("swiftc") or str(ROOT.parent / "iosbuild/swift/usr/bin/swiftc"); S = ROOT / "ios/Sources/CornerstoneLive"
swift = pytest.mark.skipif(not Path(C).exists(), reason="no Swift compiler")


@pytest.fixture(scope="session")
def game(tmp_path_factory):
    d = tmp_path_factory.mktemp("game"); subprocess.run([C, "-O", *(str(S / f"{f}.swift") for f in ("Game", "Strings", "Fusion", "LocalVPSEngine")), str(ROOT / "ios/test/game/main.swift"), "-o", str(d / "game"), "-module-cache-path", str(d / "cache")], check=True, capture_output=True)
    return lambda *lines: subprocess.run([str(d / "game")], input="\n".join(lines) + "\n", capture_output=True, text=True, check=True).stdout.splitlines()


CITIES = [(51.5, -0.12), (40.7, -74), (-33.9, 151.2), (35.7, 139.7), (-1.29, 36.8), (64.1, -21.9), (-54.8, -68.3), (0.0004, 0.0003), (1.35, 103.8), (-17.8, 179.999), (78.2, 15.6), (19.4, -99.1)]


@swift
def test_squares_are_the_maps_squares_everywhere(game):  # every face of the cube, both hemispheres and the date line
    rng = np.random.default_rng(1); at = CITIES + [(math.degrees(math.asin(a)), b) for a, b in zip(rng.uniform(-.99, .99, 300), rng.uniform(-180, 180, 300))]
    got = game(*(f"at {a} {b}" for a, b in at)); want = [s2.token(s2.cell(a, b, 16)) for a, b in at]; assert got == want
    for tok, line in zip(want, game(*(f"corners {t}" for t in want))): assert np.allclose(np.array(line.split(), float).reshape(4, 2), s2.corners(s2.number(tok)), atol=1e-9)
    mid = [tuple(map(float, l.split())) for l in game(*(f"centre {t}" for t in want))]; assert [s2.token(s2.cell(a, b, 16)) for a, b in mid] == want
    assert game("corners zz", "corners X", "centre ffffffffffffffff") == ["", "", "none"]


@swift
def test_walking_lights_and_the_camera_anchors(game):
    assert game("step a 0 d", "step a 0 d", "step a 1 d", "step a 0 d", "step b 1 d") == ["lit", "none", "anchored", "none", "anchored"]
    j = json.loads(game("step a 0 d", "step b 1 d", "finish 1500 1 8 3", )[-1]); assert j["lit"] == {"a": 1, "b": 2} and j["days"]["d"]["squares"] == 2 and j["days"]["d"]["locks"] == 1 and j["waiting"]["gold"] and j["worst"] == 8
    assert "waiting" not in json.loads(game("finish 24 0 0 1")[0])


@swift
def test_only_walking_counts(game): assert game("counts 5 1.4", "counts 5 9", "counts 80 1", "counts 0 1", "counts 5 -1") == ["true", "false", "false", "false", "true"]
@swift
def test_the_day_is_the_players_own(game): assert game("day 1798588800 Pacific/Auckland", "day 1798588800 America/Los_Angeles") == ["2026-12-30", "2026-12-29"]


@swift
@pytest.mark.parametrize("a,b", CITIES)
def test_arrows_lead_to_the_nearest_dark_square(game, a, b):
    here = game(f"at {a} {b}")[0]; first = game(f"next {a} {b}")[0]; second = game(f"next {a} {b} {first}")[0]; assert first == here and second != first
    mid = np.array(game(f"centre {second}")[0].split(), float); assert math.hypot((mid[0] - a) * 111195, ((mid[1] - b + 180) % 360 - 180) * 111195 * math.cos(math.radians(a))) < 420


@swift
def test_a_pile_stands_only_if_it_would(game):
    assert game("falls 0 1 .3", "falls 0 1 .3 .3 .9 .3", "falls 0 1 .3 .6 .9 .3", "falls 0 1 .3 .4 .9 .3 .8 .8 .3") == ["-1", "-1", "1", "1"]  # the last: each step is fine, together they lean too far
    assert game("pile 0", "pile 3", "pile 9", "pile 10", "pile 20") == ["", "0 1 2", "0 1 2 3 4 5 6 7 8", "9", "18 19"]
    w = [float(game(f"shape 1 5 {i}")[0].split()[0]) for i in range(9)]; assert w == sorted(w, reverse=True) and w[-1] >= .24


@swift
@pytest.mark.parametrize("tile", sorted((ROOT / "community_tiles").glob("*/*.cbin")), ids=lambda p: p.stem)
def test_keystones_are_never_in_the_sky(game, tile):  # on the real public tiles
    a = game(f"key {tile}", f"key {tile}"); assert a[0] == a[1]
    if a[0] == "none": return
    k = np.array(a[0].split(), float); r = tile.read_bytes(); n, step = struct.unpack_from("<4s2I", r, 0)[2], struct.unpack_from("<f", r, 72)[0]; c = np.frombuffer(r, "<f4", n * 16, 96).reshape(n, 4, 4)[:, :3, 3]
    d = np.hypot(*(c[:, :2] - k[:2]).T); i = d.argmin(); assert 4 < d[i] < 20 and 1 < k[2] - (c[i, 2] - 1.4) < 3.2 and abs(math.degrees(math.atan2(k[2] - c[i, 2], d[i]))) < 20  # seen almost level


@swift
def test_arrows_or_the_edge(game):
    assert game("side 10 0 24", "side 90 0 24", "side 270 0 24", "side 5 355 24", "side 300 20 24") == ["0", "1", "-1", "0", "-1"]
    m = 1 / 111195; p = np.array(game(f"ahead 0 {3 * m} 14 0 0 {100 * m} 0 {100 * m} {100 * m}")[0].split(), float) / m; assert np.allclose(p, [14, 0], atol=.1)
    p = np.array(game(f"ahead {95 * m} 0 14 0 0 {100 * m} 0 {100 * m} {100 * m}")[0].split(), float) / m; assert np.allclose(p, [100, 9], atol=.1)
    assert game("ahead 0 0 14 1 2", "ahead 0 0 14") == ["1.0 2.0", "none"]


@swift
def test_a_place_is_drawn_where_it_stands(game):  # the way back from the map to the phone's own axes
    turn = .7; k = (111229.0, 71695.8); c, s = math.cos(turn), math.sin(turn); go = lambda e, n: (c * e + s * n + 7, -s * e + c * n - 3); lines = []
    for i in range(40): a, b = go(0, i); lines += [f"V {i} {a} {b} .5 {turn}", f"P {50 + i / k[0]:.9f} 1 101.5 0 80 {a} {b} .5 {turn}"]
    a, b, up = map(float, game(*lines, f"place {50 + 45 / k[0]:.9f} {1 + 8 / k[1]:.9f} 103")[-1].split()); assert np.hypot(*np.subtract((a, b), go(8, 45))) < .1 and abs(up - 2) < .05
    assert game("place 50 1 0") == ["none"]


@swift
def test_what_went_wrong_is_told_apart(game):
    said = {"1 1 Matched locally, 60 corners": "sure", "1 0 Match unsure (local)": "unsure", "0 0 Street not recognised (local)": "miss", "0 0 This area isn't mapped yet": "unmapped", "0 0 Map download failed": "offline", "0 0 Add DINOv2Look": "models", "0 0 ALIKED CoreML inference failed": "broken"}
    assert game(*(f"outcome {k}" for k in said)) == list(said.values()); runner = (S / "LocalVPSRunner.swift").read_text(); assert all(w in runner for w in ("This area isn't mapped", "Map download failed", "Add DINOv2Look"))


@swift
def test_a_report_says_what_fails_and_nothing_about_who(game):
    out = game("saw miss 4870a4abd 3f9a1c20 0 300 10", "saw sure 4870a4abd 3f9a1c20 0 200 12.6", "saw sure 4870a4abd 3f9a1c20 1 400 30", "saw unmapped 48aa - 0 5 40", "saw sure 48aa - 0 5 41", "report", "report"); r = json.loads(out[5])
    assert r["cells"] == [{"cell": "4870a4abd", "map": "3f9a1c20", "light": "dark", "asked": 1, "sure": 1, "unsure": 0, "ms": 400, "first": 0}, {"cell": "4870a4abd", "map": "3f9a1c20", "light": "day", "asked": 2, "sure": 1, "unsure": 0, "ms": 300, "first": 3}]
    assert r["fails"] == {"unmapped": 1} and set(r) == {"v", "app", "phone", "day", "cells", "fails"} and "48aa" not in out[5] and out[6] == "none"


@swift
def test_a_very_long_walk_is_sent_in_parts(game):
    out = game(*(f"saw sure cell{i:03d} m 0 200 {i}" for i in range(130)), "saw offline x m 0 1 200", "report")[-1].split("|"); r = [json.loads(x) for x in out]
    assert [len(x["cells"]) for x in r] == [60, 60, 10] and [x["fails"] for x in r] == [{"offline": 1}, {}, {}] and len({c["cell"] for x in r for c in x["cells"]}) == 130

@swift
def test_every_phone_gets_words(game):
    ask = {"fr-CA": "fr", "zh-Hant-TW": "zh-Hant", "zh-TW": "zh-Hant", "zh-Hans-SG": "zh-Hans", "zh": "zh-Hans", "iw-IL": "he", "pt-BR,en": "pt", "sw-KE,fr-FR": "fr", "sw-KE": "en", "in": "id"}
    assert game(*(f"words {k}" for k in ask)) == list(ask.values()); assert game("text gps_off de", "text gps_off xx", "text nothing de") == ["GPS liegt 7 m daneben", "GPS is off by 7 m", "nothing"]


def test_words_are_complete_and_built(tmp_path):
    keys, d = strings.load(); assert len(d) >= 21; made = (S / "Strings.swift").read_text()
    for w in d.values(): assert all(json.dumps(x, ensure_ascii=False) in made for x in w), "run python tools/strings.py"

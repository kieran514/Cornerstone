"""Every row of the "what we find -> action" table, on a made-up straight street."""
import sys
from pathlib import Path
import numpy as np, pytest
sys.path[:0] = [str(Path(__file__).resolve().parent.parent)]
from vps.keep_map import decide, plan, smooth, wins
VIEWS = np.array([[0, y, 0, 100, 250] for y in range(0, 1000, 5)], float); NONE = np.zeros((0, 8))


def seen(y=500, x=0, yaw=0, light=100, sharp=250, drive=9, day=9, corners=0): return np.array([x, y, yaw, light, sharp, drive, day, corners], float)


def failed(*days, **k): return np.array([seen(drive=i + 1, day=d, **k) for i, d in enumerate(days)])


@pytest.mark.parametrize("name,photo,visits,action", [
    ("no map there", seen(x=300, corners=0), NONE, "map"), ("only the other direction", seen(yaw=180), NONE, "map"), ("place unknown: never map on that alone", seen(x=np.nan), NONE, "place"),
    ("matches well", seen(corners=80), NONE, "skip"),
    ("first failure", seen(), NONE, "watch"), ("second drive to fail", seen(), failed(1), "watch"), ("third drive to fail", seen(), failed(1, 5), "remap"),
    ("three failures on one day: roadworks or a jam", seen(day=1), failed(1, 1), "watch"), ("matched since the failures", seen(), np.r_[failed(1, 2), [seen(drive=5, day=6, corners=60)]], "watch"),
    ("failed again after the last success", seen(), np.r_[[seen(drive=5, day=1, corners=60)], failed(3, 4)], "remap"),
    ("night cannot judge a day map", seen(light=20), failed(1, 2, 3), "skip"), ("failures at night do not count", seen(), failed(1, 2, 3, light=20), "watch"), ("fogged windscreen cannot judge", seen(sharp=50), failed(1, 2), "skip"),
    ("the same drive asked again is one voice", seen(drive=1), failed(1), "watch"), ("failures on the other carriageway do not count", seen(), failed(1, 2, yaw=180), "watch"),
    ("earlier drives were asked 24 m further on", seen(), failed(1, 5, y=524), "remap"),
    ("clearly better footage", seen(corners=80, sharp=500), NONE, "replace"), ("a little better", seen(corners=80, sharp=300), NONE, "skip"), ("sharp but dark", seen(corners=80, sharp=500, light=40), NONE, "skip")])
def test_table(name, photo, visits, action): assert decide(photo, VIEWS, visits) == action


def test_a_drive_becomes_stretches_and_blips_are_absorbed():
    P = np.array([seen(y=y, corners=0 if y in (200, 500) or 600 <= y < 800 else 90) for y in range(0, 1000, 20)] + [seen(y=y) for y in range(1000, 1300, 20)]); W = plan(P, VIEWS, np.concatenate([failed(1, 5, y=y) for y in range(600, 800, 20)]))
    assert [w[2] for w in W] == ["skip", "remap", "skip", "map"] and abs(W[1][0] - 590) < 21 and abs(W[1][1] - 790) < 21 and W[0][0] == 0 and W[-1][1] == 1280 and all(a[1] == b[0] for a, b in zip(W[:-1], W[1:]))


def test_smoothing_never_loses_road():
    r = np.random.default_rng(0)
    for _ in range(50): go = np.cumsum(r.uniform(5, 30, 40)); S = smooth(go, list(r.choice(["map", "skip", "remap"], 40))); assert S[0][0] == go[0] and S[-1][1] == go[-1] and all(a[1] == b[0] and a[2] != b[2] for a, b in zip(S[:-1], S[1:]))


def test_the_old_map_goes_only_if_the_new_one_wins():
    old = np.array([[30, 2.0]] * 15 + [[0, np.nan]] * 10); assert wins(old, np.array([[60, 1.8]] * 25)) and not wins(old, old) and not wins(old, np.array([[60, 5.0]] * 25)) and not wins(old[:10], old[:10])

"""Deciding what is already mapped, on made-up answers."""
import sys
from pathlib import Path
import numpy as np
sys.path[:0] = [str(Path(__file__).resolve().parent.parent)]
from vps.seen_before import believable, stretches
T = np.arange(0, 200, 2.0)


def pieces(keep): return [(a, b, bool(k)) for a, b, k in stretches(T, keep)]


def whole(P):  # end to end, no stretch lost
    assert P[0][0] == T[0] and P[-1][1] == T[-1] and all(a[1] == b[0] for a, b in zip(P[:-1], P[1:])) and all(b > a for a, b, _ in P)


def test_a_known_street_is_not_mapped_again_even_with_a_few_misses():
    k = np.ones(100, bool); k[[0, 20, 21, 22, 60, 99]] = False; P = pieces(k); whole(P); assert [p[2] for p in P] == [True]


def test_an_unknown_street_is_mapped_whole(): assert pieces(np.zeros(100, bool)) == [(0.0, 198.0, False)]


def test_only_the_new_middle_is_mapped_with_an_overlap():
    k = np.ones(100, bool); k[40:70] = False; P = pieces(k); whole(P); assert [p[2] for p in P] == [True, False, True]; a, b, _ = P[1]; assert 70 <= a < 78 and 140 < b <= 148


def test_new_start_and_new_end():
    k = np.zeros(100, bool); k[30:70] = True; P = pieces(k); whole(P); assert [p[2] for p in P] == [False, True, False]


def test_one_lucky_answer_does_not_make_a_street_known():
    k = np.zeros(100, bool); k[50] = True; assert [p[2] for p in pieces(k)] == [False]


def test_an_impossible_jump_is_dropped():
    xy = np.c_[T * 10.0, 0 * T]; xy[33] += [0, 900]; sure = np.ones(100, bool); sure[10] = False; k = believable(T, xy, sure); assert not k[33] and not k[10] and k.sum() == 98
    assert believable(T, xy, np.zeros(100, bool)).sum() == 0


def test_a_missed_photo_is_put_between_its_neighbours_but_not_across_a_long_gap():
    from vps.seen_before import between
    t = np.arange(6) * 2.0; xy = np.array([[0, 0], [9, 9], [20, 0], [9, 9], [9, 9], [500, 0.0]]); k = np.array([1, 0, 1, 0, 0, 1], bool); p, y = between(t, xy, np.array([350, 0, 10, 0, 0, 10.0]), k)
    assert np.allclose(p[1], [10, 0]) and abs((y[1] + 180) % 360 - 180) < 1e-6 and np.isnan(p[3:5]).all()

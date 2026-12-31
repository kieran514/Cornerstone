"""tools/splat/local_ba.py follows corners back only if the way there was fine. That changes nothing as long as OpenCV follows each corner on its own."""
import cv2
import numpy as np
import pytest


@pytest.mark.parametrize("window, levels", [(31, 3), (21, 1), (11, 0)])  # the settings of the three rounds
def test_a_corner_is_followed_the_same_with_and_without_the_others(window, levels):
    rng = np.random.RandomState(0)
    a = cv2.normalize(cv2.GaussianBlur(rng.rand(300, 400).astype(np.float32), (0, 0), 2), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    b = np.roll(a, (2, 3), (0, 1))
    p = cv2.goodFeaturesToTrack(a, 400, 0.01, 6)[:, 0]
    start = p + rng.uniform(-4, 8, p.shape).astype(np.float32)  # some start too far off and get lost
    opt = dict(winSize=(window, window), maxLevel=levels, criteria=(3, 30, 0.01), flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    q, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, p.copy(), start.copy(), **opt)
    some = rng.rand(len(p)) < 0.4
    q2, ok2, _ = cv2.calcOpticalFlowPyrLK(a, b, p[some].copy(), start[some].copy(), **opt)
    assert np.array_equal(ok[some], ok2)
    assert np.array_equal(q[some][ok2[:, 0] > 0], q2[ok2[:, 0] > 0])

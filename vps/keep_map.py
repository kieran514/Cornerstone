"""What to do with a new drive over streets that may already be mapped. One answer per photo, then smoothed into stretches:
map      no saved view here facing this way
skip     the photo matches the map (or cannot judge it: other light, blurred)
watch    it should have matched and did not, but too few drives say so yet
remap    CHANGED drives on at least two days, in light like the map's, all failed here since the last success: the street has changed
place    nothing says where the photo was taken: find the route first (refilter_anchored.py), then ask again
replace  it matches, and the new footage is clearly better; the old map is only dropped once `wins` says the new one is better
Every drive leaves its visits (place, heading, light, sharpness, day, matched or not) in visits.npz beside the map, so later drives can be compared with it."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import numpy as np
NEAR, FACING, SURE = 15.0, 45.0, 20  # metres and degrees from a saved view within which a photo ought to match; agreeing corners of a sure answer
SPREAD = 30.0  # metres: earlier visits this close speak about the same spot (drives are asked every 20 to 30 m)
LIGHT, BLUR, BETTER, BURNT = 0.5, 0.6, 1.6, 170  # doublings of brightness still alike; share of the map's sharpness needed to judge it; times sharper that is clearly better; too bright to be better
CHANGED, LEAST = 3, 40.0  # drives that must fail; metres: no shorter stretch gets an answer of its own
FIELDS = ("x", "y", "yaw", "light", "sharp", "drive", "day", "corners")  # one visit


def photo_quality(im):
    """(brightness, sharpness) at one size, sky and bonnet left out so clouds and dashboards do not count"""
    import cv2
    g = cv2.cvtColor(cv2.resize(im, (640, 360), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)[120:320]; return float(g.mean()), float(cv2.Laplacian(g, cv2.CV_64F).var())


def near(v, x, y, yaw, far=NEAR): return (np.hypot(v[:, 0] - x, v[:, 1] - y) < far) & (np.abs((v[:, 2] - yaw + 180) % 360 - 180) < FACING)


def alike(light, other): return np.abs(np.log2(np.maximum(light, 1) / np.maximum(other, 1))) < LIGHT


def decide(p, views, visits):
    """p: this photo's visit (FIELDS; x is nan if nothing says where it was taken). views: (n, 5) saved views as x, y, yaw, light, sharp. visits: earlier ones, FIELDS."""
    x, y, yaw, light, sharp, drive, day, corners = p
    if not np.isfinite(x): return "place"
    v = views[near(views, x, y, yaw)]
    if not len(v): return "map"
    lit, crisp = np.median(v[:, 3]), np.median(v[:, 4])
    if corners >= SURE: return "replace" if sharp > BETTER * crisp and 2**-LIGHT * lit < light < BURNT else "skip"
    if not alike(light, lit) or sharp < BLUR * crisp: return "skip"
    e = visits[near(visits, x, y, yaw, SPREAD) & (visits[:, 5] != drive)] if len(visits) else visits; e = e[alike(e[:, 3], lit) & (e[:, 4] >= BLUR * crisp)] if len(e) else e
    if len(e) and (e[:, 7] >= SURE).any(): e = e[e[:, 6] > e[e[:, 7] >= SURE, 6].max()]  # only failures on days after the last success
    return "remap" if len(set(e[:, 5])) + 1 >= CHANGED and len(set(e[:, 6]) | {day}) >= 2 else "watch"


def smooth(go, acts, least=LEAST):
    """[(from, to, action)] in metres along the drive; stretches shorter than `least` take the answer of the longer neighbour."""
    b = [0, *(i for i in range(1, len(acts)) if acts[i] != acts[i - 1]), len(acts)]; edge = np.r_[go[0], (go[1:] + go[:-1]) / 2, go[-1]]; S = [[edge[i], edge[j], acts[i]] for i, j in zip(b[:-1], b[1:])]
    while len(S) > 1:
        i = min(range(len(S)), key=lambda k: S[k][1] - S[k][0])
        if S[i][1] - S[i][0] >= least: break
        j = max((k for k in (i - 1, i + 1) if 0 <= k < len(S)), key=lambda k: S[k][1] - S[k][0]); S[j][0], S[j][1] = min(S[i][0], S[j][0]), max(S[i][1], S[j][1]); del S[i]
        for k in range(len(S) - 1, 0, -1):
            if S[k][2] == S[k - 1][2]: S[k - 1][1] = S[k][1]; del S[k]
    return [(float(a), float(b), w) for a, b, w in S]


def wins(old, new):
    """Swap maps? Both answered the same photos, taken by drives that built neither: (corners, metres off) per photo. Needs to find more, and be no less accurate."""
    a, b = old[:, 0] >= SURE, new[:, 0] >= SURE; both = a & b
    return len(old) >= 20 and b.mean() >= a.mean() + 0.05 and (not both.any() or np.median(new[both, 1]) <= 1.1 * np.median(old[both, 1]))


def plan(photos, views, visits, along=None):
    go = along if along is not None else np.r_[0, np.cumsum(np.nan_to_num(np.linalg.norm(np.diff(photos[:, :2], axis=0), axis=1)))]; return smooth(go, [decide(p, views, visits) for p in photos])

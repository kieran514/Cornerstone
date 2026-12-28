"""The drive fusion on made-up drives over one L-shaped road, where the truth is known."""
import json, sys, types
from pathlib import Path
import numpy as np, pytest
sys.path[:0] = [str(Path(__file__).resolve().parent.parent / "tools")]
pytest.importorskip("scipy")
try: import fuse_common  # noqa: F401  needs the drives' folder
except FileNotFoundError: pytest.skip("no dashcam folder on this computer", allow_module_level=True)
import fuse_solve


def road(n=120, side=0.0):
    k = np.arange(n); yaw = np.where(k < 60, 0.0, 90.0) + 3 * np.sin(k / 9); step = 6.0 * np.c_[np.sin(np.radians(yaw)), np.cos(np.radians(yaw))]; return np.r_[[[side, 0.0]], np.cumsum(step, 0)[:-1] + [side, 0]], yaw


def drive(stretch, off, share=0.9, side=0.0):
    """LoopMap's shape is right apart from a stretch; the filter's route is `off` metres too far along the road from photo 40 on."""
    z, yaw = road(side=side); d = np.diff(z, axis=0).dot([1, 1j]); turn = yaw - yaw[0]; q = d * np.exp(1j * np.radians(yaw[:-1])); path = np.r_[0, np.cumsum(q * np.exp(-1j * np.radians(turn[:-1])))]
    a = np.radians(yaw); late = np.clip((np.arange(len(z)) - 40) / 20, 0, 1)[:, None] * off; go = np.c_[np.sin(a), np.cos(a)]
    return types.SimpleNamespace(pick=np.arange(len(z)), pxy=z + late * go, pyaw=yaw, path=path, turn=turn, ruler=np.full(len(z), stretch), frame=np.arange(len(z)), share=np.full(len(z), share)), z, yaw


def link(za, ya, zb, yb, i, j, rng, wrong=0.0):
    d = za[i] - zb[j]; a = np.radians(yb[j]); return (1, i, 2, j, np.cos(a) * d[0] - np.sin(a) * d[1] + rng.normal(0, 0.1) + wrong, np.sin(a) * d[0] + np.cos(a) * d[1] + rng.normal(0, 0.1), (ya[i] - yb[j] + 180) % 360 - 180, 40)


@pytest.mark.parametrize("wrong", [0, 6])
def test_links_pull_the_drives_together(wrong):
    rng = np.random.default_rng(0); (A, za, ya), (B, zb, yb) = drive(1.0, 0.0), drive(1.03, 40.0, 0.5, side=1.5); L = [link(za, ya, zb, yb, i, i + int(rng.integers(-1, 2)), rng, 25.0 if n < wrong else 0) for n, i in enumerate(rng.permutation(np.arange(2, 118))[:50])]; L = np.array(L, float)
    P = fuse_solve.graph({1: A, 2: B}, L); ea, eb = np.linalg.norm(P[1][0] - za, axis=1), np.linalg.norm(P[2][0] - zb, axis=1); assert np.median(np.linalg.norm(fuse_solve.gaps(P, L[wrong:]), axis=1)) < 0.6
    assert np.linalg.norm(B.pxy - zb, axis=1).max() > 39; assert eb.max() < 12 and ea.max() < 12; assert np.linalg.norm((P[2][0] - P[1][0]) - (zb - za), axis=1).max() < 1.5


def test_alone_a_drive_keeps_its_route():
    A, za, _ = drive(1.0, 0.0); P = fuse_solve.graph({1: A}, np.zeros((0, 8))); assert np.linalg.norm(P[1][0] - za, axis=1).max() < 0.5


def test_a_moving_car_is_pulled_back_to_the_road_but_not_onto_its_middle():
    A, za, _ = drive(1.0, 0.0); A.pxy = A.pxy + np.where((np.arange(120) > 20) & (np.arange(120) < 45), 30.0, 5.0)[:, None] * [1, 0]
    top = za[60, 1]

    def line(z):  # the same L: north, then east
        x, y = z.T; up = abs(x) + np.maximum(y - top, 0) < abs(y - top) + np.maximum(-x, 0); return np.where(up, abs(x), abs(y - top)), np.where(up[:, None], np.c_[np.sign(x), 0 * x], np.c_[0 * x, np.sign(y - top)])
    far = lambda P: abs(P[1][0][21:45, 0]).max()
    free, held = fuse_solve.graph({1: A}, np.zeros((0, 8))), fuse_solve.graph({1: A}, np.zeros((0, 8)), road=line); assert far(held) < far(free) - 2 and np.median(abs(held[1][0][:20, 0])) > 3


def test_street_map_evidence_brings_back_a_drive_that_slid_along_the_road():
    """The map says where the turn is: evidence peaks at the true place, across the road everywhere and along it only near the turn."""
    A, za, ya = drive(1.0, 24.0); g = np.arange(-40, 41, 2.0); E = np.zeros((120, 3, 41, 41), np.float32); X, Y = np.meshgrid(g, g); a = np.radians(ya)
    for i in range(120):
        dx, dy = A.pxy[i, 0] + X - za[i, 0], A.pxy[i, 1] + Y - za[i, 1]; side, along = np.cos(a[i]) * dx - np.sin(a[i]) * dy, np.sin(a[i]) * dx + np.cos(a[i]) * dy
        E[i] = 3 * np.exp(-(side**2) / 18 - (along**2 / 18 if 55 < i < 66 else 0))
    A.evidence, A.grid, A.turns = E, g, np.array([-3.0, 0, 3.0]); none = np.zeros((0, 8)); err = lambda P: np.linalg.norm(P[1][0] - za, axis=1)
    held, free = err(fuse_solve.graph({1: A}, none, evidence=True)), err(fuse_solve.graph({1: A}, none)); distrust = err(fuse_solve.graph({1: A}, none, evidence=True, loose=4))
    assert held[50:70].max() < 2 and held.max() < free.max() - 1 and distrust.max() < 1
    A.evidence = 0 * E; P = fuse_solve.graph({1: A}, none, evidence=True); assert np.linalg.norm(P[1][0] - A.pxy, axis=1).max() < 24  # a map that says nothing must not throw the drive about


def test_no_road_pull_near_the_edge_of_the_street_map():
    ok = fuse_solve.covered(np.array([[0.0, 0], [430, 0], [470, 0], [900, 0], [540, 0]]), np.array([[0.0, 0], [950, 0]])); assert ok.tolist() == [True, True, False, True, True]

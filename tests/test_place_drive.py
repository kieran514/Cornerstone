"""Setting a refined drive back on the ground, on made-up cameras."""
import sys
from pathlib import Path
import numpy as np, pytest
sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent.parent / "tools")]
try: from vps.place_drive import bend
except FileNotFoundError: pytest.skip("no dashcam folder on this computer", allow_module_level=True)


def cameras(n=100):
    """A bending, climbing road, 4 m between photos; x right, y down, z forward."""
    a = np.radians(np.linspace(-20, 70, n)); go = np.c_[np.sin(a), np.cos(a)]; C = np.tile(np.eye(4), (n, 1, 1)); C[:, :3, 0] = np.c_[np.cos(a), -np.sin(a), 0 * a]; C[:, :3, 1] = [0, 0, -1]; C[:, :3, 2] = np.c_[go, 0 * a]
    C[:, :2, 3] = np.r_[[[0, 0]], np.cumsum(4 * go, 0)[:-1]]; C[:, 2, 3] = np.linspace(0, 8, n); return C


def test_a_turned_and_stretched_drive_comes_back():
    C = cameras(); a = np.radians(3.0); R = np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]]); B = C.copy(); B[:, :3, :3] = R @ C[:, :3, :3]; B[:, :3, 3] = 1.05 * C[:, :3, 3] @ R.T + [5, -7, 2]; f = 10 + 4 * np.arange(100); k = np.arange(0, 100, 2)
    N, s = bend(B, f, f[k], C[k, :2, 3], C[:, 2, 3]); assert np.abs(N[:, :2, 3] - C[:, :2, 3]).max() < 0.05 and np.abs(N[:, 2, 3] - C[:, 2, 3]).max() < 0.7; assert np.abs(N[:, :3, :3] - C[:, :3, :3]).max() < 0.01; assert np.allclose(s, 1 / 1.05, atol=0.005); assert np.allclose(N[:, :3, :3] @ N[:, :3, :3].transpose(0, 2, 1), np.eye(3), atol=1e-9)


def test_nothing_to_do_changes_nothing():
    C = cameras(); f = np.arange(100); N, s = bend(C, f, f[::2], C[::2, :2, 3], C[:, 2, 3]); assert np.abs(N[:, :3, 3] - C[:, :3, 3]).max() < 0.05 and np.allclose(s, 1, atol=1e-3)

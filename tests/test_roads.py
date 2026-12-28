"""Guesses off the road lose belief only when the car is moving fast."""
import sys
from pathlib import Path
import numpy as np, pytest, torch
sys.path[:0] = [str(Path(__file__).resolve().parent.parent / "tools")]
from navroads import KEEP, Away, on_roads

ROAD = (np.array([[-500.0, 1000.0]]), np.array([[900.0, 1000.0]]))  # east-west, at north 1000


class Flat:
    def ratio(self, j, center, p, T, alpha): return torch.ones(p.shape[1])


def nav(speed):
    n = on_roads(Flat)(); n.speed, n.roads = np.array([speed]), Away(lambda: ROAD); return n


P = torch.tensor([[0.0, 0, 0, 0], [0.0, 8, 20, 200]])  # metres north of the centre


@pytest.mark.parametrize("speed,want", [(1.0, [1, 1, 1, 1]), (12.0, [1, 1, KEEP, KEEP])])  # far off the road is no better than a little off it
def test_only_fast_and_off_the_road(speed, want): assert np.allclose(nav(speed).ratio(0, np.array([0.0, 1000.0]), P, 1, 0.1).numpy(), want)


def test_grid_follows_the_car():
    n = nav(12.0); r = [n.ratio(0, np.array([x, 1000.0]), P, 1, 0.1)[2].item() for x in (0, 140, 300, 600)]; assert np.allclose(r, KEEP)


def test_distances(): d = Away(lambda: ROAD)(torch.zeros(3), torch.tensor([0.0, 30.0, -50.0]), np.array([10.0, 1000.0])); assert abs(d.numpy() - [0, 30, 50]).max() <= 2


def test_no_roads_on_the_map_means_no_penalty():
    n = nav(12.0); assert np.allclose(n.ratio(0, np.array([0.0, 5000.0]), P, 1, 0.1).numpy(), 1)


def test_a_wide_road_is_not_a_cliff():
    p = torch.tensor([[0.0] * 3, [12.0, 16.0, 20.0]]); r = nav(12.0).ratio(0, np.array([0.0, 1000.0]), p, 1, 0.1).numpy(); assert r[0] > 0.75 and 0.35 < r[1] < 0.85 and r[2] < 0.45


def test_the_wrong_order_is_refused():
    from navpf4 import choosing
    with pytest.raises(AssertionError): on_roads(choosing(Flat))

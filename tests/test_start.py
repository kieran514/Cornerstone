"""The start that follows every direction first (tools/navpf4.py), on a pretend filter: no GPU, no photos."""
import numpy as np
import pytest
import torch
from navpf4 import GOOD, PROBE, choosing


class Fake:
    """Truth: heading 100. The first photo is misleading (it likes 280); later ones fit only guesses that point the right way."""
    photos, helps = 200, True

    def ratio(self, j, center, p, T, alpha):
        like = 280 if j == 0 else 100
        return torch.where(((p[2] - like + 180) % 360 - 180).abs() < 30, 20.0 if (j == 0 or self.helps) else 1.0, 0.2)

    def estimate(self, p, w): return w

    def smooth(self, history, steps): self.smoothed_runs = getattr(self, "smoothed_runs", 0) + 1; return dict(x=1)

    def track(self, start, heading, rtk, T, alpha, seed, limit=None):
        g = torch.Generator().manual_seed(seed); p = torch.rand(4, 20000, generator=g) * 360; w = torch.full((20000,), 1 / 20000); out = 0
        for j in range(min(limit or self.photos, self.photos)):
            w = w * self.ratio(j, None, p, T, alpha); w = w / w.sum(); self.estimate(p, w); out += 1
            if 1 / (w**2).sum() < 10000: p = p[:, torch.multinomial(w, 20000, replacement=True, generator=g)]; w = torch.full((20000,), 1 / 20000)
        self.smoothed = dict(yaw=float(p[2].median()), **self.smooth([], [])); return dict(photos=out, yaw=float(p[2].median()))


def turn(a, b): return abs((a - b + 180) % 360 - 180)


def test_the_plain_filter_is_fooled_and_the_new_start_is_not():
    f = Fake(); f.photos = 1  # one misleading photo decides everything
    assert turn(Fake.track(f, None, None, False, 1, 0.2, 0, 1)["yaw"], 280) < 45
    n = choosing(Fake)(); z = n.track(None, None, False, 1, 0.2, 0)
    assert turn(z["yaw"], 100) < 45 and n.fit > GOOD and z["photos"] == 200 and turn(n.smoothed["yaw"], 100) < 45


def test_probes_are_short_and_not_smoothed():
    n = choosing(Fake)(); n.track(None, None, False, 1, 0.2, 0)
    assert n.smoothed_runs == 1 and len(n.tried) == 1 and n.photos > PROBE


def test_a_route_that_never_fits_is_called_poor(capsys):
    class Hopeless(Fake): helps = False
    n = choosing(Hopeless)(); n.track(None, None, False, 1, 0.2, 0)
    assert n.fit < GOOD and len(n.tried) == 3 and "do not trust" in capsys.readouterr().out


@pytest.mark.parametrize("kw", [dict(heading=100, limit=None), dict(heading=None, limit=5)])
def test_a_known_heading_or_a_short_run_goes_straight_through(kw):
    n = choosing(Fake)(); n.track(None, kw["heading"], False, 1, 0.2, 0, limit=kw["limit"]); assert not hasattr(n, "tried")

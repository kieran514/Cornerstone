"""navpf3 with a start that cannot be fooled by the first photos. A parked car facing a house may be taken as pointing the other way; every correct guess is
then dropped and none can come back. Here each quarter of the compass is followed on its own for the first PROBE photos (about 3 m apart), so no direction can push out another.
The one that explains those photos best is then tracked to the end. If the whole route still fits the map badly, the next best direction is tried, and the best fit is kept.
fit: mean log of how much better than chance the street map explains each photo."""
import numpy as np
import torch

PROBE, GOOD, TRIES = 80, 1.0, 3  # GOOD, from four dashcam drives: right routes 1.86 to 2.99, wrong ones 0.06 at most


def choosing(Base):
    class Chooser(Base):
        toward, probing, ev = None, False, ()

        def ratio(self, j, center, p, T, alpha):
            r = super().ratio(j, center, p, T, alpha)
            if self.toward is not None:  # the first photo only
                r = torch.where(((p[2] - self.toward + 180) % 360 - 180).abs() <= 45, r, torch.full_like(r, 1e-9)); self.toward = None
            self.last = r
            return r

        def estimate(self, p, w):  # w already holds this photo's weight: take it out again to get the photo's own evidence
            self.ev.append(float(1 / (w / self.last).sum()))
            return super().estimate(p, w)

        def smooth(self, history, steps, *a, **k):
            return {} if self.probing else super().smooth(history, steps, *a, **k)

        def attempt(self, toward, start, rtk, T, alpha, seed, limit=None):
            self.toward, self.ev, self.probing = toward, [], limit is not None
            z = super().track(start, None, rtk, T, alpha, seed, limit=limit)
            self.probing = False
            return z, float(np.mean(np.log(self.ev[1:]))) if len(self.ev) > 1 else -np.inf  # the first photo's evidence only says how much of the compass was left out

        def track(self, start, heading, rtk, T, alpha, seed, limit=None):
            if heading is not None or limit is not None:
                self.toward, self.ev = None, []
                return super().track(start, heading, rtk, T, alpha, seed, limit=limit)
            probes = {t: self.attempt(t, start, rtk, T, alpha, seed, PROBE)[1] for t in (0, 90, 180, 270)}
            best = None; self.tried = []
            for t in sorted(probes, key=probes.get, reverse=True)[:TRIES]:
                z, fit = self.attempt(t, start, rtk, T, alpha, seed); self.tried.append((t, probes[t], fit))
                if best is None or fit > best[1]: best = z, fit, self.smoothed
                if fit > GOOD: break
            z, self.fit, self.smoothed = best
            print("   direction: " + ", ".join(f"{t} deg first {PROBE} photos {p:.2f}" for t, p in probes.items()) + " | tried " + ", ".join(f"{t} deg: fit {f:.2f}" for t, _, f in self.tried) + ("" if self.fit > GOOD else " | POOR FIT: do not trust this route"), flush=True)
            return z

    return Chooser

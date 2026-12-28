"""Do the controls of tools/scale_tests.py flag unobservable scale, and rescue the tracking?

Every tracked variant starts from the known scale, like the baseline `fixed`. The
thresholds are chosen on two drives and applied to the third. CPU only.
"""
import sys

from fuse_vo import *

source = sys.argv[1]
Z, T = {}, {}
for d in DRIVES:
    if (OUT / f"scaletests_{source}_{d}.npz").exists():
        Z[d], T[d] = dict(np.load(OUT / f"fuse_{source}_{d}.npz")), dict(np.load(OUT / f"scaletests_{source}_{d}.npz"))
full = lambda x: np.stack([np.interp(np.arange(37), np.arange(0, 37, 2), r) for r in x])


def scores(d):
    F = Z[d]["evidence"]
    rev, shuf, zero = full(T[d]["reversed"]), full(T[d]["shuffled"]), T[d]["zero"][:, None]
    n, k = np.arange(len(F)), F.argmax(1)
    delta = {
        "move": F.max(1) - zero[:, 0],
        "order (reversed)": (F - rev)[n, k],
        "order (shuffled)": (F - shuf)[n, k],
    }
    return F, dict(reversed=F - rev, shuffled=F - shuf, worst=F - np.maximum(rev, shuf)), delta


def track(z, E, keep=None):
    """Most likely path of the scale from the known start; without evidence, hold it."""
    first, n = z["first"], len(z["path"])
    lo, size = first.min(), first.max() - first.min() + 37
    g = np.full((n, size), -np.inf)
    for i in range(n):
        g[i, first[i] - lo : first[i] - lo + 37] = E[i] if keep is None or keep[i] else 0
    g = np.maximum(g - g.max(1, keepdims=True), -1e4) / 4
    a = np.arange(size) * STEP
    move = -0.5 * ((a[:, None] - a[None]) / 0.04) ** 2
    s = g[0] - 0.5 * ((a + lo * STEP - np.log(1 / z["true"][0])) / 0.05) ** 2
    back = []
    for i in range(1, n):
        q = s[:, None] + move
        back.append(q.argmax(0))
        s = q.max(0) + g[i]
    k = [s.argmax()]
    for b in back[::-1]:
        k.append(b[k[-1]])
    return np.clip(np.array(k[::-1]) - (first - lo), 0, 36)


def result(d, k):
    z, n = Z[d], np.arange(len(k))
    e = np.linalg.norm(z["poses"][n, k][:, :2] - z["gt"][:, :2], axis=1)
    scale = np.exp((z["first"] + k) * STEP) * z["true"]
    return e, 100 * np.expm1(np.abs(np.log(scale)))


def show(d, name, k, extra=""):
    e, off = result(d, k)
    print(f"  {name:44s} {'/'.join(f'{100 * np.mean(e < t):.1f}' for t in (1, 3, 5)):16s} scale off: median {np.median(off):.0f}%, 90th {np.percentile(off, 90):.0f}%{extra}")


S = {d: scores(d) for d in Z}
print("1. SEPARATION: percentiles 10/50/90 of each control, and % of windows <= 0")
for m in ("move", "order (reversed)", "order (shuffled)"):
    print(f"  {m:18s}", "   ".join(f"{d}: {np.percentile(S[d][2][m], [10, 50, 90]).round(0)} {100 * np.mean(S[d][2][m] <= 0):.0f}%" for d in Z))
off = {d: result(d, Z[d]["evidence"].argmax(1))[1] for d in Z}
print("   does it predict a wrong scale (>20% off) in a window? AUC, 0.5 = chance")
for m in ("move", "order (reversed)", "order (shuffled)"):
    row = []
    for d in [*Z, "all"]:
        v = np.concatenate([S[x][2][m] for x in ([d] if d != "all" else Z)])
        bad = np.concatenate([off[x] for x in ([d] if d != "all" else Z)]) > 20
        a, b = v[~bad], v[bad]
        row.append(f"{d}: {np.mean((a[:, None] > b[None]) + 0.5 * (a[:, None] == b[None])):.2f} ({bad.sum()} wrong)" if len(a) and len(b) else f"{d}: -")
    print(f"  {m:18s}", "  ".join(row))

GRID = [-np.inf, 0, 2, 5, 10, 15, 20, 30, 40, 60, 80, 100]
print("2. RESCUE: position within 1/3/5 m")
for d in Z:
    z, (F, D, delta) = Z[d], S[d]
    chosen, _ = analyse(z)
    print(d)
    show(d, "correct scale", chosen["oracle"])
    show(d, "fixed at the start", chosen["fixed"])
    show(d, "tracked, no control", track(z, F))
    for m in D:
        show(d, f"one window, forward minus {m}", D[m].argmax(1))
        show(d, f"tracked, forward minus {m}", track(z, D[m]))
    for m in delta:
        show(d, f"tracked, gate {m} > 0", track(z, F, delta[m] > 0), f", keeps {100 * np.mean(delta[m] > 0):.0f}%")
        others = [x for x in Z if x != d]
        value = [np.mean([np.mean(result(x, track(Z[x], S[x][0], S[x][2][m] > t))[0] < 3) for x in others]) for t in GRID]
        t = GRID[int(np.argmax(value))]
        show(d, f"tracked, gate {m} > {t} (other drives)", track(z, F, delta[m] > t), f", keeps {100 * np.mean(delta[m] > t):.0f}%")

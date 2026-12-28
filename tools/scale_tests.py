"""Is the scale observable? Controls for the evidence of tools/fuse_vo.py.

zero      all the photos of the window at one place, with their turns
reversed  displacements negated, same turns
shuffled  displacements permuted among the photos, same turns
All three equal the forward motion at scale 0. Same volumes, seeds and lattice as
fuse_vo.py, every second scale; the forward evidence is reused and spot-checked.

python tools/scale_tests.py SOURCE DRIVE [LIMIT]
"""
import sys
import time

from fuse_vo import *

source, number = sys.argv[1:3]
limit = int(sys.argv[3]) if len(sys.argv) > 3 else None
old = np.load(OUT / f"fuse_{source}_{number}.npz")
data, _, XY, YAW, drives, index = load_data()
keys = keyframes(XY, drives, index)[DRIVES[number]]
xy, yaw, frame = XY[keys], YAW[keys], index[keys]
poses = np.load(OUT / f"{source}_{number}.npz")["poses"]
path = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
cached = torch.load(OUT / "images_variety.pt")
model, rng = Matcher(), np.random.RandomState(0)
offsets = rng.uniform(-10, 10, (len(xy), 2))
centers = xy + rng.uniform(-1, 1, (len(xy), 2)) * PRIOR
order = np.random.RandomState(1)
volumes, out, start = {}, {k: [] for k in ("zero", "reversed", "shuffled")}, time.time()


def evidence(window, ref, motion):
    belief = torch.zeros((ref.h, ref.w, ROTATIONS), device="cuda")
    for j, (delta, turn) in zip(window, motion):
        lp, canvas = volumes[j]
        value, valid = propagate_belief(
            tensor(delta), tensor(turn), ref, canvas, lp.float(), num_rotations=ROTATIONS
        )
        assert valid.all(), "a hypothesis is outside of the tile"
        belief += value[0, 0]
    return belief.flatten().double().logsumexp(0).item()


for n, i in enumerate(np.arange(len(keys))[::4][:limit]):
    window = np.flatnonzero((np.abs(path - path[i]) <= WINDOW) & (np.linalg.norm(xy - xy[i], axis=1) <= WINDOW))
    for j in window:
        if j not in volumes:
            raster, canvas = get_tile(data, xy[j] + offsets[j], HALF)
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                lp = model(*encode_images(model, cached, [keys[j]]), raster[None].cuda())[0]
            volumes[j] = lp.half(), canvas
    for j in [j for j in volumes if j < window[0]]:
        del volumes[j]
    _, ref = get_tile(data, centers[i], PRIOR)
    vo = [planar(poses, frame[i], frame[j]) for j in window]
    D, A = np.array([d for d, _ in vo]), [a for _, a in vo]
    perm = order.permutation(len(window))
    scales = np.exp((old["first"][n] + np.arange(0, 37, 2)) * STEP)
    best = 2 * (old["evidence"][n].argmax() // 2)
    again = evidence(window, ref, zip(D * scales[best // 2], A))
    assert abs(again - old["evidence"][n][best]) < 0.05, (again, old["evidence"][n][best])
    out["zero"].append(evidence(window, ref, zip(0 * D, A)))
    out["reversed"].append([evidence(window, ref, zip(-D * s, A)) for s in scales])
    out["shuffled"].append([evidence(window, ref, zip(D[perm] * s, A)) for s in scales])
out = {k: np.array(v) for k, v in out.items()}
assert all(np.isfinite(v).all() for v in out.values())
if limit is None:
    np.savez(OUT / f"scaletests_{source}_{number}.npz", **out)
else:
    for n in range(limit):
        print("  best forward %.1f | zero %.1f | best reversed %.1f | best shuffled %.1f" % (old["evidence"][n].max(), out["zero"][n], out["reversed"][n].max(), out["shuffled"][n].max()))
print(f"{number}: {len(out['zero'])} windows, {time.time() - start:.0f} s", flush=True)

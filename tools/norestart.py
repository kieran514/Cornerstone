"""Diagnosis: tools/navpf.py with ONE change, no random restarts (new = 0). Not the frozen method.
python tools/norestart.py MOTION START SEEDS DRIVE...  (START pose or mom, see kitti_rest.py) -> navpf_{drive}_{motion}_norestart_{seed}.npz"""
import sys, types
from pathlib import Path
sys.path[:0] = ["tools", "."]
src = Path("tools/navpf.py").read_text()
old = "new = int(2.5e-4 * m)"
assert src.count(old) == 1
m = types.ModuleType("navpf_nr")
exec(compile(src.replace(old, "new = 0"), "navpf_nr", "exec"), m.__dict__)
np, OUT = m.np, m.OUT
cfg = m.json.loads(m.CONFIG.read_text())
motion, start, seeds = sys.argv[1], sys.argv[2], int(sys.argv[3])
tag = 'norestart' + ('mom' if start == 'mom' else '')
if start == 'mom':
    m.PRIOR = 2
for name in sys.argv[4:]:
    if all((OUT / f'navpf_{name}_{motion}_{tag}_{s}.npz').exists() for s in range(seeds)):
        continue
    d = m.Drive(name)
    if motion == "loopmap":
        d.poses["loopmap"] = np.load(OUT / f"loopmap_{name}.npz")["poses"]
    for s in range(seeds):
        f = OUT / f"navpf_{name}_{motion}_{tag}_{s}.npz"
        if not f.exists():
            z, _ = d.run(motion, "noisy" if start == "mom" else "pose", s, **cfg)
            np.savez(f, poses=d.nav.P, gt=d.gt, **z)
print("DONE")

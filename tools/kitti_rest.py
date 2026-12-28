"""KITTI odometry sequences 01, 02, 04, 07, 08, 10 with the frozen filter.
python tools/kitti_rest.py link              sequence 08 = frames 1100-5170 of drive 0028, renumbered
python tools/kitti_rest.py run MOTION START DRIVE...    three seeds each
START pose: true position +-2 m, heading +-6 deg. mom: true position +-2 m, heading UNKNOWN,
like MoM, which uses the first position with a 2 m prior and finds the heading on the map.
"""
import navpf
from navpf import *


def link():
    from pathlib import Path
    root = Path("datasets/kitti/2011_09_30").resolve()
    for sub, ext in (("image_02/data", "png"), ("oxts/data", "txt")):
        a, b = root / "2011_09_30_drive_0028_sync" / sub, root / "2011_09_30_drive_1028_sync" / sub
        b.mkdir(parents=True, exist_ok=True)
        for k in range(1100, 5171):
            assert (a / f"{k:010}.{ext}").exists()
            q = b / f"{k - 1100:010}.{ext}"
            if not q.exists():
                q.symlink_to(a / f"{k:010}.{ext}")


def run(motion, start, names):
    cfg = json.loads(CONFIG.read_text())
    if start == "mom":
        navpf.PRIOR = 2
    for name in names:
        d = None
        for seed in range(3):
            path = OUT / f"navpf_{name}_{motion}_{start}_{seed}.npz"
            if path.exists():
                continue
            if d is None:
                d = Drive(name)
                if motion == "loopmap":
                    d.poses["loopmap"] = np.load(OUT / f"loopmap_{name}.npz")["poses"]
                    assert len(d.poses["loopmap"]) == len(d.gt)
            z, _ = d.run(motion, "noisy" if start == "mom" else start, seed, **cfg)
            np.savez(path, poses=d.nav.P, gt=d.gt, **z)
    print("RUNDONE", flush=True)


if __name__ == "__main__":
    link() if sys.argv[1] == "link" else run(sys.argv[2], sys.argv[3], sys.argv[4:])

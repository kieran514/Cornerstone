"""tools/navpf.py, unchanged and frozen, with LoopMap's motion from the known pose.
python tools/navpf_lm.py DRIVE...
"""
import navpf
from navpf import *

if __name__ == "__main__":
    cfg = json.loads(CONFIG.read_text())
    for name in sys.argv[1:]:
        d = Drive(name)
        d.poses["loopmap"] = np.load(OUT / f"loopmap_{name}.npz")["poses"]
        assert len(d.poses["loopmap"]) == len(d.gt)
        for motion in ("loopmap", "vo", "rtk"):
            for seed in range(3):
                path = OUT / f"navpf_{name}_{motion}_pose_{seed}.npz"
                if not path.exists():
                    z, _ = d.run(motion, "pose", seed, **cfg)
                    np.savez(path, poses=d.nav.P, gt=d.gt, **z)
    print("RUNDONE", flush=True)

"""The frozen system on LaMAria (never used for development), scored as in MoM's Tab. 5 and 12.
Same steps and settings as run_video.py; known: the camera's calibrated field of view and the
true start position +-2 m. Unknown: heading, scale, tilt.
lamaria_run.py run SEQ... | table"""
import json
import os
import subprocess
import sys

import run_video as rv

sys.path[:0] = [str(rv.ROOT / "tools"), str(rv.ROOT)]
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("WALKS", os.path.join(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2])), "lamaria")))  # or a Boreas folder
MOM = {  # 2D ATE, position R@1/3/5 m, yaw R@1/3/5 deg: MoM, then AutoCompass + VGGT-Omega
    "R_11_5cp": ((0.86, 74.5, 100, 100, 25.2, 59.3, 76.9), (1.11, 51.6, 100, 100, 20.6, 53.5, 72.6)),
    "R_12_10cp": ((0.94, 79.5, 99.2, 100, 23.5, 56.5, 76.2), (0.94, 64.4, 100, 100, 21.6, 56.7, 77.0)),
    "sequence_1_19": ((0.96, 74.0, 99.7, 100, 26.2, 59.9, 78.4), (1.18, 80.2, 95.3, 99.8, 23.8, 57.5, 76.7)),
}


def run(seq, seeds=3):
    work = ROOT / "runs" / seq
    work.mkdir(parents=True, exist_ok=True)
    subprocess.run([str(rv.HOME / "venv/bin/python"), "-W", "ignore", str(rv.ROOT / "tools/loopmap_video.py"), str(ROOT / "photos" / seq), str(work / "chunks"), str(rv.CKPT), str(rv.STRIDE), "full"], check=True)
    from loopmap_chain import chain
    from maploc.utils.geo import Projection
    import navpf2 as nf
    import scenelib
    from navigate import evaluate, show

    chain("video", work / "chunks", work / "motion.npz")
    lm, gt = np.load(work / "motion.npz"), np.load(ROOT / "gt" / f"{seq}.npz")
    P, keys = lm["poses"], lm["keyframes"]
    files = sorted((ROOT / "photos" / seq).glob("*.jpg"))
    assert len(files) == len(P) == len(gt["yaw"])
    L, _ = scenelib.level(P, keys)
    projection = Projection(*gt["ll"][0])
    truth = np.c_[projection.project(gt["ll"]), gt["yaw"]]
    nf.SPEED, nf.PRIOR = (0.5, 40), 2
    nav = nf.Tracker(rv.Photos(files, float(gt["focal"]) if "focal" in gt else 0.5, L, P, rv.LazyMap(projection, rv.ROOT / "cache")), L)
    cfg = json.loads((nf.LOG / "navpf2_config.json").read_text())
    nav.sigma, nav.join = cfg["sigma"], cfg["join"]
    nav.chunks = lm["chunk"][(np.searchsorted(keys, np.arange(len(P)), "right") - 1).clip(0)]
    moving = np.flatnonzero(nav.step > 0.1 * np.percentile(nav.step, 90))[:61]
    nav.start_frame = lambda: (int(moving[0]), moving)
    for s in range(seeds):
        file = lambda tag: work / f"{tag}_{s}.npz"
        if file("smoothed").exists():
            continue
        at = truth[moving[0], :2] + np.random.RandomState(s).uniform(-1, 1, 2) * nf.PRIOR
        z = nav.track(at, None, False, seed=s, **json.loads(nf.CONFIG.read_text()))
        for tag, q in (("causal", z), ("smoothed", nav.smoothed)):
            print(seq, "seed", s, tag, show(evaluate(q, L, truth)), flush=True)
            np.savez(file(tag), poses=L, gt=truth, **q)


def table():
    from mom_metrics import metric

    for seq, (mom, ac) in MOM.items():
        rows = {"MoM": mom, "AutoCompass+VGGT": ac}
        for tag in ("causal", "smoothed"):
            m = [metric(np.load(f)) for f in sorted((ROOT / "runs" / seq).glob(f"{tag}_?.npz"))]
            if m:
                rows[f"ours {tag} x{len(m)}"] = np.mean(m, 0)
                rows[f"   {tag} ATE per run"] = [k[0] for k in m]
        print(seq)
        for k, v in rows.items():
            print(f"   {k:24}", " ".join(f"{x:6.2f}" for x in v))


if __name__ == "__main__":
    if sys.argv[1] == "table":
        table()
    else:
        for s in sys.argv[2:]:
            run(s)

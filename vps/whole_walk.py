"""Refine a whole walk as ONE piece (local search + BA over every photo), so the map has no seams between blocks.
refine.py does ~100 m at a time and each block then sits on the route separately, which left neighbours 0.35 to 2.2 m apart in Birmingham.
The GPU search takes 400 photos at a time, because 2,900 do not fit in 12 GB.
python vps/whole_walk.py SCENE OUT.npz [--no-check] [--hold-lens] [--fov DEG]      frame, c2w (metres east-north-up from the scene's origin), K at photo size, depth correction per photo
--no-check: do not measure afterwards how far off the photos are, before and after. It only prints them, and takes longer than the refinement itself.
--hold-lens: keep the focal length of the first map (MapAnything's). On a straight street almost any lens fits, and refinement drifts to one that
cannot be right; a phone is then placed up to 12 m wrong, though the cameras still lie on the road and pass every GPS check.
--fov DEG: exact known horizontal FOV in degrees (e.g. 90 for 360° pinhole crops); sets and freezes focal length."""
import os, subprocess, sys, tempfile, time
from pathlib import Path
import cv2, numpy as np
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
from vps.build_map import load_scene_frames, scale_K
from mapping_env import ba_python
from vps.refine import consistency, pose


def stretch(fr, w2c, xyz, K, W, H):
    """LoopMap's depth against the adjusted points in front of each camera."""
    if len(xyz) == 0:
        return np.ones(len(fr), dtype=np.float64)
    from scipy.spatial import cKDTree
    tree, s = cKDTree(xyz), []
    for f, T in zip(fr, w2c):
        x = xyz[tree.query_ball_point(-T[:3, :3].T @ T[:3, 3], 30)]; c = x @ T[:3, :3].T + T[:3, 3]; c = c[(c[:, 2] > 1) & (c[:, 2] < 28)]; q = c[:, :2] / c[:, 2:] * K[0, 0] + K[:2, 2]
        m = (q > 0).all(1) & (q[:, 0] < W) & (q[:, 1] < H); h, w = f["depth"].shape; q, c = q[m], c[m]
        v = np.log(c[:, 2] / f["depth"][(q[:, 1] * h / H).astype(int), (q[:, 0] * w / W).astype(int)]); v = v[abs(v) < .3]; s.append(np.exp(np.median(v)) if len(v) > 30 else np.nan)
    s = np.array(s, dtype=np.float64); fill = float(np.nanmedian(s)) if np.isfinite(s).any() else 1.0
    return np.where(np.isfinite(s), s, fill)


if __name__ == "__main__":
    fov = None
    if "--fov" in sys.argv:
        fi = sys.argv.index("--fov")
        if fi + 1 >= len(sys.argv): raise SystemExit(__doc__)
        fov = float(sys.argv[fi + 1])
        del sys.argv[fi : fi + 2]
    check, hold = "--no-check" not in sys.argv, ("--hold-lens" in sys.argv or fov is not None); sys.argv = [a for a in sys.argv if a not in ("--no-check", "--hold-lens")]
    if len(sys.argv) != 3 or sys.argv[1] in ("-h", "--help"): raise SystemExit(__doc__)
    ba = ba_python(); scene, out = Path(sys.argv[1]), Path(sys.argv[2]); t = time.time(); fr, _ = load_scene_frames(scene); H, W = cv2.imread(str(fr[0]["path"])).shape[:2]
    c2w = np.stack([pose(f) for f in fr]); K = np.median([scale_K(f["K_small"], f["depth_img_hw"], (H, W)) for f in fr], 0)
    if fov is not None:
        f_exact = float((W * 0.5) / np.tan(np.radians(fov * 0.5)))
        K[0, 0] = K[1, 1] = f_exact
    else:
        K[0, 0] = K[1, 1] = (K[0, 0] + K[1, 1]) / 2
    with tempfile.TemporaryDirectory(dir=out.parent) as d:
        np.savez(f"{d}/init.npz", names=[f["path"].name for f in fr], w2c=np.linalg.inv(c2w), K=K, depth=np.stack([f["depth"] for f in fr])); print(len(fr), "photos", flush=True)
        # always its own process, also in a worker (tools/warm.py): in one that has refined another street before, it comes out differently
        subprocess.run([ba, "-W", "ignore", str(ROOT / "tools/splat/local_ba.py"), str(fr[0]["path"].parent), f"{d}/init.npz", f"{d}/ba.npz"], check=True, env={"HEAL": "1", **os.environ, **({"FOCAL": str(K[0, 0])} if hold else {})})
        z = np.load(f"{d}/ba.npz"); w2c, K2, xyz = z["w2c"], z["K"][0], z["xyz"]
    new, s = np.linalg.inv(w2c), stretch(fr, w2c, xyz, K2, W, H); import schemas; W = schemas.Whole(frame=[f["frame"] for f in fr], c2w=new, K=K2, stretch=s); np.savez(out, **W.model_dump())
    for q in schemas.torn(W, schemas.Motion.load(scene / "work/motion.npz")): print("LOOK AT", q, flush=True)
    seen = "not checked"
    if check: o0, o1 = consistency(fr, c2w, [K] * len(fr), np.ones(len(fr)), n=200), consistency(fr, new, [K2] * len(fr), s, n=200); seen = f"off by {o0[0]:.1f} -> {o1[0]:.1f} px (90%: {o0[1]:.0f} -> {o1[1]:.0f})"
    mv = np.linalg.norm(new[:, :3, 3] - c2w[:, :3, 3], axis=1)
    print(f"{seen} | cameras moved {np.median(mv):.2f} m, at most {mv.max():.2f} | focal {K[0,0]:.0f} -> {K2[0,0]:.0f} | depth x{s.min():.2f}-{s.max():.2f} | {time.time()-t:.0f} s", flush=True)

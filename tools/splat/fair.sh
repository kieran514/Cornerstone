#!/bin/bash
# Photos in, splat out: each method alone on the machine, same number of starting points, same training.
S=${CORNERSTONE_DATA:-..}/splat; T=$PWD/tools/splat; I=$S/clip/images; R=$S/clip/fair; D=$S/dmapenv/bin; G=$S/splatenv/bin/python
export DMAP_CACHE_DIR=$S/cache TRITON_CACHE_DIR=$S/cache/triton TORCH_HOME=$S/cache/torch PYTORCH_ALLOC_CONF=expandable_segments:True
[ -e $R ] && { echo "$R exists"; exit 1; }; mkdir -p $R
t() { local n=$1; shift; /usr/bin/time -a -o $R/times.txt -f "$n %e" "$@" 2>&1 | grep -v -E "^[IW]2026|INFO dinov3" | tail -4 | cut -c1-300; [ ${PIPESTATUS[0]} = 0 ] || { echo "FAILED $n"; exit 1; }; }
t loopmap ${CORNERSTONE_DATA:-..}/loopmap/venv/bin/python -W ignore tools/loopmap_video.py $I $R/chunks ${CORNERSTONE_DATA:-..}/model.safetensors 1 full
t join .venv/bin/python $T/loopmap_init.py $I $R/chunks $R/init.npz
t refine $D/python $T/local_ba.py $I $R/init.npz $R/ours_all.npz
t colmap $D/python $T/colmap_poses.py $I $R/colmap
t dmap $D/dmap reconstruct $I --out $R/dmap --weights $S/weights --sequential --set matching.pairs_per_view=6
$D/python $T/export.py $R/colmap/sparse/0 $R/colmap_all.npz
$D/python $T/export.py $R/dmap/sparse/0 $R/dmap_all.npz
.venv/bin/python - $I $R <<'E' || exit 1
import sys, cv2, numpy as np
I, R = sys.argv[1:]; g = np.random.default_rng(0)
z = np.load(R + "/init.npz"); n, (h, w) = len(z["names"]), z["depth"].shape[1:]; xyz, rgb = [], []
for name, T, d in zip(z["names"], z["w2c"], z["depth"]):  # LoopMap alone: random pixels of its own depth
    im = cv2.imread(f"{I}/{name}"); H, W = im.shape[:2]; k = g.choice(h * w, 400, replace=False)
    u, v = (k % w + 0.5) * W / w, (k // w + 0.5) * H / h; q = d.ravel()[k]; K = z["K"]
    c = np.c_[(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(len(k))] * q[:, None]
    ok = q > 0; xyz.append(((c - T[:3, 3]) @ T[:3, :3])[ok]); rgb.append(im[v.astype(int), u.astype(int), ::-1][ok])
np.savez(R + "/loopmap_all.npz", names=z["names"], w2c=z["w2c"], K=np.stack([z["K"]] * n), xyz=np.concatenate(xyz), rgb=np.concatenate(rgb))
M = {m: dict(np.load(f"{R}/{m}_all.npz")) for m in ("ours", "colmap", "dmap", "loopmap")}
N = min(len(m["xyz"]) for m in M.values()); print("points", {k: len(m["xyz"]) for k, m in M.items()}, "-> each", N)
for k, m in M.items():
    p = g.choice(len(m["xyz"]), N, replace=False); m["xyz"], m["rgb"] = m["xyz"][p], m["rgb"][p]; np.savez(f"{R}/{k}.npz", **m)
E
$D/python $T/pose_error.py $R/{colmap,loopmap,ours,dmap}.npz
echo POSESDONE; cat $R/times.txt
for m in ours colmap dmap loopmap; do t splat_$m $G -W ignore $T/train.py $I $R/$m.npz $R/splat_$m; done
cat $R/times.txt; echo FAIRDONE

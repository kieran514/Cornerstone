#!/bin/bash
# Do the fixes close the quality gap? Full-size depth, wider search, rescaled depth, one focal length.
S=${CORNERSTONE_DATA:-..}/splat; F=$S/clip/fair; O=$F/screen; D=$S/dmapenv/bin/python; I=$S/clip/images; L=experiments/selfteach/logs; W=/tmp/claude-1000/s/071867100151/scratchpad/fair
export TRITON_CACHE_DIR=$S/cache/triton TORCH_HOME=$S/cache/torch PYTORCH_ALLOC_CONF=expandable_segments:True
until grep -q "GPUSPLATDONE" $L/gpu_splat.log; do sleep 3; done
$D -W ignore tools/splat/loopmap_light.py $I ${CORNERSTONE_DATA:-..}/model.safetensors $O/full_init.npz low_vram 2>&1 | tail -2 | cut -c1-300
r() { env POINTS=1400 "${@:3}" $D -W ignore tools/splat/local_ba.py $I $2 $O/$1.npz 2>&1 | grep -E "^round 2|npz|rror" | cut -c1-230 | sed "s/^/$1: /"; }
r quarter $F/timed_low_vram.npz; r full $O/full_init.npz; r fullwide $O/full_init.npz REACH=16 LEVELS=2; r quarterwide $F/timed_low_vram.npz REACH=16 LEVELS=2
$D $W/screen.py $O/{quarter,full,fullwide,quarterwide}.npz; echo SCREENDONE
.venv/bin/python - $O <<'E' || exit 1
import sys, numpy as np
for m in ("quarter", "fullwide"):
    z = dict(np.load(f"{sys.argv[1]}/{m}.npz")); p = np.random.default_rng(0).choice(len(z["xyz"]), 13712, replace=False)
    z["xyz"], z["rgb"] = z["xyz"][p], z["rgb"][p]; np.savez(f"{sys.argv[1]}/{m}_equal.npz", **z)
E
for m in quarter fullwide; do $S/splatenv/bin/python -W ignore tools/splat/train.py $I $O/${m}_equal.npz $O/splat_$m 2>&1 | tail -1; done; echo SPLATSDONE
echo FIXESDONE

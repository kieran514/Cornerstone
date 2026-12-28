#!/bin/bash
# Light LoopMap pass + our search and BA, timed alone; then its splat from the same number of points.
S=${CORNERSTONE_DATA:-..}/splat; F=$S/clip/fair; T=tools/splat; D=$S/dmapenv/bin/python; I=$S/clip/images
export TRITON_CACHE_DIR=$S/cache/triton TORCH_HOME=$S/cache/torch PYTORCH_ALLOC_CONF=expandable_segments:True
until grep -q "TYPICALDONE\|every repeat" experiments/selfteach/logs/colmap_typical.log; do sleep 3; done; sleep 5
t() { local n=$1; shift; /usr/bin/time -a -o $F/times.txt -f "$n %e" "$@" 2>&1 | grep -v -E "^[IW]2026" | tail -2 | cut -c1-300; [ ${PIPESTATUS[0]} = 0 ] || { echo "FAILED $n"; exit 1; }; }
for m in balanced low_vram; do t light_$m $D -W ignore $T/loopmap_light.py $I ${CORNERSTONE_DATA:-..}/model.safetensors $F/timed_$m.npz $m; done
m=$(grep "^light_" $F/times.txt | tail -2 | sort -k2 -n | head -1 | sed 's/light_//; s/ .*//'); echo "using $m"
t light_refine $D $T/local_ba.py $I $F/timed_$m.npz $F/combined_all.npz
.venv/bin/python - $F <<'E' || exit 1
import sys, numpy as np
z = dict(np.load(sys.argv[1] + "/combined_all.npz")); p = np.random.default_rng(0).choice(len(z["xyz"]), 13712, replace=False)
z["xyz"], z["rgb"] = z["xyz"][p], z["rgb"][p]; np.savez(sys.argv[1] + "/combined.npz", **z)
E
$D $T/pose_error.py $F/combined.npz; grep light $F/times.txt
t splat_combined $S/splatenv/bin/python -W ignore $T/train.py $I $F/combined.npz $F/splat_combined
grep splat_ $F/times.txt; echo COMBINEDDONE

#!/bin/bash
# COLMAP's splat again, on the first repeat run without a misplaced photo; same training and point count.
S=${CORNERSTONE_DATA:-..}/splat; R=$S/clip/fair; T=tools/splat; L=experiments/selfteach/logs/colmap_repeat.log
until grep -q "REPEATDONE\|failed" $L; do sleep 3; done; cat $L
k=$(grep "^colmap_run" $L | awk '{split($0,a,"max "); split(a[2],b," "); if (b[1]<50) {print $1; exit}}')
[ -n "$k" ] || { echo "every repeat misplaced a photo"; exit 1; }
.venv/bin/python - $R/$k $R/colmap_typical.npz <<'E'
import sys, numpy as np
z = dict(np.load(sys.argv[1])); n = min(13712, len(z["xyz"])); p = np.random.default_rng(0).choice(len(z["xyz"]), n, replace=False)
z["xyz"], z["rgb"] = z["xyz"][p], z["rgb"][p]; np.savez(sys.argv[2], **z); print("using", sys.argv[1], n, "points")
E
export TORCH_HOME=$S/cache/torch
/usr/bin/time -f "wall %e s" $S/splatenv/bin/python -W ignore $T/train.py $S/clip/images $R/colmap_typical.npz $R/splat_colmap_typical 2>&1 | tail -2
echo TYPICALDONE

#!/bin/bash
# Why did the fast version's splat score lower? More matches in BA, and the same splat with another seed.
S=${CORNERSTONE_DATA:-..}/splat; F=$S/clip/fair; G=$S/splatenv/bin/python; export TORCH_HOME=$S/cache/torch
.venv/bin/python - $F <<'E' || exit 1
import sys, numpy as np
z = dict(np.load(sys.argv[1] + "/more_1400.npz")); p = np.random.default_rng(0).choice(len(z["xyz"]), 13712, replace=False)
z["xyz"], z["rgb"] = z["xyz"][p], z["rgb"][p]; np.savez(sys.argv[1] + "/more.npz", **z)
E
$G -W ignore tools/splat/train.py $S/clip/images $F/more.npz $F/splat_more 2>&1 | tail -1
SEED=1 $G -W ignore tools/splat/train.py $S/clip/images $F/combined.npz $F/splat_combined_seed1 2>&1 | tail -1
SEED=1 $G -W ignore tools/splat/train.py $S/clip/images $F/ours.npz $F/splat_ours_seed1 2>&1 | tail -1
echo QUALITYDONE

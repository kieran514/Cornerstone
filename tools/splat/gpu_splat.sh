#!/bin/bash
# The splat from the GPU search's output, to set beside the one from the CPU search (splat_combined).
S=${CORNERSTONE_DATA:-..}/splat; F=$S/clip/fair; export TORCH_HOME=$S/cache/torch
until grep -q QUALITYDONE experiments/selfteach/logs/quality.log; do sleep 5; done
.venv/bin/python - $F <<'E' || exit 1
import sys, numpy as np
z = dict(np.load(sys.argv[1] + "/ba_cuda1.npz")); p = np.random.default_rng(0).choice(len(z["xyz"]), 13712, replace=False)
z["xyz"], z["rgb"] = z["xyz"][p], z["rgb"][p]; np.savez(sys.argv[1] + "/combined_gpu.npz", **z)
E
$S/splatenv/bin/python -W ignore tools/splat/train.py $S/clip/images $F/combined_gpu.npz $F/splat_combined_gpu 2>&1 | tail -1
echo GPUSPLATDONE

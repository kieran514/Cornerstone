#!/bin/bash
# Odometry noise, then one drive vs several. One GPU job at a time; safe to restart.
cd "$(dirname "$0")/.."; set -o pipefail; L=experiments/selfteach/logs; P=".venv/bin/python -W ignore"
nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,memory.used,utilization.gpu,pstate --format=csv,noheader -l 2 >> $L/gpu.csv & M=$!; trap "kill $M" EXIT
rm -f $L/variety.log
[ -e experiments/selfteach/odometry_noise.npz ] || $P tools/odometry_noise.py 2>&1 | grep -v INFO | tee $L/noise.log || echo "NOISE FAILED"
$P tools/variety.py run 2>&1 | grep --line-buffered -v INFO | tee $L/variety.log || { echo "VARIETY FAILED"; exit 1; }
$P tools/variety.py summary 2>&1 | grep -v INFO

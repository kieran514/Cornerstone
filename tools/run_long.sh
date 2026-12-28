#!/bin/bash
# Odometry, photos and the frozen test on the new drives. Stops at the first failure.
cd "$(dirname "$0")/.."; L=experiments/selfteach/logs; P=".venv/bin/python -W ignore"
set -eo pipefail
trap 'echo "FAILED at line $LINENO"' ERR
sha256sum -c $L/scale_window.sha256
for d in 0033 0018; do $P tools/scale_long.py run $d 1 2>&1 | grep -v INFO; done
echo CHECKED
for d in 0033 0018; do $P tools/scale_long.py run $d 2>&1 | grep -v INFO; done
CUDA_VISIBLE_DEVICES="" $P tools/scale_long.py summary 0018 0033 2>&1 | grep -v INFO
echo FINISHED

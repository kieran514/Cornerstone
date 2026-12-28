#!/bin/bash
# The map step again for the first five dashcam trips, one at a time (two do not fit on the GPU).
cd "$(dirname "$0")/.."; export PYTHONPATH=.:tools TAG=fixed PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Set START_A and START_B env vars ("LAT LON") before running locally.
K="${START_B:?Set START_B='LAT LON'}"; G="${START_A:?Set START_A='LAT LON'}"
for j in "22 $K" "3 $K" "2 $G" "8 $G"; do .venv/bin/python -W ignore tools/refilter.py $j 25 2 2>&1 | grep --line-buffered -E "^trip|Error"; done; echo CHAINDONE

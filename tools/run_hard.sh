#!/bin/bash
# Difficult photos (corners, ACE, ACE-G) beside LoopMap with few patches; accuracy only, timings were taken alone.
L=experiments/selfteach/logs; export PYTHONPATH=.:tools OMP_NUM_THREADS=2 TRITON_CACHE_DIR=${CORNERSTONE_DATA:-..}/splat/cache/triton
A=${CORNERSTONE_DATA:-..}/vps_ace/env/bin/python; ALL=$(python3 -c "import json;print(*[b['name'] for b in json.load(open('${CORNERSTONE_DATA:-..}/vps_ace/revisit/blocks.json'))])")
${CORNERSTONE_DATA:-..}/splat/dmapenv/bin/python -W ignore vps/joint_sample.py $ALL > $L/joint_sample.log 2>&1 &
( python -W ignore vps/hard.py corners $ALL > $L/hard_corners.log 2>&1; $A -W ignore vps/hard.py ace ace $ALL > $L/hard_ace.log 2>&1
  $A -W ignore vps/hard.py ace acegq 0018_0030 0018_0524 0018_0675 0018_0789 > $L/hard_aceg.log 2>&1; $A -W ignore vps/hard.py ace acegfull 0018_0524 > $L/hard_acegfull.log 2>&1
  .venv/bin/python -W ignore vps/table.py $(for c in clear dark blur tilt hidden small gps; do for m in nine ninesep ace; do echo hard_${c}_$m; done; done) 2>&1 | grep -v INFO; echo "-- drive 0018 only"
  .venv/bin/python -W ignore vps/table.py $(for c in clear dark blur tilt hidden small; do for m in nine ace acegq; do echo hard_${c}_$m; done; done) 2>&1 | grep -v INFO; echo HARDDONE ) & wait
for c in easy far; do .venv/bin/python -W ignore vps/table.py $(for m in only676 only338 only150 only50 keys50 9rep1024; do echo pt_${c}_$m; done) 2>&1 | grep -v INFO; done; echo SAMPLEDONE

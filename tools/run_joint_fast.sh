#!/bin/bash
# After the patch test: where LoopMap's time goes, then its fast versions, then the matcher's timing with the GPU to itself.
L=experiments/selfteach/logs; until grep -q PATCHESDONE "$1"; do sleep 2; done
export PYTHONPATH=.:tools TRITON_CACHE_DIR=${CORNERSTONE_DATA:-..}/splat/cache/triton; Y=${CORNERSTONE_DATA:-..}/splat/dmapenv/bin/python
PROFILE=1 $Y -W ignore vps/joint_fast.py 0018_0524 2>&1 | grep -v INFO | tail -12
$Y -W ignore vps/joint_fast.py $(python3 -c "import json;print(*[b['name'] for b in json.load(open('${CORNERSTONE_DATA:-..}/vps_ace/revisit/blocks.json'))])") > $L/joint_fast.log 2>&1; tail -12 $L/joint_fast.log
for c in easy far; do .venv/bin/python -W ignore vps/table.py $(for m in lm4x676 lm2x676 lm1x676 lm2x300 1sep 9sep 9rep1024 9rep2048; do echo pt_${c}_$m; done) 2>&1 | grep -v INFO; done; echo JOINTFASTDONE

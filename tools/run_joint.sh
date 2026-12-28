#!/bin/bash
# LoopMap placing each new photo together with 9 mapped ones, after the nearby-photos baseline.
L=experiments/selfteach/logs; until grep -q NEARDONE "$1"; do sleep 3; done
export PYTHONPATH=.:tools TRITON_CACHE_DIR=${CORNERSTONE_DATA:-..}/splat/cache/triton
${CORNERSTONE_DATA:-..}/splat/dmapenv/bin/python -W ignore vps/joint.py ../model.safetensors 9 $(python3 -c "import json;print(*[b['name'] for b in json.load(open('${CORNERSTONE_DATA:-..}/vps_ace/revisit/blocks.json'))])") 2>&1 | grep -v INFO | tail -25
.venv/bin/python -W ignore vps/kitti_revisit.py score joint9 2>&1 | grep -v INFO; echo JOINTDONE

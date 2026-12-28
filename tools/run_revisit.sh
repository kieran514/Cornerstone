#!/bin/bash
# LoopMap and BA for every first-pass block, then place the maps and run feature matching.
R=${CORNERSTONE_DATA:-..}/vps_ace/revisit; Y=${CORNERSTONE_DATA:-..}/splat/dmapenv/bin/python; CK=${CORNERSTONE_DATA:-..}/model.safetensors
export TRITON_CACHE_DIR=${CORNERSTONE_DATA:-..}/splat/cache/triton PYTORCH_ALLOC_CONF=expandable_segments:True
for d in $R/0*/; do
  [ -e $d/ba.npz ] && continue
  $Y -W ignore tools/splat/loopmap_light.py $d/map/rgb $CK $d/init.npz low_vram 2>&1 | tail -1 | cut -c1-200
  $Y -W ignore tools/splat/local_ba.py $d/map/rgb $d/init.npz $d/ba.npz 2>&1 | tail -1 | cut -c1-200
done
PYTHONPATH=.:tools .venv/bin/python -W ignore vps/kitti_revisit.py place 2>&1 | grep -v INFO; PYTHONPATH=.:tools .venv/bin/python -W ignore vps/kitti_revisit.py sift 2>&1 | grep --line-buffered -v INFO; echo REVISITDONE

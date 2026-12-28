#!/bin/bash
# The same with 200 photos per LoopMap window; search and BA always cover every photo.
B=${CORNERSTONE_DATA:-..}/boreas/bench; Y=${CORNERSTONE_DATA:-..}/splat/dmapenv/bin/python; T=tools/splat; L=experiments/selfteach/logs
CK=${CORNERSTONE_DATA:-..}/model.safetensors; t() { /usr/bin/time -f "$1: %e s, %M KB" "${@:2}" 2>&1 | grep -v -E "^[IW]2026"; }
export PHOTOS=200 TRITON_CACHE_DIR=${CORNERSTONE_DATA:-..}/splat/cache/triton PYTORCH_ALLOC_CONF=expandable_segments:True
until grep -q OURSDONE $L/bench_ours.log; do sleep 5; done
for n in 300 1000; do
  d=$B/$n
  t "200 at once, $n LoopMap" $Y -W ignore $T/loopmap_light.py $d/images $CK $d/init200.npz low_vram | tail -8 | cut -c1-300
  t "200 at once, $n refine" $Y -W ignore $T/local_ba.py $d/images $d/init200.npz $d/ours200.npz | tail -8 | cut -c1-300
done
.venv/bin/python $T/bench_boreas.py score $(ls $B/{300,1000}/{init200,ours200,ours,colmap}.npz)
echo ALL200DONE

#!/bin/bash
# Ours again on 300 and 1,000 photos, now in windows, after COLMAP has finished; then score everything.
B=${CORNERSTONE_DATA:-..}/boreas/bench; Y=${CORNERSTONE_DATA:-..}/splat/dmapenv/bin/python; T=tools/splat; L=experiments/selfteach/logs
CK=${CORNERSTONE_DATA:-..}/model.safetensors; t() { /usr/bin/time -f "$1: %e s, %M KB" "${@:2}" 2>&1 | grep -v -E "^[IW]2026"; }
export TRITON_CACHE_DIR=${CORNERSTONE_DATA:-..}/splat/cache/triton PYTORCH_ALLOC_CONF=expandable_segments:True
until grep -q BENCHDONE $L/bench_boreas.log; do sleep 5; done
for n in 300 1000; do
  d=$B/$n
  t "ours $n LoopMap" $Y -W ignore $T/loopmap_light.py $d/images $CK $d/init.npz low_vram | tail -8 | cut -c1-300
  t "ours $n refine" $Y -W ignore $T/local_ba.py $d/images $d/init.npz $d/ours.npz | tail -8 | cut -c1-300
done
.venv/bin/python $T/bench_boreas.py score $(ls $B/*/init.npz $B/*/ours.npz $B/*/colmap.npz)
echo OURSDONE

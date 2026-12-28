#!/bin/bash
# Clean timing of 300 photos with nothing else running.
B=${CORNERSTONE_DATA:-..}/boreas/bench; Y=${CORNERSTONE_DATA:-..}/splat/dmapenv/bin/python; T=tools/splat; L=experiments/selfteach/logs
CK=${CORNERSTONE_DATA:-..}/model.safetensors; t() { /usr/bin/time -f "$1: %e s, %M KB" "${@:2}" 2>&1 | grep -v -E "^[IW]2026"; }
export TRITON_CACHE_DIR=${CORNERSTONE_DATA:-..}/splat/cache/triton PYTORCH_ALLOC_CONF=expandable_segments:True
until grep -q ALL200DONE $L/bench_200.log; do sleep 5; done
for n in 300; do
  d=$B/$n
  t "ours $n LoopMap" $Y -W ignore $T/loopmap_light.py $d/images $CK $d/init_t.npz low_vram | tail -8 | cut -c1-300
  t "ours $n refine" $Y -W ignore $T/local_ba.py $d/images $d/init_t.npz $d/ours_t.npz | tail -8 | cut -c1-300
done
.venv/bin/python $T/bench_boreas.py score $B/300/ours_t.npz
echo TIMEDONE

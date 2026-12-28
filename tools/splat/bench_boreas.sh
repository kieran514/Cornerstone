#!/bin/bash
# Poses for 100, 300 and 1,000 street photos: ours (LoopMap, local search, BA) and COLMAP on the CPU.
B=${CORNERSTONE_DATA:-..}/boreas/bench; Y=${CORNERSTONE_DATA:-..}/splat/dmapenv/bin/python; T=tools/splat
CK=${CORNERSTONE_DATA:-..}/model.safetensors; t() { /usr/bin/time -f "$1: %e s, %M KB" "${@:2}" 2>&1 | grep -v -E "^[IW]2026|window"; }
export TRITON_CACHE_DIR=${CORNERSTONE_DATA:-..}/splat/cache/triton PYTORCH_ALLOC_CONF=expandable_segments:True
for n in 100 300 1000; do
  d=$B/$n
  t "ours $n LoopMap" $Y -W ignore $T/loopmap_light.py $d/images $CK $d/init.npz low_vram | tail -3 | cut -c1-300
  t "ours $n refine" $Y -W ignore $T/local_ba.py $d/images $d/init.npz $d/ours.npz | tail -6 | cut -c1-300
done
for n in 100 300 1000; do
  d=$B/$n
  t "colmap $n" timeout 5400 $Y $T/colmap_poses.py $d/images $d/colmap sequential simple | tail -3 | cut -c1-300
  [ -d $d/colmap/sparse/0 ] && $Y $T/export.py $d/colmap/sparse/0 $d/colmap.npz
done
.venv/bin/python $T/bench_boreas.py score $(ls $B/*/init.npz $B/*/ours.npz $B/*/colmap.npz)
echo BENCHDONE

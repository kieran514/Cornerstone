#!/bin/bash
# Refinement again with cameras softly held to LoopMap's (HOLD), from the same LoopMap results; after the other runs.
B=${CORNERSTONE_DATA:-..}/boreas/bench; Y=${CORNERSTONE_DATA:-..}/splat/dmapenv/bin/python; T=tools/splat; L=experiments/selfteach/logs
t() { /usr/bin/time -f "$1: %e s, %M KB" "${@:2}" 2>&1 | grep -v -E "^[IW]2026"; }
until grep -q TIMEDONE $L/bench_time.log; do sleep 5; done
for n in 100 300 1000; do t "ours $n refine, held" $Y -W ignore $T/local_ba.py $B/$n/images $B/$n/init.npz $B/$n/ours_held.npz | tail -4 | cut -c1-300; done
.venv/bin/python $T/bench_boreas.py score $(ls $B/*/{init,ours,ours_held,init200,ours200,colmap}.npz 2>/dev/null)
echo HOLDDONE

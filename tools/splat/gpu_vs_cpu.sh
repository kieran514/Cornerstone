#!/bin/bash
# Search, BA and dense points: GPU against CPU, alone, from the same LoopMap start.
S=${CORNERSTONE_DATA:-..}/splat; F=$S/clip/fair; D=$S/dmapenv/bin/python; L=experiments/selfteach/logs
until grep -q "SPEEDDONE\|Error" $L/loopmap_speed.log; do sleep 2; done; sleep 4
for r in cuda1 cpu1 cuda2 cpu2; do
  echo "== $r"; DEVICE=${r%?} /usr/bin/time -f "wall %e s" $D -W ignore tools/splat/local_ba.py $S/clip/images $F/timed_low_vram.npz $F/ba_$r.npz 2>&1 | grep -v "^[IW]2026" | tail -8 | cut -c1-260
done
$D tools/splat/pose_error.py $F/ba_{cuda1,cuda2,cpu1,cpu2}.npz; echo GPUCPUDONE

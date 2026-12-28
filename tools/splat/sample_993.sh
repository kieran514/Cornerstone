#!/bin/bash
# All 993 Boreas photos in one LoopMap run, most tokens kept in normal memory.
S=${CORNERSTONE_DATA:-..}; B=$S/boreas/bench; Y=$S/splat/dmapenv/bin/python; O=$S/boreas/sampled
export TRITON_CACHE_DIR=$S/splat/cache/triton PYTORCH_ALLOC_CONF=expandable_segments:True OFFLOAD=1
r() { timeout 3000 $Y -W ignore tools/splat/loopmap_sampled.py $B/1000/images $O/$1.npz "${@:2}" 2>&1 | grep -v "^[IW]2026" | tail -2 | cut -c1-260 | sed "s/^/$1: /"; $Y tools/splat/sample_score.py $O/$1.npz; }
$Y tools/splat/sample_score.py $B/1000/{init,init200,ours_held,colmap}.npz
r 993_light asap_light; echo LIGHTDONE
r 993_asap asap
r 993_fixed15 fixed 0.15
echo ALL993DONE

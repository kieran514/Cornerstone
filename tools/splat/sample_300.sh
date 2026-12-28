#!/bin/bash
# Sampled attention on Boreas photos: a check on 100, then 300 in one run. After the COLMAP comparison.
S=${CORNERSTONE_DATA:-..}; B=$S/boreas/bench; Y=$S/splat/dmapenv/bin/python; O=$S/boreas/sampled; mkdir -p $O; L=experiments/selfteach/logs
export TRITON_CACHE_DIR=$S/splat/cache/triton PYTORCH_ALLOC_CONF=expandable_segments:True
until grep -q HOLDDONE $L/bench_hold.log; do sleep 3; done
r() { timeout 900 $Y -W ignore tools/splat/loopmap_sampled.py $B/$1/images $O/$2.npz "${@:3}" 2>&1 | grep -v "^[IW]2026" | tail -2 | cut -c1-260 | sed "s/^/$2: /"; }
r 100 100_exact exact; r 100 100_all fixed 1.0; r 100 100_fresh20 fresh 0.2
$Y tools/splat/sample_score.py $B/100/init.npz $O/100_{exact,all,fresh20}.npz; echo CHECKDONE
r 300 300_asap asap; r 300 300_light asap_light
for s in 0 1; do r 300 300_fixed20_$s fixed 0.2 $s; r 300 300_fresh20_$s fresh 0.2 $s; done
for p in 15 25; do r 300 300_fixed$p fixed 0.$p; r 300 300_fresh$p fresh 0.$p; done
r 300 300_exact exact
$Y tools/splat/sample_score.py $B/300/{init,init200,colmap}.npz $O/300_*.npz
echo SAMPLEDONE

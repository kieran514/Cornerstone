#!/bin/bash
# The corner map on Niantic's Wayspots (10 scenes): LoopMap depth for 150 mapped photos, then every 3rd new photo.
W=${CORNERSTONE_DATA:-..}/vps_ace/public/wayspots; L=experiments/selfteach/logs; export PYTHONPATH=.:tools OMP_NUM_THREADS=2 TRITON_CACHE_DIR=${CORNERSTONE_DATA:-..}/splat/cache/triton MOST=150 TURN=1 STEP=3
S="cubes wintersign inscription therock tendrils map squarebench statue lawn"
${CORNERSTONE_DATA:-..}/splat/dmapenv/bin/python -W ignore vps/public.py depth $(for s in $S; do echo $W/wayspots_$s; done) > $L/ways_depth.log 2>&1 &
D=$!
one(){ for s in $*; do until [ -s $W/wayspots_$s/corner_map/depth.npz ] && grep -q "wayspots_$s .*used" $L/ways_depth.log $L/ways_bears.log 2>/dev/null; do kill -0 $D 2>/dev/null || { grep -q "wayspots_$s .*used" $L/ways_depth.log $L/ways_bears.log || { echo "NO DEPTH $s"; continue 2; }; break; }; sleep 2; done
python -W ignore vps/public.py run $W/wayspots_$s 2>&1 | grep -v INFO | tail -3; done; }
one bears cubes inscription tendrils squarebench lawn > $L/ways_a.log 2>&1 & one wintersign therock map statue > $L/ways_b.log 2>&1 & wait; cat $L/ways_depth.log $L/ways_a.log $L/ways_b.log | grep -v INFO; echo WAYSDONE

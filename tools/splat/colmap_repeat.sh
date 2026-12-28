#!/bin/bash
# COLMAP differs from run to run: three more, after the timed splats so nothing disturbs those.
L=experiments/selfteach/logs/fair.log; S=${CORNERSTONE_DATA:-..}/splat; R=$S/clip/fair; D=$S/dmapenv/bin/python; T=tools/splat
until grep -q "FAIRDONE\|FAILED" $L; do sleep 5; done
grep -q FAILED $L && { echo "fair run failed"; exit 1; }
for k in 2 3 4; do
  $D $T/colmap_poses.py $S/clip/images $R/colmap_run$k 2>&1 | grep "^COLMAP" | cut -c1-200
  $D $T/export.py $R/colmap_run$k/sparse/0 $R/colmap_run$k.npz
done
$D $T/pose_error.py $R/colmap.npz $R/colmap_run{2,3,4}.npz $S/clip/result/colmap.npz
echo REPEATDONE

#!/bin/bash
# Same clip, three sources of poses, same splat training. Waits for the GPU.
S=${CORNERSTONE_DATA:-..}/splat; T=$PWD/tools/splat; LAM=experiments/selfteach/logs/lamaria.log
export DMAP_CACHE_DIR=$S/cache TRITON_CACHE_DIR=$S/cache/triton TORCH_HOME=$S/cache/torch
until grep -q "FINISHED\|failed" $LAM && [ -d $S/splatenv/lib/python3.10/site-packages/gsplat ]; do sleep 10; done
sleep 10
D=$S/dmapenv/bin; G=$S/splatenv/bin/python; I=$S/clip/images; R=$S/clip/result; mkdir -p $R
[ -f $R/colmap/info.json ] || $D/python $T/colmap_poses.py $I $R/colmap 2>&1 | grep -v "^[IW][0-9]" | tail -5
if [ ! -f $R/dmap/poses.npz ]; then
  /usr/bin/time -f "dmap wall %e s, host memory %M KB" $D/dmap reconstruct $I --out $R/dmap --weights $S/weights --sequential --save-initial 2>&1 | tail -40
fi
$D/python $T/export.py $R/colmap/sparse/0 $R/colmap.npz
$D/python $T/export.py $R/dmap/sparse/0 $R/dmap.npz
$D/python $T/export.py $R/dmap/initial/sparse/0 $R/loopmap.npz
for m in colmap loopmap dmap; do [ -f $R/$m.npz ] && $G -W ignore $T/train.py $I $R/$m.npz $R/splat_$m; done
echo COMPAREDONE

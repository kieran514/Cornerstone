#!/bin/bash
# DMap with fewer pairs per photo until it fits on 12 GB, then the two missing splats.
S=${CORNERSTONE_DATA:-..}/splat; T=$PWD/tools/splat; I=$S/clip/images; R=$S/clip/result
export DMAP_CACHE_DIR=$S/cache TRITON_CACHE_DIR=$S/cache/triton TORCH_HOME=$S/cache/torch PYTORCH_ALLOC_CONF=expandable_segments:True
D=$S/dmapenv/bin; G=$S/splatenv/bin/python
for n in 8 6 4; do
  O=$R/dmap_$n
  [ -f $O/poses.npz ] || /usr/bin/time -f "dmap pairs $n: wall %e s, host memory %M KB" $D/dmap reconstruct $I --out $O --weights $S/weights --sequential --save-initial --set matching.pairs_per_view=$n 2>&1 | grep -v "INFO dinov3" | tail -30
  [ -f $O/poses.npz ] && break
done
[ -f $O/poses.npz ] || { echo "DMap does not fit"; exit 1; }
$D/python $T/export.py $O/sparse/0 $R/dmap.npz
$D/python $T/export.py $O/initial/sparse/0 $R/loopmap.npz
for m in loopmap dmap; do $G -W ignore $T/train.py $I $R/$m.npz $R/splat_$m; done
echo COMPAREDONE

#!/bin/bash
# Refine every block with BA, build the VPS map, then test it from the saved files. One GPU job at a time: the filter runs beside it.
export PYTHONPATH=.:tools; L=experiments/selfteach/logs; S=out/birmingham_fixed; Y=".venv/bin/python -W ignore"
for try in 1 2 3; do for b in $(seq 0 19); do [ -e $S/ba/block_$(printf %03d $b).npz ] || $Y vps/refine.py $S $S/ba $b 2>&1 | grep -E "^block|OutOfMemoryError" | cut -c1-260 >> $L/refine.log; done; done
[ $(ls $S/ba/block_*.npz | wc -l) = 20 ] || { tail -5 $L/refine.log; echo REFINEFAILED; exit; }
$Y vps/build_map.py --scene $S --ba $S/ba --out $S/vps_ba --steps 2500 2>&1 | grep --line-buffered -v INFO > $L/vps_ba.log
BA=$S/ba $Y vps/check_map.py saved $S $S/vps_ba 2>&1 | grep -v INFO > $L/vps_saved.log
BA=$S/ba $Y vps/check_map.py gap $S 4 10 16 2>&1 | grep -v INFO > $L/vps_gap_ba.log; $Y vps/check_map.py gap $S 4 10 16 2>&1 | grep -v INFO > $L/vps_gap.log
cat $L/refine.log; grep saved $L/vps_ba.log; tail -4 $L/vps_saved.log $L/vps_gap_ba.log $L/vps_gap.log; echo VPSDONE

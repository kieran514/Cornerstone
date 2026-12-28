#!/bin/bash
# The saved corner map on KITTI and Boreas, Birmingham packed beside it, then upright Wayspots.
P=python; V=${CORNERSTONE_DATA:-..}/vps_ace; L=experiments/selfteach/logs; export PYTHONPATH=.:tools OMP_NUM_THREADS=2
set -- $(python3 -c "import json;print(*[b['name'] for b in json.load(open('$V/revisit/blocks.json'))])")
( $P -W ignore vps/corner_eval.py kitti $1 $2 $3 $4 $5 $6; $P -W ignore vps/corner_eval.py boreas boreas_900 boreas_2200 ) > $L/ce_a.log 2>&1 &
( $P -W ignore vps/corner_eval.py kitti $7 $8 $9 ${10} ${11}; $P -W ignore vps/corner_eval.py boreas boreas_4700 boreas_6000; $P -W ignore vps/corner_map.py pack out/birmingham_auto $V/birmingham out/birmingham_auto/vps_corners ) > $L/ce_b.log 2>&1 & wait
grep -hv INFO $L/ce_a.log $L/ce_b.log | tail -45; .venv/bin/python -W ignore vps/corner_eval.py table 2>&1 | grep -v INFO; echo STREETSDONE
W="cubes inscription lawn map statue"; X="bears squarebench tendrils therock wintersign"; $P -W ignore vps/corner_eval.py ways $(for s in $W; do echo wayspots_$s; done) > $L/ce_c.log 2>&1 & $P -W ignore vps/corner_eval.py ways $(for s in $X; do echo wayspots_$s; done) > $L/ce_d.log 2>&1 & wait
grep -hv INFO $L/ce_c.log $L/ce_d.log | tail; .venv/bin/python -W ignore vps/corner_eval.py table 2>&1 | grep -v INFO | sed -n '/== ways/,$p'; echo EVALDONE

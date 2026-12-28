#!/bin/bash
# When ACE's weather runs are done: pause before ACE-G, do the upright Wayspots comparison, then ACE-G.
V=${CORNERSTONE_DATA:-..}/vps_ace; L=experiments/selfteach/logs; W=$V/public/wayspots_up; export PYTHONPATH=.:tools
until grep -q ACECDONE $L/weather2.log; do sleep 1; done
pkill -f "^bash tools/run_weather2.sh"; sleep 1; for p in $(pgrep -f "run_ace.sh acegc") $(pgrep -f "session_id acegc-boreas"); do kill $p; done; pkill -f "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l"; sleep 4
S="bears cubes inscription lawn map squarebench statue tendrils therock wintersign"; set -- $S
go(){ for s in "$@"; do MOST=150 STEP=3 OMP_NUM_THREADS=2 python -W ignore vps/public.py run $W/wayspots_$s 2>&1 | grep "photos |"; done; }
go $1 $2 $3 $4 $5 > $L/up_a.log & go $6 $7 $8 $9 ${10} > $L/up_b.log & wait; cat $L/up_a.log $L/up_b.log; echo UPOURSDONE
for s in $S; do ROOT=$W bash tools/run_ace.sh aceup ace.yaml "" "" wayspots_$s; .venv/bin/python -W ignore vps/upright.py score aceup | grep "_$s "; done
mkdir -p $V/public/side; for s in bears squarebench; do mkdir -p $V/public/side/wayspots_$s; ln -sfn $V/public/wayspots/wayspots_$s/train $V/public/side/wayspots_$s/map; ln -sfn $V/public/wayspots/wayspots_$s/test $V/public/side/wayspots_$s/query; ROOT=$V/public/side bash tools/run_ace.sh aceside ace.yaml "" "" wayspots_$s; ln -sf $V/public/side/ace_out/aceside-wayspots_${s}_registered_poses.txt $W/ace_out/; done
.venv/bin/python -W ignore vps/upright.py score aceup aceside; echo UPACEDONE
bash tools/run_weather2.sh > $L/weather3.log 2>&1; grep -v INFO $L/weather3.log | tail -45; echo ALLDONE

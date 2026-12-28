#!/bin/bash
# After Wayspots: summer map vs night, rain, snow. One job at a time on the GPU, so the times count; peak memory every 0.5 s.
V=${CORNERSTONE_DATA:-..}/vps_ace; L=experiments/selfteach/logs; export PYTHONPATH=.:tools OMP_NUM_THREADS=4 TRITON_CACHE_DIR=${CORNERSTONE_DATA:-..}/splat/cache/triton MOST=150 TURN=0
N="boreas_900 boreas_2200 boreas_4700 boreas_6000"; S=$(for n in $N; do echo $V/public/$n; done); A=$V/env/bin/python; P=python
until grep -q WAYSDONE $WAYS && grep -q FETCHDONE $FETCH; do sleep 3; done
for s in $S; do ln -sfn train $s/map; done
peak(){ n=$1; shift; ( m=0; while :; do x=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ $x -gt $m ] && m=$x && echo $m > $L/peak_$n; sleep .5; done ) & w=$!; t=$(date +%s); "$@"; echo "PEAK $n $(cat $L/peak_$n) MiB, $(($(date +%s)-t)) s"; kill $w; }
echo "idle $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
peak ours_loopmap ${CORNERSTONE_DATA:-..}/splat/dmapenv/bin/python -W ignore vps/public.py depth $S 2>&1 | grep -v INFO
peak ours_corners $P -W ignore vps/weather.py ours $S 2>&1 | grep -v INFO | tail -8
ROOT=$V/public peak ace_train bash $PWD/tools/run_ace.sh ace ace.yaml "" "" $N
peak ace_use $A -W ignore vps/weather.py ace ace $S 2>&1 | grep -E "^ace|PEAK|Error"
.venv/bin/python -W ignore vps/weather.py table $S 2>&1 | grep -v INFO; echo OURSACEDONE
for n in $N; do ROOT=$V/public peak aceg_train bash $PWD/tools/run_ace.sh acegfull ace_g_5min.yaml "--buffer_device cpu" "" $n; peak aceg_use $A -W ignore vps/weather.py ace acegfull $V/public/$n 2>&1 | grep -E "^ace|PEAK|Error"; done
.venv/bin/python -W ignore vps/weather.py table $S 2>&1 | grep -v INFO; echo WEATHERDONE

#!/bin/bash
# ACE again with centred positions (its half-precision numbers are too coarse a kilometre from zero), then ACE-G at its published settings.
V=${CORNERSTONE_DATA:-..}/vps_ace; L=experiments/selfteach/logs; export PYTHONPATH=.:tools OMP_NUM_THREADS=4; N="boreas_900 boreas_2200 boreas_4700 boreas_6000"; S=$(for n in $N; do echo $V/public/$n; done); A=$V/env/bin/python
peak(){ local n=$1; shift; ( m=0; while :; do x=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ $x -gt $m ] && m=$x && echo $m > $L/peak_$n; sleep .5; done ) & local w=$! t=$(date +%s); "$@"; echo "PEAK $n $(cat $L/peak_$n) MiB, $(($(date +%s)-t)) s"; kill $w; }
echo

for n in $N; do ROOT=$V/public peak acegc_train bash $PWD/tools/run_ace.sh acegc ace_g_5min.yaml "--buffer_device cpu" "" $n; peak acegc_use $A -W ignore vps/weather.py ace acegc $V/public/$n 2>&1 | grep -E "^ace|PEAK|Error"; .venv/bin/python -W ignore vps/weather.py table $V/public/$n 2>&1 | grep acegc; done
.venv/bin/python -W ignore vps/weather.py table $S 2>&1 | grep -v INFO; echo WEATHER2DONE

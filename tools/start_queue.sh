#!/bin/bash
# After the dashcam queue: the new start (navpf4) on the four tuning drives, then on every old benchmark, one seed each.
cd "$(dirname "$0")/.."; export PYTHONPATH=.:tools PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True SHARE=0.6 SEEDS=0
while pgrep -f tools/dashcam_all.py >/dev/null; do sleep 5; done
P=".venv/bin/python -W ignore"; F='^trip|direction|Error|CHOOSE'
H="${START_A:?Set START_A='LAT LON'}"; K="${START_B:?Set START_B='LAT LON'}"
for j in "3 $K" "14 $H" "2 $H" "9 $H" "19 $H" "22 $K"; do ROADS=1 SEEDS=0,1 TAG=road $P tools/refilter_next.py $j 25 2>&1 | grep --line-buffered -E "$F"; done; $P tools/offroad.py 2 3 9 14 19 22 2>&1 | grep rulerroad; echo ROADSDONE
for j in "2 $H" "3 $K" "9 $H" "22 $K"; do SEEDS=0,1 TAG=next $P tools/refilter_next.py $j 25 2>&1 | grep --line-buffered -E "$F"; done; echo DRIVESDONE
for i in loopmap:{s04,s07,0020,s01,s10,0033,0018,0027,s02,s08} live:{0020,0033,0018,0027} walk:{R_11_5cp,R_12_10cp,sequence_1_19} boreas:boreas-2021-08-05-13-34; do $P tools/height_test.py choose $i 2>&1 | grep --line-buffered -E "$F"; done; echo STARTDONE

#!/bin/bash
# ACE on upright Wayspots, then ACE-G on Boreas, one at a time.
V=${CORNERSTONE_DATA:-..}/vps_ace; W=$V/public/wayspots_up; P=python; export PYTHONPATH=.:tools
for s in bears cubes inscription lawn map squarebench statue tendrils therock wintersign; do ROOT=$W bash tools/run_ace.sh aceup ace.yaml "" "" wayspots_$s; .venv/bin/python -W ignore vps/upright.py score aceup | grep "_$s "; done
for s in bears squarebench; do D=$V/public/side/wayspots_$s; mkdir -p $D; ln -sfn $V/public/wayspots/wayspots_$s/train $D/map; ln -sfn $V/public/wayspots/wayspots_$s/test $D/query; ROOT=$V/public/side bash tools/run_ace.sh aceside ace.yaml "" "" wayspots_$s; ln -sf $V/public/side/ace_out/aceside-wayspots_${s}_registered_poses.txt $W/ace_out/; done
.venv/bin/python -W ignore vps/upright.py score aceup aceside; echo UPACEDONE
bash tools/run_weather2.sh 2>&1 | grep -v INFO; echo LASTDONE

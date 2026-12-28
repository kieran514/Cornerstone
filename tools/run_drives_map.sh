#!/bin/bash
# the covering drive pieces: refine the shape (lens fixed at its measured focal), set it back on the fused route, pack S2 cells
set -o pipefail
cd "$(dirname "$0")/.."; N=${CORNERSTONE_DATA:-..}/dashcam/map; PY=.venv/bin/python; MP=python; OUT=out/birmingham_drives/vps_s2; export PYTHONPATH=.:tools FOCAL=1000 HEAL=1 HOLD=0.1
mkdir -p $OUT
for t in 02 17 19 18 03 15; do
  date +%T; echo "trip $t"
  [ -f $N/trip$t/shape.npz ] || $PY -W ignore vps/whole_walk.py $N/trip$t $N/trip$t/shape.npz 2>&1 | grep -v INFO | cut -c1-260
  $PY -W ignore vps/place_drive.py $((10#$t)) $N/trip$t/shape.npz $N/trip$t/whole.npz 2>&1 | grep -v INFO || { echo "MAPFAILED trip $t"; exit 1; }
  $MP -W ignore vps/tiles.py pack $N/trip$t $N/trip$t/whole.npz $OUT 16 d$t 2>&1 | grep -v INFO | tail -1 || { echo "MAPFAILED trip $t"; exit 1; }
done
date +%T; du -sh $OUT; echo MAPDONE

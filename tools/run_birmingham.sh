#!/bin/bash
# The user's walk: first 3 minutes, then all of it, reusing the finished LoopMap windows. Settings frozen.
cd .; S=${CORNERSTONE_DATA:-..}; L=experiments/selfteach/logs
export LOOPMAP_HOME=$S/loopmap_fast TRITON_CACHE_DIR=$S/splat/cache/triton
read LAT LON < out/birmingham_start.txt  # not in the repository
V=${CORNERSTONE_DATA:-..}/birmingham/IMG_6162.mov; A=out/birmingham/work; B=out/birmingham_3min/work
mkdir -p $A/photos $B/photos
if ! [ -e $A/extracted ]; then ffmpeg -v error -y -threads 6 -i $V -vf "fps=10,scale='min(1280,iw)':-2" -q:v 3 -start_number 0 $A/photos/%06d.jpg && touch $A/extracted || exit 1; fi
echo "photos: $(ls $A/photos | wc -l)"
for i in $(seq 0 1799); do ln -f $A/photos/$(printf %06d $i).jpg $B/photos/; done
until grep -q ALL993DONE $L/sample_993.log; do sleep 3; done
go() { .venv/bin/python -W ignore run_video.py --video $V --lat $LAT --lon $LON --radius 20 --mode walk --height 1.5 "$@" 2>&1 | grep -v INFO; }
date +%T; go --name birmingham_3min --seconds 180; echo SHORTDONE
mkdir -p $A/chunks; for f in $(ls $B/chunks/chunk_*.npz | head -n -2); do cp -n $f $A/chunks/; done
date +%T; go --name birmingham; echo WALKDONE; date +%T

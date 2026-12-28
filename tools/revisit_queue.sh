#!/bin/bash
# Missing maps, ACE-G's speed alone, then ACE at its published settings on every block.
L=experiments/selfteach/logs; R=${CORNERSTONE_DATA:-..}/vps_ace; B=$(ls $R/revisit | grep ^00)
until grep -q REVISITDONE $L/revisit.log; do sleep 3; done
bash tools/run_revisit.sh > $L/revisit2.log 2>&1; cat $L/revisit2.log | cut -c1-260; echo MAPSDONE
(cd $R/weights; $R/env/bin/python -W ignore $1 2>&1 | grep -E "GiB|Error" | cut -c1-200); echo BENCHDONE
bash tools/run_ace.sh ace ace.yaml "" "" $B; echo ACEDONE

#!/bin/bash
cd "$(dirname "$0")/.."; L=experiments/selfteach/logs; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while pgrep -f "kitti_rest.py run loopmap mom 0033 s02" >/dev/null; do sleep 2; done
one() { t=$1; shift; for i in 1 2 3 4; do .venv/bin/python -W ignore tools/norestart.py $* >> $L/nr_$t.log 2>&1 && return 0; echo "retry $t $*"; sleep 15; done; echo "FAILED $t $*"; }
A="s10 0033 s04 s07 0020 s02"; B="s08 0018 0027 s01"
(one a loopmap pose 3 $A; one a loopmap mom 3 $A; one a rtk pose 1 $A) &
(one b loopmap pose 3 $B; one b loopmap mom 3 $B; one b rtk pose 1 $B) &
wait; CUDA_VISIBLE_DEVICES="" .venv/bin/python -W ignore tools/mom_table.py "loopmap norestart" "loopmap norestartmom" "rtk norestart" "loopmap mom" 2>&1 | grep -v INFO
echo NRDONE

#!/bin/bash
# run_final.sh SIGMA JOIN: after the sweep. Frozen filter on all ten, live LoopMap, rtk smoothing.
cd "$(dirname "$0")/.."; L=experiments/selfteach/logs; LM=${CORNERSTONE_DATA:-..}/loopmap; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
sha256sum -c $L/navpf2.sha256 || exit 1
one() { t=$1; shift; for i in 1 2 3 4; do .venv/bin/python -W ignore tools/navpf2.py $* >> $L/final_$t.log 2>&1 && { echo "done $t $1 $2 $(date +%H:%M)"; return 0; }; echo "retry $t $*"; sleep 15; done; echo "FAILED $t $*"; }
# live LoopMap first and alone on the GPU, so that its timing counts
for x in "2011_09_30 0020 0020live" "2011_09_30 0033 0033live" "2011_09_30 0018 0018live" "2011_10_03 0027 0027live"; do
  set -- $x; $LM/venv/bin/python -W ignore $LM/live.py $x 2>&1 | grep windows || echo "FAILED live $x"; .venv/bin/python tools/loopmap_chain.py $3 | cut -c1-60; done
S=$SIGMA; J=$JOIN
(one a loopmap mom 3 $S $J tight s10 0033 s04 s07 0020 s02; one a live mom 3 $S $J tight 0020 0033) &
(one b loopmap mom 3 $S $J tight s08 0018 0027 s01; one b live mom 3 $S $J tight 0018 0027) &
wait; echo FINALDONE

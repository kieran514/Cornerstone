#!/bin/bash
# Finish the runs of run_six.sh. Finished runs are skipped, so a retry after a full GPU is safe.
cd "$(dirname "$0")/.."; L=experiments/selfteach/logs; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
sha256sum -c $L/navpf.sha256 || exit 1
one() { # TAG MOTION START DRIVES
  for t in 1 2 3 4; do .venv/bin/python -W ignore tools/kitti_rest.py run $2 $3 $4 >> $L/rest_$1.log 2>&1 && { echo "done $1"; return 0; }; echo "retry $1"; sleep 20; done; echo "FAILED $1"; return 1; }
(one mom_a loopmap mom "s04 s07 s10 0020 0033 s02"; one rtk_a rtk pose "s04 s07 s10 s02") & A=$!
(while pgrep -f "kitti_rest.py run loopmap mom s01" >/dev/null; do sleep 3; done; one mom_b loopmap mom "s01 s08 0018 0027"; one rtk_b rtk pose "s08 s01") & B=$!
wait $A; a=$?; wait $B; b=$?
[ $a$b = 00 ] && echo RESTDONE || echo "FAILED some"

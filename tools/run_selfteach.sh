#!/bin/bash
# Resumable queue: ARM:SEED ... Finished runs are skipped. Only reads the GPU sensors.
cd "$(dirname "$0")/.."; O=experiments/selfteach; L=$O/logs; P=".venv/bin/python -W ignore tools/selfteach.py"
nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,memory.used,utilization.gpu,pstate --format=csv,noheader -l 2 >> $L/gpu.csv & M=$!
trap "kill $M" EXIT
for r in "$@"; do a=${r%:*}; s=${r#*:}
  if [ ! -e $O/eval_${a}_$s.npz ]; then
    [ -e $O/head_${a}_$s.pt ] || $P train --arm $a --seed $s 2>&1 | grep -v INFO
    $P eval --arm $a --seed $s 2>&1 | grep -v INFO
    [ -e $O/eval_${a}_$s.npz ] || { echo "FAILED $r"; exit 1; }
  fi
done; echo QUEUEDONE

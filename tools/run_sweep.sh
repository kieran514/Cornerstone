#!/bin/bash
# Scale noise, chosen on 0020 only: lowest mean 2D ATE of 3 seeds, position-only start, causal output.
cd "$(dirname "$0")/.."; L=experiments/selfteach/logs; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
r() { .venv/bin/python -W ignore tools/navpf2.py loopmap mom 3 $1 $2 $3 0020 2>&1 | grep -v INFO | tee -a $L/sweep_$3.log; }
(r 0.02 0.02 sw2; r 0.0025 0.0025 sw025; r 0.001 0.02 swj) &
(r 0.005 0.005 sw05; r 0.001 0.001 sw01) &
wait; echo SWEEPDONE

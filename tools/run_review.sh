#!/bin/bash
# The experiments answering the review, after the missing seeds. Safe to restart.
cd "$(dirname "$0")/.."; L=experiments/selfteach/logs; P=".venv/bin/python -W ignore"
until grep -qE "QUEUEDONE|FAILED" $L/queue1.log; do sleep 3; done
grep -q QUEUEDONE $L/queue1.log || { echo "QUEUE1 FAILED"; exit 1; }
$P tools/check_unfrozen.py > $L/check.log 2>&1; grep -v INFO $L/check.log | tail -5
grep -q "CHECK OK" $L/check.log || { echo "CHECK FAILED"; exit 1; }
$P tools/selfteach.py teacher --rotations 256 2>&1 | grep -v INFO
$P tools/selfteach.py eval --arm original 2>&1 | grep -v INFO
./tools/run_selfteach.sh gt2_unf:0 fused2_unf:0 gt2_unf:1 fused2_unf:1
$P tools/summarize_selfteach.py; $P tools/analyze_review.py; echo ALLDONE

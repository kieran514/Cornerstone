#!/bin/bash
# after the compression test: links between overlapping drives; pairs whose routes did not change are kept
cd "$(dirname "$0")/.."; L=experiments/selfteach/logs
until grep -q SMALLERDONE $L/smaller.log 2>/dev/null; do pgrep -f tools/run_smaller.sh >/dev/null || { grep -q SMALLERDONE $L/smaller.log || { echo "MATCHFAILED: the compression test stopped early"; exit 1; }; }; sleep 10; done
date +%T; PYTHONPATH=.:tools python -W ignore -u tools/fuse_match.py 2>&1 | grep -v INFO; date +%T; echo MATCHENDED

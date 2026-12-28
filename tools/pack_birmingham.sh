#!/bin/bash
# ACE at its published settings on all 20 Birmingham blocks, after the KITTI tests; then pack the private map.
L=experiments/selfteach/logs; W=${CORNERSTONE_DATA:-..}/vps_ace/birmingham
until grep -q ACEGDONE $L/revisit_queue2.log; do sleep 5; done
ROOT=$W bash tools/run_ace.sh ace ace.yaml "" "" $(ls $W | grep ^block_)
PYTHONPATH=.:tools .venv/bin/python -W ignore vps/ace_map.py pack - $W ace out/birmingham_auto/vps_ace 2>&1 | grep -v INFO; echo PACKDONE

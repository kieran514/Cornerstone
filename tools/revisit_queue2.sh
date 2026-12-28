#!/bin/bash
# ACE-G after ACE: a quarter of the published batch on every street of drive 0018 (good GPS), then the published settings on one street.
L=experiments/selfteach/logs; until grep -q ACEDONE $L/revisit_queue.log; do sleep 3; done
bash tools/run_ace.sh acegq ace_g_5min.yaml "--batch_size 10240 --buffer_device cpu" "" 0018_0524 0018_0675 0018_0030 0018_0789; echo QUARTERDONE
bash tools/run_ace.sh acegfull ace_g_5min.yaml "--buffer_device cpu" "" 0018_0524; echo ACEGDONE

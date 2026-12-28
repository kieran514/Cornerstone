#!/bin/bash
# After the chunks: join them, then the frozen filter with LoopMap's motion, then 3D errors.
cd "$(dirname "$0")/.."; L=experiments/selfteach/logs; C=${CORNERSTONE_DATA:-..}/loopmap/chunks.log
until grep -q "CHUNKSDONE 0027" $C; do grep -q FAILED $C && { echo "FAILED chunks"; exit 1; }; sleep 3; done
sleep 5; set -e
.venv/bin/python tools/loopmap_chain.py 0033 0018 0020 0027
sha256sum -c $L/navpf.sha256
a=""; for d in "0033 0020" "0018"; do .venv/bin/python -W ignore tools/navpf_lm.py $d > $L/navpf_lm_${d%% *}.log 2>&1 & a="$a $!"; done; for p in $a; do wait $p; done
.venv/bin/python -W ignore tools/navpf_lm.py 0027 > $L/navpf_lm_0027.log 2>&1
cat $L/navpf_lm_00*.log | grep -v INFO
CUDA_VISIBLE_DEVICES="" .venv/bin/python -W ignore tools/ate3d.py 2>&1 | grep -v INFO
echo FINISHED

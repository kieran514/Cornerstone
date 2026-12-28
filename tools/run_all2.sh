#!/bin/bash
cd "$(dirname "$0")/.."; L=experiments/selfteach/logs
until grep -q SWEEPDONE $L/sweep.log; do pgrep -f tools/run_sweep.sh >/dev/null || { sleep 2; grep -q SWEEPDONE $L/sweep.log || { echo "FAILED sweep"; exit 1; }; }; sleep 3; done
CUDA_VISIBLE_DEVICES="" .venv/bin/python -W ignore tools/pick_scale.py 2>&1 | grep -v INFO
[ -e $L/navpf2_config.json ] || { echo "FAILED choice"; exit 1; }
sha256sum tools/navpf2.py $L/navpf2_config.json > $L/navpf2.sha256
export SIGMA=$(.venv/bin/python -c "import json;print(json.load(open('$L/navpf2_config.json'))['sigma'])") JOIN=$(.venv/bin/python -c "import json;print(json.load(open('$L/navpf2_config.json'))['join'])")
./tools/run_final.sh

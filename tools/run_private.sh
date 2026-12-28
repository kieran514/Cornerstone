#!/bin/bash
# People and vehicles, then the maps that give away less, on all KITTI streets.
P=python; L=experiments/selfteach/logs; export PYTHONPATH=.:tools OMP_NUM_THREADS=2
ALL=$(python3 -c "import json;print(*[b['name'] for b in json.load(open('${CORNERSTONE_DATA:-..}/vps_ace/revisit/blocks.json'))])"); set -- $ALL
$P -W ignore vps/private.py masks $ALL > $L/private_masks.log 2>&1; tail -11 $L/private_masks.log
until grep -q HARDDONE "$OLD"; do sleep 2; done
$P -W ignore vps/private.py test $1 $2 $3 $4 $5 $6 > $L/private_a.log 2>&1 & $P -W ignore vps/private.py test $7 $8 $9 ${10} ${11} > $L/private_b.log 2>&1 & wait
grep -h photos $L/private_a.log $L/private_b.log; for c in easy far; do .venv/bin/python -W ignore vps/table.py $(for m in all alls d5k1024 d5k1024s d5k512 d5k512s d5k256 d5k256s d10k512 d10k512s d10k256 d10k256s d20k1024 d20k1024s d20k512 d20k512s d20k256 d20k256s; do echo prv_${c}_$m; done) 2>&1 | grep -v INFO & done; wait; echo PRIVATEDONE

#!/bin/bash
# Patch-sampling test on all KITTI streets, three at a time.
P=python; L=experiments/selfteach/logs; export PYTHONPATH=.:tools OMP_NUM_THREADS=2; rm -f $L/patches_?.log
go(){ o=$1; shift; $P -W ignore vps/patches.py "$@" 2>&1 | grep --line-buffered -v INFO > $L/patches_$o.log; }
go a 0018_0030 0018_0675 0018_0789 0027_0030 & go b 0027_0101 0027_0395 0027_0516 & go c 0027_0680 0027_0801 0027_2337 0018_0524 & wait
cat $L/patches_?.log; for c in easy dark far fardark; do .venv/bin/python -W ignore vps/table.py $(for m in 1sep 9sep $(for N in 1 9; do for h in rand best rep; do for k in 128 256 512 1024 2048; do echo $N$h$k; done; done; done); do echo pt_${c}_$m; done) 2>&1 | grep -v INFO & done; wait; echo PATCHESDONE

#!/bin/bash
# The nearby-photos baseline on all KITTI streets, three at a time; 0018_0524 last and alone, for honest timings.
P=python; L=experiments/selfteach/logs; export PYTHONPATH=.:tools OMP_NUM_THREADS=2; rm -f $L/near_[abcd].log
go(){ o=$1; shift; $P -W ignore vps/nearby.py "$@" 2>&1 | grep --line-buffered -v INFO > $L/near_$o.log; }
go a 0018_0030 0018_0675 0018_0789 0027_0030 & go b 0027_0101 0027_0395 0027_0516 & go c 0027_0680 0027_0801 0027_2337 & wait
go d 0018_0524; cat $L/near_[abcd].log
.venv/bin/python -W ignore vps/kitti_revisit.py score $(for n in 1 3 9 20; do echo near_gps${n}_depth near_look${n}_depth; done) near_thin5_depth near_thin10_depth near_thin20_depth sift ace > $L/near_score.log 2>&1; grep -E "ALL|^0018|^0027" $L/near_score.log; echo NEARDONE

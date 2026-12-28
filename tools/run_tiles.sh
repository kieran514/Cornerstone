#!/bin/bash
# After whole_walk.py: pack the S2 map, then the 100 unseen photos, the harder "nearby photos hidden" check, and wrong GPS.
P=python; export PYTHONPATH=.:tools OMP_NUM_THREADS=2; A=out/birmingham_auto; L=experiments/selfteach/logs
$P -W ignore vps/tiles.py pack $A $A/whole.npz $A/vps_s2 2>&1 | tail -4
$P -W ignore vps/seam_test.py new; $P -W ignore vps/seam_test.py far > $L/s2_far.log 2>&1 & $P -W ignore vps/seam_test.py wrong 20 50 > $L/s2_w1.log 2>&1 & $P -W ignore vps/seam_test.py wrong 100 0 > $L/s2_w2.log 2>&1 & wait
grep -h photos $L/s2_far.log $L/s2_w1.log $L/s2_w2.log; echo TILESDONE

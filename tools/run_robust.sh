#!/bin/bash
# Sturdier matching on Boreas: the right street, then photos of other streets. Four at a time.
P=python; export PYTHONPATH=.:tools OMP_NUM_THREADS=1; L=experiments/selfteach/logs
for w in "" wrong; do for s in 900 2200 4700 6000; do $P -W ignore vps/robust.py boreas_$s $w > $L/robust_$s$w.log 2>&1 & done; wait; .venv/bin/python vps/robust.py table; done; echo ROBUSTDONE

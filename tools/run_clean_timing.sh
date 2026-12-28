#!/bin/bash
# The matcher's timing with the GPU to itself, after the LoopMap test. Results under another name, the main ones stay.
until grep -q JOINTFASTDONE "$1"; do sleep 2; done; export PYTHONPATH=.:tools
TAG=tm STEP=4 CONDITIONS="easy far" python -W ignore vps/patches.py 0027_0680 2>&1 | grep -v INFO | tail -3
.venv/bin/python -W ignore vps/table.py $(for c in easy far; do for m in 1sep 9sep 1rep256 1rep512 1rep1024 9rep256 9rep512 9rep1024 9rep2048; do echo tm_${c}_$m; done; done) 2>&1 | grep -v INFO; echo TIMINGDONE

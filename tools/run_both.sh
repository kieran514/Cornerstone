#!/bin/bash
# The filter that carries both rulers, on everything, two at a time; then what was left of the height-only test.
export PYTHONPATH=.:tools; O=experiments/selfteach/logs
go() { for i in "${@:3}"; do .venv/bin/python -W ignore tools/height_test.py $2 $i 2>&1 | grep --line-buffered -E "HEIGHT|BOTH|Error" | tee -a $O/$2_$1.log; done; }
A="walk:sequence_1_19 loopmap:0033 loopmap:s01 loopmap:0027 loopmap:s07 live:0027 live:0020"
B="walk:R_12_10cp live:0033 boreas:boreas-2021-08-05-13-34 loopmap:s08 live:0018 loopmap:0018 loopmap:s10 loopmap:s04 loopmap:0020 loopmap:s02 walk:R_11_5cp"
go a both $A & go b both $B & wait; echo BOTHSECONDPASS; go a both $A $B; echo BOTHDONE
go a run $A & go b run $B & wait; go a run $A $B; echo HEIGHTDONE

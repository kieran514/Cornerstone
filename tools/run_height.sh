#!/bin/bash
# The height fix on everything, two at a time; finished runs are skipped, and a second pass retries failures.
export PYTHONPATH=.:tools; O=experiments/selfteach/logs; Y=".venv/bin/python -W ignore tools/height_test.py run"
go() { for i in "${@:2}"; do $Y $i 2>&1 | grep --line-buffered -E "HEIGHT|Error" | tee -a $O/height_$1.log; done; }
A="loopmap:s01 live:0033 walk:sequence_1_19 loopmap:0033 loopmap:0027 loopmap:s07 live:0027"
B="loopmap:s08 walk:R_12_10cp boreas:boreas-2021-08-05-13-34 live:0018 loopmap:0018 loopmap:s10 loopmap:s04 loopmap:0020 loopmap:s02 live:0020 walk:R_11_5cp"
go a $A & go b $B & wait; echo SECONDPASS; go a $A $B; echo HEIGHTDONE

#!/bin/bash
# waits for the road test, then scores the shrunken maps: two streets at a time
cd "$(dirname "$0")/.."; L=experiments/selfteach/logs; PY=python
while pgrep -f "road_test.py run" >/dev/null; do sleep 10; done; date +%T
for s in boreas_900 boreas_2200 boreas_4700 boreas_6000; do echo "$s"; echo "$s wrong"; done | xargs -P 3 -I{} sh -c "$PY -W ignore vps/smaller.py run {} 2>&1 | grep -v INFO"
.venv/bin/python -W ignore vps/smaller.py table; date +%T; echo SMALLERDONE

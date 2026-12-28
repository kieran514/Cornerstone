#!/bin/bash
# The held-out drives first, then two development drives without the shortcuts.
cd "$(dirname "$0")/.."
set -o pipefail
for d in "$@"; do
  [ -e experiments/selfteach/frozen_$d.npz ] || .venv/bin/python -W ignore tools/scale_frozen.py run $d 2>&1 | grep -v INFO || { echo "FAILED $d"; exit 1; }
done
echo QUEUEDONE

#!/bin/bash
# run_nav.sh "DRIVE MODE [options]" ...
cd "$(dirname "$0")/.."; set -o pipefail
for job in "$@"; do
  .venv/bin/python -W ignore tools/navfilter.py run $job 2>&1 | grep -v INFO || { echo "FAILED $job"; exit 1; }
done
echo QUEUEDONE

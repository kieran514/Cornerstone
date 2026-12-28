#!/bin/bash
# Per recording: wait for the download, extract the photos, run the frozen system.
D=${CORNERSTONE_DATA:-..}/lamaria; LOG=experiments/selfteach/logs
sha256sum -c --quiet $LOG/${FROZEN:-lamaria_frozen.sha256} || exit 1
for s in "$@"; do
  until [ -f $D/vrs/$s.vrs ]; do pgrep -f "[d]ownload_ranges.py" >/dev/null || { sleep 5; [ -f $D/vrs/$s.vrs ] || { echo "no download for $s"; exit 1; }; }; sleep 10; done
  $D/venv/bin/python tools/lamaria_extract.py $D $s 2>&1 | grep -v -E "INFO|DEBUG" || true
  [ -f $D/gt/$s.npz ] || { echo "extraction failed: $s"; exit 1; }
  PYTHONPATH=. .venv/bin/python -W ignore tools/lamaria_run.py run $s 2>&1 | grep --line-buffered -v INFO
  [ -f $D/runs/$s/smoothed_2.npz ] || { echo "run failed: $s"; exit 1; }
done
PYTHONPATH=. .venv/bin/python -W ignore tools/lamaria_run.py table 2>&1 | grep --line-buffered -v INFO
echo FINISHED

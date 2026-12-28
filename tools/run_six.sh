#!/bin/bash
# After the first four drives: LoopMap, odometry and the frozen filter on the other six.
cd "$(dirname "$0")/.."; L=experiments/selfteach/logs; LM=${CORNERSTONE_DATA:-..}/loopmap; D=$L/download_six.log
A=(s04 s07 s10 s01 s02 s08)
declare -A X=([s04]="2011_09_30 0016" [s07]="2011_09_30 0027" [s10]="2011_09_30 0034" [s01]="2011_10_03 0042" [s02]="2011_10_03 0034" [s08]="2011_09_30 1028")
declare -A R=([s04]=2011_09_30_drive_0016 [s07]=2011_09_30_drive_0027 [s10]=2011_09_30_drive_0034 [s01]=2011_10_03_drive_0042 [s02]=2011_10_03_drive_0034 [s08]=2011_09_30_drive_0028)
fail() { echo "FAILED $*"; exit 1; }
ready() { until grep -q "ready ${R[$1]} " $D; do pgrep -f download_kitti_partial.py >/dev/null || sleep 5; grep -q "ready ${R[$1]} " $D && break; pgrep -f download_kitti_partial.py >/dev/null || fail download $1; sleep 3; done; [ $1 != s08 ] || .venv/bin/python -W ignore tools/kitti_rest.py link >/dev/null || fail link; }
# odometry on the CPU, as soon as each drive is there
(for s in ${A[@]}; do ready $s; [ -e experiments/selfteach/vo_$s.npz ] || nice .venv/bin/python -W ignore tools/mono_vo.py ${X[$s]} $s > $L/vo_$s.log 2>&1 || fail vo $s; echo "odometry $s"; done; echo VODONE) & V=$!
until grep -qE "^FINISHED|^FAILED" $L/loopmap.log || ! pgrep -f tools/run_loopmap.sh >/dev/null; do sleep 3; done
for s in ${A[@]}; do ready $s; $LM/venv/bin/python -W ignore $LM/chunks.py ${X[$s]} $s >> $L/loopmap_six.log 2>&1 || fail loopmap $s; .venv/bin/python tools/loopmap_chain.py $s || fail chain $s; done
wait $V || fail odometry
sha256sum -c $L/navpf.sha256 || fail hash
go() { # MOTION START: two processes at a time, similar total length
  .venv/bin/python -W ignore tools/kitti_rest.py run $1 $2 $3 > $L/six_$1_$2_a.log 2>&1 & local a=$!
  .venv/bin/python -W ignore tools/kitti_rest.py run $1 $2 $4 > $L/six_$1_$2_b.log 2>&1 & local b=$!
  wait $a && wait $b || fail $1 $2; grep -hv INFO $L/six_$1_$2_[ab].log; }
S1="s04 s07 s10 s02"; S2="s01 s08"
go loopmap pose "$S1" "$S2"
go loopmap mom "$S1 0020 0033" "$S2 0018 0027"
go rtk pose "$S1" "$S2"
go vo pose "$S1" "$S2"
echo SIXDONE

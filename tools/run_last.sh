#!/bin/bash
# One job at a time: Birmingham check, timing alone, ACE on upright Wayspots, ACE-G on Boreas.
V=${CORNERSTONE_DATA:-..}/vps_ace; W=$V/public/wayspots_up; P=python; export PYTHONPATH=.:tools
until grep -q EVALDONE $EVAL; do sleep 2; done; sleep 3; OMP_NUM_THREADS=4
export OMP_NUM_THREADS; echo "GPU before timing: $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"
$P -W ignore $SPOT 2>&1 | grep SPOT; echo SPOTDONE
STEP=3 $P -W ignore vps/corner_eval.py boreas boreas_900 boreas_4700 2>&1 | grep "^boreas"; STEP=5 $P -W ignore vps/corner_eval.py kitti 0018_0524 0027_0516 2>&1 | grep "^kitti"
.venv/bin/python -I - <<'E'
import numpy as np,glob
for k in ("kitti","boreas"):
    Z=[np.load(f) for f in sorted(glob.glob(f"experiments/selfteach/corner/{k}_*_time.npz"))]; a,b,n=[np.concatenate([z[x][2:] for z in Z]) for x in ("ms1","ms9","n1")]; c=np.concatenate([z["cond"][2:] for z in Z])
    for q in dict.fromkeys(c): i=c==q; t=np.where(n[i]<40,a[i]+b[i],a[i]); print(f"TIME {k:6} {q:8} {i.sum():3} photos | one pass {np.median(a[i]):.0f} ms | the nine extra passes {np.median(b[i]):.0f} ms | with fallback median {np.median(t):.0f}, mean {t.mean():.0f} ms")
E
echo TIMEDONE
for s in bears cubes inscription lawn map squarebench statue tendrils therock wintersign; do ROOT=$W bash tools/run_ace.sh aceup ace.yaml "" "" wayspots_$s; .venv/bin/python -W ignore vps/upright.py score aceup | grep "_$s "; done
for s in bears squarebench; do D=$V/public/side/wayspots_$s; mkdir -p $D; ln -sfn $V/public/wayspots/wayspots_$s/train $D/map; ln -sfn $V/public/wayspots/wayspots_$s/test $D/query; ROOT=$V/public/side bash tools/run_ace.sh aceside ace.yaml "" "" wayspots_$s; ln -sf $V/public/side/ace_out/aceside-wayspots_${s}_registered_poses.txt $W/ace_out/; done
.venv/bin/python -W ignore vps/upright.py score aceup aceside; echo UPACEDONE
bash tools/run_weather2.sh 2>&1 | grep -v INFO; echo LASTDONE

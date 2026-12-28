#!/bin/bash
# ACE-G on five upright Wayspots, one after the other (about half an hour each on a 3060); finished scenes are kept. The phone page's GPU service is stopped meanwhile: they do not fit together.
cd "$(dirname "$0")/.."; V=${CORNERSTONE_DATA:-..}/vps_ace; systemctl --user stop cornerstone-vps; sleep 3
for s in lawn; do [ -e $V/public/wayspots_up/wayspots_$s/corner_map/poses.npz ] || STEP=3 PYTHONPATH=.:tools $HOME/anaconda3/envs/mapanything/bin/python -W ignore vps/public.py run $V/public/wayspots_up/wayspots_$s 2>&1 | grep small; done; .venv/bin/python vps/viewpoint.py aceup
for s in ${@:-cubes lawn squarebench tendrils inscription}; do date +%T; ROOT=$V/public/wayspots_up OMP_NUM_THREADS=4 bash tools/run_ace.sh acegup ace_g_5min.yaml "--buffer_device cpu" "" wayspots_$s; .venv/bin/python vps/viewpoint.py | tail -16; done; echo ACEGDONE

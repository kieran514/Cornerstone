#!/bin/bash
# run_ace.sh NAME CONFIG "TRAIN OPTIONS" "LOCALISE OPTIONS" BLOCK...   Niantic's ACE / ACE-G on the revisit blocks, their code unchanged.
R=${CORNERSTONE_DATA:-..}/vps_ace; Y=$R/env/bin/python; N=$1 C=$2 TR=$3 RE=$4; shift 4; T=${ROOT:-$R/revisit}; mkdir -p $T/ace_out; cd $R/weights
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for b in "$@"; do
  D=$T/$b; O=$T/ace_out; id=$N-$b; [ -e $O/$id.done ] && continue
  { $Y -W ignore ./tools/ace_train.py --config $C --dataset.rgb_files "$D/map/rgb/*.jpg" --dataset.pose_files "$D/map/poses/*.txt" --dataset.calibration_files "$D/map/calibration/*.txt" --session_id $id --output_dir $O --buffer_creation_workers 6 $TR && { [ ! -d "$D/query" ] ||
    $Y -W ignore -m ace_g.register_images --config $O/${id}_map.yaml --dataset.rgb_files "$D/query/rgb/*.jpg" --dataset.calibration_files "$D/query/calibration/*.txt" --output_dir $O --num_data_workers 4 $RE; }; } > $O/$id.log 2>&1 && touch $O/$id.done
  echo "$id: $(grep -oE 'Total time.*|Avg. proc.*|[A-Za-z.]*Error.*' $O/$id.log | tr '\n' ' ' | cut -c1-250)"
done

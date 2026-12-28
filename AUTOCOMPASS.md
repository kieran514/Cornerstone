# AutoCompass GPS supervision on an RTX 3060

Adds two losses of AutoCompass (arXiv 2609.02798) to OrienterNet, one config each:
- `autocompass_rel_3060`: relative poses, 0.1 * Eq. 7 + Eq. 11. The best in the paper. It
  trains on pairs from the same SfM cluster, at most 100 m apart, and has no GPS loss:
  the GPS only centers the map tiles.
- `autocompass_gps_3060`: "raw GPS", Eq. 4.

Not implemented: the relative-distance loss (Eq. 14) and combinations of GPS and
relative-pose losses, which are worse in the paper (Tab. 7).

Compare models on KITTI: `tools/download_kitti_test.py`, then
`.venv/bin/python tools/compare_kitti.py original=experiments/orienternet_mgl.ckpt new=experiments/<name>/last-step.ckpt`

Run everything from this folder.

1. Tests: `.venv/bin/python -m pytest tests -s`
2. Data: get a free token at https://www.mapillary.com/dashboard/developers, then:
   `read -rs MAPILLARY_TOKEN && export MAPILLARY_TOKEN` and `./prepare_mgl.sh toulouse`
3. Baseline, original weights:
   `.venv/bin/python -m maploc.evaluation.mapillary --experiment OrienterNet_MGL --output_dir outputs/baseline model.num_rotations=256 'data.scenes=[toulouse]'`
4. Short trial (about 1000 steps):
   `.venv/bin/python -m maploc.train --config-name autocompass_gps_3060 experiment.name=gps_trial training.trainer.max_steps=1000`
5. Fine-tune (50k steps): same command with another name and without `max_steps`.
6. Evaluate: step 3 with `--experiment <name>`.

Measured on this 3060 with synthetic images: about 2.4 batches/s and a peak of 8.5 GB
including the desktop, i.e. about 1.5 days for 50k steps. Checkpoints are 660 MB each.

Caveats
- OrienterNet divides its match scores by the batch size. The configs set
  `model.score_batch_size: 4`, as in the training of the released weights. Runs made before
  22 Dec 2026 15:55 (`gps_trial_250`, `control_250`, `gps_gentle_250`) used a scale of 2, so
  their comparisons are not reliable. The comparison tools use 1 for all models, like the
  official evaluation.
- Toulouse has only 60 validation panoramas. Add scenes with
  `./prepare_mgl.sh lemans` and `'data.scenes=[toulouse,lemans]'`.
- Keep `bf16-mixed`: `16-mixed` overflows to NaN with the released weights.
- The MGL validation poses are themselves noisy (the paper's point), so a small change
  there is inconclusive. Prefer KITTI (`maploc.evaluation.kitti`) for the final verdict.
- If memory runs out: `data.loading.train.batch_size=1` with
  `training.trainer.accumulate_grad_batches=12`.
- The weights are licensed CC-BY-NC: non-commercial use only.

`datasets` and `experiments` are links to `${CORNERSTONE_DATA:-..}`: the SSD needs
to be mounted. The code and the Python environments stay here.

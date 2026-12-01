# Ablation C — repeat (c2)

This repeat writes outputs and temporary files under `ablation_c2` and uses the
W&B project `ink_ablation_c2`. Variant IDs remain `c0`–`c4`, as in the original C.

C2 uses the winning **A4 configuration**: one best checkpoint selected by validation
Dice as the teacher (`k: 1`, no SWA teacher). A4 replaces B1 as the starting
configuration; the C0–C3 refinement/TTA combinations remain unchanged.
Every ID has `low`, `medium`, and `high` noise variants.

| ID | Remove small components | Binary closing | Teacher TTA |
| --- | --- | --- | --- |
| c0 | yes | no | no |
| c1 | yes | no | yes |
| c2 | yes | yes | no |
| c3 | yes | yes | yes |
| c4 | no | no | yes |

C4 uses only A4's threshold/confidence/uncertainty refinement plus TTA.

## Configuration

All Hydra imports and model-schedule presets come exclusively from this folder
and `../common/`. There are no config dependencies on A, B, `aug/`,
`refinement/`, or the pre-ablations. Their requested TTA/refinement parameters
are frozen locally. Training uses the existing repository entry points.

- `base.yaml` inherits `../common/base.yaml`, with C2-specific temporary paths,
  W&B project `ink_ablation_c2`, and Top-k/SWA-k retention controlled by
  `ablation.k` (default 1). Only Top-1 is used for teachers, matching A4.
- `noisy_student.yaml` inherits the local base and
  `../common/noisy_student.yaml`, preserving the shared iteration, resume,
  and teacher-source logic. It trains three students initially
  (`start_iteration: 1`, `iterations: 4`, exclusive upper bound).
- Each concrete config imports its common model and input-noise presets and
  selects its local refinement preset and optional TTA preset. C4 inherits
  the common A4 pseudo-label refinement without morphological operations.
- The initial teacher is the existing A0 supervised baseline matching noise
  and seed, exactly as in A4. This repeat uses A4's configuration and trains its own
  students; a completed A4 Noisy Student run is not needed.
- Iteration 0 is the S baseline; student iterations 1–5 use M, L, L, L, L.
  The first job trains iterations 1–3; the resume job trains 4–5.
  The full model schedule stays identical across both jobs; its final entry
  is reused for iteration 5, as in A4.
- Shared settings remain unchanged: 50 epochs per iteration, training batch
  size 15, prediction batch size 80, 3 labeled, 7 unlabeled, 3 validation
  segments; the same low/medium/high input and model noise.
- DataLoader workers: **12** (`dataloader.num_workers`) for training,
  validation, and prediction. The array script already requests 16 CPUs.
- Real-label/validation mask refinement remains enabled with margin factor
  0.25 and closing factor 0.4. Label refinement remains disabled. The table
  varies pseudo-label refinement independently of that mask refinement.
  All mask-refinement settings are inherited from `../common/base.yaml`,
  exactly as in A4 (`targets: [real]`, `apply_to_val: true`,
  `pseudo_threshold: 0.5`, `margin: null`, `closing: null`,
  `closing_method: auto`, `chunk_size: 2048`, `progress: false`).

## Pseudo-label refinement

Steps execute in this order:

1. Threshold: **0.5**.
2. Confidence: **0.8**; retain pixels with `confidence > 0.8`.
3. Uncertainty: **0.15**; retain pixels with `uncertainty < 0.15`.
4. Only C0–C3: remove small components (`remove_small_objects`): `min_size: 20000`,
   `connectivity: 4`, `update_mask: true`.
5. Only C2/C3: `binary_closing`, `kernel_size: 45`, `iterations: 2`,
   `probability_threshold: 0.5`, `update_mask: true`.

Threshold, confidence, and uncertainty thresholds match A4's
`../common/noisy_student.yaml`. Confidence and uncertainty always update the
pseudo mask and clear excluded pixels in the pseudo label; the implementation
does not use an `update_label` flag. The local refinement presets omit it.
The starting configuration uses A4's single teacher instead of B1's five teachers.

Remove-small refinement excludes removed component pixels from the training
mask. Closing then operates on the masked pseudo label and the soft
probabilities. With `update_mask: true`, newly added label pixels are also
enabled in the training mask, provided their original, unrefined probability
is at least **0.5**. This intentionally allows closing to restore pixels
previously excluded by confidence, uncertainty, or remove-small refinement.

The local morphological parameters match the current
`conf/refinement/advanced.yaml`. Unlike the original C configs and older
pre-ablations with `update_mask: false` for closing, this repeat intentionally
enables mask updates for closing in variants C2 and C3.

## TTA

C0/C2 inherit `aug.variants: []` and `tta_num: 1`: one untransformed prediction
per checkpoint, matching A4.

C1/C3/C4 use the four variants from `conf/aug/tta.yaml`:

1. Identity (no transform).
2. Horizontal flip, `p: 1`.
3. Vertical flip, `p: 1`.
4. Horizontal and vertical flips, both `p: 1`.

Each variant runs **once per checkpoint** (`tta_num: 1`); predictions are
transformed back before aggregation. With k = 1 this yields 4 teacher passes
per tile for C1/C3/C4 and 1 for C0/C2. Only the transforms are copied from the TTA
source config; its teacher-selection flags are not used. TTA applies to
pseudo-label generation, as in the existing pipeline.

## Run

From the repository root with the existing cluster environment and `.env`,
reuse the A0 baselines with at least one retained Top-k checkpoint:

```text
${OUTPUT_DIR}/ablation_a/supervised/a0_${ablation.noise}/seed_${train.seed}/checkpoints
```

Override `ablation.teacher_root` or `train.teacher_checkpoint` if stored elsewhere.

Run folders are stable across jobs and contain ID, noise, and seed:

```text
${OUTPUT_DIR}/ablation_c2/noisy_student/c4_low/seed_42
```

`ablation.run_dir` defines this default. `path.output_dir` uses it for a fresh
run and uses `train.resume_output_dir` for continuation. Temporary folders
remain unique per job to avoid cache collisions. Fresh training rejects an
occupied run folder; use the resume config to continue it. For an independent
repeat, override `ablation.run_dir` in both stages.

First stage: train **three student iterations (1–3)**:

```bash
mkdir -p logs
for id in c0 c1 c2 c3 c4; do
    for noise in low medium high; do
        sbatch --job-name="c2_${id}_${noise}" slurm_job_scripts/train_array.sbatch "ablation/c2/${id}_${noise}"
    done
done
```

Each array runs seeds **42, 1042, 2042, 3042, 4042**:
15 configurations and 75 independent runs per stage. Each task requests one
A100, 16 CPUs, and 23:59 hours.

After the first stage finishes, continue **two more student iterations (4–5)**:

```bash
for id in c0 c1 c2 c3 c4; do
    for noise in low medium high; do
        sbatch --job-name="c2_${id}_${noise}_resume" slurm_job_scripts/train_array.sbatch "ablation/c2/resume/${id}_${noise}"
    done
done
```

The resume presets set `train.start_iteration: 4`, `train.iterations: 6`,
`train.teacher_checkpoint: auto`, `train.resume_output_dir: ${ablation.run_dir}`,
and `train.resume_run: auto`. They restore the saved teacher from iteration 3
and append to the existing W&B run. The array script selects the same five
seeds in both stages; no timestamp or job ID lookup is needed.

For example, submit just C4-low with:

```bash
sbatch --job-name=c2_c4_low slurm_job_scripts/train_array.sbatch ablation/c2/c4_low
# Once iterations 1–3 have completed:
sbatch --job-name=c2_c4_low_resume slurm_job_scripts/train_array.sbatch ablation/c2/resume/c4_low
```

Preview without training:

```bash
python train.py --config-name ablation/c2/c3_medium --cfg job --resolve
python train.py --config-name ablation/c2/resume/c3_medium --cfg job --resolve
```

If a job stops before completing iteration 3, resume from the last completed
iteration instead: set `train.start_iteration=<next_iteration>` and keep
`train.iterations=4` to finish the first stage. Resume works at iteration
boundaries, not within an epoch. For runs created with the previous timestamped
paths, explicitly set `train.resume_output_dir=/path/to/existing/c2_run` for each
seed. Runs started with different worker counts retain their original settings
when resumed because the pipeline validates training configuration consistency.

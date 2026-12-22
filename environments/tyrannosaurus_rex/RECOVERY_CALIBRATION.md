# Measuring a recovery reference on the current T. rex

With no registered profile, a managed Recover run measures its certified Hold
parent before training. It saves the quiet samples with the frozen judge in the
Recover stage's `config/` directory. Pin the same parent across training seeds.
Use the optional procedure below to register a shared reference for the model.

The [physics-r7 measurements](../../docs/investigations/TREX_RECOVERY_STAGE_FIRST_RUNS_2026_08.md)
remain historical diagnostics. No Hold is certified on the current body (physics r13), so no
profile is registered. The pushed statue's reward in `recover.toml` serves the collapse monitor.
It measures neither the settled Hold height nor limits for returning to a stable posture.

## Register a shared profile

Use a trusted, complete Hold stage directory for `tyrannosaurus_rex/anatomical` with
a passing six-heading certificate. Set `HOLD_STAGE` to that directory and `CALIBRATION_ID`
to a new filename-safe measurement ID. Run these commands from the repository root.

```bash
: "${HOLD_STAGE:?Set HOLD_STAGE to the certified Hold stage directory}"
: "${CALIBRATION_ID:?Choose a unique measurement ID}"
measurement_dir=$(mktemp -d)
python -m environments.shared.scripts.calibrate_recovery \
  --species tyrannosaurus_rex --embodiment anatomical \
  --hold-stage-dir "$HOLD_STAGE" --output "$measurement_dir/quiet.json"
python -m environments.shared.scripts.assemble_recovery_profile \
  --species tyrannosaurus_rex --embodiment anatomical \
  --measurement "$measurement_dir/quiet.json" \
  --artifact "$CALIBRATION_ID.json.gz" --calibration-id "$CALIBRATION_ID"
python -m environments.shared.scripts.assemble_recovery_profile --check
```

The collector checks the Hold verdict against the current model, plant, task and gate.
It verifies the selected policy and normalization hashes and rechecks the heading report
and CSV. It then runs deterministic inference without pushes for 20 episodes on seeds
12042–12061. This seed block is separate from the handoff selection, brace and certification
panels. Each episode must survive all 1,000 steps. A terminal fall at the time limit fails.

Following the first-runs protocol in §4.1, discard 200 settling steps per episode.
The remaining 16,000 observations give the median pelvis height. The limits are
1.5 times the 99.9th percentiles of absolute deviation from that height, tilt, and
planar speed. The recorded minimum foot force has a zero floor. Section 4.2 explains
why a single zero-force reading is consistent with quiet stance.

Assembly writes the compressed measurement to `environments/tyrannosaurus_rex/data/`
and its profile to `configs/tyrannosaurus_rex/anatomical/recovery_calibration.json`.
Review the two files together. Loading the profile re-derives the judge from the
archived observations and compares the current identities. After a plant or task
change, repeat the measurement on the new plant.

## Freeze the comparison panels

Set `RECOVER_STAGE` to a new recover attempt and `HOLD_ZIP` and `HOLD_VECNORM` to
the selected PPO Hold checkpoint and its paired normalization file. The freeze
checks quiet Hold occupancy and rolls both the zero-action statue and the learned
constant brace under the same measured judge. The CLI and notebook use this producer.

```bash
python -m environments.shared.harnesses.freeze_recovery_gate \
  --species tyrannosaurus_rex --embodiment anatomical \
  --stage-dir "$RECOVER_STAGE" --policy-zip "$HOLD_ZIP" --vecnorm "$HOLD_VECNORM" \
  --algorithm ppo
```

A profile sets posture limits. A frozen resolution fixes the comparisons. Only a
passing recover policy on the registered 40 episodes qualifies the stage. The
current paired test uses exact win and loss bounds with a Bonferroni correction.
The older paired t bounds cannot be used for this decision.

## Historical diagnostics

To apply the historical r7 posture limits to the current plant for comparison, run
`python -m environments.shared.harnesses.recovery_offdist_panel --controller statue --schedule on --safe-set calibrated`.
The output sets `certification_eligible` to `false`. This run measures the current
plant under the old thresholds and cannot reproduce historical physics.

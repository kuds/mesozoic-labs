# Velociraptor stance: logging that would help (ranked)

**Date:** 2026-12-09. A companion to `ARM_C_PLAN.md` (part 7 there chooses which of these arm C's launch
commits carry). § numbers name the sections of `docs/investigations/VELOCIRAPTOR_STANCE_DRIFT_2026_11.md`.

**Built:** items 1-5 and 7, on 2026-12-10, as the plan's T1-T6 (its part 8, step 1), and item 10's `term_pad_load`
with the pad-load term the same day (T7; step 2). Each says so below, with its commits; part 7 of the plan names the
new columns and keys. Items 6, 8 and 9, and item 10's leg-term quality, are not built. The plan's identity check
(part 8, step 3) passed the same day: seed 43's stance trains bit for bit as before, from scratch and across same-stage
resumes, and the new code only adds fields. Apart from the Built bullets, this note describes the code before step 1,
and its line numbers are of 40837eff.

The largest gap is that the raptor's training and evaluation logs record nothing about where
the load sits under each foot:

- arm A's pad drift was found only by offline rolls after 2M, although the touch sensors already showed it at 1M;
- the T4-versus-CPU question rests on a hardware record that is incomplete;
- none of B′'s 14 early ends could be traced from what the runs logged.

The items below are ranked by their value to future runs against their cost. For each one this note gives what to
log, the evidence from this investigation, where in the code it goes, and whether arm C's screen reads it. None of
them changes training or a digest, provided each lands with the PR #714-style identity check (the same weights,
statistics and files from seeded runs before and after). Items 1, 3, 4 and 8 also apply to any model whose feet have
no box sole: the 2026-10-25 decision names the Velociraptor and the Brachiosaurus.

## 1. Live per-pad load share from the touch sensors

- **What.** Each metatarsal pad's share of its foot's load: pad / (pad + d3 + d4) touch.
  - In `train_episodes.csv`: six touch-share columns per training episode.
  - In `gate_progress.npz`, per evaluation: the median pad share R and L, the lighter pad's median and least value,
    and the median |R−L|, on the episodes that reached the horizon.
- **Why.** No live pad readout exists for the raptor, and none of the eight runs' `gate_progress.npz` (six arm seeds,
  two controls) holds a pad, foot or load key.
  - Arm A's right pad fell to 0.007 and 0.093 by 2M.
  - At 1M the median |R−L| on the certification panel was already 0.077 and 0.125, against the statue's 0.033 and
    arm B's 0.001-0.018. A live readout would have shown the split at the 1M evaluation and at every 100k after.
  - The touch proxy equals the floor-truth `support_geom_share` within 0.001 on six statue seeds and four ankle holds.
  - The existing whole-foot share in `diagnostics.npz` cannot see this drift. A −0.06 right-ankle hold took the left
    pad from 0.307 to 0.063 while the whole-foot share moved only to 0.52 / 0.48, and on arm A's 2M panel the feet
    stayed at 0.475 / 0.525 while the right pad sat at 0.007.
- **Where.**
  - `rollout_ledger.TouchLayout.from_morphology` skips a foot with `sole_geom < 0` (`rollout_ledger.py:136`). It
    should accept a sole-less foot whose support geoms each carry one touch sensor, as the raptor's six do.
  - For evaluation, read the sensors at each step in the evaluation callback and publish them as `_publish_leg_dc`
    does (`eval_diagnostics.py:1316`). No contact recorder is needed.
  - Size: about 40-60 lines plus tests, and under 1 MB at 11M (estimate).
- **Arm C.** Reported, beside the statue's value on each seed's own in-training panel (on two such panels the statue's
  pad medians were 0.293-0.309, its lighter pad at least 0.262, and its |R−L| median 0.030-0.032). The certify run
  watches it to 11M. It is not judged, because the proxy is verified only on the statue and on static holds, not under
  a noisy policy or in falls.
- **Built.** As T1 (6cfb1aee; review fix c360d451). The raptor's pad sensor is `r_foot_touch` / `l_foot_touch`, on
  the metatarsus that carries the MTP pad. The training ledger has eight raptor columns, not six (a `_digits` column
  per foot), and `eval_episodes.csv` has them too. `gate_progress.npz` has `touch_pad_share_r_median`, `_l_median`,
  `_lighter_median`, `_lighter_min`, `_abs_r_minus_l_median` and `_episodes`, which do not go to TensorBoard.
  `progress.json`'s `training_rollouts` now has `touch_shares` for the raptor too. On the statue (seeds 3042-3047)
  the evaluation's touch shares were within 6.07e-5 of floor truth.

## 2. Hardware and device per session, and wall time per evaluation

- **What.**
  - In `stage_config.json`'s `run` block at the first save, and in every `resume_sessions` entry: the device PPO ran
    on, the torch build, CUDA availability, the GPU model, the CPU model and count, and the torch threads.
  - In `gate_progress.npz`: `wall_time_s` and the evaluation's seconds per row.
  - In `progress.json`: a steps/s history.
- **Why.**
  - §8's T4-versus-CPU caveat. B′, on T4s, fell more at 0.5-1M (11.5 and 8.4% against 3.3 and 6.5% for arm B on CPU)
    and ended more panel seeds early at 1M (2 and 3 against 1 and 1). That difference is confounded with the training
    seeds.
  - Today the `gpu` block appears only when CUDA is detected, and it is re-detected and overwritten on every save, a
    resume included (`config.py` around 1415-1422). An absent block means a CPU runtime or a failed detection.
  - Resume entries record commit, version, steps and checkpoint but no hardware (`config.py:746-782`), and PPO's
    device is not recorded.
  - `progress.json` keeps only the latest session's speed and the last five evaluations (`progress_report.py:59`,
    452-463).
- **Where.** `config.save_stage_config` and the resume-session record; the provenance sessions; the gate-progress row;
  `progress_report.py`. Size: about 20-30 lines (estimate). The recipe digest hashes only the algorithm's kwargs and
  the `warmup_` / `ramp_` / `warm_start_` curriculum keys (`config.py:922`, 959-991), so a `run` field enters no
  digest. `digest_snapshot --check` should confirm it.
- **Arm C.** Judged, as a standing condition. Every session must be on a CPU runtime: a GPU session reads NOT COUNTED,
  and a missing record reads UNVERIFIED.
- **Built.** As T4 (69fb70c7, 79db695a), with the timing in T3's commit (b5c09c48): `run.hardware` and
  `run.resume_sessions[i].hardware` (`config.session_hardware()`, twelve fields), `progress.json`'s `sessions_total`
  and `sessions` (the newest 20, each with its `steps_per_s` and `device`), and `gate_progress.npz`'s `eval_seconds`
  and `wall_time_s`. The `gpu` block and the provenance sessions are unchanged. After a same-stage resume into a
  fresh directory, the earlier sessions' hardware is in the stage directory that `run.load_path` names.

## 3. Fall side and spawn per episode

- **What.** In `train_episodes.csv` and `eval_episodes.csv`: the root roll (mean and last), the lateral CoM offset
  (mean and last), the spawn's lateral and fore-aft root velocity, a per-leg summary of the reset noise, and the
  environment's episode index.
- **Why.**
  - The training ledger cannot say which side a fall went. B s43's ten `excessive_tilt` falls at 0.5-1M ended at a
    median pitch of −0.5° and a CoM of +0.056 m, so they were not forward falls, but their side is unknown.
  - The five traced early ends all began from resets that left the body drifting left (0.031-0.034 m/s, inside the
    −0.048 to +0.046 m/s spread of spawn velocities on two in-training panels).
  - With the spawn logged, every training and evaluation episode would test whether lateral spawn velocity predicts
    falls. It would also bear on §8's open question of a left-right asymmetry in the plant or the resets.
- **Where.** `rollout_ledger.episode_columns` and `_close`, which already copy the root quaternion and subtree CoM at
  every step; for evaluation, `_episode_spawn` and `_spawn_columns` in `eval_diagnostics.py`. Size: about 10 columns,
  30-50 lines (estimate).
- **Arm C.** Reported. Its early-end Then reads it (early ends by side, and spawn velocity as a predictor).
- **Built.** As T2 (3e603380): in `train_episodes.csv`, `root_roll_mean_deg`, `root_roll_last_deg`,
  `com_lateral_mean_m`, `com_lateral_last_m`, `spawn_root_vel_fore_aft_mps`, `spawn_root_vel_lateral_mps` and
  `env_episode`; in `eval_episodes.csv`, the six measures behind a `live_` prefix, with no `env_episode` and a NaN
  spawn on each sub-env's first episode of an evaluation. The per-leg summary of the reset noise is not built.

## 4. Achieved leg angles beside the commanded ones

- **What.** In `gate_progress.npz`: the L/R mean and the L−R of the achieved joint offsets from home, for hip pitch,
  hip roll, knee and ankle, beside the commanded `leg_dc_*`.
- **Why.**
  - The `leg_dc_*` keys are commanded targets: the action's DC mapped through `_scale_action`, less the home control.
    They cover hip pitch, knee and ankle only (`SAGITTAL_LEG_JOINTS`, `eval_diagnostics.py:38`).
  - In the traced arm A 2M episode (A s43, mirrored 3069) the commanded ankle split was −3.01° and the achieved split
    −0.99°. The knee read −1.48° against −0.32°, and hip pitch −1.23° against −0.13°.
  - The traced falls began with both hip rolls negative, which no live key records.
- **Where.** `_publish_leg_dc` (`eval_diagnostics.py:1316`), from `qpos` at each evaluation step. Size: 20-40 lines
  (estimate).
- **Arm C.** Reported. The judged split stays the commanded one, whose history exists.
- **Built.** As T3 (b5c09c48): `leg_achieved_l_r_mean_<joint>_deg` and `leg_achieved_l_minus_r_<joint>_deg`. The
  hip roll is signed + abduction. The raptor's hip-roll axes both point forward, so both hip rolls below home in
  MuJoCo's own sign read a negative L−R and a mean near 0. The window leaves out each episode's terminal step, which
  `leg_dc_*` pools.

## 5. A committed fall-trace tool

- **What.**
  - Commit the tool that traced §5's falls, recording per step: root roll and pitch, lateral CoM and velocity, each
    foot's load, each pad's share, and each leg joint's error from home.
  - Later, save such a trace automatically for every early-ended in-training evaluation episode, so Colab runs bring
    their own fall traces.
- **Why.** The five traced early ends came from a scratchpad tool that is not committed (§8). None of B′'s 14 early
  ends (5 on 3042-3081, 9 on 7042-7081) was traced, and no file holds their joint angles, so whether they are the same
  slow left fall is open.
- **Where.** `environments/shared/scripts/episode_trace_report.py` (extended); the evaluation callback, for the
  automatic version. Size: 60-100 lines (estimate).
- **Arm C.** Every early end is traced after the verdict and recorded beside it, not judged.
- **Built.** As T5 (8f3b4590), the committed tool only: the per-step balance columns, the spawn and a 6° leg-error
  onset per episode, and `--zero-action` for the statue. `<joint>_error_deg` keeps MuJoCo's own sign. The automatic
  traces are not built.

## 6. A judged readout on the ankle split that is already logged

- **What.** No logging change: a screen rule on `gate_progress.npz` `leg_dc_l_minus_r_ankle_deg`.
- **Why.** The key has been logged at every evaluation since the registered screen.
  - Arm A first passed 1.0° at 1.1M (s44) and 1.3M (s43), and reached 2.94-3.30° by 2M.
  - Arm B and B′ stayed within 0.45° to 2M.

  So §8's "no live readout watches the ankle split" was a missing rule, not missing data.
- **Where.** `docs/investigations/velociraptor_stance_2026_11/screen_judge.py`.
- **Arm C.** Judged: any absolute value above 1.0° at an evaluation from 1M to 2M fails. The bar was set after seeing
  arms A and B, and is named post hoc.

## 7. One-sided ankle rows in the critic probe's bank

- **What.** Left-only and right-only ankle −0.03 rows on reset seeds 3042 and 3043, kept in the bank arrays, with a
  value gap per side against the statue.
- **Why.** The bank holds mirror-even rows only (`policy_probe.py:77-88`, both ankles moved together), so it could not
  see arm A's split. The probe fired without a lean on four of six arm series under its sign-only rule.
- **Where.** `BANK_SPEC`, which needs a per-side offset. Size: about 30 lines; `policy_probe.npz` grows about 40%
  (about 3.6 to 5 MB at 11M), and the bank build takes about 2-3 s more per session (estimates). The bank runs on a
  separate environment under the global RNG guard, so training is unchanged. It must land before a run trains,
  because a resume drops the earlier rows when the bank changes.
- **Arm C.** Reported. It is informative on the base-A cell. Under B″'s mirror critic it reads about symmetric by
  construction, and its value is unverified.
- **Built.** As T6 (e2c99652, a2652757): `ankle_left_minus_0.03` and `ankle_right_minus_0.03` on 3042 and 3043 after
  the ten rows, `bank_ankle_side`, and `value_ankle_left_minus_minus_statue` and
  `value_ankle_right_minus_minus_statue`. A resume keeps the rows of a file written before them when its bank is the
  new bank's mirror-even rows, NaN at the one-sided rows; any other bank change still drops the earlier rows.
  - Readers: archived scripts under `docs/investigations/stance_2026_10` that reduce over every bank row would include
    the one-sided rows on a file written after e2c99652. Among them, a mean or maximum over the rows of
    `bank_action_now`, or of its difference from their own pass: `overnight_probes/early_bias/` `eb_probe_noise.py`,
    `eb_probe_fine.py`, `eb_probe_series.py`, `eb_actual.py` and `eb_explore.py`,
    `overnight_probes/early_warning/ew_events.py`, `overnight_probes/verify_early_warning/vew_probecheck.py`, and
    `stance5/tailscreen/probes/` `policy_probe_read/read_probe.py`, `skeptic/npz_spot.py` and
    `probecheck/npz_read.py`; these read NaN on a resumed file's older rows. Every `bank_raw_obs` row:
    `overnight_probes/early_warning/ew_common.py`'s REF set, `overnight_probes/early_bias/` `eb_realized.py`,
    `eb_update.py` and `eb_update_prev.py`, `overnight_probes/verify_early_bias/` `vb_bank_weights.py`, `vb_update.py`
    and `vb_update_v1.py`, and `overnight_probes/verify_early_warning/vew_measure.py`. Where they index
    `statue_settled` as rows 0 and 5, that still holds.

## 8. The floor-truth recorder and `screen_v2` for sole-less feet

- **What.** Let the evaluation's contact recorder run for the raptor. That means replacing the seven gates on the foot
  keys with a "recorder wanted" predicate (`eval_diagnostics.py` 842, 888, 985, 1056, 1657, 1749, 2234 at 40837eff;
  1251, 1297, 1833, 1904, 2520, 2612, 3110 at 79db695a). It unlocks:
  - the 23 `screen_v2_*` keys;
  - per-geom share and duty;
  - posture columns, hip roll among them;
  - body columns, among them root roll and lateral displacement;
  - saturation and spawn columns.
- **Why.**
  - It is the floor-truth version of item 1.
  - It keeps trajectories bit-identical (verified on two seeds with 1000 random actions).
  - It costs +0.148 s per 1000-step zero-action episode, +25% (measured on a sandbox CPU; Colab and the body capture
    unmeasured).
  - Its duty and coverage counts would have shown the control's pad lift live by 1M, where its certificate fails
    those bars; 0.5M is unverified.
  - They would not have flagged arm A at 1M, where duty and coverage held. Item 1's continuous share would have.
- **Where.** The seven gates above; the `test_eval_diagnostics` telemetry rows. `eval_episodes.csv` grows from 8 to
  about 170 columns (several MB at 11M).
- **Arm C.** Not read. It reverses the maintainer's 2026-10-25 decision (no posture or body columns for models without
  a recorder), and on 2026-12-10 the maintainer deferred it to after arm C.

## 9. A step-limited stop for screens

- **What.** A notebook setting and a callback that end training at the first rollout at or past N, once the N
  checkpoint is saved. The callback:
  - leaves the learning-rate schedule on the full budget;
  - flushes Drive;
  - records `run.stop_at_timesteps` and a final progress status;
  - does not hand the stage to the gate. A gate verdict (`gate_verdict.json`) would block a resume, which is how the
    opt-in `hop_watch` stop behaves.
- **Why.** B s44 ran to 5.4M and B′ to 2.3-2.4M, with `progress.json` still reading `training`. A manual stop skips
  the notebook's own flush.
- **Where.** The notebook's configuration and chain cells; a callback in `train_base.py`. Size: 30-40 lines
  (estimate).
- **Arm C.** Not read. Arm C stops by hand at 3M.

## 10. Per-term logging for new terms

- **What.**
  - `term_pad_load` in `gate_progress.npz`, from a `reward_pad_load` key in `diagnostics.py` and `visualization.py`,
    whenever the pad-load term is on;
  - per-joint narrow and broad leg-term quality in `info`, if a broad component is built.
- **Why.** The investigation priced every term by exact offline re-scoring of saved trajectories. A live per-term
  charge shows a term working, or not, before the readouts move.
- **Where.** `diagnostics.py`, `visualization.py`, the env's `info`.
- **Arm C.** `term_pad_load` is reported, beside the statue's charge.
- **Built (step 2: 7771f5af, review fixes 165bad68).** `term_pad_load` only. The evaluation records any `reward_*`
  info key in `gate_progress.npz` as `term_*`, so `term_pad_load` comes from the env's `reward_pad_load` key, emitted
  while `pad_load_weight` is above 0. `diagnostics.py` lists the key for `diagnostics.npz` (a NaN series on a run
  without the term) and TensorBoard, and `visualization.py` maps it to its weight. The env's `info` also gets
  `r_pad_load_share`, `l_pad_load_share` and `pad_load_charge` (plan part 3).

## Process, no code

- **Copy each screen's stage directory whole,** with `models/`, `diagnostics.npz` and `eval_episodes.csv`, and the run
  directory's `provenance.json`. B′'s copies hold `provenance.json` and a `diagnostics.npz` to about 0.08M only, and
  no `eval_episodes.csv`. So B′'s in-training early ends cannot be indexed by episode, and its explained variance
  after 0.08M cannot be read.
- **Roll the archived 0.5M and 1.5M checkpoints** on 3042-3081 for the pad trend (reported). Whether they would have
  shown arm A's split at 1.5M is unverified.
- **Read the whole-foot touch share** in `diagnostics.npz` as a forward-lean readout, not a pad readout. In the
  control it moved from 0.48-0.50 to 0.52-0.54 at 0.5-0.7M, roughly in step with the hip lean, but it barely moved
  for arm A.

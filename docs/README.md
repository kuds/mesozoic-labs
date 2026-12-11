# Documentation Map

The docs fall into a few categories with different lifecycles. Knowing which
category a document belongs to tells you whether to trust it as current,
read it as history, or update it when things change. Multi-doc topics that grow
past a couple of files get their own subdirectory (`investigations/`,
`reviews/`, `hardware/`), indexed below; `hardware/` also has its own README.

| Category | Lifecycle | Where |
|---|---|---|
| **Living reference** | Continuously updated; always current | `docs/` root ([KNOWN_ISSUES.md](KNOWN_ISSUES.md)) |
| **Plans & designs** | Updated until executed, then marked complete | `docs/` root |
| **Hardware & sim-to-real** | Status notes on the robot versions (README, parts and costs, sizes, lessons), updated as the work moves; the sim-to-real plan and the Microduck reference are dated records | [`hardware/`](hardware/) |
| **Investigations & run analyses** | Point-in-time, dated; never rewritten (corrections are appended or cross-linked) | [`investigations/`](investigations/) |
| **Code & repo reviews** | Archived records; findings migrate to KNOWN_ISSUES | [`reviews/`](reviews/) |

## Living reference

- [KNOWN_ISSUES.md](KNOWN_ISSUES.md) — the single list of verified-but-unfixed
  findings and standing recommendations. Fixed items are deleted; full context
  stays in the archived review or investigation they came from.
- [NEXT_STEPS.md](NEXT_STEPS.md) — the entry point for the behavior-recipes
  program state, the run plan and the open items.
- [PLANT_CONTRACT.md](PLANT_CONTRACT.md) — versioned policy-interface,
  physics, visual, and source identities for MuJoCo models and checkpoints.
- [RESULT_BUNDLES.md](RESULT_BUNDLES.md) — canonical Colab/Google Drive result
  artifacts, per-deliverable publication (result schema v5: bundle status,
  `gate_verdict.json`, `ancestors/` records), provenance capture, and
  promotion validation.
- [DRIVE_LAYOUT.md](DRIVE_LAYOUT.md) — the tree the notebooks write under
  `MyDrive/mesozoic-labs/logs/`: the model, run and stage levels with each
  file's writer and readers, the derived `reports/` tree, the older layouts,
  the `RUN_ID` rules, the placement rule and retention.
- [TRAIN_DIRECTION_AND_TERRAIN.md](TRAIN_DIRECTION_AND_TERRAIN.md) — operator
  guide for the #540/#541 pilot pipeline (2026-09-15), command line only since
  the notebook-only PR-12 slice (D-D13); pilot outputs are evaluation-only
  (D-D9) until the nodes are re-homed as manifest nodes (consolidation PR-11).
- [SPECIES_CATALOG.md](SPECIES_CATALOG.md) lists the **registered training environments**, with their
  specifications, stage budgets, gates, success definitions and historical run summaries.
  `python -m environments.shared.species_catalog` generates the whole file.
- [Aquatic modeling guide](https://mesozoiclabs.com/docs/aquatic-models) covers marine animals and the physics
  of their simulated tasks. The [*Nanaimoteuthis* experiment](../examples/nanaimoteuthis_haggarti/README.md)
  measures open-water swimming and turning. The [*Keuppia* experiment](../examples/keuppia_levante/README.md)
  measures a tendon-driven arm on a dry bench. Each includes a scripted replay and reproduction commands.
  The [contributor guide](../CONTRIBUTING.md#adding-a-marine-reference) describes how to add another sea animal.
- [SPECIES_NAMING.md](SPECIES_NAMING.md) — the species IDs, the
  embodiments and the one rule that derives every model identifier from the
  pair (species, embodiment); the display names that
  `configs/species_manifest.toml` owns.

## Plans & designs

| Document | Date | Status |
|---|---|---|
| [MICRODUCK_TRANSFER_DESIGN_2026_10.md](MICRODUCK_TRANSFER_DESIGN_2026_10.md) | 2026-10-26 | Proposed — MicroDuck lessons for gait validity, motion initiation, calibrated robot actuation, sensor-realizable policies and exported-controller rehearsal; staged acceptance criteria within the existing SB3, plant-contract and gait-plan decisions |
| [ROADMAP.md](ROADMAP.md) | 2026-10-05 | Active — phased project timeline |
| [RECOMMENDATIONS.md](RECOMMENDATIONS.md) | 2026-03-25 | Dated snapshot — the codebase-wide improvement backlog as of 2026-03-25 (one item added 2026-07-27, §6.1 reworded 2026-07-13), not maintained; ROADMAP.md holds the phased plan and KNOWN_ISSUES.md the open problems, and D-D17 retired the JAX/MJX migration it recommends |
| [RL_TRAINING_PLAN.md](RL_TRAINING_PLAN.md) | 2026-03-26 | Dated planning snapshot (update notes 2026-04-18, 2026-09-13, 2026-09-27, 2026-11-24 and 2026-12-10) — trial list for the remaining SAC/PPO runs; its notebook setup predates the behavior chain loop (`BEHAVIOR`) and the id-named T-Rex stage configs, which the 2026-09-13 note maps; its trials 2 and 4 were Ray Tune sweeps, retired by D-D17 (the notebook and sweep JSONs are recoverable from the `0.3.8` tag); D-D59 (2026-11-23) removed the hunt, so its `"hunt"` chain and Stage 3 `food_reach` trials have no task left; the 2026-12-10 note maps D-D82's names (`"stance"` and `"walk"` are `"hold"` and `"locomote"`) |
| [TREX_LEG_FLEXING_PLAN.md](TREX_LEG_FLEXING_PLAN.md) | 2026-07-27 | Option 1 (stance correction) implemented; options 2–4 open, step 5 (port to the raptor) withdrawn — see the raptor review |
| [MJX_CONVERSION_PLAN.md](MJX_CONVERSION_PLAN.md) | 2026-07-13 | Retired design record (D-D17) — cleanup PR-B removed the JAX/MJX runtime it built; the frozen MJX interface core it kept for the policy-interface digests was removed once the last two species declared themselves SB3-only (`configs/plant_versions.toml` note 23; [PLANT_CONTRACT.md](PLANT_CONTRACT.md)) |
| [WEBSITE_PLAN.md](WEBSITE_PLAN.md) | — | **Complete** (2026-09-30; update 2026-11-23) — Docusaurus site improvements; of its two remaining items, the unused apex GIFs were kept (maintainer decision, 2026-09-30) until D-D59 deleted them with the strike GIFs they duplicated (2026-11-23), and the logo size went to KNOWN_ISSUES.md |
| [BALANCE_REWARD_METRICS.md](BALANCE_REWARD_METRICS.md) | 2026-03-16 | Withdrawn: Ray Tune retired (D-D17) — composite ASHA metric for stage-1 sweeps, never implemented |
| [PLANT_VALIDATION_AND_STAGE1_OBJECTIVE.md](PLANT_VALIDATION_AND_STAGE1_OBJECTIVE.md) | 2026-07-31 | Active — **read before any stage-1 work.** Why every reset was geometrically invalid, why the stage-1 objective's optimum is the zero-action policy, and what replaces the reward gate |
| [STAGE1_SPLIT_PLAN.md](STAGE1_SPLIT_PLAN.md) | 2026-07-31 | Implemented (rev 5; status 2026-09-30) — design record of the split of balance into 1a stance / 1b recovery: `stance_quality/v1` shipped 2026-08-01 and the recovery stage through STAGE1B_IMPLEMENTATION_PLAN.md by 2026-08-16; its held-out confirmation panel is open in KNOWN_ISSUES.md |
| [STAGE1B_IMPLEMENTATION_PLAN.md](STAGE1B_IMPLEMENTATION_PLAN.md) | 2026-08-15 | Dated planning snapshot (updates 2026-08-22, 2026-08-23 and 2026-08-28) — companion to STAGE1_SPLIT_PLAN.md mapping the recovery stage (1b) onto the tree; W1–W5 landed 2026-08-16 and P5 froze `recovery_quality/v1` on 2026-08-28 |
| [BEHAVIOR_RECIPES_PLAN.md](BEHAVIOR_RECIPES_PLAN.md) | 2026-09-05 | Active — adopted design turning the stage ladder into a DAG of behavior recipes (hold / locomote / follow direction; the hunt was removed by D-D59 on 2026-11-23), each a separately certified, separately published policy. Implemented: Phase A (manifest v2, per-node gate verdicts, cross-run ancestor reuse, per-deliverable publication, the notebook chain loop; #528–#531), Phase B (the measured hunting gate `task_success/v1`, deleted with the hunt by D-D59; gate-configuration digests with reuse rule 7, seed replication as provenance; #532–#536), Phase C (the 3-dim command segment on all six species and `widen_checkpoint`; #537–#539) and Phase C½ (the walker, certified by the r13 run `20260914_123816`); Phase D's pilot pipeline (#540/#541) is folded back by the consolidation plan; Phase E (follow-on) is pending. §6.1 records the D-A, D-B and D-C decisions and §6.2 the D-D and G series, append-only |
| [CONSOLIDATION_PLAN_2026_09.md](CONSOLIDATION_PLAN_2026_09.md) | 2026-09-17 | Active — fifteen-PR sequence folding the #540/#541 pilots and the certified library into the recipes machinery, released 2026-09-20 in the notebook-first order of D-D13, with PR-14 split in three (D-D15); its status table is the landing record of every PR in the sequence and of the PRs outside it, the cleanup's included (Conventions below), and the sections of the PRs landed by `0.3.9` point to their full text at commit `20ab100`; paused after PR-10 on 2026-10-05 until one or two species walk well (its status table) |
| [CLEANUP_PLAN_2026_09.md](CLEANUP_PLAN_2026_09.md) | 2026-09-26 | Active — the cleanup left after #558 and its follow-up (#559): the retirement of Ray Tune, the Vertex AI tuning sweeps, the single-job Vertex AI route and GCS upload, mjlab and JAX/MJX behind a frozen MJX interface core, so no digest moves (D-D17); the smaller cleanup PRs CU-1..CU-17 and their order against consolidation PR-8..PR-15, the deferred PRs first (§3.1 item 5); the decisions they need, each with its outcome (§2); the digest-snapshot harness and its golden (D-D22); the 2026-09-25 eval-only check of the certified walkers on the direction/terrain recipes; and the lessons of the #558 reviews. §3.1 keeps the cleanup's records up to CU-17 as its history |
| [GAIT_QUALITY_PLAN_2026_09.md](GAIT_QUALITY_PLAN_2026_09.md) | 2026-09-28 | Proposed; GQ-6 (a) and GQ-7 (a) taken for stance only on 2026-10-06 (D-D23: the floor-truth stance gate `stance_quality/v2`, registered; its dated §11), and the same day D-D24 (T-Rex physics r8 with the T-Rex stance on `stance_quality/v2`, overtaking GQ-12 for T-Rex; its dated §12) and D-D25 (velociraptor physics r3 with its foot-sensor repair, its SB3-only exit and the velociraptor stance on `stance_quality/v2`, overtaking §9's sensor exclusion and stranding the walker GQ-11 would re-panel; its dated §13), and on 2026-10-07 D-D26 (anatomical compsognathus physics r2 with a soft-cubic leg interface and the compsognathus stance on `stance_quality/v2`, stranding the other walker GQ-11 would re-panel; its dated §16), D-D27 (the T-Rex stance follow-up after the first two r8 stance runs, both refused by `stance_quality/v2`; GQ-12's third seed becomes recipe guidance; its dated §14) and D-D28 (a pad centre-of-pressure bar in `stance_quality/v2`, declared by the T. rex and compsognathus stances; with the maintainer's heading decision of the same day, its dated §15), and on 2026-10-17 D-D36 (one short T-Rex walking pilot from an uncertified stance checkpoint, a deliberate exception to GQ-3 (a) and GQ-17's retrain order, both still open; its dated §17, with a note of 2026-10-18 on D-D36's amendment: the pilot read STILL, and a second pilot, not yet trained, is pre-registered under the same exception, and a second note of 2026-10-18 on D-D37: the second pilot is parked for three T-Rex stance screen runs, which answer no GQ, and a note of 2026-10-19: those runs fail their fixed criteria and the second pilot stays parked, its parent not decided, and a note of 2026-10-19, later, on D-D39: three more T-Rex stance screen runs, and the second pilot stays parked, and a note of 2026-10-20: those runs fail their fixed criteria, and the parent they offer the second pilot is still `stance3_armLT_s60`'s final, and a note of 2026-10-20, later, on D-D40, another T-Rex stance screen, and D-D36's amendment: the second pilot is to be rebuilt for that final as its parent, and a note of 2026-10-22: the D-D40 screen holds on one of its three runs (not adopted; to be replicated on two more seeds), and the second pilot was rebuilt for that final and its branch pushed, not yet trained, and a note of 2026-10-22, later, on D-D41: a replication of that screen on two more seeds, and the second pilot keeps that final as its parent for now, and a note of 2026-10-24: the replication holds on one of its two runs (not adopted), and a note of 2026-10-24, later, on D-D42: a next T-Rex stance round on the tail saturation habit, to be designed and approved before any training, and a note of 2026-10-24, later still, on D-D43: a scratch CPU continuation screen of a bound on the T-Rex tail-tip actuator's mean, and a note of 2026-10-25: that screen adopts neither bound, and the second pilot keeps its parent, not yet trained; and a later note of 2026-10-25, on D-D44: T. rex physics r10, the preloaded tail springs, which strands the second pilot's r9 parent on `main`, and a note of 2026-10-27, on D-D45: the second pilot retired, never launched, and the first r10 stance round launched), the rest open — acts on the 2026-09-28 gait audit ([investigations/GAIT_AUDIT_2026_09.md](investigations/GAIT_AUDIT_2026_09.md)): gait measured on floor-truth contact through the per-substep hook, per-episode gait gates (`locomotion_gait/v1`, later `stance_quality/v2` and `recovery_quality/v2`), per-species task revisions (`gait-r1`) that change what the rewards pay, and the PR-G0..PR-G10 sequence; eighteen decisions (GQ-1..GQ-18), D-D23 having taken GQ-6 (a) and GQ-7 (a) for stance, D-D24 overtaken GQ-12 for the T-Rex, D-D25 §9's velociraptor sensor exclusion and D-D26 GQ-11 (a) for the compsognathus walker; its code PRs come after the 0.3.9 cut and, by the maintainer's choice of 2026-10-02, after the deferred cleanup; §10 holds a prompt for continuing the work in a fresh session |
| [TRICERATOPS_ROBOT_PORT_2026_11.md](TRICERATOPS_ROBOT_PORT_2026_11.md) | 2026-11-27 | Active — design record of the draft PR that adds the 60 cm Triceratops robot as model `triceratops_horridus/robot` (hold, then locomote) and three opt-in shared features, off for every existing model: a servo (actuation) delay, per-episode physics randomisation and sensor noise; five commits, landing order, who sees which feature, verification gates; the owner decisions of the build's decision log that bear on it, D32 to D61 (§2) |
| [MARINE_TRAINING_PLAN_2026_12.md](MARINE_TRAINING_PLAN_2026_12.md) | 2026-12-07 | Adopted, not yet built — training the marine models in the SB3 notebook (D-D81): one notebook, no marine notebook; the behaviours' four roles (hold, recover, locomote, reach), which D-D82 makes the behaviour names on every model, with its four rename PRs; the *Nanaimoteuthis* swimmer's `hold` and `locomote` stages (0.05% heavier than water, about half of what its fins can hold under a complete added-mass model, with the measurement; a `hold_trim/v1` gate; four-value fin-stroke action, a third observation schema, a `swim` profile of `command_tracking/v1`, neutral stability since no righting moment is sourced, no certification before added mass); the rules scoped to legged models; *Keuppia* promoted after the swimmer; the PR sequence and the maintainer's 56 answers |
| [REFACTORING.md](REFACTORING.md) | 2026-03-19 | **Complete** — v0.3.0 consolidation plan |
| [CODE_CONSOLIDATION.md](CODE_CONSOLIDATION.md) | 2026-03-19 | **Complete** — v0.3.0 implementation record |

## Hardware & sim-to-real

High-level notes on the robot versions of the simulated species, in
[`hardware/`](hardware/): the parts and costs considered, the sizes tried and
what was learned, with the current status in its [README](hardware/README.md).
This repository holds simulation only; the hardware build itself will get its own
repository. Nothing has been built or bought.

As of 18 Nov 2026 the first planned build is a 60 cm Triceratops (a quadruped,
about 12 kg, landed estimate $20.1k–$23.0k). The T. rex robot study is paused
with a 75 cm body as its lead size.

| Document | Date | One-liner |
|---|---|---|
| [hardware/README.md](hardware/README.md) | 2026-11-23 | Status, the robot concepts at a glance and where the detailed records are |
| [hardware/PARTS_AND_COSTS.md](hardware/PARTS_AND_COSTS.md) | 2026-11-22 | Parts and estimated costs of each concept, the parts shared across builds and the first purchases planned |
| [hardware/SIZES.md](hardware/SIZES.md) | 2026-11-22 | Sizes tried for the T. rex, the Triceratops and the other concepts, and what size taught |
| [hardware/LESSONS_LEARNED.md](hardware/LESSONS_LEARNED.md) | 2026-11-22 | What was tried, what happened, the lessons that carry over and the open questions |
| [hardware/SIM_TO_REAL_PLAN.md](hardware/SIM_TO_REAL_PLAN.md) | 2026-07-19 | Sim-to-real feasibility & phased plan — the six sim↔hardware gaps |
| [hardware/REFERENCE_MICRODUCK_2026_10.md](hardware/REFERENCE_MICRODUCK_2026_10.md) | 2026-10-31 | Dated reference, read not run: Microduck's training stack against the T. rex tail habit, split into training-setup lessons for the anatomical models now and sim-to-real practices for later |

## Investigations & run analyses

Dated, evidence-driven analyses of training runs and reward behavior, in
chronological order. Each is frozen at its date; follow-ups cross-link rather
than rewrite. Notes dated before D-D17 cite code it retired (the sweeps,
mjlab, the single-job Vertex AI route and GCS upload, and the JAX/MJX runtime); the release tag `0.3.8`
(`afad625`), which predates the retirement, and git history keep that code
reachable, so check out the tag or the commit a note names to reproduce one.

Decision D-D33 (2026-10-11) renamed the species to their binomial IDs and made
embodiment (`anatomical`, `robot`) a separate axis. Documents dated before it,
and CHANGELOG entries before it, name species, paths, classes, Gymnasium IDs
and config files as they were then (`trex`, `compsognathus_robot`,
`environments/trex/envs/trex_env.py`, `MesozoicLabs/TRex-v0`,
`configs/velociraptor/stage1_balance.toml`, …). The CHANGELOG's D-D33
Migration entry maps each to its new name; check out `f40c11d3`, or the commit
a note names, to run what such a note describes.

| Document | Date | One-liner |
|---|---|---|
| [TRAINING_REVIEW.md](investigations/TRAINING_REVIEW.md) | 2026-03-25 | Review of 140+ SB3 runs (Feb–Mar); empirical basis for the low-penalty stage-2 reward recipe |
| [TRAINING_REVIEW_JAX_STAGE1.md](investigations/TRAINING_REVIEW_JAX_STAGE1.md) | 2026-04-01 | T-Rex JAX/MJX stage-1 run review (KL-halt behavior) |
| [REWARD_DISCREPANCY_INVESTIGATION.md](investigations/REWARD_DISCREPANCY_INVESTIGATION.md) | 2026-04-02 | T-Rex stage-1 reward vs episode-length inconsistency root cause |
| [REWARD_SCALE_REDESIGN.md](investigations/REWARD_SCALE_REDESIGN.md) | 2026-04-18 | Stage-3 terminal-bonus rescale analysis (implementation deferred) |
| [STAGE2_INVESTIGATION.md](investigations/STAGE2_INVESTIGATION.md) | 2026-07-09 | Root cause of the velociraptor stage-2 locomotion collapse (bounded-plant actuator clipping) |
| [STAGE2_RECOMMENDATIONS.md](investigations/STAGE2_RECOMMENDATIONS.md) | 2026-07-11 | Replication review of run 20260711_165924, corrected fall-penalty math, ranked plan — validated 2026-07-12 by run 20260711_235303 (stages 1–3 cleared, stage-2 record); §5 has the outcome and cross-species lessons |
| [VELOCIRAPTOR_STAGE1_BASIN_INVESTIGATION.md](investigations/VELOCIRAPTOR_STAGE1_BASIN_INVESTIGATION.md) | 2026-07-20 | Commit A physics probe and A-only PPO run 20260720_203454; natural-lean reward-conflict diagnosis, pending Commit B validation, and fresh-run decision rules; a 2026-10-06 note appended to §9 records what velociraptor physics r3 (D-D25) changed under it |
| [TREX_HOME_EQUILIBRIUM.md](investigations/TREX_HOME_EQUILIBRIUM.md) | 2026-07-23 | T-Rex neutral-stance basin repair, home-residual action mapping, and live plantar contact sensors |
| [TREX_STAGE1_LEG_JITTER.md](investigations/TREX_STAGE1_LEG_JITTER.md) | 2026-07-24 | Jittery leg movement in run `20260723_204941` stage 1 (SB3 PPO, 6.0M steps): root cause in the exploration/entropy schedule (`algo_std` stuck near 1.0), not the reward shaping; one-line config fix applied pending a validation run |
| [TREX_REVIEW_2026_07.md](investigations/TREX_REVIEW_2026_07.md) | 2026-07-28 | T-Rex simulation review of tree `081a2020`: `environments/trex/**`, `configs/trex/**` and the shared code the T-Rex executes, with findings copied to KNOWN_ISSUES |
| [FOOT_SENSOR_VERIFICATION.md](investigations/FOOT_SENSOR_VERIFICATION.md) | 2026-07-31 | Foot touch sensors versus `mj_contactForce`: discharges the STAGE1_SPLIT_PLAN §7.2 sensor-verification prerequisite — whether `unsupported_duty = 0.209` on a plant that never falls is real airtime or a sensor under-reporting; a 2026-10-06 note is appended: the velociraptor under-read is repaired by its physics r3 (D-D25) |
| [TREX_STAGE1_BOUNCE_2026_08.md](investigations/TREX_STAGE1_BOUNCE_2026_08.md) | 2026-08-05 | Three 10M stage-1 runs (one pass, two phase-locked bounces at 1/6 and 1/5 duty). Why raising `leg_home_pose_weight` could not work, why the bounce is 450 points *worse* than not bouncing and so is not a reward problem, the filter probe confirming the tremor is load-bearing, and why seed replicates outrank any further reward tweak |
| [TREX_STAGE1_PASSIVE_TOES_RUN_2026_08.md](investigations/TREX_STAGE1_PASSIVE_TOES_RUN_2026_08.md) | 2026-08-09 | Run `20260808_230537` (seed 42, 10M steps) on the passive-toes plant (physics r7 / policy interface r10, action_dim 15) — the first honest 10M steps; FAIL at the stance gate; PRs #499–#501 |
| [TREX_STAGE1_NARROW_TOLERANCE_RUN_2026_08.md](investigations/TREX_STAGE1_NARROW_TOLERANCE_RUN_2026_08.md) | 2026-08-10 | Run `20260809_155206` (seed 42, 10M steps) with `leg_home_pose_tolerance` 0.20 → 0.10 rad and re-derived rails (#502): the knee-lock run, FAIL at the stance gate |
| [TREX_STAGE1_GATE_PASS_RUN_2026_08.md](investigations/TREX_STAGE1_GATE_PASS_RUN_2026_08.md) | 2026-08-11 | Run `20260810_145546` (seed 42, 10M steps) on the filtered plant (policy interface r11: 10 Hz command low-pass, #503; the #504 shaping pack; rails re-derived) — the first certified stance GATE: PASS |
| [TREX_STAGE1_SEED43_REPLICATE_2026_08.md](investigations/TREX_STAGE1_SEED43_REPLICATE_2026_08.md) | 2026-08-15 | Run `20260815_014118` (seed 43, identical gate-pass configuration): FAIL at duty 0.0597 / UCB 0.0747 — the first seed replicate; n = 2 says the configuration is seed-dependent, not solved |
| [TREX_RECOVERY_STAGE_FIRST_RUNS_2026_08.md](investigations/TREX_RECOVERY_STAGE_FIRST_RUNS_2026_08.md) | 2026-08-22 | The recovery stage (1b): first successful recovery training runs, the P3 safe-set calibration, the derived disturbance (165.5 N for 0.2 s from the plant), and what the evidence does and does not support |
| [TREX_STANCE_WIDENED_INTERFACE_2026_09.md](investigations/TREX_STANCE_WIDENED_INTERFACE_2026_09.md) | 2026-09-14 | **(template — re-scoped 2026-09-19 in its appended §6; seed-44 results filled 2026-09-20 and 2026-09-23, §7–§8 appended, §9 correction 2026-09-23)** The certified stance parents `20260810_145546` / `20260815_205206` widened to the Phase C interface (policy interface r13) with `widen_checkpoint` + `WIDEN_FROM`, re-paneled under the new task hash, one recovery freeze re-rolled from the widened handoff, and the C½ walker; the sessions' exact knobs and commands are written. The seed-42 widen and the C½ walker sessions are superseded by the fresh r13 run `20260914_123816` (stance and locomotion both certified); the seed-44 widen of `20260815_205206` (an r11 archive two revisions behind r13, `WIDEN_MAX_REVISION_GAP = 2`, decision D-C17; KNOWN_ISSUES) ran 2026-09-20 as `20260920_010912`: re-panel identical to the r11 certificate, recovery certified 2026-09-21, T-Rex stance at replication 2 (the notebook knobs named there left with consolidation PR-14a, D-D14; a new widen is the command-line recipe in [PLANT_CONTRACT.md](PLANT_CONTRACT.md), per the note's appended §10) |
| [DRIVE_RUN_SURVEY_2026_09.md](investigations/DRIVE_RUN_SURVEY_2026_09.md) | 2026-09-17 | Per-species survey of the maintainer's Drive under the Phase C interface: T-Rex run `20260914_123816` (seed 42, r13; stance and locomotion both `gate_verdict.json` PASS) is the certified walker `TRUNK_FROM = "auto"` reuses, seed 43 (`20260915_160239`) failed the stance duty rail, the seed-44 r11 stance `20260815_205206` and the compsognathus r1 stance `20260909_162812` are widen candidates, the July velociraptor and brachiosaurus runs are fresh starts; ends with the six recommended training sessions; a 2026-09-23 correction is appended (the seed-42 run's records cannot be rebuilt in place) |
| [GAIT_AUDIT_2026_09.md](investigations/GAIT_AUDIT_2026_09.md) | 2026-09-28 | Replays of fifteen nodes (every certified node on Drive, the failed dibothrosuchus walk, the in-training dibothrosuchus re-run and the July brachiosaurus walker) against floor-truth foot contact: two of the five certified walkers are genuine (compsognathus walks, velociraptor runs) and three hop on both feet (trex `20260914_123816` and `20260925_033501`, compsognathus_robot `20260924_031815`); one of the six certified stances is clean; the zero-action statue passes every stance gate; the robot's touch sensors count sole-on-sole contact as floor support; the in-training dibothrosuchus re-run `20260928_012318` is a three-legged skid its gate would pass; evidence files (the probe, a per-node CSV, sha256 sums) in [gait_2026_09/](investigations/gait_2026_09/README.md) |
| [STANCE_HACK_AUDIT_2026_10.md](investigations/STANCE_HACK_AUDIT_2026_10.md) | 2026-10-06 | Replays, with each lane's claims re-measured independently, of every current stance node and its zero-action statue on the six models: no stance node stands as its statue does (T-Rex props a leg on a rolled pad edge after a reset hop, velociraptor crouches on saturated servos and chatters, compsognathus marches on one toe, the robot stacks its feet, dibothrosuchus is the untrained statue, three-legged in some episodes); the design of the floor-truth stance gate `stance_quality/v2` (D-D23) and its 40-episode validation, every statue clean and every audited stance panel failing; appended §7, the T-Rex adoption on physics r8 (D-D24): the r8 statue clean on 40/40 under the committed bars, the four audited T-Rex stances on 0/40; appended §8, the velociraptor adoption on physics r3 (D-D25): the r3 statue clean on 40/40, the two audited checkpoints of the velociraptor stance on 0/40; appended §9 (2026-10-07), the first two T-Rex physics-r8 stance runs and the follow-up (D-D27): both runs fail v2 as recorded and re-derived (seed 42 a 12.5 Hz two-foot micro-hop, 0/40; seed 44 a settle stomp with a few-percent whole-episode hop mode and heading dependence, 13/40), the root causes in the reward and recipe, and the reward, recipe and gate changes with their re-scoring; appended §10 (2026-10-07), the pad centre-of-pressure bar (D-D28): seed 44's left foot on its pad's front edge at 0.850–1.000 of the half-length on 140/140 episodes against the statue's 0.480 at most over 238, the bar at 0.80, what it leaves open (partial-edge stances: a late drift onto the edge, a rolled pad on three corners) and old panels' handling; appended §11 (2026-10-07, revised 2026-10-08), the compsognathus standing review's root causes and the adoption on physics r2 with the soft-cubic leg interface (D-D26): the r2 statue clean on 40/40, a square-wave two-foot hop after the settle clean on 0/410 under the window hop pair the adoption adds to `stance_quality/v2` (a sine-driven bounce and a one-foot flutter still certify), the two certified r1 marches on 0/20, and D-D28's pad centre-of-pressure bar at 0.70 on the r2 statue (0.143–0.155, heel side), which refuses pads leaned onto their front or heel edges, the swept-back crouch and the toe tap that every other bar admits; appended §12 (2026-10-11), the T. rex statue on physics r9, the elliptic friction cone (D-D29): clean on 39/40 of the certification seeds (seed 3081 nosedives on reset noise) and on 236/240 out of sample, 4 falls in 280 against r8's 2, a 2.061° pad tilt on 1 of the 240 and fewer loaded sole contacts, with every bar kept |
| [STANCE_REWARD_PILOT_FINDINGS_2026_10.md](investigations/STANCE_REWARD_PILOT_FINDINGS_2026_10.md) | 2026-10-10 | Summarized findings from all 15 completed 1M-step stance reward pilots (research branch `codex/stance-reward-experiments`, `b2c04be`): T-Rex CoP-margin gains at n = 3 with a per-seed table; the base T-Rex reward CoP-indifferent (a 0/40 pad-edge policy and a gate-passing one earn the same, both above the statue); the velociraptor failure an exploration-driven hop with digit IV unloaded; the full-budget production runs on the same tasks as a reference; and paired reward, exploration, observation and plant follow-ups with their acceptance criteria |
| [TREX_STANCE_SYMMETRY_AND_FOOT_2026_10.md](investigations/TREX_STANCE_SYMMETRY_AND_FOOT_2026_10.md) | 2026-10-17 | The T-Rex stance experiments of 2026-10-12 to 2026-10-17: run `20261011_165957` refused with a pad on its toe edge (a small left/right-antisymmetric leg offset that the closed chain of two planted legs turns into a one-pad edge, under a reward flat in CoP); the lower-noise, CoP-term and capped-leg-authority screens, each failing its predeclared criteria; the symmetry screen (mirror-symmetric PPO with the lateral lean term and the settled leg target: symmetric policies, verdict O9 on a forward creep and joint-noise falls); the physics-r10 foot screen (arm L on draft #623's foot fails all four criteria, two seeds on their toes; #623 parked); the toe-lean diagnosis (no reward term pays for the lean, the r10 digits let it survive past the rail, and what starts it is unexplained); the walking pilot's pre-registration (decision D-D36 of 2026-10-17, [BEHAVIOR_RECIPES_PLAN.md](BEHAVIOR_RECIPES_PLAN.md) §6.2; launched that day, its outcome to be appended as a dated note); corrections, withdrawn claims and method lessons; evidence files, frozen verdict scripts and sha256 sums in [stance_2026_10/](investigations/stance_2026_10/README.md); appended §15 (2026-10-18), the pilot's outcome (STILL on all three seeds, final), the stage's six-heading certificate rolled offline on the arm L checkpoints and an offline battery (report only; thin passes), the fore-aft bar's blind spots (pad-only, unsigned), a foot and ankle audit, a literature report and a second pilot's pre-registration (not yet trained), with their evidence in the same folder; appended §16 (2026-10-18), the offline diagnosis of that day (the committed reward pays for a forward lean, arm L barely resists one, and the lean lives in the ankles) and three full T-Rex stance screen runs in place of the second pilot, which is parked (decision D-D37; launched that day, not yet judged), with their criteria, Colab steps and frozen judge in `stance3/` of the same folder; appended §17 (2026-10-19), the three runs judged by their fixed criteria: all three fail (arm L on its no-drift range and joint-space noise falls, the heavier leg term on fore-aft on both seeds and on the gate on seed 60), the decision table's line is 3b and the best final checkpoint by the fixed rule is seed 60's with the heavier leg term; report-only readouts (arm L's ankle-carried drift, a left-right foot split left from the spawn stagger, a pinned tail actuator) and an overnight scratch experiment (report only); the next round, walking pilot 2's parent and any criteria change listed as proposals, not decided; evidence in `stance3/results/` of the same folder, and the night continuations' no-change comparison in `stance3/night/`; appended §18 (2026-10-19), decision D-D39: three T-Rex stance screen runs of the heavier leg term with a foot-stagger penalty, from scratch, judged against two of §16's runs, with their criteria in `stance4/` of the same folder; appended §19 (2026-10-20), the stance4 screen judged by its fixed criteria: all three runs fail (seeds 52 and 60 on the gate and fore-aft, seed 42 on all four criteria, the actuator-saturation rail failing in most of its episodes), the decision table's line is 5 and the stagger penalty is not adopted; the best stagger final is one episode short of seed 60's final with the heavier leg term, which stays the parent the criteria offer the second pilot; report-only extras, the notebook's gates, diagnostic panels and readouts (by 4,194,304 the penalty had lined the feet up, but on seeds 52 and 60 the left-right split stayed as a per-foot loading split, and seed 52's stagger grew again later); two overnight scratch experiments, report only: a replicate study of the stagger penalty in continuation (the stagger shrank on every seed, K2a did not separate) and a continuation test of a per-foot CoP band prototype (lower K2a and split for both parents, with new safety flags on one); evidence in `stance4/results/`, `stance4/night/`, `stance4/night2/` and `stance4/copband/` of the same folder; appended §20 (2026-10-20), decision D-D40: a from-scratch T-Rex stance screen of a per-foot centre-of-pressure band on the foot-stagger arm, with the stance4 runs as its control (its code, criteria, judge and Colab steps being built separately, not yet committed anywhere public), and the amendments of D-D39 (its outcome; the L4 runtime confirmed) and D-D36 (walking pilot 2 to be rebuilt for seed 60's final with the heavier leg term as its parent); appended §21 (2026-10-22), the stance5 screen of the band judged by its fixed criteria: seed 52 holds, seed 60 fails on joint-space noise falls and seed 42 on the gate (its tail-tip actuator pinned at +1) and on noise falls, the decision table's line is 3 (not adopted; replicate on two more seeds), and seed 52's final ties seed 60's final with the heavier leg term under the parent rule (report only); the band's build and package, with its screen branch pushed, report-only extras, gates, certificates, panels and band readouts, the offline diagnosis of the stance4 seed-42 saturation (the tail-tip actuator commanded at +1) and walking pilot 2's rebuild (its branch pushed, not yet trained); evidence in `stance5/`, `stance4/satdiag/` and `pilot2/` of the same folder; appended §22 (2026-10-22), decision D-D41: a replication of the unchanged band recipe on two more seeds, adopted only if both hold, with walking pilot 2's parent kept for now, and the amendments of D-D40 (its build, runtime and outcome) and D-D36 (walking pilot 2 rebuilt); appended §23 (2026-10-24), the replication judged by its fixed criteria: seed 70 holds and seed 80 fails on the gate (its tail-tip actuator pinned at +1), two of the five band runs hold, the decision table's line is 2 and the band is not adopted, and seed 52's final still ties seed 60's final with the heavier leg term under the parent rule (report only); the report-only notebook gates, certificates and saturation alarm, the K3 diagnosis of the band runs' noise falls (hip-pitch noise, not the tail habit; the mechanism open), a scratch experiment on the tail habit (a bound on the policy mean; not established) and report-only K3 readouts on the new runs; and decision D-D42 of 2026-10-24: the next round targets the tail saturation habit, its design pending; evidence in `stance5/replication/`, `stance5/k3diag/` and `stance5/tailexp/` of the same folder; appended §24 (2026-10-25), the tail-habit round: D-D42's report-only tools and three more in their own pull requests (D-D42 amended), the options study and no-training CPU probes (report only: no reward incentive for tail-up found at two band checkpoints, and the unclipped tail settles at a fixed point of a positive loop), decision D-D43 (a scratch CPU continuation screen of a training-loss bound on the tail-tip actuator's mean, upper side, in three arms and 18 replicates, its criteria approved before any training step) and its outcome, final and verified: neither bound adopted (at 0.90 every replicate reads RAIL, with tail-up saturation episodes; at 0.60 the rail clears but the tail stays parked), with the posture options next; evidence in `stance5/tailscreen/` of the same folder; appended §25 (2026-10-25, later), the posture options study (no posture reachable on physics r9 holds a level tail), the r10 tail probe and the CPU checks of its candidate SR3 (r9 checkpoints zero-shot on it, the statue through the gate's code, the heading-invariance test's float32 fragility diagnosed), all without training, and decision D-D44: T. rex physics r10, the three tail pitch springs preloaded so the passive tail holds level, with `tail_home_pose` re-centred on it and every r9-pinned constant re-measured ("physics r10" here is the plant counter's next integer, not the foot of the parked draft #623 that §6 names); evidence in `stance5/tail_sr3/` of the same folder; appended §26 (2026-10-27), physics r10 on `main`, the report-only telemetry for the first r10 stance round (no new MuJoCo sensor; an in-run K3 panel), walking pilot 2 retired, and decisions D-D45 to D-D51: that round's design (arm LTSB ported to r10, seeds 60, 42 and 80, 12M steps on Colab L4s), its all-or-nothing run handling, its approval and its launch on 2026-10-27, results pending; evidence in `stance6_setup/` and `stance5/k3extract/` of the same folder, and the round's pre-registration in `stance6/`; appended §27 (2026-10-28), that round judged by its approved criteria, final: line 1, a tail rail formed on r10 in training (seed 42 pinned the tail-tip actuator at +1 and failed its gate, seed 60 parked it, seed 80 passed its gate with a saturation habit on the neck; the runs with an alarm 2 of 3 against r9's 2 of 5, nothing significant), with the report-only readouts, an entropy analysis and the review, D-D51 amended and decision D-D52 (a CPU continuation screen of the entropy coefficient, its criteria to be approved before any training); evidence in `stance6_results/` of the same folder; appended §28 (2026-10-29), that screen judged by its approved criteria, final: line 3, no difference detected (removing the remaining entropy bonus from two mid-rise states changed nothing it could detect), D-D52 amended and decisions D-D53 to D-D55, pointing to [TREX_TAIL_SATURATION_HABIT_2026_10.md](investigations/TREX_TAIL_SATURATION_HABIT_2026_10.md); evidence in `ecs_results/` of the same folder; appended §29 (2026-10-30), a pointer to that note's §9: the overnight probes and two critic-blind screens (from 1.05M steps not informative; from 2.1M line 2, reduced: hiding the tail angle from the critic stopped the climb toward the rail), with decisions D-D56 to D-D58 (next a long critic-blind study to 12M, pending as of 16:32 UTC that day); evidence in `critic_blind_results/`, `overnight_probes/`, `bias_screen/` and `bias_screen2/` of the same folder; appended §30 (2026-11-06), the maintainer's stance-landing decision: the recipe of the three r10 phase-critic screen runs (LTSB with mirror-KL PPO) on `main` for its certification by two new seeds, and the nine r10 screen runs never count; appended §31 (2026-11-08), that certification: `trex_stance_r10_ltsb_s44` and `trex_stance_r10_ltsb_s43` both pass the six-heading certificate (40/40 seeds clean at every heading) and the fresh-seed audit on seeds 7042–7081, the second's bundle records replication 2 (the first's keeps 1), neither hop watch tripped and the handoffs are at 10.85M and 11.35M steps |
| [TREX_TAIL_SATURATION_HABIT_2026_10.md](investigations/TREX_TAIL_SATURATION_HABIT_2026_10.md) | 2026-10-29 | Everything tried on the T-Rex tail saturation habit (the tail-tip pitch command held at +1 in deterministic play) from 2026-07-09 to 2026-10-29, in one record with a 187-row ledger: what it is and how it is detected, where it stands, every observation, change, probe, screen and round in date order, the evidence by hypothesis, the interventions, the lessons learned and the open questions; with the entropy continuation screen of D-D52 (24 scratch CPU continuations; line 3, no difference detected), and the centre-of-mass revisit and tail clamp test of D-D53, the normaliser probe of D-D54 and the posture tests of D-D55, none of which trained (the rail is no balance aid and persists through a learned positive feedback from the observed tail angle; why the loop forms in training is open); evidence in `ecs_results/`, `com_revisit/`, `tail_probes/` and `tail_record/` of [stance_2026_10/](investigations/stance_2026_10/README.md); updated 2026-10-30 (§9): the early-bias probe, the early-warning tests and two critic-blind screens (from 1.05M steps not informative; from 2.1M line 2, reduced), with decisions D-D56 to D-D58; evidence in `critic_blind_results/`, `overnight_probes/`, `bias_screen/` and `bias_screen2/` of the same folder |
| [swimmer_hold_2026_12/](investigations/swimmer_hold_2026_12/README.md) | 2026-12-08 | Can the *Nanaimoteuthis* swimmer hold station slightly heavier than water once MuJoCo's missing added-mass term is put in? Code, controllers, raw results and reports of the measurement of decision 43 ([MARINE_TRAINING_PLAN_2026_12.md](MARINE_TRAINING_PLAN_2026_12.md) §4.7), which set decision 44's weight: two independent implementations of the complete added-mass force (an exact solve, chosen, and a lagged cross-check), 758 judged episodes plus an independent review's 36, a welded-lift probe and the searches; with complete added mass the fins hold up to about 0.1% heavier than water, the plan takes 0.05%; five quick tests and `SHA256SUMS` |

## Code & repo reviews

Archived point-in-time reviews in [`reviews/`](reviews/) —
[VELOCIRAPTOR_PLANT_REVIEW.md](reviews/VELOCIRAPTOR_PLANT_REVIEW.md)
(2026-07-27, anatomy and mechanics audit of the raptor plant against published
*Velociraptor* measurements; execution was deferred until the T-Rex clears
stages 1–3, and its appended outcome records what velociraptor physics r3,
D-D25 of 2026-10-06, fixed and what stays open; its dated status note of
2026-11-09 records that velociraptor physics r5, the life-size plant of the
maintainer's decision of 2026-11-08, closes every finding still open, and that
recommendation R7, the nosedive threshold's constructor argument, is not
done),
[REPO_REVIEW_2026_06.md](reviews/REPO_REVIEW_2026_06.md),
[REPO_REVIEW_2026_07_RL_GCP.md](reviews/REPO_REVIEW_2026_07_RL_GCP.md),
[TREX_REVIEW_2026_08_MERGES_AND_NEXT_STEPS.md](reviews/TREX_REVIEW_2026_08_MERGES_AND_NEXT_STEPS.md)
(2026-08-23, run `20260821_142144` and merges #506–#510),
[RL_PIPELINE_GAP_REVIEW_2026_08.md](reviews/RL_PIPELINE_GAP_REVIEW_2026_08.md)
(2026-08-28, pipeline gaps and cleanup findings at `ea0d339`; its appended
appendix B records what became of every finding as of 2026-09-30, and its open
findings are in KNOWN_ISSUES),
[SB3_NOTEBOOK_REVIEW_2026_11.md](reviews/SB3_NOTEBOOK_REVIEW_2026_11.md)
(2026-11-22, the SB3 training notebook, the pipeline behind it and every
post-training artifact across all seven models, written before the hunt's
removal and the command-driven walk; its appended status of 2026-11-25,
decision D-D63 (7), marks each of its 141 findings addressed, moot or open on
that day's tree; its 110 open findings are folded into KNOWN_ISSUES by
decision D-D65 (4), as its addendum of 2026-11-26 records),
[TRICERATOPS_60CM_BUILD_REVIEW_2026_12.md](reviews/TRICERATOPS_60CM_BUILD_REVIEW_2026_12.md)
(2026-12-05, an independent engineering review of the 60 cm Triceratops build
at build commit `24e79822` and `main` `15738acc`: standing, walking, actuation,
mechanical design, simulation fidelity, the stance rounds, cost, schedule and
safety, with a second reviewer re-checking 79 of the 91 findings, then three
whole-robot configurations tested on a realistic drive model and attacked;
simulation and desk work only, nothing built; the findings that concern this
repository's pipeline are in KNOWN_ISSUES),
[CEPHALOPOD_PHYSICS_REVIEW_2026_12.md](reviews/CEPHALOPOD_PHYSICS_REVIEW_2026_12.md)
(2026-12-06, pull request #715's Gymnasium tasks and the physics of the two marine references: five
simulator experiments, each re-measured by a second reviewer; its open reference-model changes are in
KNOWN_ISSUES),
[CODE_REVIEW.md](reviews/CODE_REVIEW.md) (superseded). Open findings live in
[KNOWN_ISSUES.md](KNOWN_ISSUES.md), not here.

Per-species model references, each linked from its species README:

| Document | Date | One-liner |
|---|---|---|
| [VELOCIRAPTOR_ANATOMICAL_REFERENCE.md](reviews/VELOCIRAPTOR_ANATOMICAL_REFERENCE.md) | 2026-11-20 | Velociraptor proportions, feet, plumage evidence, standing balance, reference walk and repeatability (physics r5, visual r6) |
| [TREX_ANATOMICAL_REVIEW_2026_11.md](reviews/TREX_ANATOMICAL_REVIEW_2026_11.md) | 2026-11-21 | T. rex proportions and foot, balance and foot placement, the reference walk, and how three archived physics-r10 PPO checkpoints replay on the revised model (physics r11, visual r5) |
| [BRACHIOSAURUS_ANATOMICAL_REFERENCE.md](reviews/BRACHIOSAURUS_ANATOMICAL_REFERENCE.md) | 2026-12-09 | Brachiosaurus fossil scale, skin evidence, standing loads and reference walk (physics r7), with the earlier stance and browsing trials |
| [DIBOTHROSUCHUS_ANATOMICAL_REFERENCE.md](reviews/DIBOTHROSUCHUS_ANATOMICAL_REFERENCE.md) | 2026-12-09 | Dibothrosuchus specimen measurements, reconstructed body carriage, matched renders, stand-to-walk replay and command-tracking trials |
| [TRICERATOPS_HORRIDUS_ANATOMICAL_REFERENCE.md](reviews/TRICERATOPS_HORRIDUS_ANATOMICAL_REFERENCE.md) | 2026-12-10 | Adult Triceratops specimen measurements, matched views, standing recovery and scripted walking and steering trials |
| [COMPSOGNATHUS_ROBOT_DESIGN.md](reviews/COMPSOGNATHUS_ROBOT_DESIGN.md) | 2026-11-21 | Design record of the Rev B Compsognathus robot (`compsognathus_longipes` / `robot`): mass budget, servo candidates, sensor layout, actuation and contact assumptions, and the standing validation of both Compsognathus models; moved from the species README |
| [ALLOSAURUS_ANATOMICAL_REFERENCE.md](reviews/ALLOSAURUS_ANATOMICAL_REFERENCE.md) | 2026-11-21 | Allosaurus proportions, feet, balance, reference walk, limits of the reconstruction and training-environment checks (physics r1) |

The anatomical Compsognathus model is reviewed in
[ANATOMY_AND_BALANCE.md](../environments/compsognathus_longipes/ANATOMY_AND_BALANCE.md), kept with the species
package.

## Conventions

- New run analysis or root-cause doc → `investigations/`, dated in the header,
  linked from the table above.
- New code/repo review → `reviews/`, findings copied into KNOWN_ISSUES.
- The root README is the repository's front page: what the project is, how
  to install it, one quick start and where to go next. Run metrics, stage
  budgets, flag references and status narrative live on the pages it links
  to; its species and notebook tables, and the species catalog, are generated.
- Don't rewrite a dated document when conclusions change — append a correction
  note that links to the newer analysis (the appended §6–§10 of
  [investigations/TREX_STANCE_WIDENED_INTERFACE_2026_09.md](investigations/TREX_STANCE_WIDENED_INTERFACE_2026_09.md),
  or appendix B of
  [reviews/RL_PIPELINE_GAP_REVIEW_2026_08.md](reviews/RL_PIPELINE_GAP_REVIEW_2026_08.md), is the pattern).
- Decision ids (D1–D5, the D-A, D-B, D-C, D-D, G and GQ series, and the cleanup
  plan's §2 row numbers) are used exactly as recorded and never renumbered; a
  decision row changes only by an appended, dated amendment.
- Relative Markdown links only, and every link must resolve, with one exception (decision D-D82): a link in a dated
  record to a file that D-D82's rename renamed is left as written and resolves at commit `d847cc7`, the tree the
  rename was applied to (read it with `git show d847cc7:<path>`). Seven such links point to a model's former
  `stance.toml` or `locomotion.toml`, now `hold.toml` and `locomote.toml`: two in
  `investigations/TREX_TAIL_SATURATION_HABIT_2026_10.md`, one in
  `investigations/VELOCIRAPTOR_STAGE1_BASIN_INVESTIGATION.md`, three in
  `reviews/DIBOTHROSUCHUS_ANATOMICAL_REFERENCE.md` (two to the former `stance.toml`, one to the former
  `locomotion.toml`) and one in `environments/compsognathus_longipes/TRAINING_RECIPE_REVIEW.md`. A living document
  links the file by its new name.
- **One landing record.** A PR's landing (its number, merge date and CI
  result) is recorded by the PR after it, in two places only: the PR's row in
  the status table of
  [CONSOLIDATION_PLAN_2026_09.md](CONSOLIDATION_PLAN_2026_09.md) (a PR outside
  the consolidation sequence goes in the cleanup row or a row of its own) and
  its number in its entry in [CHANGELOG.md](../CHANGELOG.md). Every other
  document, a plan's own PR sections included, points there instead of
  restating it, and states order without tense ("the deferred cleanup comes
  before PR-8"). The rule governs landings from cleanup CU-17 on (the
  maintainer's ruling of 2026-10-02). The records written before it are
  history and take no new landing notes. The cleanup plan (§3.1 above all),
  the decision rows (append-only) and dated notes keep theirs; cleanup CU-17
  cut running accounts and landing lists, among them the consolidation
  sections landed by `0.3.9`, NEXT_STEPS.md's landing narrative and table,
  the cleanup plan's header chronicle and §1 items 1 and 2, this file's plan
  rows and the list in the KNOWN_ISSUES pilots entry, pointing to the status
  table or to a commit that holds the old text (`20ab100` for those
  consolidation sections).
  `environments/shared/tests/test_landing_records.py` fails a later PR's
  landing record ("landed as #NNN", "#NNN merged", "#NNN's CI", a row of a
  landed-PR table) in the root README, CONTRIBUTING, `results/README.md`, the
  species READMEs and every document under `docs/` outside `investigations/`
  and `reviews/`.


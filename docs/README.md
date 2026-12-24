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
- [SB3_TRAINING.md](SB3_TRAINING.md) — choose a model and behavior, train or view a run,
  resume an interrupted stage and publish results from the SB3 notebook.
- [RESULT_BUNDLES.md](RESULT_BUNDLES.md) — canonical Colab/Google Drive result
  artifacts, per-deliverable publication (result schema v5: bundle status,
  `gate_verdict.json`, `ancestors/` records), provenance capture, and
  promotion validation.
- [DRIVE_LAYOUT.md](DRIVE_LAYOUT.md) — the tree the notebooks write under
  `MyDrive/mesozoic-labs/logs/`: the model, run and stage levels with each
  file's writer and readers, stage folders, publication files, per-run
  reports, model indexes, older layouts,
  the `RUN_ID` rules, the placement rule and retention.
- [TRAINING_ARTIFACT_PRESENTATION.md](TRAINING_ARTIFACT_PRESENTATION.md) explains how to
  interpret training reports, checkpoint choices, figures and replays.
- [TRAIN_DIRECTION_AND_TERRAIN.md](TRAIN_DIRECTION_AND_TERRAIN.md) covers
  changing commands on flat ground and 3D commands in open water. The final
  sections document the earlier direction and terrain pilots.
- [SPECIES_CATALOG.md](SPECIES_CATALOG.md) lists the **registered training environments**, with their
  specifications, stage budgets, gates, success definitions and historical run summaries.
  `python -m environments.shared.species_catalog` generates the whole file.
- [Aquatic modeling guide](https://mesozoiclabs.com/docs/aquatic-models) covers marine animals and the physics
  of their simulated tasks. [*Nanaimoteuthis*](../examples/nanaimoteuthis_haggarti/README.md) uses paired fins.
  [*Keuppia*](../examples/keuppia_levante/OPEN_WATER.md) uses a modeled jet and arm tendons.
  Both support the same [open-water training tasks](../examples/shared/SWIMMING.md) in the SB3 notebook.
  The [contributor guide](../CONTRIBUTING.md#adding-a-marine-reference) describes how to add another sea animal.
- [SPECIES_NAMING.md](SPECIES_NAMING.md) — the species IDs, the
  embodiments and the one rule that derives every model identifier from the
  pair (species, embodiment); the display names that
  `configs/species_manifest.toml` owns.

## Plans & designs

| Document | Date | Status |
|---|---|---|
| [ROADMAP.md](ROADMAP.md) | 2026-12-13 | Phases, milestones and the current land curriculum |
| [RECOMMENDATIONS.md](RECOMMENDATIONS.md) | 2026-03-25 | March backlog. See [known issues](KNOWN_ISSUES.md) for open findings. |
| [RL_TRAINING_PLAN.md](RL_TRAINING_PLAN.md) | 2026-03-26 | Historical SAC and PPO trials, including the retired sweeps and hunt |
| [TREX_LEG_FLEXING_PLAN.md](TREX_LEG_FLEXING_PLAN.md) | 2026-07-27 | Option 1 (stance correction) implemented; options 2–4 open, step 5 (port to the raptor) withdrawn — see the raptor review |
| [MJX_CONVERSION_PLAN.md](MJX_CONVERSION_PLAN.md) | 2026-07-13 | Retired JAX/MJX design (D-D17). See the [plant contract](PLANT_CONTRACT.md) for current identities. |
| [WEBSITE_PLAN.md](WEBSITE_PLAN.md) | — | Completed Docusaurus improvements and later asset changes |
| [BALANCE_REWARD_METRICS.md](BALANCE_REWARD_METRICS.md) | 2026-03-16 | Withdrawn ASHA metric proposal for the retired Ray Tune sweeps |
| [PLANT_VALIDATION_AND_STAGE1_OBJECTIVE.md](PLANT_VALIDATION_AND_STAGE1_OBJECTIVE.md) | 2026-07-31 | **Read before changing Hold.** Reset geometry, zero-action rewards and gate design |
| [STAGE1_SPLIT_PLAN.md](STAGE1_SPLIT_PLAN.md) | 2026-07-31 | Implemented split of balance into stance and recovery |
| [STAGE1B_IMPLEMENTATION_PLAN.md](STAGE1B_IMPLEMENTATION_PLAN.md) | 2026-08-15 | Design and rollout of the separate recovery stage and its frozen gate |
| [BEHAVIOR_RECIPES_PLAN.md](BEHAVIOR_RECIPES_PLAN.md) | 2026-09-05 | Behavior graph, checkpoint reuse and publication. Sections 6.1 and 6.2 record the decisions. |
| [CONSOLIDATION_PLAN_2026_09.md](CONSOLIDATION_PLAN_2026_09.md) | 2026-09-17 | Plan for integrating the pilots. Its status table is the [landing record](#conventions). |
| [CLEANUP_PLAN_2026_09.md](CLEANUP_PLAN_2026_09.md) | 2026-09-26 | Backend retirements, remaining cleanup decisions and the history through CU-17 |
| [GAIT_QUALITY_PLAN_2026_09.md](GAIT_QUALITY_PLAN_2026_09.md) | 2026-09-28 | Gate proposals and decisions following the [gait audit](investigations/GAIT_AUDIT_2026_09.md) |
| [HEADING_INVARIANCE_DESIGN_2026_10.md](HEADING_INVARIANCE_DESIGN_2026_10.md) | 2026-10-08 | Heading-free observations and six-heading checks, with [experimental evidence](investigations/heading_2026_10/README.md) |
| [TRICERATOPS_ROBOT_PORT_2026_11.md](TRICERATOPS_ROBOT_PORT_2026_11.md) | 2026-11-27 | Design for the [registered 60 cm simulation](SPECIES_CATALOG.md#triceratops_horridus-robot), including delay, physics variation and noise |
| [MARINE_TRAINING_PLAN_2026_12.md](MARINE_TRAINING_PLAN_2026_12.md) | 2026-12-07 | Experimental free swimming for both animals. Registration and certification remain open. |
| [REFACTORING.md](REFACTORING.md) | 2026-03-19 | **Complete** — v0.3.0 consolidation plan |
| [CODE_CONSOLIDATION.md](CODE_CONSOLIDATION.md) | 2026-03-19 | **Complete** — v0.3.0 implementation record |

## Hardware & sim-to-real

High-level notes on the robot versions of the simulated species, in
[`hardware/`](hardware/): the parts and costs considered, the sizes tried and
what was learned, with the current status in its [README](hardware/README.md).
This repository holds simulation only. The build of the 60 cm Triceratops is in
[triceratops-robot](https://github.com/mesozoic-labs/triceratops-robot). Nothing has been built or bought.

As of 18 Nov 2026 the first planned build is a 60 cm Triceratops (a quadruped,
about 12 kg, landed estimate $20.1k–$23.0k). The T. rex robot study is paused
with a 75 cm body as its lead size.

| Document | Date | One-liner |
|---|---|---|
| [hardware/README.md](hardware/README.md) | 2026-11-23 | Status, the robot concepts at a glance and where the detailed records are |
| [hardware/ROBOT_PROFILES.md](hardware/ROBOT_PROFILES.md) | 2026-12-13 | Configure and validate drive, joint and structural reporting for a new robot |
| [hardware/PARTS_AND_COSTS.md](hardware/PARTS_AND_COSTS.md) | 2026-11-22 | Parts and estimated costs of each concept, the parts shared across builds and the first purchases planned |
| [hardware/SIZES.md](hardware/SIZES.md) | 2026-11-22 | Sizes tried for the T. rex, the Triceratops and the other concepts, and what size taught |
| [hardware/LESSONS_LEARNED.md](hardware/LESSONS_LEARNED.md) | 2026-11-22 | What was tried, what happened, the lessons that carry over and the open questions |
| [hardware/SIM_TO_REAL_PLAN.md](hardware/SIM_TO_REAL_PLAN.md) | 2026-07-19 | Sim-to-real feasibility & phased plan — the six sim↔hardware gaps |
| [hardware/REFERENCE_MICRODUCK_2026_10.md](hardware/REFERENCE_MICRODUCK_2026_10.md) | 2026-10-31 | Dated comparison of Microduck training and sim-to-real practices with the T. rex tail experiments |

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
| [STAGE2_RECOMMENDATIONS.md](investigations/STAGE2_RECOMMENDATIONS.md) | 2026-07-11 | Replication, corrected fall penalties and the validation run in §5 |
| [VELOCIRAPTOR_STAGE1_BASIN_INVESTIGATION.md](investigations/VELOCIRAPTOR_STAGE1_BASIN_INVESTIGATION.md) | 2026-07-20 | Physics probe, reward conflict and the later r3 correction |
| [TREX_HOME_EQUILIBRIUM.md](investigations/TREX_HOME_EQUILIBRIUM.md) | 2026-07-23 | T-Rex neutral-stance basin repair, home-residual action mapping, and live plantar contact sensors |
| [TREX_STAGE1_LEG_JITTER.md](investigations/TREX_STAGE1_LEG_JITTER.md) | 2026-07-24 | Exploration and entropy schedule behind leg jitter in run `20260723_204941` |
| [TREX_REVIEW_2026_07.md](investigations/TREX_REVIEW_2026_07.md) | 2026-07-28 | T. rex simulation and shared code at `081a2020` |
| [FOOT_SENSOR_VERIFICATION.md](investigations/FOOT_SENSOR_VERIFICATION.md) | 2026-07-31 | Foot sensor readings compared with contact forces, with the Velociraptor r3 correction |
| [TREX_STAGE1_BOUNCE_2026_08.md](investigations/TREX_STAGE1_BOUNCE_2026_08.md) | 2026-08-05 | Three stance runs, phase-locked bouncing and tests for load-bearing tremor |
| [TREX_STAGE1_PASSIVE_TOES_RUN_2026_08.md](investigations/TREX_STAGE1_PASSIVE_TOES_RUN_2026_08.md) | 2026-08-09 | Passive toes and the failed stance gate in run `20260808_230537` |
| [TREX_STAGE1_NARROW_TOLERANCE_RUN_2026_08.md](investigations/TREX_STAGE1_NARROW_TOLERANCE_RUN_2026_08.md) | 2026-08-10 | Tighter home-pose tolerance and knee locking in run `20260809_155206` |
| [TREX_STAGE1_GATE_PASS_RUN_2026_08.md](investigations/TREX_STAGE1_GATE_PASS_RUN_2026_08.md) | 2026-08-11 | First stance pass with the filtered controller in run `20260810_145546` |
| [TREX_STAGE1_SEED43_REPLICATE_2026_08.md](investigations/TREX_STAGE1_SEED43_REPLICATE_2026_08.md) | 2026-08-15 | The same stance configuration failed with seed 43 |
| [TREX_RECOVERY_STAGE_FIRST_RUNS_2026_08.md](investigations/TREX_RECOVERY_STAGE_FIRST_RUNS_2026_08.md) | 2026-08-22 | First recovery runs, calibration and limits of the disturbance test |
| [TREX_STANCE_WIDENED_INTERFACE_2026_09.md](investigations/TREX_STANCE_WIDENED_INTERFACE_2026_09.md) | 2026-09-14 | Checkpoint widening and seed replication. See the [plant contract](PLANT_CONTRACT.md) for current instructions. |
| [DRIVE_RUN_SURVEY_2026_09.md](investigations/DRIVE_RUN_SURVEY_2026_09.md) | 2026-09-17 | Which checkpoints existed on Drive, with the September 23 correction |
| [GAIT_AUDIT_2026_09.md](investigations/GAIT_AUDIT_2026_09.md) | 2026-09-28 | Fifteen replays exposed hopping and sliding. [Probe, data and checksums](investigations/gait_2026_09/README.md) |
| [STANCE_HACK_AUDIT_2026_10.md](investigations/STANCE_HACK_AUDIT_2026_10.md) | 2026-10-06 | Independent replays of stance policies and their zero-action baselines |
| [STANCE_REWARD_PILOT_FINDINGS_2026_10.md](investigations/STANCE_REWARD_PILOT_FINDINGS_2026_10.md) | 2026-10-10 | Fifteen reward pilots, paired comparisons and proposed follow-up tests |
| [TREX_STANCE_SYMMETRY_AND_FOOT_2026_10.md](investigations/TREX_STANCE_SYMMETRY_AND_FOOT_2026_10.md) | 2026-10-17 | Stance symmetry and foot contact. [Experiment data](investigations/stance_2026_10/README.md) |
| [TREX_TAIL_SATURATION_HABIT_2026_10.md](investigations/TREX_TAIL_SATURATION_HABIT_2026_10.md) | 2026-10-29 | Tail saturation, interventions and [supporting evidence](investigations/stance_2026_10/README.md) |
| [swimmer_hold_2026_12/](investigations/swimmer_hold_2026_12/README.md) | 2026-12-08 | Station keeping with added water mass. See the [marine plan](MARINE_TRAINING_PLAN_2026_12.md). |
| [swimmer_hydrodynamics_2026_12/](investigations/swimmer_hydrodynamics_2026_12/README.md) | 2026-12-12 | Water inertia, timestep sensitivity and controller replays. Roundoff ensemble added 2026-12-14 |
| [ALLOSAURUS_HOLD_SERVOS_2026_12.md](investigations/ALLOSAURUS_HOLD_SERVOS_2026_12.md) | 2026-12-14 | The Allosaurus on position servos (physics r3): the standing statue, the low-noise hold recipe and its screens |

## Code & repo reviews

For open findings, see [KNOWN_ISSUES.md](KNOWN_ISSUES.md). The [review archive](reviews/)
preserves the original evidence and any dated follow-ups.

| Review | Scope |
|---|---|
| [June repository review](reviews/REPO_REVIEW_2026_06.md) | Training, evaluation, documentation and experiment results |
| [July pipeline review](reviews/REPO_REVIEW_2026_07_RL_GCP.md) | Cloud integration and training backends |
| [Velociraptor plant](reviews/VELOCIRAPTOR_PLANT_REVIEW.md) | Anatomy and mechanics, with subsequent physics revisions |
| [T. rex training](reviews/TREX_REVIEW_2026_08_MERGES_AND_NEXT_STEPS.md) | August run and code changes |
| [RL pipeline gaps](reviews/RL_PIPELINE_GAP_REVIEW_2026_08.md) | Findings and their September dispositions in appendix B |
| [SB3 notebook](reviews/SB3_NOTEBOOK_REVIEW_2026_11.md) | Training and post-training artifacts before the command-driven walk |
| [60 cm Triceratops](reviews/TRICERATOPS_60CM_BUILD_REVIEW_2026_12.md) | Simulation and engineering review of the proposed build |
| [Marine physics](reviews/CEPHALOPOD_PHYSICS_REVIEW_2026_12.md) | Five simulator experiments on the two marine references |
| [Theropod Hold and Locomote](reviews/THEROPOD_HOLD_LOCOMOTE.md) | Velociraptor, [Allosaurus](reviews/ALLOSAURUS_HOLD_LOCOMOTE.md) and [T. rex](investigations/trex_rl/README.md) evaluation and checkpoint compatibility |
| [Robot loads](reviews/ROBOT_PART_LOADS.md) | Interpretation and limits of simulated Triceratops foreleg loads |
| [Robot bench evidence](reviews/ROBOT_BENCH.md) | Electrical and thermal estimates and requirements for calibration |
| [Earlier code review](reviews/CODE_REVIEW.md) | Superseded |

### Per-species model references

| Document | Date | One-liner |
|---|---|---|
| [VELOCIRAPTOR_ANATOMICAL_REFERENCE.md](reviews/VELOCIRAPTOR_ANATOMICAL_REFERENCE.md) | 2026-11-20 | Velociraptor proportions, feet, plumage evidence, standing balance, reference walk and repeatability (physics r5, visual r6) |
| [TREX_ANATOMICAL_REVIEW_2026_11.md](reviews/TREX_ANATOMICAL_REVIEW_2026_11.md) | 2026-11-21 | T. rex proportions and foot, balance and foot placement, the reference walk, and how three archived physics-r10 PPO checkpoints replay on the revised model (physics r11, visual r5) |
| [TREX_ADULT_PROPORTIONS_2026_12.md](reviews/TREX_ADULT_PROPORTIONS_2026_12.md) | 2026-12-22 | The current T. rex body: the evidence-based proportions of an adult at 21% scale, their sources, the servo gains and stance width, the zero-action stand and the reference walk (physics r13, visual r7) |
| [VELOCIRAPTOR_ADULT_PROPORTIONS_2026_12.md](reviews/VELOCIRAPTOR_ADULT_PROPORTIONS_2026_12.md) | 2026-12-23 | The current Velociraptor body: the evidence-based proportions of an adult at life size, their sources, the stance, the zero-action stand and the reference walk (physics r7, visual r8) |
| [TRICERATOPS_ADULT_PROPORTIONS_2026_12.md](reviews/TRICERATOPS_ADULT_PROPORTIONS_2026_12.md) | 2026-12-24 | The current adult Triceratops body: the evidence-based proportions of an adult at life size, their sources, the springs and motors, the zero-torque stand and the reference walk (physics r2, visual r2) |
| [NANAIMOTEUTHIS_PROPORTIONS_2026_12.md](reviews/NANAIMOTEUTHIS_PROPORTIONS_2026_12.md) | 2026-12-23 | The current *Nanaimoteuthis* body: what its fossil jaws do and do not tell, the proportions taken from living finned octopuses with their ranges and sources, the scripted swims on the earlier and the present body, and the limits of the model |
| [BRACHIOSAURUS_ANATOMICAL_REFERENCE.md](reviews/BRACHIOSAURUS_ANATOMICAL_REFERENCE.md) | 2026-12-09 | Brachiosaurus fossil scale, skin evidence, standing loads and reference walk (physics r7), with the earlier stance and browsing trials |
| [DIBOTHROSUCHUS_ANATOMICAL_REFERENCE.md](reviews/DIBOTHROSUCHUS_ANATOMICAL_REFERENCE.md) | 2026-12-09 | Dibothrosuchus specimen measurements, reconstructed body carriage, matched renders, stand-to-walk replay and command-tracking trials |
| [TRICERATOPS_HORRIDUS_ANATOMICAL_REFERENCE.md](reviews/TRICERATOPS_HORRIDUS_ANATOMICAL_REFERENCE.md) | 2026-12-10 | Adult Triceratops specimen measurements, matched views, standing recovery and scripted walking and steering trials (physics r1, visual r1) |
| [COMPSOGNATHUS_ROBOT_DESIGN.md](reviews/COMPSOGNATHUS_ROBOT_DESIGN.md) | 2026-11-21 | Rev B mass budget, sensor layout, actuation, contact assumptions and standing tests |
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
  [The link check](../environments/shared/tests/test_documentation_links.py)
  resolves local inline links and Markdown fragments in the same documents
  as the landing check below. Links into the archive are checked at their
  destination. The scan leaves the dated records themselves untouched.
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

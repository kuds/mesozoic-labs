# Result Bundles

Mesozoic Labs training runs are produced in Google Colab, persisted to Google
Drive, and promoted into `results/` later. A result bundle preserves the
evidence needed to make that hand-off reproducible.

## Two validation levels

- **Drive validation** accepts partial and gate-failed curricula. These runs
  retain their configs, checkpoints, raw evaluation episodes, and provenance
  even though they may not be publishable.
- **Promotion validation** (`validate_result_bundle(..., require_publishable=True)`)
  requires at least one *certified deliverable*, each stage's resolved config
  and plant identity, both the selected and terminal checkpoints with their
  SB3 VecNormalize sidecars, a canonical `summary.json`, matching CSV metrics,
  and valid artifact hashes. Every row in `evaluation_selected.csv` and
  `evaluation_final.csv` must identify the task in `stage_config.json` by
  `task_sha256`, use the publication evaluation seed, and match the hashes of
  that panel's checkpoint and statistics. Both panels are checked even when
  the final pair won the handoff. Re-evaluate older panels that lack these
  digests before publication.

Publication is **per deliverable** (result schema v4, and v5 since decision
D-D33 added the `embodiment` field;
[BEHAVIOR_RECIPES_PLAN §4.3](BEHAVIOR_RECIPES_PLAN.md)). The model's stage
manifest flags which nodes are deliverables and which node each one
warm-starts from. A deliverable is *certified* when its own gate passed and
every `warm_start_from` ancestor is present — trained in the bundle, or
carried by an `ancestors/<stage_id>/` record of a node reused from another run
— with a passed gate. Absence never reads as a pass.

Every bundle save names a **target deliverable** (`save_result_bundle(...,
target_deliverable=...)`; the manifest's last deliverable by default, the
notebook's `BEHAVIOR` node in the chain loop). The bundle status is:

| status | meaning |
|---|---|
| `complete` | the target is present and certified **and** every deliverable present in the run is certified — the bundle is then immutable |
| `partial` | at least one deliverable is certified, but not the target or not every present one — a hold-only run targeting locomote, a run whose locomote stage failed above a hold it trained and certified |
| `failed` | no deliverable is certified — a failed root, a trunk whose gate failed below every leaf, or a trunked run whose only trained node (its target) failed |

`summary.json` is written whenever at least one deliverable is certified, so a
failed leaf still publishes the certified trunk trained in the same run (a
trunk reused from another run is recorded under `provenance.ancestors`, not
republished) and a locomote-only run writes a valid bundle. The **primary deliverable** — `provenance.selected_model_path`
/ `model_hash` and the headline `final_avg_reward` — is the target when it is
certified, else the deepest certified deliverable in manifest order; it is
always a certified deliverable, never a failed leaf.

`require_complete=True` (the notebook's verification step) demands
`bundle_status == "complete"`, audited as `canonical-valid`;
`require_publishable=True` (the audit, the bundle writer, the species
catalog, the notebook's gate-failure branch) also accepts a partial bundle
with its summary, audited as `canonical-partial`. A partial bundle must not be
presented as a complete result. Run `20260720_203454` is a concrete
failed-but-auditable example; its role in the Velociraptor diagnosis is
documented in the
[Stage-1 basin investigation](investigations/VELOCIRAPTOR_STAGE1_BASIN_INVESTIGATION.md).

A training configuration must declare `mesozoic.stage-manifest/v2`. Mark
each publishable stage with `deliverable = true` and specify the parent of
each dependent stage with `warm_start_from`. The result summary has a
separate schema. Readers accept summary schema 5 (decision D-D63).

## Canonical layout

Human-facing labels and the shared hold/recover replay layout are
specified in [Training artifact names and hold replays](TRAINING_ARTIFACT_PRESENTATION.md),
and [DRIVE_LAYOUT.md](DRIVE_LAYOUT.md) maps every file of a run with its
writer and its readers.

A node trained or judged in the run has its stage directory, and a node
reused from another run has an `ancestors/<stage_id>/` record. The bundle
writer refuses a bundle that records one node both ways
(`reporting/bundles.py`, `result_schema.py`). A Tyrannosaurus rex locomote run
that trained its hold:

```text
<run-id>/
├── README.md                    # links to the generated page and inventory
├── provenance.json
├── plant_identity.json
├── trunk_run.json               # the trunk the notebook session resolved (mesozoic.trunk-run/v1)
├── zero_action_baseline.json    # the zero-action preflight's copy of this model's statue baseline
├── training_summary.txt
├── publication/
│   ├── collected_results.csv
│   ├── summary.json             # written when at least one deliverable is certified
│   └── artifact_manifest.json   # complete, partial or failed, written last
├── reports/                     # generated views, outside the sealed bundle
│   ├── summary.md
│   ├── index.json
│   ├── 01_hold/                 # figures, replays and media_status.json
│   └── 03_locomote/
└── stages/
    ├── 01_hold/
    │   ├── config/              # stage_config.json, fingerprints and plant identity
    │   ├── training/            # progress.json, episode logs and diagnostics
    │   ├── checkpoints/         # policies, normalization files and handoff_choice.json
    │   └── evaluation/
    │       ├── gate_verdict.json
    │       ├── evaluation_final.csv
    │       ├── evaluation_selected.csv
    │       ├── hold_heading_report.json
    │       └── hold_heading_panel_selected.csv
    └── 03_locomote/             # 02 is recover, off this chain
```

New notebook runs record two independent fields in `provenance.json`.

- `"artifact_layout": "stages/v1"` places stages in `stages/` and the
  result CSV, canonical summary and manifest in `publication/`. All paths
  in the manifest remain relative to the run root. Without this marker,
  stages and publication files stay at the run root and policies stay in
  each stage's `models/` directory.
- `"report_layout": "run/v1"` lets you rebuild `reports/summary.md` and
  `reports/index.json` or [repair media](SB3_TRAINING.md#repair-media-and-publish-a-bundle)
  even after publication. The manifest still covers the root `README.md`
  and all training records. Without this marker, media stay in the stage
  directories and pages under `<model>/reports/<tree>/<run-id>/report.md`.

Keep the complete run directory together. Reopening an older run preserves
both layouts. See the [Drive layout](DRIVE_LAYOUT.md#the-run-level) for
the path mapping and [how to locate files in code](DRIVE_LAYOUT.md#the-placement-rule).

When the locomote run reuses its hold from the trunk run, an
`ancestors/hold/` record replaces the local hold stage and its media.

```text
<run-id>/
├── ...
├── ancestors/                   # nodes reused from another run — records, never checkpoints
│   └── hold/
│       ├── ancestor.json        # mesozoic.ancestor-record/v1
│       ├── gate_verdict.json    # verbatim copies of the ancestor stage's files
│       ├── stage_config.json
│       ├── task_fingerprint.json
│       └── plant_identity.json
└── stages/03_locomote/
```

A run written before decision D-D59 removed the hunt nodes may also hold a
`04_behavior/` stage directory, the hunt its chain ended at; no current stage
resolves to it. Like every run written before that decision, it is stranded:
its checkpoints load on no current plant, and its run report says so
([DRIVE_LAYOUT.md](DRIVE_LAYOUT.md#the-reports-tree)).

A run can also hold both for one node. When the run's own verdict of a node
below the target failed or no longer passes the reuse rule, the chain loop
reuses the trunk's certified node and records it beside the run's own stage
directory. The record then stands for the node: the bundle records the node
as reused, and the stage directory stays, hashed by the manifest but not
published (`tests/test_publish_cell.py`,
`test_an_ancestor_record_stands_for_the_node_beside_a_verdict_of_the_runs_own`).
The run's report shows the node as reused and names the stage directory as
not published ([DRIVE_LAYOUT.md](DRIVE_LAYOUT.md#the-reports-tree)).

In a new stage, `evaluation/gate_verdict.json` (`mesozoic.gate-verdict/v2`)
records the verdict, the paths of the handoff checkpoint and VecNormalize
sidecar relative to the stage, and both files' SHA-256 digests.
`config/stage_config.json` records the original training settings.
Older runs keep both records at the stage root. To recheck an unsealed
stage, run `python -m environments.shared.scripts.backfill_gate_verdict <stage_dir>`.
The command takes the model and stage from the training record. It requires
the recorded task and will never overwrite a complete bundle, even with
`--force`. Use `--gate current` to check the evidence against today's gate.

- Reward gates require the recorded evaluation seed, episode count and
  `evaluation_selected.csv` bound to the stage task and selected checkpoint pair.
  When present, `evaluation_final.csv` must match that task and the final pair.
  Backfill never supplies missing evaluation metrics from training history.
- Hold v2, six-heading and command-tracking reports must match the handoff
  pair, task and applicable measurement protocol. The judge reconstructs
  the verdict from the panel rows.
- Backfill skips Hold v1 and Recovery. Use the notebook to re-evaluate these
  stages. Older Hold v1 panels lack the termination flags and policy digests
  required for publication.

The optional per-episode event column is `task_success`. Runs using the former
`success` column or missing task, model or normalization hashes require their
original revision for analysis.

Both Allosaurus checkpoint panels record `course_eligible` at every start.
A moving reset command starts a course. A stop remains ineligible even if a
later command asks the animal to move. Without live commands, the course
exists only when the forward velocity reward weight is positive. Hold has
no eligible starts. An ineligible row has a blank `task_success` cell.
An eligible row records true only for a supported crossing with no later
fall. This event has no role in the Hold or command tracking verdict.
The audit and backfill check the recorded starts against the saved task
and seed. Re-evaluate Allosaurus panels without eligibility before publishing.

For the final checkpoint, `course_completions` divided by
`course_eligible_starts` gives `mean_success_rate`. The selected checkpoint
uses `selected_model_course_completions`, `selected_model_course_eligible_starts`
and `selected_model_success_rate`. Zero eligible starts means a null JSON
rate and a blank CSV rate. Other models omit the course counts.

`distance_traveled` in each episode row is the final XY path length in
metres, summed between control boundaries. The two panel means in JSON
are `mean_distance_traveled` and `selected_model_distance`. A path includes
backtracking and lateral movement.

The verdict also records the gate it
was judged under —
`gate` (kind, schema version and the thresholds the kind consumes) and
`gate_sha256`, its digest (decision D-A22) — which reuse rule 7 compares with
the reusing run's gate; a verdict written before D-A22 lacks both and is not
a trunk until re-backfilled with `--force` (`--gate current` after a threshold
edit, for a `reward_and_length/v1` directory) — never, in a run whose bundle
is `complete`, whose verdicts stay as published (decision D-B8 as amended
2026-11-24) — and a copied verdict whose
`gate_sha256` is not the digest of its `gate` block fails the audit.

`ancestors/<stage_id>/ancestor.json` records `{schema, stage_id, stage_key,
parent_run_id, source_run_dir, source_stage_dir, handoff {name, model_path,
model_sha256, normalization_path, normalization_sha256}, task_sha256,
judged_by, reused_at}`. The reader
(`result_bundle.load_ancestor_records`) fails closed on an undeclared stage
id, a missing file, a verdict whose hashes disagree with the record's, or a
task fingerprint that disagrees between `ancestor.json`, `gate_verdict.json`
and `stage_config.json`. A stage that warm-started from a reused ancestor
records `parent_run_id` in its `stage_config.json` run block, and the audit
binds that lineage to the record's checkpoint hash. A same-stage resume keeps
the load lineage its record holds (the edge keys of a node that entered from
its parent, or a root's first load) and adds `resume_load_path` /
`resume_checkpoint_sha256` (`config.RESUME_LINEAGE_KEYS`) for the periodic
checkpoint it continued from, so a resumed-then-judged node still chains by
digest; a root trained from scratch records its first resume's load under the
lineage keys. Every same-stage resume into a directory whose
`stage_config.json` is readable keeps the record's identity: the top-level
`git_commit` and `library_version` and the run block's `timesteps` and
`label` stay the first session's, and each resume session that reached
training (its model loaded) appends its commit, library version, timesteps,
continued-from checkpoint and UTC time to `run.resume_sessions`
(`config.RESUME_SESSIONS_KEY`). The trainer prepares this record with
`config.prepare_stage_config` and writes the checkpoint lineage and session
together after loading the model and normalization data. A failed load
leaves the prior config byte-identical. A resume whose
`hyperparameters_sha256`, or whose non-empty label, differs from the
record's is refused before anything is written
(`config.refuse_resume_recipe_change`), as are a checkpoint trained on
another task and a load that cannot continue the run (a SAC load, or a
curated PPO checkpoint) into a stage directory that already holds the
stage's training records. The run block also always records
`hyperparameters_sha256` and, when set, a `label`; `train_base.train` (the
CLI `train` subcommand and the notebook's `train_stage`) and the CLI
`curriculum` (each node it trains) add `duration_seconds` at the stage's final
save (decision D-A15): the training time of the sessions that reached a final
save in this stage directory. A same-stage resume into the same directory adds
its session; a session stopped before its final save records nothing, so an
interrupted-then-resumed notebook node reports the resumed session only, and a
CLI resume into a fresh directory records its own session. A curriculum node
never resumes, and a Ctrl-C saves it, so it records the one session that
trained it.

A stage directory written by `environments/shared/scripts/widen_checkpoint.py`
(BEHAVIOR_RECIPES_PLAN §4.6 "Widening instead of retraining"; decisions D-C8,
D-C9) is a ROOT that never trained: its run block carries the parent's `seed`
/ `n_envs` / `timesteps` (and `duration_seconds` when the parent stage
directory recorded one), `hyperparameters_sha256`, an optional `label`, and
the eight `config.WIDEN_LINEAGE_KEYS` —
`widened_from_path`, `widened_from_checkpoint_sha256`,
`widened_from_normalization_sha256`, `widened_from_task_sha256`,
`widened_from_policy_interface_sha256`,
`widened_from_policy_interface_revision`, `widened_from_run_id` (the parent
run's provenance `run_id`, else its directory name; in the explicit
`--model` / `--vecnorm` form the `--parent-run-id` given, else `null`) and
`widened_by` (tool version and commit) — and NONE of the
`LOAD_LINEAGE_KEYS`. The chain loop JUDGES such a root, so its stage result
carries the 30-episode final evaluation and the selected-checkpoint panel but
no `evaluations.npz` curve: `summary.json` records its `best_eval_reward` /
`best_eval_std` / `best_eval_step` as `null`, and the `provenance.deliverables`
record copies `widened_from_run_id` from the run block, which is the one case
`validate_result_summary` accepts a null canonical `best_eval_reward` for (the
curve is the parent run's; a root that trained here still needs its own).
The `LOAD_LINEAGE_KEYS` rule:
`ancestors._check_chain` refuses a root that entered under
`initialize_next_stage`, and the audit binds `parent_run_id` to an
`ancestors/` record, so the widen keys are provenance the audit ignores and
no reader consumes. The same parent digests sit in the archive's
`mesozoic_widen_lineage` attribute; both artifacts are re-stamped with the
current plant identity and the stage's current task fingerprint (the
parent's `mesozoic_task_lineage`, when present, is kept). The report in
`evaluation/widen_report.json` (`mesozoic.widen-report/v2`; since 2026-09-19 also
`schedule_members_restated`, a member-name to `repr` map of the parent's
cloudpickled schedule members the tool re-stated so the widened archive
carries no interpreter-specific bytecode, and `schedule_members_source`,
which names where the values came from: the parent's recorded
`hyperparameters` block, else the current stage config's algorithm block;
the map is empty when the parent stored them by reference) records the parent
paths and digests, the from/to observation widths, the padded tensors and
their columns, the inserted-at map (SAC critics), the optimizer members
padded, the max |padded column| (0.0), the max action delta on zero and on
probe commands over the seeded 200-step rollout, the inherited
`num_timesteps`, the commit and the library versions. It also records
`revision_gap`, the current interface revision minus the parent revision,
and `max_revision_gap` (the `--max-revision-gap` bound it was admitted
under, default 1; decision D-C17 — a gap above 1 is only reachable across
fingerprint-only bumps, since every width and physics field is still
gated). The tool writes the parent's own handoff name plus byte-identical
`<stage_label>_final.*` copies
(so the notebook JUDGE branch fires) and never writes `gate_verdict.json`,
`provenance.json`, `gate_resolution.json`, `evaluations.npz`, `metrics.json`
or periodic checkpoints — the widened node is re-paneled before it certifies.

The training records in a completed bundle are immutable. Start a new run ID
to change a checkpoint, stage result, seed role or other captured experiment
setting. The
SB3 notebook enforces this before training: a session whose `run_id` names a
run with a `complete` bundle and which would judge or train a node there is
refused at the end of the chain resolver, before anything is written, with the
remedy (a fresh `run_id` whose `trunk_from` names that run); the chain loop
refuses, before the write, what the chain resolver cannot predict without the
reuse rule (a node held only as an `ancestors/` record that the trunk no
longer certifies, or a trunk's copy recorded into a run that lacks the
record), and manual training and resume refuse the same write
(`environments.shared.result_bundle.reentry`);
the zero-action preflight leaves such a run's `zero_action_baseline.json` as sealed.
The chain resolver also records the trunk run the session resolved in the run's
`trunk_run.json` (`mesozoic.trunk-run/v1`: `{"schema", "trunk_from"}`, the
`trunk_from` value that reproduces it: `""`, a run id or an absolute run
directory; no timestamp, so a session on the same trunk writes nothing;
`environments.shared.result_bundle.trunk_record`). It never writes it into a
`complete` run, and never over the trunk the run's `ancestors/` records came
through. Once the run holds an ancestor record the file is fixed, a session
under another trunk is warned, and the resume step refuses to resume under it
(cleanup ROW-4/6, decision 4 (a)). For a legacy record with an inconsistent
trunk see [KNOWN_ISSUES.md](KNOWN_ISSUES.md).
It is a plain run file, declared and hashed by the next bundle write like any
other.
Repeating an identical export is a write-free no-op, so a transient Drive
failure cannot remove the completion marker from an already valid bundle. A
partial marker — a chain whose target has not certified yet — is rebuilt
over by the next node's save, which is how the notebook's per-node saves grow
one bundle.

A completion marker that no longer verifies is not the end of the run when
only the artifacts the export itself regenerates (`summary.json`,
`collected_results.csv`, `provenance.json`, `plant_identity.json`) disagree
with it — an export interrupted mid-rewrite, say: the next export rebuilds
them in place, and only after the rebuilt bundle has passed every check does
it replace the marker. If a certified artifact — a checkpoint or its
VecNormalize sidecar, evaluation evidence, a stage config, a gate verdict, an
ancestor record, `trunk_run.json` (a fact about the run, which the export
does not regenerate) — changed after publication, the export refuses and
names the file; that bundle needs a new run ID.

## Source of truth

`publication/summary.json` is the canonical result for a new run.
`publication/collected_results.csv` uses the same normalized stage values
and adds the resolved hyperparameters for analysis. A promoted summary
feeds the README and website tables.

The metric definitions in `environments/shared/result_metrics.py` keep
the in-training peak, final policy and selected handoff separate. Gate
checks use the unrounded episode statistics. For display and export,
rewards use two decimal places, speeds and distances use three, and
success fractions use four. An unmeasured success rate stays empty.
The Drive table reads the published values without rounding again.

Do not manually copy metrics among JSON, CSV, and documentation. The bundle
validator treats disagreements as conflicts.

### Which checkpoint does a number describe?

| Evidence | Summary and table fields | What the number describes |
| --- | --- | --- |
| `evaluations.npz` | `best_eval_reward` in JSON, `best_mean_reward` in CSV | Highest mean return across in-training evaluation steps |
| `evaluation_final.csv` | `final_eval_reward` in JSON, `last_mean_reward` in CSV | Final checkpoint evaluated with its own normalization statistics |
| `evaluation_selected.csv` | `selected_model_reward` in JSON, `selected_model_mean_reward` in CSV | Handoff checkpoint evaluated with the statistics selected alongside it |
| Gate panel | Gate-specific counts, bounds and recorded verdict | Whether the evaluated policy met this stage's criteria |

The CLI, notebook and evidence reader use `result_metrics.evaluation_panel`
for episode statistics. Each episode gets equal weight. The spread is the
population standard deviation over episodes. Forward velocity is in m/s,
projected onto the active command heading or the spawn heading for a task
without commands. The episode mean uses every control step. Distance is
the terminal cumulative XY path in metres.

The last screen can precede an optimizer update at the very same step as
the final model. A report rebuilt from training history keeps that screen
and the separate diagnostics in `metrics.json` labelled by source. Missing
publication panels stay unavailable. An episode with incomplete velocity
samples or a missing terminal path cannot supply a finite publication row.

The standalone training CLI also writes screen diagnostics to `metrics.json`
and `curriculum_results.csv`. Its `last_screen_mean_reward` and
`last_screen_mean_episode_length` describe the last scheduled training
evaluation. Older standalone files used `last_mean_*` for these fields.
In a published results CSV, `last_mean_*` always describes the final
checkpoint. Do not merge an old standalone column into that series.

The training CLI, notebook, comparison command and training curves all use
`evaluation_history.recorded_training_screens`. The first complete reward
panel attaining the maximum supplies the peak and its step. Missing returns
leave a gap, and an incomplete last panel cannot be replaced with an earlier
one. A missing or impossible length leaves the reward measurable.

### Checking measurement consistency

Run the same deterministic cases as the shared Python CI suite from the
repository root with the test dependencies installed.

```sh
python -m pytest -v environments/shared/tests/test_measurement_matrix.py \
  environments/shared/tests/test_measurement_edges.py \
  environments/shared/tests/test_evaluation_panel_views.py
```

The [matrix](../environments/shared/tests/test_measurement_matrix.py) reads
the stage manifests and the swimmer task list. Each of the 38 cases names its
model, embodiment and task. The inventory check flags missing or repeated
cases. Add a raw observation with a known answer when adding a task, then
check the actual decision and the values a reader sees.

| Cases | Evidence and comparison |
| --- | --- |
| 9 land Hold | Scripted floor forces, model clocks and a final-step fall. The six headings pass separately but the same 40 seeds yield only 36 clean at every heading. Compare the grouped bound with the panel CSV, JSON and both text renderers. |
| 9 Locomote and 9 Follow Direction | Integrated MuJoCo poses and scripted world velocities. Check yaw, tracking windows, a new command after a stop, gate thresholds and the lines drawn from the CSV trace. One passing episode is insufficient for a panel. |
| 3 land Recover | Seeded shove schedules and scripted responses. Replay the safety mask, count recoveries, compare both paired controls and check the selection decision against the reported bounds. The Tyrannosaurus rex fixture uses provisional limits and cannot establish calibration. |
| 8 swimmer screens | Scripted poses and loads at 4 ms and 1 ms. Check paired outcomes, time windows, counts per decision and per physics step, export rows and plotted data. The fixture replaces the fluid solver. |

These cases exercise the reporting pipeline with controlled answers.
They do not validate a policy, a hardware design or the fidelity of the
physics. To revisit an old result, render to a separate output directory
from retained episode records. Leave unsupported fields unavailable and
keep the original report and verdict intact. A new certification requires
the appropriate checkpoint pair and a complete panel under its stated
protocol.

### How many Hold trials were measured?

For the floor-contact Hold gates, the summary and both results CSVs separate
the required minimum from the measured panel.

| Field | Meaning |
| --- | --- |
| `stance_required_seeds` | Minimum reset seeds under the judged gate (`min_eval_episodes`) |
| `stance_observed_seeds` | Distinct reset seeds in the scored policy panel |
| `stance_heading_count` | Number of headings measured for each seed |
| `stance_policy_episodes` | Policy episodes across all headings, excluding the zero-action reference |

For the six-heading gate, a seed counts as clean only if the policy held
at every heading. The denominator for `stance_heading_clean_seed_fraction`
and its one-sided 95% lower bound `stance_heading_clean_seed_lcb` is the
number of observed seeds. One clean seed tested at six headings gives six
policy episodes and a lower bound of 0.05. A gate requiring 40 seeds fails
that panel. A skipped or rejected report leaves the observations empty.
The single-heading gate uses `stance_clean_fraction` and `stance_clean_lcb`.

Earlier CSVs used `stance_eval_episodes` for the configured minimum. Keep
that column separate from measured counts in any historical comparison.

### Which gate judged the checkpoint?

A later judgement may apply a different gate or stricter thresholds than
training used. The exporter and evidence audit both use
`result_bundle.judgement.resolve_judgement`. For a publishable `stages/v1`
run, each local stage needs the complete `gate` snapshot and its matching
`gate_sha256` in the verdict. The resolver checks the model, stage, task
fingerprint, pass decision and selected checkpoint pair against the
recorded judgement. The audit uses the judged thresholds to reproduce a
pass from the corresponding evidence. For example, a hold judged at six
headings needs the six-heading panel even if it trained under a single-heading gate.

The summary stage and CSV row identify the judged gate with `gate_kind`,
`gate_schema_version` and `gate_sha256`. Compare `training_gate_kind` and
`training_gate_sha256` to see whether the training gate differed. The CSV's
threshold columns describe the judgement. Its `curriculum_*` columns
preserve the training settings. Older stages that predate gate snapshots
use the recorded training settings. An incomplete or contradictory snapshot
fails validation.

### How to interpret evaluation evidence

The audit returns `evaluation_evidence` separately from the bundle status.
A value of `consistent` means the published evaluation rows passed the
evidence checks. The bundle must also pass the remaining audit checks.
A value of `insufficient_evidence` means a canonical summary claims a
result the audit could not substantiate. Read `errors` for the missing
or contradictory records. A value of `not_assessed` means no such claim
was checked, for example after a failed training run.

Training history keeps the last training screen separate from the final
policy. A callback can screen a policy on the very step when PPO performs
its last update. Use `evaluation_final.csv` for the resulting checkpoint.
The independent judge table describes only the panels named there.

### Paired binary outcomes

Recovery and optional Follow reference comparisons use
`paired-binary/clopper-pearson-bonferroni/v1`. Each independent seed
contributes one policy win, tie or loss. The gain in success probability
equals the chance of a win minus the chance of a loss. Both counts use
all paired seeds, including ties. The reported one-sided 95% lower bound
subtracts the exact 97.5% upper bound for losses from the exact 97.5%
lower bound for wins. By the union bound, the two limits jointly cover
with probability at least 95% under independent, identically distributed
seed draws. Dependence between controllers within a seed is allowed.

Forty wins in forty pairs give a gain of 1.0 with a lower bound of
0.8238. Twenty ties in twenty pairs give a gain of 0.0 with a lower
bound of −0.1684. A short all-tie panel can therefore be inconclusive.
The recovery judge checks every required baseline and reports the
weakest paired lower bound. Re-freeze older recovery panels before
using the new procedure. Historical results retain their original method.

## Provenance captured at run time

`provenance.json` is initialized before training and records:

- run ID, species and embodiment (two fields; provenance schema 2), algorithm,
  and backend;
- `artifact_layout` and `report_layout` by default on a fresh run.
  Initializing provenance in an existing stage tree keeps the original
  layout and manifest coverage.
- repository URL, exact commit, dirty state, and patch hash when dirty;
- training and evaluation seed roles, and the `certification_panel` role
  (decision D-B17): the start seed of the registered 40-seed panel block
  (`constants.PUBLICATION_SEED_START`, 3042) that `hold_panel_selected.csv`
  rows and a recover stage's frozen `gate_resolution.json` are bound to at
  publication — row `i` must carry `panel_seed == role + i`, and the
  resolution's `decision_procedure.panel_seed_start` must equal the role.
  Publication rejects a recorded `hold_quality/v1` or `hold_quality/v2`
  PASS if that role is missing or refers to a different block. Both gates
  require each row to identify the selected checkpoint, normalization
  statistics when used, and the task fingerprint in `stage_config.json`.
  A row survives only if its length equals the stage horizon and
  `terminated` is false. Even a fall on the last step fails this check.
  The v2 panel must also identify this checkout's measurement version and
  definition and carry every metric its gate uses. Re-run panels that
  predate a required metric. A stage that records a
  gate kind decision D-D82 renamed (`stance_quality/v1`, `stance_quality/v2`,
  `stance_quality_heading/v1`, `recovery_quality/v1`) is refused naming the new
  kind, not re-derived.  A recorded
  `hold_quality_heading/v1` PASS (decision D-D32) is re-derived from
  `hold_heading_panel_selected.csv` alone under the same bindings plus the
  gate digest of the block the stage records: its seed block must start at
  the role, and its policy rows (and, where a statue-relative criterion is
  declared, its statue rows) must be the complete, unique grid of those seeds
  at the six headings, each heading's stamped statue reference what its
  statue rows reduce to.  A recorded `command_tracking/v1` PASS (decision
  D-D61) is re-derived from `command_tracking_panel_selected.csv` alone (one
  row per episode record, every row stamped with the profile, the
  measurement, the scored pair's digests, the task and gate digests, the
  panel's first seed, horizon and control step): the rows must record the
  certified pair, the task and gate digest of the block the stage records,
  the stage's horizon and control step, and be exactly the panel the stage's
  thresholds and command plan from the role, in order; a follow profile's
  reference rows must be the parent checkpoint the stage entered on, on the
  same seeds.  The stage directory also holds `command_tracking_report.json`
  and its text form, which the post-stage judge admits, and
  `checkpoints/handoff_choice.json`, the handoff chosen by the gated statistic on
  a selection panel from seed 2042 that shares no seed with the
  certification panel (the judge refuses a choice whose recorded selection
  plan does), which `select_handoff_checkpoint` honors.
  The stage retains `command_tracking_trace.csv`, the step rows of the chart
  episodes rolled again after the verdict and stamped with the checkpoint
  digest. The manifest hashes this trace when present. Both the notebook
  and CLI draw `command_tracking.png` and `command_gate_progress.png` in a
  local staging directory and use `atomic_copy` to publish finished files to
  the stage's media folder under `figures/`. A failed or interrupted draw
  leaves no partial PNG there. The gate decision uses neither the trace nor
  the figures.
  The role is bound per evidence file, not through
  `evaluation_protocols` (its name deliberately lacks "evaluation"), and it
  may equal the publication seed;
- deterministic evaluation protocols and episode counts;
- Python, platform, and dependency versions;
- hardware and parallel environment count;
- plant identity;
- a `sessions` record — one entry per process that touched the run: the
  creating session's `started_at`, then a `resumed_at` entry for every later
  session, carrying an `environment_drift` map when that session's
  environment differed from the original capture.

The bundle writer adds the **finalization** fields (result schema v4 onward):

- every stage's selected checkpoint hash, matching SB3 VecNormalize path/hash,
  and resolved-config hashes (`selected_checkpoints`, `config_hash`);
- `deliverables` — `{stage_key: {model_path, model_hash, normalization_hash,
  gate_kind, certified, replication: {count, runs: [{run_id, training_seed}]},
  certification_seeds, provisional}}` for every deliverable present in the
  run, plus the optional `hyperparameters_sha256` and `label` copied from
  the stage's `stage_config.json` run block (decision D-A21).
  `replication.runs` has exactly `count` entries with distinct run ids and
  distinct training seeds, THIS run first, then its replicates — the sibling
  runs under the same `LOG_BASE/<species>/<embodiment>/<algo>/` directory that certified
  the SAME recipe on another seed (decision D-B16; plan §4.5; a screen the SB3
  notebook trains with `"run_kind": "screen"` sits in `<algo>_screen/` and a
  quick test in `<algo>_quick_test/`, so neither is a sibling of a certification
  run, though the runs of one of those trees may count one another): a sibling
  counts when its stage directory for the node holds a passed, reusable
  `gate_verdict.json` with equal `task_sha256` and equal `gate_sha256`, its
  `stage_config.json` records the same plant identity and the same
  `hyperparameters_sha256` (recorded in its run block, else derived from its
  recorded algorithm, hyperparameters block and shaping keys — exactly what
  `hyperparameters_sha256` hashes — so a pre-D-A21 sibling is never skipped
  for the missing field alone), and its run block's `seed` differs.  A sibling whose
  verdict records no `gate_sha256` (judged before decision D-A22) is skipped
  until re-judged with `backfill_gate_verdict.py --force` (never, for a
  sibling whose bundle is `complete`), consistent with reuse rule 7.  A run
  that never counts (the maintainer's stance-landing
  decision of 2026-11-06: the nine r10 T. rex hold screen runs, which trained
  the landed hold recipe on branch commits, listed in
  `environments/shared/run_exclusions.py` by those commits, their run ids and
  their checkpoints, read from `provenance.json`, the stage directory's
  `stage_config.json` and its `gate_verdict.json`; a run whose stage loaded,
  resumed or widened one of their checkpoints is one too) is never counted as a
  replicate and counts no replicate of its own; it is never a reusable ancestor
  (reuse rule 9 in `environments/shared/ancestors.py`), a widening parent or a
  promotable result (the audit and the species catalog refuse its provenance,
  and a result whose provenance records one of them as an ancestor).
  `environments.shared.replication.discover_replicates_for_run`
  finds them and the SB3 notebook passes them as `save_result_bundle(replicates=...)`.
  The count is recorded at publication (decision D-B10): a replicate that finishes
  later is counted when the run's bundle is written again with the
  sibling present, which rebuilds a `partial` bundle and regenerates a
  `complete` bundle's derived artifacts (`provenance.json`, `summary.json`,
  the CSV, the manifest) when the replication record is the ONLY thing that
  changed — every certified artifact and every other result of a complete
  bundle stays immutable, and a re-run that would change anything else is
  still refused.  In the SB3 notebook a session that reuses every node
  writes no bundle. Rebuild a `partial` run with `MODE = "publish"` in
  section 2 ([Colab workflow](#colab-workflow)). This also works for a chain
  stopped at a failed node. For a `complete` bundle, `save_result_bundle`
  can refresh just the replication record as described above. The notebook's
  publish option refuses completed bundles. A key naming
  a deliverable the run holds outside the
  published chain is dropped (its node has no record in this bundle); a
  key naming no deliverable of the model is refused.
  `certification_seeds` is the stage's declared `[curriculum]` value
  (default 1; the T-Rex hold 2) and `provisional` is
  `count < certification_seeds` (decision D-B11) — the audit refuses a
  record whose first run is not this run, whose `certification_seeds` is
  not the stage config's, or whose label disagrees with its count, and the
  catalog re-derives `provisional` from the CURRENT config so a raised bar
  relabels a committed bundle without republishing it;
- `ancestors` — `{stage_key: {run_id, model_hash, normalization_hash,
  gate_kind, passed, task_sha256}}`, the projection of the on-disk
  `ancestors/` records;
- `target_deliverable` and `primary_deliverable` (stage keys, the primary
  `null` when nothing is certified), with `selected_model_path` /
  `model_hash` pointing at the primary.

The exporter sets these fields at finalization. A change in `BEHAVIOR` alone
does not prevent opening a run again under the same ID.

Dirty source trees remain auditable as partial or failed runs, but cannot be
promoted. Commit the intended source state and start a new run ID.

Missing historical values are never guessed. Legacy Drive directories remain
readable but are labelled `legacy-unverified` or `legacy-conflict`.

## Colab workflow

The SB3 notebook calls the shared bundle functions. A new run ID starts an
independent experiment. SB3's chain runs in one ordered notebook session
because its stage objects are kept in memory; the bundle is saved after every
node the chain loop trains or judges, growing from `partial` to `complete`
when the target certifies.

A node the chain loop reuses from the run's own records writes nothing, so a
session that reuses every node writes no bundle. The [SB3 training guide](SB3_TRAINING.md)
covers publishing from the run's own records. The publisher uses the chain loop's
summary and bundle writers, validates the bundle and prints its status
and what it certified. It is for a run cut off after
its last verdict but before its bundle (a hold node's probes run last and
are report only, so a runtime lost during them leaves the verdict, the stage
summary, figures and replays, and no `summary.json`, `collected_results.csv`
or `artifact_manifest.json`), and for a `partial` run re-entered to count a
replicate that certified later. In section 2, select the original
`BEHAVIOR`, model, algorithm and seed. Set `RUN_ID` to the
existing run, restore its options and choose `MODE = "publish"`. Select
**Run all** to publish without starting the training loop. The publication
step leaves Colab connected. Flush any pending Drive writes before manually
disconnecting the runtime.

The publisher preserves stage files and skips training, judging and probes. It walks the
chain as the chain loop does: root first, an ancestor's `ancestors/<id>/`
record standing for it (the target never, D-A18), and stopping after the
first failed verdict, where the chain loop halted after its write. Every
other node it meets on the chain must hold a `gate_verdict.json` in its stage
directory (found as the reuse rule finds one, `stage_dir_candidates`), whose
`stage_result` re-enters the bundle, as the chain loop's reuse of a node of
this run does. Before it writes anything it refuses a `complete` run (it is
published and immutable; the refusal message says how a late replicate is
counted into one), a `BEHAVIOR` whose target differs from the
`target_deliverable` the run's `provenance.json` records (it would retarget
the run, and a shallower target seals it `complete` without the nodes below),
a run without a stage directory or an `ancestors/` record for the model,
a node on the chain that is neither judged nor recorded (the chain loop judges
or trains it first), a node judged in the run that the bundle would leave
out (off the chain, or below the failed node), and a node whose verdict
passed but whose stage directory no longer hands on the pair the verdict
hashes (`select_handoff_checkpoint`, as the chain loop's reuse checks it; on
the command-driven locomote stage, the six-heading hold and the recover stage the pair
its handoff choice, `checkpoints/handoff_choice.json`, names, decisions D-D61 and
D-D80). The locomote node
re-enters from its `command_tracking/v1` verdict, and the writer re-derives
its pass from `command_tracking_panel_selected.csv`. A run that never wrote a
bundle records no target, so for it the publisher trusts `BEHAVIOR`. A missing
report-only file, such as a probe the cut-off skipped, does not block it. A
stage result recorded under another root (a run copied off Drive) is found
again from its verdict's stage-directory-relative, hash-bound pair, and each
node's control step, which a verdict does not record, comes from a bare env of
its task, so the summary's sim time is right for the Compsognathus pair (0.02
s). A bundle write the writer refuses puts the summary back. In a new
runtime the trainer appends its session to a `partial` run's
`provenance.json`, which verification then refuses
([KNOWN_ISSUES.md](KNOWN_ISSUES.md)); the publisher rebuilds the bundle
over it.

`publication_gate_passed` records the decision under the
[judged gate](#which-gate-judged-the-checkpoint). A recorded pass must
be reproducible from the evidence; a recorded failure is bound to its
evidence but is not re-judged, and can never be certified. Training-time
`required_consecutive` settings describe chronological evaluation batches and
are not inferred from episodes in the publication evaluation.

Reusing a run in a fresh Colab session revalidates the run's identity:
species, embodiment, algorithm, backend, seed roles, evaluation protocols and seeds,
episode and parallel-environment counts, plant identity, and the run ID must
match the captured provenance exactly, and the initializer refuses a mismatch
instead of combining stages from different experiments. Environment fields —
Python, platform, and dependency versions, the Git commit/dirty state and
patch hash, and hardware — may drift between sessions: the resume is accepted,
the top-level provenance keeps the values the first session captured, and the
drift is recorded (with a logged warning) on that session's entry in the
per-session `sessions` record. For faithful reproduction, still prefer
checking out the captured `repository_commit` and reinstalling that revision
before continuing.

The Google Drive summary notebook calls `notebook_support.drive_summary.scan_logs`.
The scanner reads verified `canonical-valid` and `canonical-partial` summaries.
It lists unverified historical folders in the audit and excludes them from
training rows, exports and charts. Text logs, loose CSVs and training arrays
cannot establish a training result.
New notebook runs capture `run_kind` in the hashed provenance. The Drive
reader quarantines copies whose recorded model, algorithm or kind conflicts
with the folder. A screen or quick test cannot become a certification run
by being moved. To validate a historical run without a recorded kind for
promotion, use its original certification tree.

The optional strict promotion cell checks placement and requires a complete
bundle. The catalog can display certified deliverables from a partial run.
For a direct integrity check, the default remains complete. Pass
`require_publishable=True` to accept certified subsets. If both flags are
explicitly true, the stricter completion check wins.

```python
from environments.shared.result_bundle import validate_result_bundle

validate_result_bundle(RUN_DIR, require_complete=True)       # the target and every present deliverable certified
validate_result_bundle(RUN_DIR, require_publishable=True)    # at least one certified deliverable, summarised
```

The audit statuses are `canonical-valid` (summary + complete manifest),
`canonical-partial` (summary + partial manifest), `partial` / `failed` (no
summary), and `canonical-conflict` (any error — including a summary whose
`bundle_status` disagrees with the manifest, or a summary under a failed
manifest).

The manifest hashes the run's files at export. Its location must match
`artifact_layout`. A manifest at the other location, even a second copy,
is a conflict. Promotion rejects undeclared artifacts. For `run/v1` only,
the writer and verifier skip the run's
top-level `reports/` directory. The manifest must cover `provenance.json`
and cannot declare a generated report, even through a symbolic link. A
`reports/` directory nested inside a stage or added to an unmarked run
remains subject to the usual checks.

The SB3 notebook flushes Google Drive before an automatic
runtime disconnect, and in Colab without Drive (`USE_GOOGLE_DRIVE = False`,
whose runs live only on the VM's disk) it never disconnects automatically
(`notebook_runtime.disconnect_runtime`). The session remembers whether any
run used the VM's disk, even after Drive is enabled again. Standalone report tools refuse an output directory
inside a run (`result_bundle.refuse_output_inside_run`:
`stance_gate_report.py --out-dir`, `episode_trace_report.py --out-dir`,
`warm_start_noise_scan.py --out-dir`,
`harnesses/recovery_offdist_panel.py --out`). `widen_checkpoint.py` refuses a
target in a run whose bundle is `complete`, and
`harnesses/freeze_recovery_gate.py` refuses such a run and a stage directory
that holds `gate_verdict.json`, `--replace` or not.

## The cross-run table and offline judgements

Each run's records stay in its own folder. The Google Drive summary notebook
reads every model's runs into one table, one row per stage of each training
run (`source` `training`, with the stage's gate verdict in `stage_passed`).
Section 9 saves the table as `logs/runs_summary.csv` and each model's rows
as `logs/<species>/<embodiment>/runs_summary.csv`. It reads only the model
directories the species manifest lists and skips archived sweeps
([DRIVE_LAYOUT.md](DRIVE_LAYOUT.md#generations)).

Before saving, it adds the rows of the repository's offline-judgement ledger,
`results/offline_judgements.csv`, as `source` `offline`: gate certificates and
pilot judgements of a checkpoint made outside training, by someone who cannot
write to the run's Drive folder, and recorded by pull request instead
([results/README.md](../results/README.md#offline-judgements-offline_judgementscsv)
documents its columns). The ledger is read from the notebook's own checkout
(on Colab, `REPO_REF`, `main` by default), so a row added on `main` appears
the next time the notebook runs on Colab. A row records a judgement only: it
certifies no run and promotes nothing.

`environments.shared.result_scope.certification_fields` distinguishes a
`panel_passed` result from the bundle's `recorded_certified` flag. Only an
eligible training deliverable with a passing panel and a published certification
counts as `certified`. A screen, quick test, excluded run or non-advancing pilot
never counts. `provisional` means that a certified deliverable falls short of
`certification_seeds`. `replicated` requires at least two distinct training seeds
and meeting that requirement. Drive and the run index show the requirement at
publication. The catalog uses the current requirement. Reset seeds and multiple
judgements of one checkpoint do not add training replicates.

The notebook calls `environments.shared.reporting.runs_summary`.
`load_offline_judgements` validates the ledger. `merge_runs_summary` appends
its rows with `run_path` as `run_dir`. Offline PASS and FAIL set `panel_passed`
true and false respectively. Other outcomes leave it empty. All offline rows
leave `stage_passed` and `run_kind` empty. `write_runs_summary` writes the union
of every row's columns, leaving missing cells empty. The identity and outcome
columns come first, then the ledger's own
when the file holds an offline row, then every other column sorted, then the
metric columns of `collected_results.csv`. Each file is written to a
temporary file beside it and moved over it with `os.replace`, as
`progress.json` is, so a runtime reclaimed mid-write leaves the previous
table, never half of one. Each time the table has rows, the notebook rewrites
the combined file and the files of the models in the table whole, and keeps no
dated copies; a model with offline rows but no folder on Drive gets its
`logs/<species>/<embodiment>/` folder, to hold its `runs_summary.csv`. It
writes no table when the logs directory does not exist (Drive not mounted; it
never creates that directory) or when the table has no rows, and then leaves
any earlier table as it was; a model no longer in the table also keeps its
earlier file. Without the ledger file it saves the table with no offline rows.
Whenever the logs directory exists, rows or none, the same cell also rebuilds
the run pages, file inventories and model indexes.

The table is a view, rebuilt from the run folders and the ledger each time
the notebook saves it, and nothing reads it back. It is not a promotion record:
a run is promoted only through its bundle, as above. Each model's
`reports/INDEX.md` links to the page for each run in either
[report layout](DRIVE_LAYOUT.md#the-reports-tree). The same rows are in
`reports/index.json` at the model level.

## Public result paths

New results require Stable-Baselines3 PPO or SAC. Use `save_result_bundle`
to write a validated publication and `build_result_summary` to inspect a
summary in memory from finalized provenance. The catalog can still read
historical JAX/MJX results at their original paths.

```text
results/<species>/<embodiment>/ppo/summary.json       # SB3 PPO
results/<species>/<embodiment>/sac/summary.json       # SB3 SAC
results/<species>/<embodiment>/jax_ppo/summary.json   # JAX/MJX PPO, recorded before D-D17
```

The validator still files a `jax-mjx` summary under `jax_<algorithm>/`, so a
JAX run recorded before D-D17 retired that backend (cleanup PR-B) is never
mislabeled as a different reinforcement-learning algorithm; nothing writes one
now, and `results/` holds only Stable-Baselines3 results (none at present:
decision D-D59 deleted the four historical summaries with the hunt nodes their
last stage trained; `results/README.md` names the last commit that holds them). The paths are
unchanged by schema v4; the summary carries the deliverables map. Decision
D-D33 added the `<embodiment>` level and made `species` and `embodiment` two
required fields of every summary (result schema 5; the CSV gains an
`embodiment` column). The readers accept schema 5 alone. A summary of
schema 3 or 4 names a species ID that no longer exists and is refused.
Schema 2, the integer-stage form of the four summaries committed until
D-D59 (`git show 6c9982d81c8a:results/<path>`), is refused too since
decision D-D63, by a message that names that commit as the tree that
still reads them (version 0.4.0.dev2). It names the commit, not the
version: a later tree that still declares 0.4.0.dev2 came after D-D59
removed the stage 3 they record, and refuses them. `results/` holds no
summary at present, and no writer has emitted schema 2 since schema 3
replaced it.

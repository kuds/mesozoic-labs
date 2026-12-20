# Drive layout

The tree the notebooks write on Google Drive, and what writes and reads each
part of it. This is a living reference (the maintainer's decision of
2026-11-26): change it in the same pull request as a writer or a reader.
[RESULT_BUNDLES.md](RESULT_BUNDLES.md) specifies what a bundle must hold and
how it is validated; this page says where things are.

`LOG_BASE` is the root. The [SB3 training workflow](SB3_TRAINING.md) sets it to
`/content/drive/MyDrive/mesozoic-labs/logs` when it runs in Colab with
`USE_GOOGLE_DRIVE = True`, and to the checkout's `logs/` otherwise: on
Colab with `USE_GOOGLE_DRIVE = False` that is the VM's own disk, which Colab
deletes with the runtime. The Drive summary notebook
(`notebooks/google_drive_summary.ipynb`) reads the same folder as
`LOGS_DIR`. "Read by people" below means that no code reads the file back.

```text
<LOG_BASE>/
├── runs_summary.csv                    registered models, from the Drive summary notebook
├── marine/<species>/<behavior>/<stamp>/  experimental swimmer runs
├── <species>/<embodiment>/             one directory per model of configs/species_manifest.toml
│   ├── runs_summary.csv                this model's rows
│   ├── zero_action_baselines/          <stamp>.json per model scored, <stamp>.txt tables
│   ├── reports/                        model index and older runs' reports
│   ├── <algo>/<run_id>/                the certification tree (RUN_KIND = "certify")
│   │   ├── stages/                     records and checkpoints for each trained stage
│   │   ├── publication/                result CSV, summary when certified, manifest
│   │   └── reports/                    run page, file index and stage media
│   ├── <algo>_screen/<run_id>/         screens, pilots, experiments (RUN_KIND = "screen")
│   └── <algo>_quick_test/<run_id>/     pipeline checks (RUN_KIND = "quick_test")
└── <old id>/                           everything written before decision D-D33: not read
```

`<algo>` is the lowercase `ALGORITHM`, `ppo` or `sac`
(`environments/shared/run_tree.py`, `run_tree_name`).

## Marine runs

The [two swimmers](../examples/shared/SWIMMING.md) use the same `USE_GOOGLE_DRIVE`
setting and log root as registered models. Each run writes a fresh directory under
`marine/<species>/<behavior>/`. Completed runs include evaluation traces,
`reports/summary.md` and charts. Training also saves a checkpoint. To reopen a report,
set `MODE = "view"`, paste the absolute path of the timestamped run directory into
`REPORT_DIR` and select **Run all**.

The rest of this page covers registered models. Choose run settings in section 2
of the SB3 notebook. The [training guide](SB3_TRAINING.md#advanced-settings)
also shows the lowercase keys for `ADVANCED` overrides.

## The model level

| Item | Writer | Readers |
|---|---|---|
| `<LOG_BASE>/runs_summary.csv` | The Drive summary notebook, section 9 (`reporting.runs_summary.write_runs_summary`), replaced whole each time the table has rows | Read by people; nothing reads it back |
| `<species>/<embodiment>/runs_summary.csv` | The same cell, one file per model in the table (a model with offline rows but no folder gets its folder) | Read by people |
| `zero_action_baselines/<stamp>.json` | The SB3 notebook's zero-action preflight (`environments/shared/scripts/zero_action_baseline.py`, `preflight`): one record per model scored (the selected model), written only when the baseline changed apart from its time; `<stamp>` is `YYYYmmdd_HHMMSS` | The same preflight, which compares the newest record before it writes; people. Training reads the run's copy (run level) |
| `zero_action_baselines/<stamp>.txt` | The same preflight writes the table of every model scored, beside the trained model's records, written only when it changed | The same preflight (the newest table); people |
| `reports/` | `environments/shared/scripts/run_report.py`, through `environments/shared/reporting/run_index.py` (next section). The SB3 notebook updates the run page, file index and model index after every `save_run_bundle` and in the verification step (`write_run_report_quietly`, best-effort), and the Drive summary notebook's section 9 updates the pages and indexes for every model (`write_model_reports`); a file whose text is unchanged is not rewritten | People; the trainer prints the first lines of `INDEX.md`. The Drive summary's walker skips it |
| `<algo>/`, `<algo>_screen/`, `<algo>_quick_test/` | The trainer creates the run directory in the tree selected by `RUN_KIND` (`run_tree.run_tree_name`) | `"trunk_from": "auto"` scans `<algo>/` only (`ancestors.select_trunk`); seed-replicate discovery scans a run's own siblings (`replication.discover_replicates`); the Drive summary walks the model directory and reads each run's tree into `run_kind` (`run_tree.run_kind_of`) |

New notebook runs store `run_kind` in `provenance.json`. The manifest
covers this field, so a copied screen or quick test keeps its original kind.
The Drive reader compares the recorded model, algorithm and kind with the
folder and quarantines mismatches. Older runs without `run_kind` retain
their tree-based classification. For promotion, verify an older run in
its original tree.

## The reports tree

Open `<run_id>/reports/summary.md` for a new run. To compare runs or find
an older report, open `<species>/<embodiment>/reports/INDEX.md`. The model
index links to each run's page in either layout.

```text
<species>/<embodiment>/
├── <tree>/<run_id>/                  certify, screen or quick test
│   ├── README.md                     links to the run page and inventory
│   ├── provenance.json               records the artifact and report layouts
│   ├── stages/01_hold/               training records, evidence and checkpoints
│   ├── publication/                  result files and manifest
│   └── reports/
│       ├── summary.md                run page
│       ├── index.json                file inventory (schema "mesozoic.run-index/v1")
│       └── 01_hold/                  one folder per stage with media
│           ├── figures/
│           │   └── training_history/
│           ├── replays/
│           └── media_status.json
└── reports/
    ├── INDEX.md                      one row per run, grouped by state, newest first
    ├── index.json                    the same rows (schema "mesozoic.model-index/v1")
    ├── <tree>/<run_id>/              older runs only
    │   ├── report.md
    │   └── index.json
    ├── <tree>/<run_id>.probes/       separate output from manually rerun probes
    └── <run name>/                   older flat runs and command-line curriculum runs
```

`run_layout.RunLayout` reads two independent fields in `provenance.json`.
`artifact_layout` selects [the training and publication paths](#the-run-level).
`report_layout` selects the report paths and which files the manifest covers.
The same rules apply to certification runs, screens and quick tests.

- **Fresh runs** record `"report_layout": "run/v1"` when initialized in an
  empty directory or one containing only `README.md`. The initializer writes
  a README unless one already exists.
  The bundle manifest covers the README. Only the run's top-level
  `reports/` tree is reserved for derived output. The bundle manifest omits
  that tree, so rebuilding a page or repairing a replay leaves the certified
  files and their hashes unchanged. The result summary, verdicts, evidence
  CSVs and checkpoints are covered by the manifest.
- **Runs without the marker** keep their existing layout. Their report folder
  mirrors the run's path under the model's `reports/` directory
  (`run_index.report_dir_for`). Their stage directories keep their figures,
  replays and media records. Their manifests still cover those files.
  This includes runs first published from existing stage directories.
  Reopening a run leaves its layout intact. Creating a directory named
  `reports/` does not change that rule.

To regenerate a run page, file inventory and model index from the repository
root, set `RUN_DIR` to the run directory. To rebuild every page for a model,
set `MODEL_DIR` to its `<species>/<embodiment>/` directory and use the second
command.

```bash
python -m environments.shared.scripts.run_report "$RUN_DIR"
python -m environments.shared.scripts.run_report --model-dir "$MODEL_DIR"
```

`run_report.py` skips unchanged files. Before writing inside a run with a
manifest, it checks that the manifest covers the recorded report layout.
It refreshes the page and inventory in place, leaving media and training
records untouched. For runs with external reports it
rebuilds a changed report folder beside the old one, carrying along any
extra files. It replaces each model index file atomically. A report folder
whose run is gone drops out of the index and stays on disk. Send your own
probe output to the model's `reports/<tree>/<run_id>.probes/` directory, as
the missing-probe commands suggest.

`run_index.discover_runs` scans the run trees and the model directory,
skipping `reports/`, `sweeps/`, `zero_action_baselines/` and hidden
directories. The index lists a flat `<algo>_<YYYYMMDD_HHMMSS>/` run from
before 2026-03-31 or a command-line `curriculum_<timestamp>/` run under
`(model directory)`. The stage directory layout shown on each page is
independent of report placement. It can be `NN_<stage_id>` (from
2026-08-20), `stage<N>`, `bare <stage_id>` (such as `hold/`) or `none`.

- **`INDEX.md`** lists each run's id, tree, state, certified deliverables,
  whether they are provisional, replication count and handoff, with a link
  to its run page. A run without a sealed bundle (no
  `artifact_manifest.json`, or one that cannot be read) certifies nothing
  here, whatever its `provenance.json` records: its row reads `none
  published`, with the nodes whose verdict passed. A run of `<algo>/` that
  `run_exclusions.excluded_run_reason` names (the nine r10 hold screens,
  and runs built on them) reads `never counts`, and a stranded run (below)
  reads `stranded`. A row reads less than a page and carries no warning
  count.
- **The run page** (`summary.md`, previously `report.md`) shows the state,
  one row per node, the gate kind, verdict and handoff, or a link to the
  trunk run for a reused node once its page exists. It reads short certificate
  and probe summaries
  from the small text reports such as `hold_heading_report.txt`,
  `hold_gate_report.txt` and `command_tracking_report.txt`. It links to figures,
  training history and replays. For an unfinished run the notebook can reopen,
  the page names the next step (`run_index.NEXT_STEPS`). A trained node still
  awaiting judgement needs the chain loop or resume step before publication.
- **Warnings** identify unclassified files, unreadable records, missing
  checkpoint pairs and absent probes. The index checks the trunk beside the
  run for a reused pair. It expects declared hold probes
  (`stage_artifacts.declared_stance_probes`) only for verdicts written by
  `generate_stage_artifacts`. The command-line curriculum's judge runs no
  probes. For missing or unfinished media (`run_index.stage_media_gaps`),
  see [media repair](SB3_TRAINING.md#repair-media-and-publish-a-bundle).
  Repair skips a stage represented by an ancestor record. Restore an
  unreadable manifest before trying a repair.
- **A stranded run** is one whose recorded plant (its `provenance.json`'s,
  else a `plant_identity.json`) is not the model's current plant, as the
  committed `configs/plant_manifest.generated.json` gives it
  (`run_index.plant_drift`, comparing the fields
  `plant_contract.validate_recorded_identity` compares). None of its
  checkpoints loads on this checkout, and a notebook session refuses to
  re-enter it. Its page says which fields differ and names no next step
  (when its `artifact_manifest.json` cannot be read, one: restoring the
  manifest so the record reads again, `run_index.RECORD_STEP`, which
  re-enters nothing), its warnings name no command that re-judges a stage
  or rolls a probe again, its certified deliverables read as a record of
  what passed then, and its row says `stranded`. Every run written before
  decision D-D59 is stranded: all seven plants moved and every checkpoint of
  every model was stranded once (`configs/plant_versions.toml`, note 24).
  Where the plant contract cannot be imported (its package imports MuJoCo),
  the current plant is unknown: no run reads as stranded, and each page
  says the plant cannot be read.
- **A run refused re-entry** is one that is not stranded but whose
  `provenance.json` records another plant identity than the one a new run
  records (`run_index.reentry_drift`): a change to the plant's appearance or
  source files alone (its visual revision and digest, its source-closure
  digest) moves no field a checkpoint depends on, so its checkpoints still
  load and a later run can still reuse its passed nodes, but the trainer records the whole identity and `result_bundle.initialize_result_bundle`
  refuses a run whose `provenance.json` records another. Its page names the
  fields and, as for a stranded run, no next step but restoring an
  unreadable manifest.
- **The run's `index.json`** lists each artifact's path, stage, role and size.
  The inventory omits its own page and JSON file. It copies each available
  digest from `artifact_manifest.json` (`hash_source` is `"manifest"`). For
  files outside the manifest, including new runs' media, it reads the size
  from the listing, sets `sha256` to `null` and records `hash_source` as
  `"none"`. Building the inventory never re-hashes the run.
  `result_bundle.inventory.ARTIFACT_ROLES` assigns the roles in
  `result_bundle.inventory.ROLES`.
- **The stage inventory** in the run page and the JSON file’s `stages` map
  covers each stage trained in this run. Check `certification` for files
  needed to support a recorded pass, including the panel for that gate.
  Check `resume` for checkpoint and normalization pairs by filename and for
  optional training ledgers. A pair of files can still be damaged or come
  from different steps. The trainer checks the pair when resuming.
  Check `presentation` for missing media and probes. Those gaps leave the
  recorded verdict unchanged. Use `result_bundle.audit_result_bundle` to
  verify hashes and certification evidence.

| Role | Files |
|---|---|
| `bundle` | `collected_results.csv`, `summary.json`, `artifact_manifest.json` under `publication/` or at the root of an older run |
| `provenance` | `provenance.json`, `trunk_run.json` |
| `fingerprint` | `plant_identity.json` (run and stage), `task_fingerprint.json` |
| `config` | `stage_config.json`, and `gate_resolution.json`, frozen before the node trains |
| `verdict` | `gate_verdict.json` |
| `handoff` | `checkpoints/handoff_choice.json` (`models/handoff_choice.json` in older runs), the pair a `command_tracking/v1` locomote stage, a `hold_quality_heading/v1` hold stage or a `recover_quality/v1` recover stage hands on |
| `certificate` | `hold_gate_report.*`, `hold_heading_report.*` and `command_tracking_report.*` |
| `evidence` | `evaluation_selected.csv` (a hunt's `task_success/v1` evidence too, in a run written before decision D-D59), `evaluation_final.csv`, the hold and command-tracking panel CSVs and `recovery_*.csv` |
| `ledger` | what training writes as it goes (the stage table's ledgers, `progress.json`, `hop_watch.json`), and `curriculum_results.csv` |
| `baseline` | `zero_action_baseline.json` |
| `checkpoint`, `normalization` | `checkpoints/` (`models/` in older runs) holds the policies, and their `_vecnorm.pkl` and `_vecnormalize_<steps>_steps.pkl` statistics |
| `tensorboard`, `figure`, `training_history`, `replay` | `tensorboard/`, `figures/`, `figures/training_history/`, `replays/`, and the figures and replays of a stage root written before `replays/` existed |
| `trace` | `command_tracking_trace.csv`, the step rows `figures/command_tracking.png` is drawn from |
| `probe` | the hold probes |
| `summary_text` | `README.md`, `training_summary.txt`, `stage_summary.txt` |
| `media_status` | `media_status.json`, the record of a stage's figure and replay steps |
| `ancestor_record` | everything under `ancestors/<stage_id>/` |
| `report_only` | sidecars no reader names: `handoff_in_training.json`, `widen_report.json`, and the retired `stage_result.json` and `k3_panel.*` files |
| `renamed` | a hold report, panel or probe file named before decision D-D82 renamed it (`stance_gate_report.*`, `stance_panel_selected.csv`, `stance_heading_report.*`, `stance_heading_panel_selected.csv`, `stance_gate_probe_*`, `stance_heading_probe.*`): listed, never read; the page says why once per stage |
| `unclassified` | a name no writer writes, which the page names in a warning |

A run's state comes from its files. `run_index.py` defines each one, and
`INDEX.md` groups the runs in this order (`run_index.RUN_STATES`):

| State | The run holds |
|---|---|
| `complete` | An `artifact_manifest.json` recording `complete`: the target and every deliverable it records are certified |
| `partial` | A manifest recording `partial`: at least one deliverable it records is certified, and its target or another deliverable it records is not |
| `failed` | A manifest recording `failed`: no deliverable it records is certified, and the run has no `summary.json` |
| `judged_no_bundle` | No manifest, and a stage directory holding `gate_verdict.json` |
| `post_training_cut` | No manifest, a stage directory holding evaluation CSVs (`evaluation_selected.csv` or `evaluation_final.csv`), and no stage holding a verdict |
| `training_cut` | No manifest, at least one checkpoint, and no stage holding an evaluation CSV or a verdict |
| `bundle_unreadable` | An `artifact_manifest.json` that cannot be read or records another status, so the bundle's status is unknown |
| `empty` | Nothing trained: no stage directory holds a checkpoint. At most the records written before training, or the `ancestors/` records of reused nodes |

After these groups `INDEX.md` adds `unreadable` (`run_index.INDEX_STATES`),
which is no run state: a run whose records raised something unforeseen while
the index read them, its row showing the error.

The first three and `bundle_unreadable` come from
`result_bundle.read_bundle_status`; the others, for a run without a manifest,
from its most advanced stage directory. The states describe files, not
history: a run trained before verdicts existed (`stage<N>/` directories)
reads as `training_cut` or `post_training_cut`, and its page says so.

## The run level

A run directory is `<LOG_BASE>/<species>/<embodiment>/<tree>/<run_id>/`.
New SB3 notebook runs record `"artifact_layout": "stages/v1"` in
`provenance.json`. Keep this file and the relative paths intact when
copying a run. Pass the run directory itself to the validator, the
report writer and the notebook's `REPORT_DIR`.

| Artifact | `stages/v1` | Without `artifact_layout` |
|---|---|---|
| Trained or judged stage | `stages/01_hold/` | `01_hold/` or an older name |
| Saved settings and identity | `config/` inside the stage | Stage root |
| Progress, diagnostics and episode logs | `training/` inside the stage | Stage root |
| Policies, normalization and handoff choice | `checkpoints/` inside the stage | `models/` inside the stage |
| Verdict, certificate and evaluation CSVs | `evaluation/` inside the stage | Stage root |
| Result summary, CSV and manifest | `publication/` inside the run | Run root |

A run can have `"report_layout": "run/v1"` without `artifact_layout`.
The report reader keeps its in-run reports and the older training paths.
Training and in-place resume of managed runs require both markers. Open an
older run with `MODE = "view"`, or use its original revision for more training
in place. Report repair and publication preserve the recorded layout.
Standalone CLI stages outside a managed run have no run-level provenance
and use a single stage directory.

A node trained or judged in the run has a stage directory, and a node reused
from another run has an `ancestors/<stage_id>/` record. A run can hold both
for one node: when the run's own verdict of a node below the target failed or
no longer passes the reuse rule, the chain loop reuses the trunk's certified
node and records it beside the stage directory. The record then stands for
the node. The bundle records the node as reused, and the stage directory
stays, hashed by the manifest but not published
(`tests/test_publish_cell.py`,
`test_an_ancestor_record_stands_for_the_node_beside_a_verdict_of_the_runs_own`).
The run's report shows the node as reused, linked to the trunk run's report,
and names the stage directory as not published; it reads nothing else from
it. What the bundle writer refuses is a bundle that records one node both as
trained in the run and as reused (`reporting/bundles.py`, `result_schema.py`).

```text
<run_id>/
├── README.md                    links to reports/summary.md and reports/index.json
├── provenance.json
├── plant_identity.json
├── trunk_run.json
├── zero_action_baseline.json
├── training_summary.txt
├── publication/
│   ├── summary.json             only when at least one deliverable is certified
│   ├── collected_results.csv
│   └── artifact_manifest.json   written last by the bundle writer
├── reports/                     derived output in the run/v1 layout
├── ancestors/<stage_id>/        a node reused from the trunk run: records only
└── stages/NN_<stage_id>/        a node trained or judged in this run
```

| Item | Writer | Readers |
|---|---|---|
| `provenance.json` | The trainer when the run opens (`result_bundle.initialize_result_bundle`); a later session is checked against it and recorded in its `sessions` record; the bundle writer adds the finalization fields (`reporting.bundles.save_result_bundle`, `result_bundle.update_provenance`) | The trainer (a pinned `trunk_from` must name the same model, algorithm and backend); trunk selection; the publisher (the recorded `target_deliverable`); the audit (`result_bundle/audit.py`); the Drive summary; the run index (`reports/`), which also compares its `plant_identity` with the current plant; the report tools, which take the nearest directory holding it as the run and refuse an output there (`result_bundle.run_directory` and `refuse_output_inside_run`) |
| `plant_identity.json` | The bundle writer, at every save | The audit (it must match `provenance.json`); the reuse rule, for a stage directory without its own (`ancestors.py`); the run index, for a run whose `provenance.json` records no plant |
| `trunk_run.json` | The chain resolver (`result_bundle.trunk_record.record_trunk_run`): the `trunk_from` value that reproduces the trunk; never written into a `complete` run, and fixed once the run holds an `ancestors/` record | The chain resolver (it warns of another trunk); the resume step (`result_bundle.reentry.refuse_trunk_other_than_recorded`); the run index (`reports/`) |
| `zero_action_baseline.json` | The zero-action preflight: a copy of the trained model's record, rewritten only when the baseline changed apart from its time, and never written into a `complete` run | `curriculum/baseline_watch.py` (the training-time warning), `progress.json`'s `zero_action_reward` (`curriculum/progress_report.py`) and the statue line of `figures/gate_progress.png` (`visualization.plot_gate_progress`) |
| `publication/summary.json` | The bundle writer, whenever at least one deliverable is certified | The audit; the Drive summary; a promoted copy under `results/`, which the species catalog reads |
| `publication/collected_results.csv` | The bundle writer, at every save | The audit (`result_bundle.compare_summary_to_csv`); the Drive summary |
| `training_summary.txt` | `reporting.text_summaries.write_training_summary`, from the chain loop after every node it trains or judges, from manual training and from the publisher | Read by people |
| `README.md` | `result_bundle.initialize_result_bundle` via `run_layout.RunLayout.write_readme` on a fresh run | Readers opening the run directory |
| `reports/` | `scripts/run_report.py` writes the run page and inventory. The stage media writers below add figures, replays and status for each stage. | The model index links to the page. The SB3 notebook reads the page and saved media. |
| `publication/artifact_manifest.json` | The bundle writer records the status (`complete`, `partial` or `failed`) and hashes the bundle files after validation. The [report layout](#the-reports-tree) determines whether the run's top-level `reports/` is excluded. | `result_bundle.read_bundle_status`, which every refusal to write into a `complete` run reads (the chain resolver, the chain loop, the manual, resume, zero-action and publish steps, `backfill_gate_verdict.py`, `harnesses/freeze_recovery_gate.py`); the bundle writer's next save; the audit; the Drive summary; the run index (`reports/`) |
| `ancestors/<stage_id>/` | `ancestors.record_ancestor` (the chain loop, `curriculum --trunk-from`): `ancestor.json` and copies of the ancestor stage's `gate_verdict.json`, `stage_config.json`, `task_fingerprint.json` and `plant_identity.json`, never a checkpoint | `result_bundle.load_ancestor_records` (the bundle writer and the audit); the reuse rule of a later run trunked from this one, which follows the record to the run that certified the node; the publisher; `result_bundle/reentry.py`; the run index (`reports/`, `ancestor.json`), which links the node to the trunk run's report |

The bundle is saved after every node the chain loop or manual training
trains or judges, and records `complete`, `partial` or `failed` by what is
certified so far (`result_schema.bundle_status_for`). The publisher
(`MODE = "publish"`) writes `training_summary.txt` and the bundle for a run
that has none yet, such as one cut off during a hold node's probes.

Two Tyrannosaurus rex locomote runs, one that reused the hold from its trunk
and one that trained it:

```text
<run_id>/                        <run_id>/
├── ancestors/hold/              ├── stages/01_hold/
└── stages/03_locomote/          └── stages/03_locomote/
```

A run written before decision D-D59 removed the hunt nodes may end at a hunt
instead: `03_behavior/` or `04_behavior/` beside these (`stage3/` before
2026-08-20). The stage level below describes those directories.

## The stage level

A stage directory is `stages/NN_<stage_id>/` in a new run. The number
`NN` is the node's position in
the model's stage manifest (`configs/<species>/<embodiment>/stages.toml`,
`stage_manifest.stage_dirname`), not its place in the chain. Velociraptor,
Brachiosaurus, Dibothrosuchus, Allosaurus and both Triceratops models write
`01_hold/`, `02_locomote/` and, for the optional follow target, `03_follow_direction/`.
Their independent Recover branch starts from Hold and writes `04_recover/`.
T. rex and both Compsognathus models reserve `02_recover/` for the independent
recover branch. Their follow chain writes `01_hold/`, `03_locomote/` and
`04_follow_direction/`.

On every model the locomote stage follows a live
command (decision D-D62): each episode draws one heading-and-speed command
at reset (`command_mode = "heading_and_speed"`, the stage's `[commands]` table), a
forward cruise or, on about 15% of episodes, an exactly zero command to
stand still. It is judged once, after training, by `command_tracking/v1`
with the `walk` profile (decision D-D61) on the handoff its gated statistic
chose, whose files the table below names. Follow changes the planar heading and speed
during the episode, including stops and restarts. Its post-training judge runs
`command_tracking/v1` with the `follow` profile on the chosen handoff.

Readers find a stage under any
name it was ever written under (`stage_manifest.stage_dir_candidates`)
except one with a retired id (below).

Run folders written before decision D-D82 renamed the stage ids on 2026-12-10
name their stages `01_stance/`, `02_recovery/`, `03_locomotion/` (or
`02_locomotion/`) and their trunk records `ancestors/stance/` and so on.
They are left as they are and no reader resolves them. The notebook's
resume step, chain loop and manual node, the re-entry preflight, the Drive
summary and the run index name such a folder and say why
(`stage_manifest.retired_stage_dir_message`), and a new run is started
instead.

Runs started after the second change's merge (2026-12-10 17:19 UTC) and
before the third's have their stages under the new ids but their hold
reports under the old names: `stance_gate_report.*`,
`stance_panel_selected.csv`, `stance_heading_report.*`,
`stance_heading_panel_selected.csv`, `stance_gate_probe_*` and
`stance_heading_probe.*`, with the keys `min_clean_stance_lcb`,
`stance_report_episodes` and `stance_probe_*` in their `stage_config.json`.
They are left as they are and no reader reads them under the old names. The
re-entry preflight (`result_bundle.refuse_pre_report_rename_run`), the
command-line resume, the reuse rule, the backfill tool and the Drive summary
name each old file and key and say why, and the run index lists the files
under `renamed`; a new run is started instead.

A run written before decision D-D59 can also hold a hunt stage, the
`behavior` node (legacy stage 3) that followed the locomote stage: `03_behavior/` on
the Velociraptor, Brachiosaurus and Dibothrosuchus, `04_behavior/` on the
T. rex and both Compsognathus models (`stage3/` before 2026-08-20). Its
locomote stage was judged by `reward_and_length/v1`, without a command, and its hunt
by `reward_and_length/v1` with a `min_success_rate` floor or, on the T. rex,
by the `task_success/v1` gate (a lower confidence bound on the success
rate), whose evidence is the hunt's `evaluation_selected.csv`. Decision
D-D59 retired that gate kind and the floor with the nodes. No manifest
declares the node now: the run index still reads the directory as the
`behavior` stage, after the declared ones, and says no chain walks or
reuses it, and `backfill_gate_verdict.py` refuses a recorded block that
names a retired gate kind or key. Such a run is stranded (above) in any
case.

`<label>` below is the stage's file label (`stage_manifest.stage_label`):
`stage<N>` for a numbered stage, its id (`recover`) otherwise. The groups
say what a file is for and are not the run index's roles (the role table
above): the index files `gate_resolution.json`, grouped here with the
recover stage's evidence, as `config`, since it is frozen before the node trains,
and `hop_watch.json`, a sidecar here, as `ledger`, since training writes it.

For `stages/v1`, the table below lists filenames inside these folders.

- `config/` contains the saved stage configuration, fingerprints and
  frozen `gate_resolution.json`. Recover also stores `config/recovery_reference.json.gz`
  here when it measures posture limits from the certified Hold parent.
- `training/` contains progress, ledgers, all NPZ files, `metrics.json`,
  `hop_watch.json`, TensorBoard logs and robot diagnostics.
- `checkpoints/` contains policies, normalization files and `handoff_choice.json`.
- `evaluation/` contains the verdict, evidence, certificates, probes, stage
  summary and associated files such as `command_tracking_trace.csv` and
  `handoff_in_training.json`.

In the `run/v1` report layout, `figures/`, `figures/training_history/`,
`replays/` and `media_status.json` are relative to
`<run>/reports/NN_<stage_id>/`. Without that marker the media are inside
the stage directory. Media checks look for plots inside `figures/` and
replays inside `replays/`. The replay cell and cleanup leave loose videos
and trace CSVs untouched, even if an older bundle lists them as replays.

| Group | Files | Writer | Readers |
|---|---|---|---|
| Verdict | `gate_verdict.json` | `generate_stage_artifacts` (`reporting/stage_artifacts.py`); the CLI `curriculum` (`train_base.train_curriculum`), judged by its in-training manager or, on a `hold_quality/v2` or `hold_quality_heading/v1` hold stage and on locomote and follow, by its post-training judge; `scripts/backfill_gate_verdict.py` | The reuse rule (`ancestors.find_certified_ancestor`); seed replication; the chain loop and the publisher, whose bundle takes the node's result from it; the audit; the run index (`reports/`) |
| Evidence | `evaluation_selected.csv`, `evaluation_final.csv` | `reporting.csv_output.save_evaluation_episodes`, from `stage_artifacts.evaluate_stage_checkpoints` (the notebook's evaluation of the selected and final checkpoints). Until decision D-D59 a hunt's `task_success/v1` stage also had `evaluation_selected.csv` written by `train_base`'s post-training panel and by `generate_stage_artifacts` before the verdict, both removed with the gate; the runs that trained a hunt keep the file | The bundle writer and the audit, by fixed path (`result_bundle/evidence.py`) |
| Evidence (recover) | `gate_resolution.json`, `recovery_episodes_<controller>.csv`, `recovery_shoves_<controller>.csv` | `harnesses/freeze_recovery_gate.py` before training; `recovery_evaluation.write_recovery_evidence` after | The live gate, publisher and audit use `recovery_evidence.read_policy_recovery_panel` to verify both policy CSVs against the selected checkpoint, VecNormalize statistics, task and frozen resolution. They check the full push schedule against each seeded reset and replay the dwell rule from the per-step safe mask. |
| Certificate | `hold_gate_report.json`, `hold_gate_report.txt`, `hold_panel_selected.csv` (hold gates v1 and v2); `hold_heading_report.json`, `hold_heading_report.txt`, `hold_heading_panel_selected.csv` (`hold_quality_heading/v1`) | `generate_stage_artifacts`, before the verdict, and on a `hold_quality/v2` or `hold_quality_heading/v1` hold stage the CLI `curriculum`'s post-training judge (`stage_artifacts._write_stance_gate_report`, `reporting/stance_report.py`, `curriculum/stance_heading_gate.py`) | The gate judge (`reporting.gates.evaluate_stage_gate`); `backfill_gate_verdict.py`; the audit, which re-derives a v2 or heading PASS from the panel CSV; the `.txt` files are read by people and by `reports/` |
| Certificate (locomote and follow) | `command_tracking_report.json`, `command_tracking_report.txt`, `command_tracking_panel_selected.csv` (`command_tracking/v1`, decision D-D61): the cruise and stand panel or the changing-command panel rolled on the chosen handoff | `generate_stage_artifacts`, before the verdict, and the CLI `curriculum`'s post-training judge (`stage_artifacts._write_command_tracking_report`, `reporting/command_tracking_report.py`) | The gate judge (`reporting.gates.evaluate_stage_gate`), which admits the report; `backfill_gate_verdict.py`; the bundle writer and the audit, which re-derive a PASS from the panel CSV (`result_bundle/evidence.py`); the `.txt` file is read by people and by `reports/` |
| Handoff choice | `checkpoints/handoff_choice.json` (`mesozoic.handoff-choice/v1`): the pair the gated statistic chose on a selection panel from seed 2042, among `robust_best_model`, `best_model` and the final pair (a locomote stage, D-D61; a six-heading hold or a recover stage, D-D80, which roll two saves of one policy once and record a stage whose candidates are all one policy without a panel, `passed` and `key` null) | `stage_artifacts.ensure_handoff_choice` (`command_tracking_report.choose_command_handoff`, `handoff_choice.choose_stance_heading_handoff` or `choose_recovery_handoff`, then `checkpoints.write_handoff_choice`): at the end of training (`train_base.py`), and in `stage_artifacts.evaluate_stage_checkpoints` when the stage holds no valid choice under its current gate | `curriculum.checkpoints.select_handoff_checkpoint`, so every reader of the handoff (the replays, the judge, the next node, reuse, the publisher) follows the one choice; the stage's judge, which refuses a handoff that is not the choice |
| Configs | `stage_config.json` | `config.save_stage_config` when training starts (a same-stage resume saves it again, keeping the first session's record) | The bundle writer (the config hash) and the audit; the reuse rule; seed replication; the RESUME cell; the Drive summary's configuration viewer; the training history; the run index (`reports/`) |
| Fingerprints | `task_fingerprint.json`, `plant_identity.json` | `config.save_stage_config` | The reuse rule, and the ancestor record that copies them; the training history (the plant check) |
| Ledgers | `evaluations.npz` (SB3's `EvalCallback`), `diagnostics.npz` (`diagnostics.py`; a resume copies the earlier file aside first as `diagnostics.prior_<UTC>.npz`, never deleted), `gate_progress.npz` and `eval_episodes.csv` (`eval_diagnostics.py`), `train_episodes.csv` (`rollout_ledger.py`), `policy_probe.npz` (`policy_probe.py`, PPO), `metrics.json` (`train_base.py`, the post-training panels) | Training | Checkpoint selection (`curriculum/checkpoints.py`); the figures; the training history; `stage_artifacts.build_stage_results_from_eval_data` |
| Progress | `progress.json` | `curriculum/progress_report.py`, during training | The training history (its checkpoint record and last step); people, mid-run |
| Summary | `stage_summary.txt` | `reporting.text_summaries.write_stage_summary`, after the verdict | People reading the stage's evaluation |
| Media record | `media_status.json` (`media_status/v1`): each media step's start (the renderer, whether a GPU is visible, the CPUs and the memory), then its outcome: `done`, `warned` (the replays finished but skipped a pair that has no matched observation statistics, which a second attempt would skip again), `partial` (only some files were copied), `failed` (rendering failed or no files could be copied), `timeout` (the replay child rendered no frame and wrote no file for its timeout) or `crashed`, with the child's exit code, the time it ran and the replays it kept. A step left at `started` is ongoing or interrupted. Each step records its last attempt and the files copied, so a later loss can also be detected. | `reporting.media_runtime.MediaStatus`, from the figure and replay steps of `generate_stage_artifacts` and `stage_artifacts.regenerate_stage_media`; written directly to the stage's media folder so the record survives a process lost during a step | The run index, which warns of a step that did not finish cleanly (`run_index.stage_media_gaps`, which also flags a stage the notebook judged that holds neither this file nor its media); the SB3 notebook's media repair cell, which prints it |
| Probes | `hold_gate_probe_filtered`, `_constant`, `_release`, `_impulse` and `hold_heading_probe`, each `.txt` and `.json`, for each `hold_probe_*` key the stage declares | `generate_stage_artifacts`, last of all (`_run_stance_probes`) | Report only: the heading-probe handoff warning reads `hold_heading_probe.json`, and the run's report warns of a declared probe that is missing on a stage whose verdict `generate_stage_artifacts` wrote (the command-line curriculum's judge rolls none) |
| Sidecars | `handoff_in_training.json`; `hop_watch.json` (only when the hop watch trips); `widen_report.json` (archived widened roots) | `handoff_in_training.json`: the certificate writers, beside the certificate (`stage_artifacts._write_handoff_sidecar`), so `generate_stage_artifacts` and the CLI `curriculum`'s post-training judge (a `hold_quality/v2` or `hold_quality_heading/v1` hold stage, and the locomote stage); `curriculum/hop_watch.py`, during training; the retired Phase C converter | Read by people |
| Trace | `command_tracking_trace.csv`: the step rows of the locomote stage's chart episodes, rolled again after the verdict | `stage_artifacts.write_command_tracking_figures` (`reporting/command_tracking_trace.py`), from `generate_stage_artifacts` and the CLI `curriculum`'s post-training judge, which first removes the trace and figures an earlier judgement left (Retention, below) | `visualization.plot_command_tracking` and media repair use the trace if present. The manifest covers it. The gate decision is independent of it. |
| Retired | `k3_panel.csv`, `k3_panel.json` and the `k3_panel.prior_<stamp>.*` copies a resume set aside (the in-run K3 noise panel, decision D-D48, retired by the maintainer's decision of 2026-11-26); `stage_result.json` (the JAX stage writer, until decision D-D17); a hunt's whole stage directory (decision D-D59, above); the hold reports, panels and probe reports under their names before decision D-D82's third change (above) | No writer now; the runs that ran them keep them, such as the three `stance6_r10LTSB` screens | Nothing reads them but the run index |
| `checkpoints/` | `<label>_<steps>_steps.zip` and `<label>_vecnormalize_<steps>_steps.pkl` (periodic), `best_model`, `robust_best_model` and `<label>_final`, each `.zip` with its `_vecnorm.pkl`; on the locomote stage, the six-heading hold and the recover stage also `handoff_choice.json` (above) | Training (`train_base.py`; retention below) | The handoff selection (`curriculum.checkpoints.select_handoff_checkpoint`: the stage's recorded choice, else `robust_best_model`, then `best_model`); the next node; the resume step; the bundle (the selected pair); the training history |
| `training/tensorboard/` | TensorBoard event files | `tb_sync.py`, copied from local scratch during training | TensorBoard |
| `figures/` | `training_curves.png`, `locomotion_health.png`, `behavioral_metrics.png`, `foot_contacts.png`, `stance_diagnostics.png`, `gate_progress.png`; on locomote and follow also `command_tracking.png` and `command_gate_progress.png` | `generate_stage_artifacts` (`visualization.py`; the command figures through `stage_artifacts.write_command_tracking_figures`, after the verdict, which the CLI `curriculum`'s post-training judge also calls) | Report only |
| `figures/training_history/` | `01_outcomes.png` to `20_gait_ledger.png`, `training_history.html`, `training_history.json` | `generate_stage_artifacts` (`reporting/training_history.py`) | Report only |
| `replays/` | `<species>_<embodiment>_<algo>_<label>_selected.mp4` and `_final.mp4`; on a hold or recover stage also a `_<view>.mp4` per camera view and a `_stance.csv` | `generate_stage_artifacts` (`evaluation.record_stage_video`) | `reporting.stage_layout.iter_replay_files` (the notebook's replay cell) |

`generate_stage_artifacts` writes in this order: the certificate (on the
locomote stage, the command-tracking report, rolled on the pair the handoff choice
names), the verdict, `stage_summary.txt`, the figures (on the locomote stage, the
trace and its two figures among them) and training history, the replays,
then the probes. The figures are drawn in local staging and published before
the replays start; the replays are recorded in a child process
(`reporting.media_runtime.run_replay_worker`), so a renderer that crashes,
is killed or hangs costs the replays alone: the replays that finished are
published, one cut short never is, and `media_status.json` records how the
step ended. The child is watched for progress, not for its total time: it
writes a heartbeat as it renders, and it is stopped only when it renders no
frame and writes no file for 10 minutes (`MESOZOIC_REPLAY_TIMEOUT_S`, at most
a week). A heavy model on a runtime without a GPU can take hours over its
replays (the robot Compsognathus's hold and recover replays render at about
4 s a step on a CPU), and a total limit would have cut them short. The child
dies with its caller (Linux's parent-death signal, so on Linux a restarted
kernel leaves no renderer behind) and ends itself a minute after its last
heartbeat's timeout. Before it kills a child it takes for hung, the caller
asks it for its Python stack (SIGUSR1), which lands in the worker's log and
in the warning that prints its tail. A
re-judge removes the replays an earlier judgement published before it records
its own. Before 2026-12-10 the figures and replays were published together,
and every SB3 notebook run on a Colab runtime without a GPU between
2026-12-05 and 2026-12-10 stopped after its verdict with neither (eight runs;
the cause in the renderer was not reproduced).
`stage_artifacts.regenerate_stage_media` draws a judged stage's figures and
replays again without judging the stage. On a `run/v1` run it uses a saved
`command_tracking_trace.csv` if available and never creates a missing trace.
It refuses a stage whose recorded task or gate differs from the checkout.
The SB3 notebook's `MODE = "repair"` option checks the judged stages in the
selected chain for missing files and unfinished media steps. A `run/v1` run can repair
media even after the bundle is complete. The repair leaves the evidence
and manifest unchanged. In older runs a new bundle write declares the
repaired media, and only an incomplete run can accept those changes.

Until decision D-D59 a hunt's `task_success/v1` evidence
came between the certificate and the verdict. The notebook writes
`training_summary.txt` and the bundle after it returns, so a runtime lost
during the probes leaves a stage with a verdict that no bundle records yet (a
run with no earlier bundle is then in the state `judged_no_bundle`).

## Generations

| Written | Where | Stage directories | Read today |
|---|---|---|---|
| Before 2026-03-31 | Flat runs `logs/<old id>/<algo>_<YYYYMMDD_HHMMSS>/`, and the Ray Tune sweeps of March 2026 in `logs/<old id>/sweeps/stage<N>_<algo>_<YYYYMMDD_HHMMSS>/` | `stage<N>/` | No |
| 2026-03-31 to 2026-10-11 | `logs/<old id>/<algo>/<run_id>/`, with quick tests in `logs/<old id>/<algo>_quick_test/<run_id>/` from 2026-09-25 | `stage<N>/` (a bare id for a semantic stage) until 2026-08-20, then `NN_<stage_id>/` | No |
| From 2026-10-11 | `logs/<species>/<embodiment>/<algo>/<run_id>/` and `<algo>_quick_test/<run_id>/`, with `<algo>_screen/<run_id>/` from 2026-11-24 | `NN_<stage_id>/` | Yes |

`<old id>` is a species id that decision D-D33 retired on 2026-10-11, such as
`trex`. Those trees stay on Drive as they are. Current code reads none of
them: the Drive summary lists them as skipped, `"trunk_from": "auto"` and
replication scan only the current trees, a pinned `trunk_from` must record
this model's species and embodiment, and the plant contract refuses their
checkpoints. To read or rerun a pre-rename run, check out `f40c11d3`
(CHANGELOG, decision D-D33).

Under a registered model, the Drive summary accepts an older flat result
bundle if it passes the same audit as a structured bundle. A run without
both provenance and an artifact manifest can appear in the audit, but it
contributes no training rows to the tables or CSV exports. The scanner
does not reconstruct verdicts from stage logs or loose CSVs. It skips
retired sweep folders and leaves existing sweep CSVs untouched. The
separate offline judgement ledger still contributes its own rows.

The current trees are read, but every run in them written before decision
D-D59 is stranded: the plant contract refuses its checkpoints, the reuse
rule refuses its nodes, and its report and index row say so (the reports
tree, above). Its stage directories may include a hunt's `03_behavior/` or
`04_behavior/` (the stage level, above). In a run written before decision
D-D82 the stage directories and `ancestors/` records are named with retired
ids, which no reader resolves (the stage level, above).

Screens and pilots trained before 2026-11-24 sit in `<algo>/`:
`environments/shared/run_exclusions.py` keeps the nine r10 hold screens
(and runs built on them) out of every count, and the walking pilots
(`pilot*_walk`) still read as certification runs.

## Other trees

- **Quick tests** use `<algo>_quick_test/` when `RUN_KIND = "quick_test"`.
  Each stage gets 50,000 steps and uses the same run layout. Quick tests can
  count one another as replicates. Certification runs exclude them from
  trunk and seed replicate selection.
- **Screens and pilots** use `<algo>_screen/` when `RUN_KIND = "screen"`.
  Screens can count one another as replicates and reuse certified ancestors
  from `<algo>/`. Certification runs exclude screens from trunk and seed
  replicate selection.
- **Command-line behavior pilots** (`environments.shared.train_behaviors`)
  write only into their `--output`, which has no default and must be new or
  empty. Nothing refuses a path under `logs/`; the operator guide's example
  is `MyDrive/mesozoic-labs/behavior_pilots/<name>/`
  ([TRAIN_DIRECTION_AND_TERRAIN.md](TRAIN_DIRECTION_AND_TERRAIN.md)).
- **Scratch.** Choose an `--out-dir` or `--out` outside every run.
  The tools `stance_gate_report.py`,
  `episode_trace_report.py`, `warm_start_noise_scan.py`,
  `harnesses/recovery_offdist_panel.py`, `plot_gate_progress.py` and
  `plot_training_history.py` all use `result_bundle.refuse_output_inside_run`.
  Their examples write under `scratch/` or `/tmp/`. No code names a scratch
  tree on Drive.
- **Managed CLI.** `python -m environments.shared.train ... run` uses the
  notebook's session and run tree under local `logs/`. Use `--run-id` to
  reopen a run and `--mode view --report-dir /absolute/path/to/run` to
  inspect saved results.
- **Standalone commands.** `python -m environments.shared.train ... train` writes
  one stage directory: its `--output-dir` (or `--log-dir`), by default
  `logs/<species>/<embodiment>/<NN_stage_id>_<timestamp>/` in the checkout.
  `... curriculum` writes a run directory, by default
  `logs/<species>/<embodiment>/curriculum_<timestamp>/`, holding
  `plant_identity.json`, `curriculum_results.csv`, `ancestors/` and its stage
  directories, but no `provenance.json` or bundle.

## Run ids

The trainer names the run directory from `run_id` and applies every
rule below before anything is written. The knob, the memo, the directory-name
rule and the re-entry of an existing id are decision D-D15's; the refusal of
an id of another tree came with the screen tree on 2026-11-24 (`run_tree.py`);
the characters of a new id, the refusal of another model's id and the banner
are the maintainer's decisions of 2026-11-26.

- `"run_id": ""` keeps the run the trainer resolved last in this runtime,
  while it is in the tree this session selects, and otherwise mints a new id
  from the time, `YYYYmmdd_HHMMSS`.
- An id is a directory name: no path, no surrounding whitespace, not `.` or
  `..`.
- A new id uses only letters, digits, `_` and `-`. A run the tree already
  holds is re-entered whatever its characters.
- An existing id re-enters a current-layout run to finish an interrupted node or a
  `partial` run, under the identity its `provenance.json` records (model,
  algorithm, seeds, plant). A `complete` run takes no new node: a new
  variant is a new id, trunked from it.
- One id names one run of a model, whatever its tree: an id that names no run
  in the selected tree but a run in another of the model's trees for
  `ALGORITHM` is refused (`run_tree.refuse_run_id_of_another_tree`).
- `SPECIES` and `EMBODIMENT` select the model, never the id: an id that names
  no run of this model in its trees for `ALGORITHM` but a run of another model
  in that model's trees is refused, naming every run of the id.
- An explicit id prints a banner naming the model, the algorithm, the run
  tree and its kind, whether the run is new or re-entered, and every other
  run of that id under `LOG_BASE`, of any model and either algorithm.

These notebook checks do not apply to a command-line `--output-dir`.

## The placement rule

Use `run_layout.RunLayout` and `run_layout.StageLayout` to locate records
across generations. For example, given a run with a locally trained hold,
this finds its progress, handoff choice, verdict, result CSV and manifest.

```python
from pathlib import Path

from environments.shared.run_layout import RunLayout, StageLayout
from environments.shared.stage_manifest import find_stage_dir

run = RunLayout(Path(RUN_DIR))
hold = StageLayout(find_stage_dir(run.run_dir, 1))
print(hold.file("progress.json"), hold.checkpoints / "handoff_choice.json")
print(hold.file("gate_verdict.json"), run.results_csv, run.manifest_path)
```

Use `reporting/stage_layout.py` for generated figures and replays.
Standalone analysis tools write outside every run. Use the model's
`reports/<tree>/<run_id>.probes/` folder for manual probes.

## Retention

No retention policy is set. Nothing deletes a run tree on Drive or locally.
The Drive summary notebook updates derived files where they belong and
never moves or deletes a run folder. `run_report.py` manages the run page,
file inventory and model indexes as described [above](#the-reports-tree).

Training retains checkpoint pairs according to the stage's settings. In
`checkpoints/` (`models/` for older runs),
`CheckpointRetentionCallback` keeps the newest `max_checkpoints` periodic
checkpoints (5 by default) and, with `checkpoint_archive_every_timesteps`,
one per interval (`curriculum/checkpoints.py`,
`prune_periodic_checkpoints`); `best_model`, `robust_best_model` and
`<label>_final` are never pruned
([TRAINING_ARTIFACT_PRESENTATION.md](TRAINING_ARTIFACT_PRESENTATION.md#onset-checkpoints-the-archive-rule)).
On the locomote stage (`command_tracking/v1`), a new judgement removes
`command_tracking_trace.csv` and the
two command figures (`figures/command_tracking.png` and
`figures/command_gate_progress.png`) an earlier judgement left
(`stage_artifacts.remove_stale_command_tracking_outputs`, from
`generate_stage_artifacts` before its figure block, whether or not graphs
are drawn, and from `stage_artifacts.write_command_tracking_figures` before
it draws), so a locomote stage re-judged with graphs off holds none of the three until
it is judged again with them on. Otherwise a writer only replaces the files
it writes and removes what it left behind itself. The bundle writer
(`result_bundle/manifest.py`) still clears legacy `.<name>.json.tmp` files.
Current writers give each temporary a unique name. Finish writing before
publishing a bundle. If publication reports an unfinished write, wait for
the writer and retry. Remove a stranded temporary only after confirming
the writer has stopped. `tb_sync.py` cleans up temporary files left by interrupted
TensorBoard copies in `tensorboard/`.

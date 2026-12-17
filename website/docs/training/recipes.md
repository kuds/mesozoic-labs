---
sidebar_position: 0
---

# Behavior Recipes

All registered land models train hold, locomote and follow direction. Some also
train recovery. Each behavior has a policy and its own gate. Later behaviors can
reuse certified checkpoints from earlier stages. This page owns that vocabulary and workflow;
the [PPO](ppo.md), [SAC](sac.md) and [hyperparameter](hyperparameters.md)
pages link here instead of re-explaining it. The SB3 notebook also supports [experimental open-water training](/docs/aquatic-models#train-the-preliminary-control-tasks)
for both cephalopods.

## One trunk, one leaf per behavior

The training tree is not a ladder whose last rung is the only product. It is
a small directed graph of certified checkpoints: one shared trunk (hold,
locomote) and a leaf per behavior built on it. Every node is judged on its own, every
deliverable is published on its own, and no run redoes work an earlier run
already certified.

| Term | Meaning |
|---|---|
| **Node** | One stage TOML (`[env]`, `[curriculum]`, `[ppo]`, `[sac]` and a `gate_kind`); one training run with one checkpoint and one gate verdict. Today's "stage". |
| **Edge** (`warm_start_from`) | The declared parent a node initialises from, under `initialize_next_stage`, with lineage recorded. |
| **Trunk** | The shared chain from hold to locomote. Recovery branches off hold. |
| **Leaf** | A node with no children, such as `follow_direction` on every model, or `recover` on the models that have it. |
| **Deliverable** | A node whose certified checkpoint is a published policy (`deliverable = true`). |
| **Recipe** | A deliverable plus its ancestor chain, *derived* from the edges; the per-entry `recipe` label groups nodes under a behavior name. "hold" = hold alone, on every model; "recover" = hold → recover where a recover node exists; "locomote" = hold → locomote. "follow" = hold → locomote → follow_direction. |
| **Certified** | A property of one checkpoint: the node's own gate passed *and* every ancestor's gate passed, with every piece of evidence hash-bound to the checkpoint it describes. |

Decision D-D82 (2026-12-07) gave the behaviors and their nodes these role
names: the labels `stance` and `walk` became `hold` and `locomote`, and the
stage ids `stance`, `recovery` and `locomotion` became `hold`, `recover` and
`locomote`, with their stage files, run folders and gate kinds. An old name
is no alias: it is refused naming the new one (`'stance' was renamed to
'hold' (decision D-D82); use 'hold'`), and a result saved under it no longer
resolves.

Until decision D-D59 (2026-11-23) six models had a hunting leaf after the locomote node:
the node `behavior` (historical stage 3), labelled `hunt`, whose task (strike,
bite proxy, food reach, snap, target reach) came from its stage TOML. That
node is removed (the prey it targeted left the scene with the policy-interface
revision that followed under the same decision).
`"hunt"` is refused naming `"locomote"` wherever a label is taken, and the id
`behavior` and legacy number 3 stay reserved, resolving to no stage.

**Follow direction** continues the locomote checkpoint on flat ground. Every
5–7 seconds the task can change speed, request a turn of up to 30° on the ground
plane, or ask the animal to stop or restart. The 25-second episodes are judged
with the `follow` profile of `command_tracking/v1`. It measures tracking,
settling after command changes, gait and survival. The thresholds remain
provisional. The pilot terrain recipes stay outside this chain.

Since decision D-D60 a stage TOML may declare a `[commands]` table. Every environment scores
a live command with a tracking reward and draws its schedule from a random
stream of its own; and every stage holds the command inputs' normalization at
identity, so a node that widens its parent's commands continues it exactly
([Hyperparameters](hyperparameters.md#commands)). Since decision D-D61 the
gate kind for a live command exists too: `command_tracking/v1`, whose `walk`
profile judges the locomote node on a panel of whole-episode cruise and stand
commands and whose `follow` profile judges the follow nodes, each with a gait
clause, and whose handoff is the checkpoint the gate itself prefers
([Hyperparameters](hyperparameters.md#curriculum-thresholds)).

**The locomote node is the first live-command stage** (decision D-D62). On every
model, `locomote` follows a narrow command distribution: each episode draws
one request at reset and keeps it, a forward cruise between half and all of
the model's cruise speed along a heading up to 15 degrees off the spawn
heading, or, in about 15% of episodes, an exactly zero command, a
whole-episode stand. Its reward is the tracking term beside the forward
locomote stage's alive, posture, effort and gait terms; a stand block pays the
hold's weights at a zero command, so zero means stand still; and a cruise
ramp raises the training commands from a quarter of the end speeds over the
first 2M steps. It is judged after training by the `walk` profile, whose
bars are provisional (decision D-D62 (16)). Since decision D-D64 the
tracking term and the gate score a moving command on a one-stride trailing
mean (`[commands] tracking_window_s`), so at a command it matches every
reference walk in the repository clears the in-tolerance fraction and the
speed ratio (the T-Rex and Allosaurus fail `heading_settle` on their
scripted starts), though no controller has yet passed a committed locomote
panel. Its handoff is the pair the gate prefers, recorded in
`handoff_choice.json`. The
hold and recover stages run no command, and their task and gate digests did not
move. Because a locomote node warm-starts from a hold with its command inputs
zeroed, the hold it starts from must be one trained on the current plant
interface. The separate terrain pilots require a command-free walker and
cannot load a current locomote checkpoint.

During training, the locomote node's evaluation env is reseeded before every
evaluation, so each evaluation rolls the same commands and the same number of
stand episodes, and `robust_best_model` scores the cruise and the stand
episodes apart (each family's mean minus its standard deviation, weighted
0.85 / 0.15 by the stop probability): a stand episode earns several times a
cruise episode, and pooled, that gap would read as risk.

Since decision D-D80 the six-heading hold and the recover node hand on the pair
their gate prefers too. After training, `robust_best_model`, `best_model` and
the final checkpoint are each rolled on a selection panel from seed 2042 (two
saves of one policy once; a stage whose candidates are one policy chooses it
without a panel), the size of
the certificate and disjoint from its seeds (for the six-heading hold
certificate, its six headings, against one statue grid when the hold
declares a statue-relative bar; for the recover node, the
frozen gate's panel paired against its nulls rolled on the same seeds), and
the one the gate ranks first is recorded in `handoff_choice.json` and
certified; a tie keeps the reward rule's order. Their in-training evaluation
env is reseeded before every evaluation as the locomote node's is, so `best_model` and
`robust_best_model` are ranked on the same episodes (on the Triceratops robot,
the observation noise drawn every step repeats only while the earlier episodes
of an evaluation last as many steps as before).

All nine legged models now use the six-heading hold test. The earlier
[adult Triceratops](/docs/models/triceratops_horridus/anatomical) hold
(`hold_quality/v2`) used fixed evaluation seeds and chose the checkpoint
by reward. Older `hold_quality/v1` and `reward_and_length/v1` runs chose by
reward on fresh evaluation episodes. To qualify a compatible checkpoint
under the current criteria, repeat selection and certification. Keep
`checkpoints/handoff_choice.json`, the selected checkpoint, its normalization
file, `evaluation/hold_heading_report.json` and `evaluation/hold_heading_panel_selected.csv`
together.

## The stage manifest

Each model declares its graph in `configs/<species>/<embodiment>/stages.toml` under
schema `mesozoic.stage-manifest/v2`. Per `[[stages]]` entry:

| Key | Meaning |
|---|---|
| `id` | The stage's identity; an open vocabulary matching `^[a-z][a-z0-9_]*$`. The four ids `hold`, `recover`, `locomote` and `behavior` are reserved and keep their meaning everywhere; `stance`, `recovery` and `locomotion`, the ids before decision D-D82, are refused naming their replacements. |
| `config` | The stage TOML file, relative to the model's config directory. |
| `legacy_number` | The integer the stage was known as before manifests existed (1, 2; 3 was the removed hunt); absent on a stage that is addressed by id only. |
| `warm_start_from` | The id of an **earlier** entry this node initialises from; absent means root. A self or forward reference is fatal. |
| `deliverable` | `true` when the node's certified checkpoint is a published policy. A v2 manifest with no deliverable is fatal. |
| `recipe` | The behavior label the node belongs to. A label resolves to its deepest deliverable in manifest order. |

Recipes are read off the edges, never declared in a second table, so adding a
behavior is adding a node with an edge. The committed T-Rex manifest:

```toml
schema = "mesozoic.stage-manifest/v2"

[[stages]]                       # quiet stance
id = "hold"
config = "hold.toml"
legacy_number = 1
recipe = "hold"
deliverable = true               # the six-heading certificate since D-D32 (v2 since physics r8, D-D24); no r10 seed yet (bar 2)

[[stages]]                       # balance under pushes
id = "recover"
config = "recover.toml"
warm_start_from = "hold"
recipe = "recover"
deliverable = true               # recover_quality/v1, judged against a per-run frozen resolution

[[stages]]
id = "locomote"
config = "locomote.toml"
legacy_number = 2
warm_start_from = "hold"         # the 2026-08-23 lineage rule, now declared;
recipe = "locomote"              # flips to "recover" once a recover run passes (plan A2)
deliverable = true
```

The anatomical Compsognathus and the Compsognathus robot commit the same
three-node layout, labels included. The anatomical Velociraptor, Brachiosaurus,
Dibothrosuchus and Allosaurus, along with both Triceratops models, commit two nodes — `hold` (labelled `hold`)
and `locomote` (labelled `locomote`, warm-started from hold) — over `hold.toml` and
`locomote.toml`; every stage file is named by its stage, with no number.
Every node in every committed manifest is a deliverable.

The labels are `hold`, `recover` and `locomote`. Each names one node
on every model that has it, so label resolution never surprises: `"hold"`
resolves to `hold` on every model (it is both the hold node's id and its
label), `"recover"` to `recover` on the T-Rex and both Compsognathus models
(chain `hold -> recover`) and to nothing elsewhere, and `"locomote"` to
`locomote` on every model. A label may equal a stage id only when it resolves to that very
stage, as all three do; the loader refuses any other overlap, so a label
never shadows a different node's id. Until decision D-D35 (2026-10-16) the
recover node was labelled `stand` too, so `"stand"` resolved to it
(the deepest `stand` deliverable) on those three models and trained hold
then push recovery there but hold alone elsewhere; the push-robust standing
policy those three publish is now the `recover` deliverable. The hold node
itself was labelled `stand` until decision D-D38 (2026-10-18) gave the
standing behavior one name, `stance`, everywhere: `"stand"` is no alias, and
every place that takes a label (the notebook's `BEHAVIOR`, `curriculum
--target`, a manifest's `recipe`, the species manifest's deliverables)
refuses it with `'stand' was renamed to 'stance' (decision D-D38) and
'stance' to 'hold' (decision D-D82); use
'hold'`. The hunt label is refused the same way since decision D-D59, with
`'hunt' was removed with every node it labelled (decision D-D59) and 'walk',
the behavior those nodes were trained from, was renamed to 'locomote' (decision
D-D82); use 'locomote'`. Inside a run, stage directories
are named `{position:02d}_{id}` (`01_hold`, `02_locomote` for the two-node
models; `01_hold`, `02_recover`, `03_locomote` on the T-Rex and both
Compsognathus models; an older run may also hold `03_behavior` or
`04_behavior`), and file labels keep `stage1`, `stage2` for the
legacy-numbered stages and the bare id otherwise (`recover_final.zip`).

New notebook runs store these directories in `stages/`. For example,
`stages/01_hold/checkpoints/` holds the selected policy, its normalization
file and `handoff_choice.json`. Look in `config/` for the stage settings,
`training/` for progress and `evaluation/` for verdicts and panels.
Older runs and standalone CLI stages keep records at the stage root and
policies in `models/`.

## What one run does

A run names a target: `BEHAVIOR` in the notebook, or `--target BEHAVIOR` on
the command line (default: the last advancing, legacy-numbered stage). It
resolves the target's ancestor chain from the manifest and walks it
root-first. At each node it does exactly one of three things:

1. **Reuse** a certified checkpoint that already exists — in this run, or,
   for an ancestor, in the trunk run — when the reuse rule below holds. A
   cross-run ancestor is recorded under `ancestors/<stage_id>/` (its JSON
   records copied, never its checkpoint pair) and loaded from where it
   lives, by the CLI and the notebook alike.
   The trunk run is the one `trunk_from` / `--trunk-from` names, or, under
   `"auto"` (the notebook default, decision D-A25), the run (in the notebook,
   one of the certification tree `<LOG_BASE>/<species>/<embodiment>/<algorithm>/`,
   whatever `run_kind` says; on the command line, a sibling of the run
   directory) whose certified ancestors cover
   the most of the chain root-first, the greatest run directory name on a
   tie (the newest timestamp id; a custom `run_id` such as `my_run` sorts
   after every timestamp). The selection prints
   the run it chose, the replication each reused node rests on, the runs it
   refused with the rule that refused them (the first 20; the selection
   object holds every run scanned), and any run whose root passed under an
   older policy interface as a candidate for the command-line widen tool
   (`widen_checkpoint --max-revision-gap N`).
2. **Judge** a node that was trained but never gated (the notebook only:
   its final checkpoint exists but `gate_verdict.json` does not, because the
   resume step finished its budget, the runtime stopped before its verdict,
   or the command-line widen tool wrote a widened root into the run), even
   when a trunk run certifies it: the loop does not consult the trunk for an
   ancestor its run holds trained but unjudged, and judges such an ancestor
   only on the parent resolved here (cleanup decision 6 (b); a run that
   already holds the trunk's copy of it as an `ancestors/` record keeps that
   record, and a root widened beside such a record is refused, naming a new
   run id). The target, and any node in a session without a trunk, get no
   such parent check (see `docs/KNOWN_ISSUES.md`).
3. **Train** it otherwise, warm-started from its parent's handoff checkpoint
   and VecNormalize sidecar along the declared edge, then judge its gate and
   write `gate_verdict.json` with the handoff paths and hashes.

The target node is never reused across runs: it is what the run exists to
certify, and an earlier run's certified target is that run's deliverable,
published from there. A node trains only on a parent that passed its gate; a
failed node stops the chain, and nothing is trained from scratch silently. In
the notebook the bundle is written before the verdict is enforced, so a
failed locomote node still publishes the certified nodes this run trained beneath it.
Ancestors reused from a trunk are not this run's deliverables: they stay
published by the run that certified them (D-A18) and appear here only under
`provenance.ancestors`, so a trunked run whose target fails has nothing
certified to publish.

### Before a locomote run: the warm-start noise scan

A locomote node (`locomote`, recipe `locomote`) warm-starts PPO from its parent's
handoff and keeps the parent's learned action std, `exp(log_std)`. With too
little noise the locomote node explores nothing: the T-Rex's walking pilot 1 stood
still on all three seeds from a parent of std 0.095. With too much, the
parent falls at once: walking pilot 3's parent stood in 9 of 120 episodes at
a uniform `log_std` of −1.5. `[curriculum] warm_start_log_std` in the locomote node's
TOML resets every actuator's `log_std` at the warm start. No committed locomote
stage declares it.

`environments/shared/scripts/warm_start_noise_scan.py` measures how much
noise a parent tolerates in the locomote node's own env, for any model, before its
first locomote run:

```bash
python -m environments.shared.scripts.warm_start_noise_scan \
  --species velociraptor_mongoliensis --embodiment anatomical \
  --stage-dir RUN/stages/01_hold --jobs 4 --out-dir scratch/noise_scan
```

Replace `RUN` with the notebook run directory. For a flat run use
`RUN/01_hold`. The scan loads the stage's handoff pair (or `--model` and `--vecnorm`), checked
against the current plant, into the locomote stage's env, built from its
committed config with the parent's VecNormalize statistics frozen. The env
and the policy are set as a fresh locomote run starts training. Every locomote node is a
live command node, so the env draws its commands from the cruise ramp's
start: the locomote node's own commands at 0.25 of their speeds, each reset seed's
own draw (on the default seeds 3042–3081, three of them, 3052, 3060 and
3074, draw a stand on every committed locomote node, against the locomote node's 15% stop
probability). As training does, the scan zeroes the hold's weights on the
command inputs, which never trained, and checks that the policy then
ignores the command. So the commands change the return, never an action,
and the stand counts measure the policy the locomote node starts from. Two reference
settings come first: the policy's mean action with no noise, and the
parent's own learned `log_std`. Each further setting writes one value
into every actuator's `log_std`, in memory only. By default the grid has
two passes. The first rounds the parent's largest learned `log_std` to a
multiple of 0.125 and runs from 0.5 below it to 1.0 above it in steps of
0.25, 7 values. The second adds one value 0.125 above the largest that stood
every episode, as walking pilot 3 added −1.875 between its −2.0 and −1.75
(`--log-std` names other values, rolled as given). Each noisy setting rolls
seeds 3042–3081 in three noise streams, 120 episodes, with actions sampled
from the policy's own distribution, up to the locomote node's episode length. An
episode stands when it reaches that horizon without a termination. The tool
prints a table and writes it with a JSON file into `--out-dir`. The table
gives the stand counts per stream, the causes of the early ends, and the
lift-offs and slide of the standing episodes. Below it is the largest grid
value at which every episode stood. If a smaller value fell, the line also
names the largest value with every smaller value standing too. While it
runs, `warm_start_noise_scan.partial.json` holds the settings finished so
far, so an interrupted scan keeps what it measured; the scan creates it
before its first setting rolls, so a second scan started into the same
directory at the same time is refused before it rolls. The tool refuses an
output directory inside a run or one that already holds a scan, finished,
running or interrupted, and it changes no config. The default scan is at
most 1.12 million control steps on the T-Rex, about 26 minutes of one CPU
on the machine it was measured on; a Colab CPU runtime is slower, and
`--jobs N` divides the time. Run it as a session of its own once the
parent's run is certified and published, not inside a training session:
only a certified hold is a locomote node's parent, and the scan needs no GPU. An
11M-step T-Rex hold run trains in about 21h11m–21h31m on an L4, and setup,
its certificate and its bundle take about 50 minutes more, so a training
session ends with about 1.6 to 2 hours of Colab's 24-hour limit left:
margin for a slow session, not time for a scan whose rate on a Colab CPU
has not been measured.

Whether to declare `warm_start_log_std` from a scan is the maintainer's
decision, per model. A value does not carry from one model or plant
revision to another: walking pilot 3's −2.0 was measured on a physics-r10
T-Rex parent, and r11 changed the T-Rex legs.

## The reuse rule

`environments/shared/ancestors.py` owns the rule; `curriculum --trunk-from`
and the notebook loop both apply it, refusing on the first failure with a
reason naming it:

1. the candidate run has a stage directory for the node, in any layout
   generation — or, holding only `ancestors/<stage_id>/ancestor.json` for it
   (it reused the node itself), the record is followed to the run that
   certified the node: its `source_run_dir` as recorded, else the run of the
   same name beside the candidate (Colab, Drive and bucket layouts keep runs
   side by side), else a refusal naming both paths. The source must pass
   every rule below, and its handoff pair must still hash to the digests the
   record bound the reuse to; at most eight records are followed and a
   record pointing back at a run already on the path is refused (D-A23);
2. that directory carries a `gate_verdict.json` that passed, hashes both
   files of its handoff pair, and judged this node's id;
3. the verdict's `task_sha256` equals the fingerprint derived from the
   current stage config — exact equality, the same check `resume_same_stage`
   applies;
4. the chain: a non-root candidate's recorded `parent_checkpoint_sha256`
   must equal the digest of the checkpoint resolved for its declared parent
   in this run, so a certified locomote node is reused only on top of the very hold
   it was trained from; a root candidate must not have entered from a parent
   at all. Reuse is therefore root-first, and once a node is trained in this
   run none of its descendants are looked up;
5. the handoff pair the directory selects now re-hashes to the verdict's
   digests, so a checkpoint rewritten after judging is refused;
6. the checkpoint's recorded plant identity validates against the current
   plant, with no legacy allowance;
7. the gate (decision D-A22; evaluated between rules 3 and 4, before the
   chain, the hashing and the plant): the verdict's `gate_sha256` — the
   digest of the gate it was judged under (`gate`: kind, schema version and
   only the thresholds the kind consumes, numerics normalised so `100` and
   `100.0` are one gate) — equals the digest of the node's current
   `[curriculum]` block. A verdict without the field was judged before D-A22
   and is refused until re-judged; a differing digest is refused naming every
   threshold that differs (`min_avg_reward: judged at 1940.0, configured
   2100.0 now`). Only the gate the verdict was judged under counts, never
   the block the directory trained under: a directory re-judged under an
   edited gate is reusable under that gate (edit a threshold, re-judge, never
   retrain). The re-judge paths are the notebook's JUDGE branch
   (`generate_stage_artifacts`, for a directory holding no verdict — remove
   a refused one first) and `backfill_gate_verdict.py --force [--gate
   current]` below. Neither writes into a run whose bundle is `complete`,
   which is immutable: such a verdict stays as published, and when rule 7
   refuses it a trunked run trains the node itself (decision D-B8 as
   amended 2026-11-24).

A candidate the rule refuses is not an error: `curriculum --trunk-from` and
the notebook loop log the refusal and train the node in the new run, so
inventory the trunk's verdicts before the first trunked run.

Two runs that both certified hold produced two different checkpoints; a
locomote node descends from exactly one of them, and ids never stand in for digests.

Trunks compose. A run that reused hold from an earlier
trunk has no hold directory, only `ancestors/hold/`; asked to follow
records (`find_certified_ancestor(..., follow_records=True)`, which
`curriculum --trunk-from` and the notebook's trunk candidate pass), rule 1 resolves through that record to the
run that certified hold, one machine-visible run directory away, and
applies every rule there. A later run trunked from it therefore reuses hold
from the original run — its `ancestors/hold/ancestor.json` and the locomote node's
`parent_run_id` name the original, never the middle run — and reuses the locomote node
the middle run trained itself. The log names the path taken (`Following the
ancestor record in <middle> to run <original>`). A source rewritten and
re-judged since the record was made is refused: the record binds the reuse to
one checkpoint pair. The record names the source by absolute path, so one
made from `--trunk-from logs/<run>` follows from any working directory; when
the recorded path is gone, the run of the same name beside the middle run is
tried (a moved `LOG_BASE`), else the refusal names both paths. The notebook's
chain loop follows records for the `TRUNK_DIR` candidate only: it tries this
run's own `RUN_DIR` first and takes a hit there as this run's own node, so a
record in `RUN_DIR` — the reuse an earlier pass made from the trunk — is never
followed, or the trunk's hold would re-enter as trained here. It consults
`TRUNK_DIR` for every ancestor `retrain_from` does not cover, except a node
`RUN_DIR` holds trained but unjudged, which it judges here instead (or
refuses as an interrupted node, or as trained on another parent than the one
resolved here); for a node the run already holds as an `ancestors/` record
the trunk is still consulted (a root widened into the run beside that record
is refused instead).

On reuse the child run writes `ancestors/<stage_id>/`: `ancestor.json` plus
verbatim copies of the ancestor stage's `gate_verdict.json`,
`stage_config.json`, `task_fingerprint.json` and `plant_identity.json` —
small records only, never the checkpoint pair — and the child node's lineage
names the ancestor's run as `parent_run_id`.

To recover a missing verdict in an unsealed run, use the recorded model,
stage, task and evidence from that stage directory.

```bash
python -m environments.shared.scripts.backfill_gate_verdict logs/<run>/stages/<stage_dir>
```

The tool reads the model and stage from `stage_config.json`. Its default,
`--gate recorded`, uses the recorded curriculum. Choose `--gate current`
after changing thresholds and add `--force` to replace an existing verdict.
A complete bundle is immutable.

Reward gates require the recorded evaluation seed and episode count plus
`evaluation_selected.csv` bound to the selected policy and normalization
file by SHA-256. Hold v2, six-heading and command gates use the saved panel
rows for the matching checkpoint pair. Hold v1 reports cannot identify
that pair and recovery needs a fresh panel. Use the notebook to measure
these stages under the current gate.

## In the notebook

In the [SB3 notebook](https://colab.research.google.com/github/kuds/mesozoic-labs/blob/main/notebooks/sb3_training.ipynb),
choose `SPECIES`, `EMBODIMENT` and `BEHAVIOR` in section 2 and select
**Runtime → Run all**. The notebook trains the selected behavior and displays a report.
Select `follow_direction` for changing planar commands on land or a fixed 3D velocity
for [swimmers](/docs/aquatic-models#train-the-preliminary-control-tasks). Both swimmers
use the `anatomical` embodiment.

To read saved results, select `MODE = "view"` and set `REPORT_DIR` to the absolute path
of the run directory. New runs for registered models keep the report at
`reports/summary.md` and the inventory at `reports/index.json`. The
`publication/` folder holds the CSV, manifest and any certified summary.
Runs with `"report_layout": "run/v1"` in `provenance.json` support
`MODE = "repair"` to regenerate missing media even after publication.
The training records stay sealed.

For interactive work, set `AUTO_DISCONNECT = False` and run sections 1–4 in
order to set up the runtime, select the task, open the run and check the plan.
Choose `MODE = "preflight"` to run these checks alone. Section 5 handles
resuming an interrupted stage. Section 6 has separate cells for training,
repair and publication. Section 7 supports manual runs. Section 8 lets you
revisit individual report cells. Section 9 handles automatic disconnection.

The forms in section 2 expose the settings below. For example, `TRUNK_FROM`
corresponds to `trunk_from`. The [SB3 training guide](https://github.com/kuds/mesozoic-labs/blob/main/docs/SB3_TRAINING.md)
also shows how to supply lowercase settings in `ADVANCED`.

| Keyword | Default | Purpose |
| --- | --- | --- |
| `trunk_from` | `"auto"` | Pick the run with the most certified ancestors, specify a run ID or path, or disable reuse with `""`. |
| `retrain_from` | `""` | Name a node to train again along with every node after it in this chain. |
| `run_label` | `""` | Record a free-text label beside each trained node’s hyperparameter digest. |
| `run_id` | `""` | Reuse the current run in this runtime or open a timestamped run. An explicit ID starts or reopens that run. |
| `run_kind` | `"certify"` | Use `"screen"` for experiments or `"quick_test"` for a 50,000-step check per stage. |
| `stage_override` | `""` | In resume or manual mode, choose a stage by ID or number. Leave blank to use the selected behavior. |
| `checkpoint_every` | blank | Save every 100,000 steps by default on staged runs. Set a positive interval to change it. |

`run_id` names a directory under `<LOG_BASE>/<species>/<embodiment>/`.
Choose `RUN_KIND` in section 2 to place the run in `<algorithm>/` for
certification, `<algorithm>_screen/` for a screen or pilot, or
`<algorithm>_quick_test/` for a quick test. Leave `TOTAL_TIMESTEPS` blank
for a quick test. Automatic trunk selection and seed-replicate discovery
for certification exclude both experimental directories, even when task,
gate, plant and recipe digests match. Runs within an experimental directory
may count one another as replicates.

New notebook runs save `run_kind` in `provenance.json`. The Drive summary
notebook checks the recorded model, algorithm and kind against the folder
and quarantines conflicting copies. Older bundles without a recorded kind
use their tree. Runs without a verified bundle appear in the audit and
contribute no training rows to the tables or exports.

Restore the original `RUN_KIND` before reopening a run in a fresh runtime.
The notebook refuses a `run_id` found only in another run tree before writing anything.
A screen pins a screen trunk as
`../<algorithm>_screen/<id>` or by its absolute path, since a bare `trunk_from`
id resolves in `<algorithm>/`. The trainer checks the tree during automatic trunk selection,
replicate discovery and pinned trunk validation. Keep checkpoints from
screens out of certification runs when using `CHECKPOINT_PATH`, the widen
tool or a command-line `--load`. Those operations do not enforce this rule.
Check that the run directory contains
`<algorithm>_screen/` before training a screen, especially on branches cut
before the screen tree was introduced on 2026-11-24.

An empty `run_id` keeps the last run in this runtime when `SPECIES`, `EMBODIMENT`,
`ALGORITHM` and `RUN_KIND` still select its tree. Otherwise the
trainer opens a timestamped run. Supply an existing ID to resume an interrupted
stage or finish a partial run. Supply a new ID such as `"20260924_120000"` to
start a fresh attempt. The trainer prints whether it opened a new run or
re-entered an existing one. `SPECIES` and
`EMBODIMENT` select the model, never the id (the maintainer's decisions of
2026-11-26). Before anything is written, the training session refuses an
explicit id that names no run of the model but a run of another model under
`<LOG_BASE>`, in the trees of this `ALGORITHM`, naming every run of that id
and the knobs that reach it; and it refuses a new id with characters other
than letters, digits, `_` and `-` (a run the tree already holds is
re-entered whatever its characters, with a note). Every explicit id prints
a banner naming the model, its species and embodiment, the algorithm, the
run tree, whether the run is new or re-entered, and every other run of that
id under `<LOG_BASE>`, of any model and either algorithm (a run of the id
under the other algorithm alone is named, not refused). These rules cover
the notebook's `run_id` only: a run directory named on the command line
(`--output-dir`, or `widen_checkpoint --to-stage-dir` below) is not checked,
so name it by the same rule. A run whose bundle
is `complete` is immutable: a session that would judge or train a node into
it is refused before anything is trained or written (in the workflow, or
in the chain loop for what the workflow cannot predict, such as a node
held only as an `ancestors/` record that the trunk no longer certifies), and
the refusal names the remedy — a fresh
`run_id` with `trunk_from` set to the complete run, which reuses its
certified nodes across runs.

For a checkpoint trained on an older policy interface, see the
[checkpoint widening procedure](https://github.com/kuds/mesozoic-labs/blob/main/docs/PLANT_CONTRACT.md).
Run the command-line tool before opening the new run. Select its new `run_id`,
the parent's `SEED` and `"trunk_from": ""`. The trainer checks the original seed
before writing and judges the widened root before consulting any trunk.

With `"trunk_from": "auto"`, the trainer selects the run in the certification
tree whose certified ancestors cover the longest prefix of the chain. A tie
goes to the greatest directory name, normally the newest timestamp. The
trainer prints the choice and any refusals. Set `trunk_from` to an empty
string to disable reuse, a run ID to pin a certification run or an absolute
path to pin a run directory.

The trainer records its choice in `trunk_run.json`. Completed runs and runs
that already hold an `ancestors/` record keep their original choice. The
trainer warns if a later session chooses a different trunk for a recorded
ancestor. A certification run's trunk is a
certification run: one under `<algorithm>_screen/` or `<algorithm>_quick_test/`
is refused before anything is written, while a screen or a quick test may pin
either. It must be a run whose
`provenance.json` names the same species, embodiment, algorithm and backend, whatever its
bundle status (a node is reused only when the reuse rule certifies it), and it
must not be this run — certified nodes of an earlier run come in through
`trunk_from`, never by pointing `run_id` at that run. `retrain_from` must name
a node on the chosen behavior's chain.

A session normally trains one behavior. For registered models, start with `hold`, then train `locomote`
in a later session using the certified Hold checkpoint. For `follow_direction`,
set `TRUNK_FROM` to the run that certified Locomote or let the trainer select
a compatible run automatically. The trainer resolves the recipe label or stage ID with
`MANIFEST.resolve_behavior(BEHAVIOR)` and walks the chain from the root. It
can train the target, any stage covered by `retrain_from`, or the full chain
for a quick test. If it cannot reuse or judge a required ancestor, it stops
before writing to that stage and prints the reason. Reuse checks this run
first, then the trunk for ancestors.

A reused hold whose recipe differs from this session's only
in `[ppo] critic_phase` is reused as it was certified (a note, not the
`retrain_from` warning a real edit gets), and the locomote node's warm start drops or
re-phases the critic's phase inputs as the locomote node declares. For a frozen-null gate kind (`recover_quality/v1`, the
`FROZEN_NULL_GATE_KINDS` set) the gate's thresholds and null panels freeze
**before** the node trains and the policy panel rolls after, on the same
frozen seeds. Every trained or judged node writes its artifacts, the training
summary and the run bundle before enforcing its verdict. A failed gate stops
training. Colab can disconnect at that point when `AUTO_DISCONNECT` is enabled
and the run is safe on Drive. A reuse that would ignore an edit to the
node's algorithm block prints a warning naming the differing keys and points
at `retrain_from`. A stage directory that already records a node is refused,
so a new variant is a new `run_id`.

**Publishing existing results.** A session that reuses every node skips the
bundle write. If the runtime ended after the last verdict but before the bundle
write, or a partial run needs to count another certified replicate, set `run_id`
to the original run. Restore `BEHAVIOR`, `SEED`, the algorithm and the
environment count, then select `MODE = "publish"` and **Run all**.
The publisher writes the training summary and bundle from the recorded results,
checks the bundle and prints its status and what it certified. It leaves
stage files intact and skips training, judging and probes. It walks the chain as the loop does,
an ancestor's `ancestors/` record standing for it, and stops after the first
failed verdict, where the loop halted. Before it writes anything it refuses a
`complete` run (already published and immutable), a `BEHAVIOR` whose target is
not the one the run's `provenance.json` records (publishing would retarget the
run), a run that holds no node of the model (usually `run_id = ""` in a fresh
runtime, where the training session opens a new run), a node on the chain, up to
the first failed verdict, that is neither judged in the run (a
`gate_verdict.json` in its stage directory) nor recorded under `ancestors/`
(the loop judges or trains it first), a node judged in the run that the
bundle would leave out, and a node whose verdict passed but whose stage no
longer hands on the pair the verdict hashes (the loop's reuse refuses it too;
on the command-driven locomote node, the six-heading hold and the recover node, the
pair its handoff choice, `handoff_choice.json`, names). A judged
node's results re-enter the
bundle from its verdict, as the loop's reuse does (the locomote node's from its
`command_tracking/v1` verdict), and a missing report-only file, such as a
probe the cut-off skipped, does not block it.

The [result bundle](https://github.com/kuds/mesozoic-labs/blob/main/docs/RESULT_BUNDLES.md#which-gate-judged-the-checkpoint)
identifies both the gate used during training and the one recorded in the
verdict. A later judgement may change the gate. Publication checks the
evidence against the recorded judgement.

**Locomote on a hold trunk.** An earlier run `20261211_150000` certified
hold for the Velociraptor under PPO. In a fresh session, select
`BEHAVIOR = "locomote"` and set `TRUNK_FROM = "20261211_150000"`.

The chain is `hold -> locomote`. The loop reuses the trunk's hold if
its verdict passed, its task digest and plant match, and it entered from no
parent; then trains `locomote` here, warm-started from the reused hold
handoff (a locomote node warm-started from a hold begins blind to its command and
learns to read it), and judges it after its budget on its `command_tracking/v1`
panel. The run directory gains `ancestors/hold/`, the trained
`02_locomote/` records `parent_run_id`, and the bundle publishes
`locomote` as its one deliverable (`target_deliverable = "2"`, its stage
key), with `provenance.ancestors` carrying hold — certified through the
trunk's verdict and still published by the trunk run.

**Recover on the T-Rex.** `"recover"` resolves to `recover`, on the T-Rex
and both Compsognathus models:

```python
BEHAVIOR = "recover"
```

The chain is `hold -> recover`. The hold is reused, certified in this run
or through `trunk_from` (the chain loop stops at a hold it cannot reuse
unless `"retrain_from": "hold"` or `RUN_KIND = "quick_test"`), then the recover gate's resolution
is frozen from the hold handoff, the recover node trains, the
frozen panel is rolled, and the `recover_quality/v1` verdict is enforced
exactly like any other node's. `BEHAVIOR = "hold"` trains the hold node
alone, on these models as on every other. The old
`RUN_RECOVERY_STAGE` switch no longer exists.

**Manual training.** Choose `MODE = "manual"` and set `STAGE_OVERRIDE` in
section 2 to train a single stage outside the chain. A blank override uses
the selected behavior. If loading a trusted policy, supply `CHECKPOINT_PATH`
in section 2 and its matching `MANUAL_VECNORM_PATH` and `MANUAL_LOAD_MODE` in
section 7. The notebook records the verdict without enforcing it. The manual
stage never feeds the chain. A complete bundle or a stage with a recorded
verdict requires a fresh `run_id`.

**Resuming a run.** Choose `MODE = "resume"` and set `RUN_ID` to the original
run. Use `STAGE_OVERRIDE` if a prerequisite was interrupted. The trainer
continues from the newest intact periodic checkpoint under `resume_same_stage`.
The loop's JUDGE branch then evaluates the stage from disk. The re-saved
`stage_config.json` keeps the load lineage
the record holds (an entered node's edge, or a root's first load) and
records the continued-from checkpoint under `resume_load_path` /
`resume_checkpoint_sha256`, so a resumed-then-judged node still chains by
digest and stays reusable. The record also keeps the first session's
`git_commit`, `library_version`, `run.timesteps` and `run.label`, and each
resume session's commit, library version, timesteps and continued-from
checkpoint are appended to `run.resume_sessions` once its model has loaded
(a resume refused or failed before training adds none). Only a PPO node is
resumed: SAC restarts its step counter on a load (its replay buffer is not
saved), so the trainer refuses an `ALGORITHM` other than `"ppo"`, and `train`
refuses such a load into a directory holding the node's records. The trainer
refuses, before it writes anything, a checkpoint trained on another task, a
resume whose `hyperparameters_sha256` differs from the node's record, naming
the keys, and a `run_label` other than the recorded label (an empty one keeps
it). A node first trained at a commit from before 2026-11-24 resumes at
`main` like any other: these checks compare it with its record, and the
re-saved record keeps its first session. The trainer warns if the target
or commit differs from the recorded one. The [resume guide](https://github.com/kuds/mesozoic-labs/blob/main/docs/SB3_TRAINING.md#resume-an-interrupted-ppo-stage)
shows how to restore `BEHAVIOR`, `RUN_ID`, `STAGE_OVERRIDE` and `TRUNK_FROM`
before selecting **Run all**. The trainer judges a stage
trained here before consulting the trunk.
Once the run holds an `ancestors/` record, the trainer refuses a resume
under another trunk than `trunk_run.json` names, and a resume of a node the
run holds as such a record (the record stays that node in the run: the loop
takes it while a trunk certifies the node, and a bundle refuses a node both
reused and trained here). A node that already holds
`gate_verdict.json` or an intact final checkpoint pair is never retrained: the
trainer skips the resume and the loop reuses, refuses or judges it (decision
D-D16).

## On the command line

### Run a notebook session locally

The `run` command uses the [SB3 notebook's session](https://github.com/kuds/mesozoic-labs/blob/main/docs/SB3_TRAINING.md#run-the-same-session-from-a-terminal)
with local storage. Start with a preflight to check the environment and
baseline. Change the mode to `train` when ready.

```bash
python -m environments.shared.train --species compsognathus_longipes --embodiment anatomical \
  run --mode preflight --behavior hold
```

Use the same settings in either interface. For example, `--behavior recover`
selects the recovery branch on supported models. The terminal prints paths
to the generated media. Use `run --mode view --report-dir /absolute/path/to/run`
with the original model and behavior to inspect saved results. Use `run --help`
after the model flags for the resume, repair, publish and manual controls.

### Standalone training

The `curriculum` command walks the chain in manifest order. Each node loads
its passed parent's checkpoint and VecNormalize sidecar. A failed parent
stops the run. Each trained node writes `gate_verdict.json`, using the
post-training judge for command tracking.

The default target is `locomote`. Use `--target hold` for hold alone, or
`--target follow` (also `--target follow_direction`) to extend the numbered
ladder by one stage. The command panel judges follow after training, outside
the integer-keyed manager. The standalone curriculum refuses skipped ladder
stages and the independent `recover` branch. Use `run --behavior recover`
or the notebook for recovery. The target is never reused from a trunk.
`--retrain-from` must name a node on the target's chain.

```bash
# Reuse an earlier run's certified hold; train locomote here
python -m environments.shared.train --species velociraptor_mongoliensis --embodiment anatomical \
  curriculum --algorithm ppo --trunk-from logs/<earlier_run> --output-dir logs/<new_run>

# A hold-only run: train the hold here as the target, stop
python -m environments.shared.train --species velociraptor_mongoliensis --embodiment anatomical \
  curriculum --algorithm ppo --target hold --output-dir logs/<hold_run>

# Tag every trained node (recorded beside its hyperparameter digest)
python -m environments.shared.train --species velociraptor_mongoliensis --embodiment anatomical \
  curriculum --algorithm ppo --label "lr-3e-4"

# One node by hand, entering from its declared parent's handoff (the pair
# 01_hold/models/handoff_choice.json names)
python -m environments.shared.train --species velociraptor_mongoliensis --embodiment anatomical \
  train --stage locomote --algorithm ppo \
  --load logs/<run>/01_hold/models/<handoff>.zip \
  --load-mode initialize_next_stage

# The non-advancing recover node (T-Rex, Compsognathus): never part of the CLI curriculum
python -m environments.shared.train --species tyrannosaurus_rex --embodiment anatomical \
  train --stage recover --algorithm ppo \
  --load logs/<run>/01_hold/models/<handoff>.zip \
  --load-mode initialize_next_stage
```

`--stage` accepts a legacy number or a stage id; `--retrain-from` accepts
either too. `--load` takes the checkpoint (`.zip` or its stem) and finds its
VecNormalize sidecar beside it as `<stem>_vecnorm.pkl`; the handoff the
curriculum promotes is the pair `models/handoff_choice.json` names on a locomote node,
a six-heading hold or a recover node (so pass that pair to `--load`), else
`robust_best_model`, else `best_model`. Every model
trains through this one entry point,
`python -m environments.shared.train --species <species> --embodiment <embodiment> <subcommand> ...`,
and both identity flags are required.

A single-node `train` run is unjudged: `train()` records the stage config,
lineage and checkpoint pair but writes no `gate_verdict.json` (the
curriculum, `generate_stage_artifacts` and the backfill tool are what write
one), and it writes into its own `--output-dir` — by default
`logs/<species>/<embodiment>/<stage_dir>_<timestamp>/` under the repository
root — not into a `<run>/01_hold/`
layout. A hand-chained ladder therefore cannot be passed as `--trunk-from`
until each stage directory has been re-judged from its recorded evidence
with the backfill tool above.

A same-stage periodic PPO checkpoint keeps the cumulative step count and
learning schedule. Choose the destination according to the history you need.

- To keep the evaluation history, episode ledgers and previous best models,
  set `--output-dir` to the interrupted stage's directory and load its own
  periodic checkpoint. Only a complete model and normalization pair can
  protect a previous best score. The trainer records the resume session and
  checkpoint lineage together once the model and normalization have loaded.
- With a fresh output directory (the CLI default), the trainer starts new
  ledgers and selects best models from the new evaluations. The original
  directory stays intact. A periodic checkpoint from another directory
  cannot be combined with existing training records.

Refusals:

- `--retrain-from` without `--trunk-from` is a usage error (without a trunk
  every stage is trained in this run already), as is naming a non-advancing
  or unknown stage. Both are raised before the run directory is created.
- `train --load-mode initialize_next_stage` refuses a checkpoint whose
  recorded stage is not this node's declared `warm_start_from` parent. The
  default `--load-mode resume_same_stage` requires an exact task match, so a
  parent's checkpoint cannot be loaded under it.
- A stage directory that already holds `stage_config.json` or
  `gate_verdict.json` is refused unless the load is an explicit
  `--load <checkpoint> --load-mode resume_same_stage` of a stage that holds no
  `gate_verdict.json`: a judged node is never trained further in place, under
  any load mode (decision D-A20 as amended 2026-11-24). `train` checks this
  before it writes anything; the curriculum checks each node when the walk
  reaches it, before that stage directory is written to — by then the run
  directory, its `plant_identity.json` and any earlier node already exist.
  The curriculum has no resume mode, so it always needs a fresh
  `--output-dir`.
- A same-stage resume is refused, before `train` writes anything, when it
  cannot continue the stage the directory records: a `--load` that is not a
  continuation into a directory that already holds that stage's training
  records (`evaluations.npz`, an episode ledger, its periodic or final
  checkpoints, a best-model pair), that is a SAC load (its replay buffer is
  not saved, so its step counter restarts) or a curated PPO checkpoint
  (`best_model.zip`, `<label>_final.zip`: no step count in the name); a
  checkpoint trained on another task; and any resume whose
  `hyperparameters_sha256` or `--label` differs from the directory's
  `stage_config.json`. Such a `--load` into a fresh directory (the default
  without `--output-dir`) trains.
- A same-stage resume of a stage whose in-training evaluation is reseeded (a
  live-command locomote node, decision D-D62; a six-heading or `hold_quality/v2`
  hold and a frozen-null recover node, decision D-D80) under a `--seed` other
  than the run's is refused before `train` writes anything: its in-training
  evaluation panel is drawn from that seed. The seed is read from the
  directory's `stage_config.json`, else from the one beside the checkpoint,
  so the refusal holds for a resume into a fresh directory too. Continuing
  such a hold or recover node from a periodic checkpoint whose record names no
  `run.evaluation_seed` (trained before D-D80, when its evaluations drew new
  episodes each time) is refused whatever the seed: train it again. The seed
  check does not apply to legacy configurations that still use
  `hold_quality/v1` or `reward_and_length/v1`.
- Non-advancing nodes (no legacy number — recover) are skipped by the CLI
  curriculum with a log line in Phase A and trained on their own with
  `train --stage recover`.

A CLI curriculum run writes `curriculum_results.csv` and a `gate_verdict.json`
per trained node but no `provenance.json` or `summary.json`; the result
bundle described below is written by the notebook. A CLI run can still serve
as a later CLI run's `--trunk-from` (it is named by its directory), and a
notebook run can serve as a CLI trunk. A pinned notebook `trunk_from`
requires a run with a `provenance.json`; `"auto"` judges siblings by their
stage records and refuses one whose `provenance.json` names another species
or embodiment, algorithm or backend.

## What a run directory holds

A new Tyrannosaurus rex notebook run under
`<LOG_BASE>/tyrannosaurus_rex/anatomical/ppo/` that trained Locomote
and reused a trunk's Hold has this layout.

```text
<run_id>/
├── README.md                   links to the run page and file inventory
├── provenance.json             includes the layout markers
├── plant_identity.json
├── trunk_run.json
├── zero_action_baseline.json
├── training_summary.txt
├── publication/
│   ├── collected_results.csv
│   ├── summary.json            when at least one deliverable is certified
│   └── artifact_manifest.json  bundle status and hashes, written last
├── reports/
│   ├── summary.md
│   ├── index.json
│   └── 03_locomote/            figures, replays and media status
├── ancestors/hold/             ancestor.json and copies of records from the trunk
└── stages/03_locomote/         02 is Recover, off this chain
    ├── config/                 stage_config.json records the parent run and checkpoint
    ├── training/               progress, episode logs and diagnostics
    ├── checkpoints/            policy pairs and handoff_choice.json
    └── evaluation/             gate_verdict.json, certificate and panel evidence
```

The `"artifact_layout": "stages/v1"` marker selects `stages/` and
`publication/`. Without it, stages and publication files sit directly
under the run. A separate `"report_layout": "run/v1"` marker allows
rebuilding generated reports without changing the manifest. Keep
`provenance.json` and the run's relative paths intact when copying it.

A run that trained its own hold has `stages/01_hold/` instead of
`ancestors/hold/`. A run can have both when its own hold verdict failed or
no longer passes the reuse rule and the chain loop then reused the trunk's
certified hold: the record stands for the node, and the bundle records
hold as reused (published by the trunk run), never as trained in this run.
A run written before decision D-D59 may also hold the hunt's `04_behavior/`;
like every run of that time, its checkpoints load on no current plant, and
its run report marks it stranded.
[docs/DRIVE_LAYOUT.md](https://github.com/kuds/mesozoic-labs/blob/main/docs/DRIVE_LAYOUT.md)
maps the whole tree under `<LOG_BASE>`, from the model directory down to each
stage directory's files, with what writes and what reads each one.

The `run` block of each `stage_config.json` records:

| Key | Meaning |
|---|---|
| `load_path`, `load_mode`, `parent_checkpoint_sha256`, `parent_task_sha256` | Where the node's initial weights came from; a from-scratch root writes none of them. |
| `parent_run_id` | Present only when the parent was a certified ancestor reused from another run. |
| `resume_load_path`, `resume_checkpoint_sha256` | The periodic checkpoint the latest same-stage resume continued from, when the record already held a load: the keys above stay that load (an entered node's edge, or a root's first load). A root trained from scratch records its first resume's load under the keys above instead. |
| `eval_freq`, `evaluation_seed` | The in-training evaluation's cadence in environment steps (decision D-D79), and the seed its env is reseeded with before every evaluation (`seed + 1000`; `null` when the stage's evaluations are not reseeded, decisions D-D62 and D-D80). |
| `resume_sessions` | One entry per same-stage resume into this directory that reached training, oldest first: its `git_commit`, `library_version`, `timesteps` (the steps it was set to train), `resume_load_path`, `resume_checkpoint_sha256` and `resumed_at`. The top-level `git_commit` and `library_version` and the run block's `timesteps` and `label` stay the first session's. |
| `hyperparameters_sha256` | A digest over the stage's `[ppo]` or `[sac]` block plus its `warmup_` / `ramp_` shaping keys, key-order independent, untouched by env kwargs, gate thresholds and the budget. Always written; a same-stage resume under another digest is refused. |
| `label` | The free-text label from `--label` / `run_label`, when one was given. A same-stage resume keeps it; another non-empty label is refused. |
| `duration_seconds` | Seconds from `train_base.train`'s start (for a `curriculum` node, from the point the node is trained rather than reused) to the stage's final save, summed over the sessions that reached a final save in this stage directory: a same-stage resume into the same directory adds its session (D-A15). A notebook session stopped before its final save records nothing, so an interrupted-then-resumed node reports the resumed session only; a CLI resume into a fresh `--output-dir` records its own session. Written by the CLI `train` and `curriculum` subcommands (every node a curriculum trains, one a Ctrl-C ended included) and the notebook's `train_stage`. `curriculum_results.csv`'s `training_duration_seconds` is the time `learn()` alone took. |

`gate_verdict.json` (schema `mesozoic.gate-verdict/v2`) records the species
and embodiment, stage and stage id, the gate kind and schema version, `passed` and the list
of failures, the handoff checkpoint and its normalization sidecar with their
digests, the `task_sha256` it was judged on, when it was judged and
`judged_by` (the post-stage judge, the in-training manager, or `backfill`).

## Publication per deliverable

Result schema v5 (`summary.json`, v4's per-deliverable shape with the
`embodiment` field; `provenance.json` is provenance schema 2). The readers
accept result schema 5 alone: decision D-D63 retired result schema 2, the
integer-stage form of the summaries committed until D-D59, which the tree
at commit `6c9982d81c8a` (version 0.4.0.dev2, before D-D59 removed the
stage 3 they record) still reads:

- `provenance.deliverables` maps each deliverable the run holds to
  `model_path`, `model_hash`, `normalization_hash`, `gate_kind`, `certified`
  and `replication`, plus the optional `hyperparameters_sha256` and `label`
  copied from the stage's run block, and `certification_seeds` and
  `provisional`, which the bundle writer derives — the stage's declared
  `[curriculum]` bar (default 1) and `replication.count < certification_seeds`
  — rather than copying from the run block. `provenance.ancestors` is the
  summary-side projection of `ancestors/<stage_id>/`.
- `replication` is writer-recorded (decision D-B10). When the notebook
  writes the run's bundle, `environments.shared.replication.discover_replicates_for_run`
  looks through the sibling runs under `LOG_BASE/<species>/<embodiment>/<algo>/` (for a
  screen or a quick test, its own `<algo>_screen/` or `<algo>_quick_test/` tree, so
  neither is ever a replicate of a certification run) for the
  same recipe on another seed — a passed, reusable `gate_verdict.json` for
  the node with equal `task_sha256` and `gate_sha256`, a `stage_config.json`
  with the same plant identity and `hyperparameters_sha256` (derived from
  the recorded blocks when a sibling saved before that field existed), and
  a different training seed (decision D-B16) — and `replication.runs` lists
  this run first, then those replicates. A sibling whose verdict has no
  `gate_sha256` is skipped until re-backfilled (rule 7). A deliverable with
  fewer runs than its stage's `certification_seeds` is `provisional` (the T-Rex
  hold declares 2; once a hold bundle is published the catalog and the
  model page render it as `1 run of 2 seeds; provisional`, re-deriving
  the label from the current config — no T-Rex hold bundle is committed
  yet; see `docs/KNOWN_ISSUES.md`). A replicate that certifies later is counted when the
  bundle of the run that should count it is written again with the sibling
  present: a `partial` bundle is rebuilt, and a `complete` bundle
  regenerates its derived artifacts when the replication record is its
  only change — anything else on a complete bundle is still refused as
  immutable. In the SB3 notebook, select `MODE = "publish"` in section 2
  for a `partial` run, including a chain stopped at a failed node
  ([In the notebook](#in-the-notebook)). For a `complete` run, see the
  [bundle writer's replication rule](https://github.com/kuds/mesozoic-labs/blob/main/docs/RESULT_BUNDLES.md).
- `target_deliverable` names the node the run aimed at and
  `primary_deliverable` the published model — the target when certified,
  else the deepest certified deliverable; `selected_model_path` is the
  primary's.
- Bundle status is `complete` when the target is present and certified and
  every present deliverable is certified, `partial` when at least one
  deliverable is certified, and `failed` otherwise. `summary.json` is written
  whenever something is certified, so a failed locomote node publishes the certified
  hold it trained, a hold-only run is a complete bundle when hold was
  its target, and a run that targeted locomote but certified only hold is
  `partial`, never `complete`. Deliverables are the nodes trained or judged in this run; a
  reused ancestor is listed under `provenance.ancestors` only, so a trunked
  run whose target fails is `failed` and writes no `summary.json` — its
  trunk is already published by the run that certified it.
- `validate_result_bundle(..., require_publishable=True)` requires at least
  one certified deliverable; `require_complete=True` keeps meaning
  `complete`. The audit reports `canonical-partial` for a bundle with at
  least one certified deliverable.

The species catalog (schema 5 today) and `configs/species_manifest.toml`
(schema 3 today) follow: stage rows carry `deliverable`, `warm_start_from` and `recipe`; the
generated species catalog page (`docs/SPECIES_CATALOG.md`) and each model
page's stage table show Recipe and Warm-start-from columns (generated,
never hand-edited); result rows list one entry per deliverable
headlined by its gate kind, with hold and recover headline values
rendered as null until a later phase exports per-stage gate metrics
(decision D-B15); and stage
videos are keyed by stage id. A result that certifies no deliverable is
never published. A historical ladder summary published `deliverables = []`
and was never relabelled certified; the four committed ones, whose last
stage was a hunt, were deleted by decision D-D59 (the last commit holding
them is named in `results/README.md`), and decision D-D63 retired their
schema.

## Experiments on a node that already passes

Certification belongs to a checkpoint for a task. The task digest covers
the species and embodiment, stage, backend, plant, the effective `[env]` block (every
reward weight, episode length, reset noise) and the push schedule. It does
not cover the `[ppo]` / `[sac]` block, the timesteps budget, or the gate
thresholds. That one fact decides what an edit does to a trunked run:

| You edit | Task digest | What a trunked run does |
|---|---|---|
| Algorithm block (`[ppo]`, `[sac]`, `warmup_` / `ramp_` shaping) | unchanged | Reuses the old certified checkpoint unless the node is the run's target or `--retrain-from` / `retrain_from` covers it. The reuse prints a warning naming the differing keys (`ppo.learning_rate`, `shaping.warmup_timesteps`) and pointing at the retrain knob — never a refusal. |
| Environment block (`[env]`, pushes, plant) | changes | Rule 3 refuses the old checkpoint; the node and everything below it retrain. Older checkpoints stay valid in the runs that certified them. |
| Gate thresholds | unchanged | Rule 7 refuses the old verdict, naming the thresholds that differ (`gate_sha256` no longer matches). Re-judge the directory under the current gate — the notebook JUDGE branch / `generate_stage_artifacts`, or `backfill_gate_verdict.py --force --gate current` for a `reward_and_length/v1` directory with bound evaluation rows; until then a trunked run trains the node itself. A run whose bundle is `complete` is never re-judged in place, so for its verdict the trunked run's training is the only route. |

Two variants of one node are two runs: writing into a stage directory that
already records a node is refused, so give each variant a fresh
`--output-dir` / `run_id`. Nothing ranks variants — compare their bundles.
To try new algorithm values on a node the trunk already certified, retrain
from it:

```bash
python -m environments.shared.train --species velociraptor_mongoliensis --embodiment anatomical \
  curriculum --algorithm ppo --trunk-from logs/<certified_run> --retrain-from locomote \
  --output-dir logs/<variant_run>
```

The variant reuses hold as an ancestor and trains locomote here. A
later run of a node built on locomote, trunked from `<variant_run>`, reuses
the variant's locomote node and, through the variant's `ancestors/hold/`
record, the hold that `<certified_run>` certified (rule 1 above): the
winning locomote node carries into later runs without retraining anything,
provided the original run is still visible from the machine — as recorded,
or beside the variant under the same log base.

## What stays on the ladder in Phase A

- The in-training `CurriculumManager` stays integer-keyed: it judges the
  advancing nodes during training, and semantic-id nodes (recover) are
  judged after the stage.
- Hold and recover deliverables headline a metric name with a null value
  until per-stage gate metrics are exported into the summary (a later phase,
  decision D-B15). A verdict records the gate it was judged under (`gate` /
  `gate_sha256`, decision D-A22). The stage row now records the judged
  gate kind, schema version and digest alongside the training gate kind
  and digest. The hunt deliverable was the exception, exporting its
  `task_success/v1` bound into the stage row, until decision D-D59 removed
  the hunt and, with it, that gate kind and its export.

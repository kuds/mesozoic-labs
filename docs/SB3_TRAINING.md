# Train and inspect a behavior in Colab

1. Open the [SB3 training notebook in Colab](https://colab.research.google.com/github/kuds/mesozoic-labs/blob/main/notebooks/sb3_training.ipynb).
   In the first form, choose `SPECIES`, `EMBODIMENT` and `BEHAVIOR`. Start with `hold`.
2. Check `ALGORITHM`, `SEED` and `USE_GOOGLE_DRIVE`. Leave `MODE` on `train`.
   Training a registered model uses its full stage budget by default. For a short
   pipeline check, [set a quick test](#advanced-settings) before running.
3. Select **Runtime → Run all**. Grant Drive access if prompted. Colab sets up
   the runtime, runs the selected task, displays the report and finishes the session.
   The same sequence works for every model.

Every species supports `anatomical`. The `robot` embodiment is available for
`compsognathus_longipes` and `triceratops_horridus`. Colab lists all choices
together. The notebook checks the selected combination before training.

| Model | Behaviors | Algorithm |
| --- | --- | --- |
| `tyrannosaurus_rex` and either `compsognathus_longipes` model | `hold`, `locomote`, `recover` | PPO or SAC |
| Other [registered models](SPECIES_CATALOG.md) | `hold`, `locomote` | PPO or SAC |
| `nanaimoteuthis_haggarti` and `keuppia_levante` | `hold`, `locomote`, `recover`, `follow_direction` | PPO |

## Find or reopen results

With Drive enabled, runs go under `/content/drive/MyDrive/mesozoic-labs/logs/`.
Copy the absolute **run directory** from the notebook output. The
[Drive layout](DRIVE_LAYOUT.md) describes the files and directories.

- For a registered model, look under `<species>/<embodiment>/<algorithm>/<run_id>/`.
  The run contains `provenance.json` and `training_summary.txt`. Its model's
  `reports/` folder holds a separate index of runs.
- An [experimental swimming run](../examples/shared/SWIMMING.md) goes under
  `marine/<species>/<behavior>/<timestamp>/`. It includes `reports/summary.md`
  and identifies the run in `screen.json` or `reports/summary.json`.

To read saved results, select the original model and behavior, choose `MODE = "view"`
and paste the absolute path into `REPORT_DIR`. Use the directory **above** any
`reports/` or stage subdirectory. Select **Run all** to display the saved summary
and available figures. Viewing does not load a policy, train or evaluate it.
Clear `REPORT_DIR` before switching back to `train`.

With `AUTO_DISCONNECT = True`, Colab flushes Drive writes before releasing a
training runtime. A failed certification gate can also release the runtime
after saving its results. An interrupted run or unexpected error stops **Run all**
before the final disconnect step.
Set `AUTO_DISCONNECT = False` for interactive work. Viewing, repair, publication
and manual training leave the runtime connected. Turning off `USE_GOOGLE_DRIVE`
stores results in the checkout's `logs/` directory on the VM. Automatic
disconnection stays disabled once a run uses that disk. Save those files
elsewhere before ending the runtime.

## Advanced settings

In Colab, show the code for the first form and edit `ADVANCED = {}`. Its keys
are optional [TrainingConfig](../notebooks/sb3_training.py) arguments. Keep
the values already on the form out of this dictionary. Use one example at a
time and reset `ADVANCED` to `{}` when switching tasks. Then select **Run all**.

For a short pipeline check on a registered model, use this setting.

```python
ADVANCED = {"quick_test": True}
```

This runs 50,000 steps per stage under `<algorithm>_quick_test/`. For a
full-budget experiment outside certification, set `"run_kind": "screen"`,
which writes to `<algorithm>_screen/`. Quick tests take precedence. Both
directories stay separate from certification runs and their automatic
checkpoint and replicate selection.

| Option for a registered model | Default | Use |
| --- | --- | --- |
| `run_id` | `""` | Open a timestamped run or reuse the active run in the same runtime and run tree. Use a new ID for a new attempt. |
| `run_kind` | `"certify"` | Choose the certification tree or `"screen"` for experiments. |
| `run_label` | `""` | Record a free-text label alongside the recipe. |
| `trunk_from` | `"auto"` | Choose an earlier run for certified ancestors. A run ID or absolute path pins one. An empty string disables cross-run reuse. |
| `retrain_from` | `""` | Train this stage and all subsequent stages in the selected behavior's chain. |
| `n_envs` | `4` | Set the number of parallel training environments. |
| `verbose` | `0` | Use `1` for progress or `2` for debugging. |
| `critic_phase` | `False` | Give the PPO critic additional phase inputs. Keep the original setting on resume. |

A new explicit ID can contain letters, digits, underscores and hyphens.
An existing ID reopens that run for the selected model, algorithm and run
tree. Include the original `run_kind` or `quick_test` when reopening a screen
or pipeline check. Use the [run ID rules](DRIVE_LAYOUT.md#run-ids) to diagnose
a collision.

### Reuse or retrain a stage

For registered models, the stage budgets and gates come from the files named in
`configs/<species>/<embodiment>/stages.toml`. The trainer checks archive loading
and measures the zero-action baseline. This baseline checks only 0° for a hold
whose certification requires six headings.

Train `hold` first. After it certifies, select `locomote` or an available
`recover` in a fresh session. The trainer automatically looks for a compatible
certified ancestor. To choose a specific run and give the new attempt a name,
replace these example IDs with yours.

```python
ADVANCED = {"run_id": "locomote_seed42", "trunk_from": "20261211_150000"}
```

To deliberately retrain the whole chain, choose a fresh `run_id` and set
`"retrain_from": "hold"`. Completed bundles are immutable. The
[behavior recipes](https://mesozoiclabs.com/docs/training/recipes) explain
certification and reuse.

The curriculum processes each stage in order.

1. **Reuse** an eligible certified stage with the expected parent and task.
2. **Judge** a finished but unjudged stage in this run before consulting the trunk. A recorded ancestor stays in its original run.
3. **Train** the requested stage when no usable result exists. A missing prerequisite stops a normal run unless you explicitly retrain it.

For registered models, `locomote` follows a heading and speed command. It mixes
forward cruises at 0.5–1 times the model's cruise speed with about 15% stationary
episodes. The initial heading is within 15° of the spawn heading. Cruise commands
ramp from a quarter of their range over two million steps. The
`command_tracking/v1` gate evaluates both cruising and stopping.

### Resume an interrupted PPO stage

If you interrupt training, the notebook leaves the last periodic checkpoint
in place and skips the final save. For a registered model, the default interval
is 100,000 steps. Work after the most recent intact checkpoint has to be
repeated. If none exists, start a new run.

Use a fresh runtime and select the original model, behavior, algorithm and
seed. Restore its training options and set `run_id` to the interrupted run.
Set `resume_stage` to the interrupted stage's ID. Copy `trunk_from` from the
run's `trunk_run.json`. Leave `retrain_from` and `run_label` empty.

```python
ADVANCED = {
    "run_id": "locomote_seed42",
    "resume_stage": "locomote",
    "trunk_from": "20261211_150000",
}
```

Select **Run all**. The trainer uses the newest intact periodic checkpoint
and matching VecNormalize file, finishes the remaining budget and judges the
stage. It rejects a changed task or recipe, a replaced trunk for recorded
ancestors and a stage that the run only reused. An intact final pair or an
existing verdict skips further training of that stage.

For a run that predates `trunk_run.json`, pin the original trunk from the
run output or the closest reused ancestor's `ancestors/<stage>/ancestor.json`.
An empty `trunk_from` is appropriate when the run trained all its own stages.
For interrupted SAC training, start a fresh run and reuse any certified
ancestors. A saved SAC policy lacks the replay buffer needed to continue in place.

Keep the checkpoint and its normalization sidecar together. If the budget is
spent and no final pair survives, start a new attempt with a fresh `run_id`.
For a [policy from an older interface](PLANT_CONTRACT.md), use the
[`widen_checkpoint` command](../environments/shared/scripts/widen_checkpoint.py)
when the change is supported. Use a fresh destination and the original seed.
The default `--max-revision-gap` is one. Set `run_id` to the new directory
name, set `trunk_from` to an empty string and select **Run all** to judge
the widened stage before consulting a trunk.

### Repair media and publish a bundle

Reopen an incomplete run with its original settings, including the target
behavior. If a judged stage lacks figures or replays, fix any renderer error
and use the repair option before publishing.

```python
ADVANCED = {"run_id": "locomote_seed42", "repair_media": True}
```

After repair, remove `repair_media`. Use the following setting to publish from
saved verdicts after a session ended before the bundle write, or to update an
incomplete run after another seed certified.

```python
ADVANCED = {"run_id": "locomote_seed42", "publish_run": True}
```

Publication rebuilds the training summary and [result bundle](RESULT_BUNDLES.md)
from the run's records. It skips training and evaluation. Every stage through
the first failed verdict must have a verdict or a recorded ancestor. Repair
and publication both refuse a completed bundle. Use only one of `resume_stage`,
`manual_node`, `repair_media` or `publish_run` at a time.

### Train one stage manually

For debugging, choose a fresh run and set `manual_node` to a stage ID. This
example trains only hold and records its verdict without advancing the chain.

```python
ADVANCED = {
    "run_id": "probe_hold",
    "run_kind": "screen",
    "manual_node": "hold",
    "manual_timesteps": 50_000,
}
```

With `manual_timesteps` omitted, the stage budget applies. To load a trusted
checkpoint, set `manual_load_path` to its stem without `.zip` and
`manual_vecnorm_path` to its matching normalization file. Set `manual_load_mode`
to `"initialize_next_stage"` for a parent handoff or `"resume_same_stage"`
for the selected stage's own checkpoint. A stage with a recorded verdict
requires a fresh attempt.

### Set the budget for an experimental PPO run

The two swimmers use a 512-decision PPO update by default. They produce
experimental evaluations and reports outside the certified curriculum.
For a longer run, set the decision count and optionally change the evaluation
and checkpoint settings.

```python
ADVANCED = {
    "decisions": 32_768,
    "checkpoint_every": 16_384,
    "eval_seeds": "9001 8006",
    "workers": 2,
    "record_forces": True,
}
```

Use distinct, nonnegative evaluation seeds, separate from the training seed.
`workers` controls parallel evaluation starts. `record_forces` adds water force
and actuator work measurements. Set `checkpoint_every` to zero to disable
intermediate checkpoints. To evaluate a trusted checkpoint on fresh starts,
keep `MODE = "train"` and supply its path with `decisions` set to zero.

```python
ADVANCED = {"checkpoint": "/absolute/path/to/policy.zip", "decisions": 0}
```

## Runtime troubleshooting

- **Checkout mismatch** — `REPO_REF` in **Set up the runtime** selects the
  Colab branch, tag or commit. Use a revision that contains the notebook
  helpers. Restart the runtime before switching revisions once imported.
- **Missing media** — Check the renderer test in setup. GPU runtimes use EGL
  and CPU runtimes use OSMesa. CPU rendering can take longer. Inspect
  `media_status.json` for a failed stage before attempting repair.
- **Local Jupyter** — Install the project with the training and visualization
  extras under `constraints.txt`. Edit the settings in the first code cell and
  run the notebook from the project checkout.

# Baseline, provenance and verification

## Scope

The workspace had no Mesozoic Labs checkout. The starting tree was a clean
clone of [kuds/mesozoic-labs](https://github.com/kuds/mesozoic-labs) main,
`64e46dacae8177a3cf6a50976501a3d6cfef1b2b`. The target
`tyrannosaurus_rex/anatomical` is the model path. There were no pending
edits, local run directories or usable trained T. rex model/normalizer pairs.
The five tracked SB3 ZIPs in `environments/shared/tests/fixtures` are
serialization and critic-phase fixtures without this plant identity.
Existing results were left in place. All new runs were local, under a
separate directory, without publication.

The Velociraptor changes were absent from the working tree and main.
The [separate RL branch](https://github.com/kuds/mesozoic-labs/commit/b8622e20ab5bb0f5b81fda48b3f415c2e9201140)
starts at the same base. The patch reuses its Gymnasium 1.0 minimum for
`Env.np_random_seed` (`780b17b5`), shared accounting, cruise warnings and
scan separation (`aecdc656`), and optional stop criteria (`baedeb65`).
It follows the matched-parent, common scoring and continuous transition
method of `b8622e20`. Earlier references on main include the plant review
`6fb44ea1`, the stance change `17b9b5a1`, statue measurements `08c04ddd`
and `425863d8`, reference walk `185b2f59` and tracking window `9784a481`.

## Comparison with the two earlier reviews

The PR is stacked on [Allosaurus #737](https://github.com/kuds/mesozoic-labs/pull/737)
at `7a9223c0`, which includes [Velociraptor #736](https://github.com/kuds/mesozoic-labs/pull/736)
through `b8622e20`. This keeps the earlier species changes out of the T. rex diff.
We reused #737's command restoration, terminal accounting, transition harness
and progress mixing. T. rex overrides only the quality calculation. The shared
default keeps its original signed velocity history for the other animals.
We reran all five live-command jobs with the restored inputs and kept the
two original command-free Hold parents and the Recover child.

The original #736 CI failed the retired-stage-name test. Its follow-up
`45e0e61d` allows a stand telemetry label and the original walk phase.
In #737 the phase moved into the shared script. This branch uses registered
families for telemetry, preserves the diagnostic labels and adds the Allosaurus
policy probes and T. rex accounting test to the SB3 job.

T. rex has a 200-step settle,
a much lower existing impact threshold, a 1.04 s reference stride and a
cruise flight cap. Its intermittent control can pass a 0.25 Hz touchdown
limit. See [the paired tests](stands.md). The tracking experiment uses
the T. rex planar error and the same 1.12 s average as its ordinary reward.
It keeps the stock tracking window across switches and scores stops instantly.
No other animal's settings were copied into T. rex.

## Identities

MuJoCo 3.10.0, Python 3.12.14, NumPy 2.5.5, Gymnasium 1.3.0, Stable-Baselines3
2.9.0 and PyTorch 2.13.0+cpu. The plant is physics r12 (`fbb083ed88d2`),
policy interface r17 (`74fd4d1843a1`), visuals r6. It has 59 observations
and 15 controls. Gravity and contact settings are unchanged.

| Stage | Task SHA-256, unchanged | Gate prefix before → after |
|---|---|---|
| Hold | `2624c86a9a0b9be7352a6170b5fa438b426842fcf2abe7f75436de78c71aac7f` | `0c960901` → `1a2fa8ca` |
| Recover | `353fc9e0b8cdc8472a0d78c60c023a49195950ffd951734d8061cc5680248cb4` | `ed56fae5` unchanged |
| Locomote | `d2f09a531010031e3a86ad4ebb31240545965527a91672b036b768ba0724b0f3` | `21c9a5fd` → `8f2c056f` |

The optional 0.25 task is `5372ec65879c961d05c9f6b62817bae37759e73559ca9f51f51e15328d33e760`.
It cannot silently resume as stock. The generated digest diff is six replaced
lines, the two gates and their PPO and SAC config views. No other task, gate
or plant digest moved. The shared tracking hook executes only on live commands.
The recovery provenance test pins its new source hash with an explanation.
Both existing Compsognathus profiles still assemble byte for byte.

## Reproduce from the repository root

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install --index-url https://download.pytorch.org/whl/cpu torch==2.13.0
uv pip install -e '.[train,test,viz]' ruff==0.17.7 mypy==2.4.1 -c constraints.txt
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
base=$(mktemp -d)
old=$(mktemp -d)
git archive 7a9223c0 environments configs pyproject.toml | tar -x -C "$base"
git archive 64e46dac environments configs pyproject.toml | tar -x -C "$old"
snapshot=environments.shared.harnesses.digest_snapshot
(cd "$base" && PYTHONPATH=. python -m "$snapshot" --block-optional-backends --check)
(cd "$base" && PYTHONPATH=. python -m "$snapshot" --block-optional-backends --exact) > "$base/before"
python -m "$snapshot" --block-optional-backends --exact > "$base/after"
diff -q "$base/before" "$base/after"
python -m "$snapshot" --block-optional-backends --check
python -m environments.shared.plant_contract --check
python -m environments.shared.scripts.assemble_recovery_profile --check
python -m environments.shared.species_catalog --check
review=docs/investigations/trex_rl
PYTHONPATH="$old" python "$review/replay_gate.py" --record > "$base/replay.json"
diff "$review/replay.json" "$base/replay.json"
python "$review/replay_gate.py"
```

In the standalone review against `64e46dac`, the 40,034 lines of
`--exact` output matched on this machine. Both SHA-256
sums were `dd76b7d7d11cf1ed325f19f3617c642d2f51065c36c451320ca694373a7a614b`.
The [six scripted records](replay.json) were captured with the clean
baseline sources. [Replay](replay_gate.py) reproduces the complete old
verdict under the recorded gate, including the undersized cruise family.
Only the three negative stop classifications change under the current gate.
For intentional regeneration use `python -m environments.shared.species_catalog`
and `python -m environments.shared.harnesses.digest_snapshot --block-optional-backends --write`.

## Test commands

Run the following Bash groups separately to reproduce the targeted checks.
These omit unrelated species training and the rest of the full CI matrix.

```bash
pytest -o addopts= --tb=short -q -ra environments/tyrannosaurus_rex/tests/ \
  environments/shared/tests/test_{task_fingerprint*,walk_stand_block,walk_command_mechanism,phase_d_command_plumbing,direction_commands,statue_constant_freshness,recovery_*,assemble_recovery_profile,mirror_kl_ppo,policy_loading}.py \
  environments/shared/tests/test_{stage_manifest,perturbation,curriculum_checkpoints,curriculum_checkpoint_archive,curriculum_policy_probe,gate_progress_resume,plant_contract_digest_snapshot}.py
pytest -o addopts= -q environments/shared/tests/test_{stance_gate_config,gait_stance_metrics,stance_gate_v2,stance_gate_v2_report,stance_heading_gate,stance_heading_report,stance_heading_judge,stance_heading_end_to_end,gate_verdict,handoff_choice,backfill_gate_verdict,run_exclusions}.py
pytest -o addopts= -q environments/shared/tests/test_{command_tracking_*,gate_schema_validation,species_catalog,warm_start_noise_scan}.py
pytest -o addopts= -q environments/shared/tests/test_{diagnostics,eval_diagnostics,curriculum_balance_telemetry,curriculum_progress_report,curriculum_early_stopping,command_tracking_charts,metrics,evaluation}.py
pytest -o addopts= -q environments/shared/tests/test_{ci_tool_pins,colab_install,behavior_checkpoint,none_stage_rollout_golden}.py
ruff check environments/ examples/ website/scripts/ notebooks/ docs/investigations/trex_rl/
ruff format --check environments/ examples/ website/scripts/ notebooks/colab_install.py docs/investigations/trex_rl/
mypy environments/ examples/ website/scripts/ notebooks/colab_install.py --ignore-missing-imports
python environments/shared/tests/notebook_cells.py
(cd website && npm ci && node_modules/.bin/tsc --noEmit && npm test && npm run build)
git diff --check
```

Run [the training script](training.md) separately to recreate the short
policies. Its output directory must be new. The section-specific commands
also regenerate the raw scripted challenges without requiring training.

## Local results on the PR branch

The exact comparison against `7a9223c0` matched all **40,034 lines** byte
for byte. Both files hashed to
`640ae705c7bcb345e0caa1b9cb295d0f334d9c1866d2dd71bf883b3c147b52b6`.
This compares the default recipes. The different hash from the original
review reflects the change in base. The 842-line generated snapshot,
plant contract, species catalog and recovery profile checks passed.
The saved historical gate replay matched the original main sources.

| Local group, in command order | Result |
|---|---|
| T. rex, shared gates, accounting, evaluations and related species | 773 passed, 6 skipped |
| Records, mirror KL, checkpoint loading, charts, progress and snapshot | 251 passed |
| Stage names, CI pins and earlier species probes | 216 passed |
| Live command identity, including pending PPO and SAC inputs | 28 passed |

Six models had no distinct stand term settings to exercise. The groups
overlap. Ruff, formatting, mypy (645 files), notebook parsing, website
type checking, 43 website tests, the build and three postbuild tests passed.
The PR workflows in this checkout target `main`. A stacked PR against
the Allosaurus branch needs local checks until it targets `main`.

```bash
pytest -o addopts= --tb=short -q -ra \
  environments/tyrannosaurus_rex/tests/test_{training_diagnostics,tracking_progress,stand_challenge,hold_review,movement_review,locomotion_walk}.py \
  environments/velociraptor_mongoliensis/tests/test_{progress_reward,walk_stop_walk}.py \
  environments/allosaurus_fragilis/tests/test_{command_incentives,reward_accounting,stand_review,walk_review}.py \
  environments/shared/tests/test_{assemble_recovery_profile,command_tracking_gate,species_catalog,warm_start_noise_scan,eval_diagnostics,evaluation,walk_stand_block,stance_gate_v2_report}.py \
  environments/shared/tests/test_command_tracking_wiring.py::TestEvidence
pytest -o addopts= --tb=short -q -ra \
  environments/shared/tests/test_{landing_records,training_artifact_names,mirror_kl_ppo,policy_loading,command_tracking_charts,curriculum_progress_report,plant_contract_digest_snapshot}.py
pytest -o addopts= --tb=short -q -ra \
  environments/shared/tests/{test_stage_manifest,test_ci_tool_pins}.py \
  environments/allosaurus_fragilis/tests/{test_policy_probes,test_command_incentives,test_stand_review,test_hold_review}.py \
  environments/velociraptor_mongoliensis/tests/test_walk_stop_walk.py
pytest -o addopts= --tb=short -q -ra \
  environments/shared/tests/test_phase_d_identity_slice.py
```

## Original review against main

Before integration with #737 the combined T. rex, task, training, command, Recover and mirror run
finished with **1,264 passed, 15 skipped and 4 expected failures**.
The focused runs overlap. Do not add their counts. The diagnostics run
passed 485 tests, the command gate and catalog checks 480, the heading
and Hold checks 486 and the noise scan 98. The workflow now explicitly
runs the T. rex accounting regression with SB3 installed. The CI pins,
Colab, progress and retired-name checks passed 71 tests together. Ruff,
mypy with the training backend, notebook parsing, the website type check,
43 website tests, the static build and three postbuild tests passed.

Early runs that overlapped edits loaded stale modules or gate keys. The
affected tests passed in fresh processes. The source pin for recovery
required the explanation above. Script controls now use `reference` and the
dashboard reads the registered command family constants to avoid using
retired stage names. No checks were disabled.

The four strict expected failures on r12 still expose physical limits
of zero control under jitter. They cover turn from spawn, motion after
3 s, settling by 2 s and post-landing slip. Six stand-block cases skip
when no distinct term settings exist. Nine pilot and eleven command-free
machine-specific replays skip on differences in Python, NumPy, CPU features
or libc. Their portable comparisons and the same-machine exact comparison
passed. No historical fixtures were regenerated in place.

"""End-to-end test of the command-line curriculum path.

Cleanup PR-A2 (docs/CLEANUP_PLAN_2026_09.md §4.5, decision D-D17) removes GCS
artifact upload from ``cli.py``, ``config.py``, ``train_base.train_curriculum``
and ``reporting/csv_output.py``.  Every other curriculum test replaces the
trainer (``test_train_base.py::TestTrainCurriculumWalksTheManifest`` mocks the
model, environments, callbacks, config writer, CSV writer and verdict writer;
``test_cli.py`` mocks ``train_curriculum`` itself), so nothing ran the path from
argv to artifacts.  These tests do: the real entry point,
``environments/shared/train.py --species <s> --embodiment <e> curriculum``, runs in a
subprocess with tiny budgets and 32-step episodes, and ``--override`` opens
the hold stage's gate so that it advances on its first evaluation.  They check
the run's on-disk contract, not learning.

The ladder is the Dibothrosuchus's: its hold stage gates on
``reward_and_length/v1``, which stage-scoped ``--override`` keys open
(``hold.curriculum.*``; velociraptor's was, until its hold moved to
``hold_quality/v2`` with physics r3, decision D-D25: the overrides that open
a reward gate are keys v2 refuses), and its locomote stage tracks a live command on
``command_tracking/v1`` (decision D-D62; its snap hunt left with decision
D-D59), which refuses those keys and is judged once, after the stage, on its
command panel: a 64-step policy on 32-step episodes settles no heading, so
the locomote stage's verdict is a recorded FAIL, the run's target, and the run still
completes.  No gate is opened for it: no bar of the kind can be.  Compsognathus's hold
node, gated by ``hold_quality/v1``, is run on its own (``--target hold``)
and judged at the overridden 32-step horizon (cleanup CU-10a):
``train_curriculum`` hands ``CurriculumCallback`` the horizon of the
overridden stage config.  Until CU-10a the callback took it from the stage
TOML that ``CurriculumManager`` re-reads (1,000 steps), so no 32-step episode
reached the horizon, none supplied an unsupported duty, and the gate could
not pass.
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("torch")
pytest.importorskip("stable_baselines3")

from environments.shared.cli import _apply_overrides  # noqa: E402
from environments.shared.config import load_all_stages  # noqa: E402
from environments.shared.curriculum.gate_schema import gate_config_sha256, gate_config_view  # noqa: E402
from environments.shared.model_id import ModelId  # noqa: E402
from environments.shared.reporting import CSV_METRIC_COLUMNS  # noqa: E402
from environments.shared.result_bundle import sha256_file  # noqa: E402
from environments.shared.stage_manifest import load_stage_manifest, stage_dirname, stage_label  # noqa: E402
from environments.shared.train_base import (  # noqa: E402
    COMMAND_TRACKING_POST_TRAINING_JUDGED_BY,
    CURRICULUM_MANAGER_JUDGED_BY,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
MODEL_ID = ModelId("dibothrosuchus_elaphros", "anatomical")
SCRIPT = REPO_ROOT / "environments" / "shared" / "train.py"
LABEL = "cli-e2e"

# The run's shape: one 64-step stage (two 32-step PPO rollouts), one evaluation
# at step 64 over 32-step episodes, one supplementary episode, and a single
# passing evaluation to advance the hold stage (the locomote stage's command_tracking/v1
# reads no consecutive passes, so the key is the hold stage's alone).
RUN_SHAPE = (
    "curriculum.timesteps=64",
    "hold.curriculum.required_consecutive=1",
    "curriculum.supplementary_episodes=1",
    "env.max_episode_steps=32",
    "ppo.n_steps=32",
    "ppo.batch_size=32",
    "ppo.n_epochs=1",
)
# The hold stage's reward_and_length/v1 criteria opened: no panel reward is below
# the rail, and no episode is too short.  Stage-scoped: the locomote stage's
# command_tracking/v1 refuses them at load (decision D-D62).
OPEN_GATES = (
    "hold.curriculum.min_avg_reward=-1000000000",
    "hold.curriculum.min_avg_episode_length=0",
)
# The compsognathus robot's hold node under hold_quality/v1 at the 32-step
# horizon (cleanup CU-10a). Only what is sized to the TOML's 1,000-step episode
# is overridden: the settling window (the TOML's 20%, 200 steps, becomes 6) and
# the reward rail (a 1,000-step return). The duty ceilings, the full-horizon
# fraction and the 40-episode panel keep the TOML's values. The robot, not the
# anatomical species, since the latter's hold moved to hold_quality/v2
# (decision D-D26); the robot trains through the unified entry point.
STANCE_MODEL_ID = ModelId("compsognathus_longipes", "robot")
STANCE_AT_32_STEPS = (
    "hold.curriculum.settle_steps=6",
    "hold.curriculum.min_avg_reward=-1000000000",
)
# The CLI flags, all real arguments of the `curriculum` subparser.
FLAGS = ("--n-envs", "1", "--seed", "0", "--eval-freq", "64", "--save-freq", "64", "--verbose", "0")

# ``-X importtime`` writes one stderr line for each module an ``import``
# statement (or ``__import__``) first loads; ``importlib.import_module`` is not
# logged. A GCS client module on it means the curriculum path reached
# cloud-upload code.
_GOOGLE_CLOUD_IMPORT = re.compile(r"^import time:.*\|\s+google\.cloud(\.|\s*$)")


def _run_cli(
    output_dir: Path, *extra: str, overrides: tuple[str, ...] = RUN_SHAPE + OPEN_GATES, model_id: ModelId = MODEL_ID
):
    """Run ``train.py --species <s> --embodiment <e> curriculum`` as a user would, and return the finished process."""
    env = dict(os.environ)
    # One thread per process: the SB3 job runs one pytest process on a
    # four-vCPU runner, and torch's default would oversubscribe it.
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    command = [
        sys.executable,
        "-X",
        "importtime",
        str(SCRIPT),
        "--species",
        model_id.species,
        "--embodiment",
        model_id.embodiment,
        "curriculum",
        *FLAGS,
        "--label",
        LABEL,
        "--output-dir",
        str(output_dir),
        *extra,
        "--override",
        *overrides,
    ]
    return subprocess.run(
        command, capture_output=True, text=True, cwd=output_dir.parent, env=env, timeout=900, check=False
    )


def _assert_succeeded(result: subprocess.CompletedProcess) -> None:
    assert result.returncode == 0, (
        f"exit {result.returncode}\n--- stdout\n{result.stdout[-4000:]}\n--- stderr\n{result.stderr[-8000:]}"
    )


def _assert_no_cloud_imports(result: subprocess.CompletedProcess) -> None:
    lines = result.stderr.splitlines()
    # The instrumentation works (otherwise the negative check below is vacuous).
    assert any(line.startswith("import time:") and "environments.shared.train_base" in line for line in lines)
    assert not [line for line in lines if _GOOGLE_CLOUD_IMPORT.search(line)]


def _expected_configs(*overrides: str, model_id: ModelId = MODEL_ID) -> dict:
    """The stage configs the run judged under: the TOMLs with the same overrides applied."""
    configs = load_all_stages(model_id)
    _apply_overrides(configs, list(overrides), model_id)
    return configs


def _read(path: Path) -> dict[str, Any]:
    record: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return record


def _rows(run_dir: Path) -> list[dict[str, str]]:
    with (run_dir / "curriculum_results.csv").open(newline="") as handle:
        return list(csv.DictReader(handle))


def _header(run_dir: Path) -> list[str]:
    with (run_dir / "curriculum_results.csv").open(newline="") as handle:
        return next(csv.reader(handle))


def _assert_checkpoints_record_the_run_seed(models: Path, run: dict[str, Any]) -> None:
    """Every SB3 archive a node saved records, in its JSON ``data`` member, the seed and environment count
    its ``stage_config.json`` run block records (decision D-D11): the model was built, or its warm start
    re-seeded, under the run's seed."""
    archives = sorted(models.glob("*.zip"))
    assert archives, models
    for archive in archives:
        with zipfile.ZipFile(archive) as opened:
            data = json.loads(opened.read("data"))
        assert (data["seed"], data["n_envs"]) == (run["seed"], run["n_envs"]), archive.name


@pytest.fixture(scope="module")
def ladder(tmp_path_factory):
    """One full CLI curriculum run (hold -> locomote), shared by the tests below."""
    run_dir = tmp_path_factory.mktemp("cli_curriculum") / "ladder"
    result = _run_cli(run_dir)
    return run_dir, result


def test_the_cli_curriculum_trains_every_advancing_stage_and_records_it(ladder):
    run_dir, result = ladder
    _assert_succeeded(result)
    _assert_no_cloud_imports(result)
    assert "Curriculum training complete!" in result.stderr

    manifest = load_stage_manifest(MODEL_ID)
    chain = [entry for entry in manifest.stages if entry in manifest.advancing_stages]
    assert [entry.reference for entry in chain] == [1, 2]
    configs = _expected_configs(*RUN_SHAPE, *OPEN_GATES)

    # The run directory: one stage directory per advancing node, the run's
    # plant identity and the stage CSV; nothing reused, nothing else written.
    assert {path.name for path in run_dir.iterdir()} == {
        stage_dirname(MODEL_ID, entry.reference) for entry in chain
    } | {
        "plant_identity.json",
        "curriculum_results.csv",
    }
    assert (run_dir / "plant_identity.json").is_file()
    assert not (run_dir / "ancestors").exists()
    # The notebook writes collected_results.csv; this path never has
    # (docs/KNOWN_ISSUES.md, Post-training artifacts item 2: CLI curriculum parity).
    assert not (run_dir / "collected_results.csv").exists()

    parent_dir = parent_verdict = None
    for entry in chain:
        stage = entry.reference
        stage_dir = run_dir / stage_dirname(MODEL_ID, stage)
        label = stage_label(stage)
        models = stage_dir / "models"

        # Per-stage records.
        for name in ("stage_config.json", "plant_identity.json", "task_fingerprint.json", "evaluations.npz"):
            assert (stage_dir / name).is_file(), f"{stage_dir.name}/{name}"
        # metrics.json is the CLI `train` subcommand's panel record
        # (train(report_metrics=True)); train_curriculum never writes it
        # (docs/KNOWN_ISSUES.md, Post-training artifacts item 2: CLI curriculum parity).
        assert not (stage_dir / "metrics.json").exists()

        # The final pair and the evaluation-selected pairs.
        for stem in (f"{label}_final", "best_model"):
            assert (models / f"{stem}.zip").is_file(), f"{stage_dir.name}/models/{stem}.zip"
            assert (models / f"{stem}_vecnorm.pkl").is_file(), f"{stage_dir.name}/models/{stem}_vecnorm.pkl"

        # The verdict (D-A5), hash-bound to the handoff pair and to the gate
        # this run judged under (D-A22): the hold stage's in-training one, the
        # locomote stage's from its post-stage command panel on the pair its gated
        # statistic chose (decisions D-D61, D-D62).
        verdict = _read(stage_dir / "gate_verdict.json")
        assert ModelId.from_record(verdict) == MODEL_ID
        assert verdict["stage"] == stage and verdict["stage_id"] == entry.id
        cur_kwargs = configs[stage]["curriculum_kwargs"]
        assert verdict["gate_sha256"] == gate_config_sha256(gate_config_view(cur_kwargs))
        if entry.id == "hold":
            assert verdict["passed"] is True and verdict["failures"] == []
            assert verdict["judged_by"] == CURRICULUM_MANAGER_JUDGED_BY
            assert verdict["gate_kind"] == "reward_and_length/v1"
            assert verdict["gate"]["thresholds"]["min_avg_reward"] == -1_000_000_000
        else:
            assert verdict["passed"] is False and verdict["failures"]
            assert verdict["judged_by"] == COMMAND_TRACKING_POST_TRAINING_JUDGED_BY
            assert verdict["gate_kind"] == "command_tracking/v1"
            assert (stage_dir / "command_tracking_report.json").is_file()
            choice = _read(models / "handoff_choice.json")
            assert verdict["checkpoint"] == f"models/{choice['selected']}.zip"
            assert verdict["checkpoint_sha256"] == choice["checkpoint_sha256"]
        checkpoint = stage_dir / verdict["checkpoint"]
        normalization = stage_dir / verdict["normalization"]
        assert checkpoint.parent == models and checkpoint.name.endswith(".zip")
        assert verdict["checkpoint_sha256"] == sha256_file(checkpoint)
        assert verdict["normalization_sha256"] == sha256_file(normalization)
        assert verdict["task_sha256"] == _read(stage_dir / "task_fingerprint.json")["task_sha256"]

        # The stage config: the recipe, the run block and the lineage.
        recorded = _read(stage_dir / "stage_config.json")
        assert ModelId.from_record(recorded) == MODEL_ID and recorded["stage"] == stage
        assert recorded["algorithm"] == "PPO"
        run = recorded["run"]
        assert (run["seed"], run["n_envs"], run["timesteps"]) == (0, 1, 64)
        assert run["label"] == LABEL
        # D-D11, as train() does: the root's model is built under the run's seed, and its children, warm-started
        # from it in this run, record that seed too (the --trunk-from test, run at another seed than its trunk,
        # tells a re-seeded warm start from one that keeps its parent's seed); the node's duration recorded (D-A15).
        _assert_checkpoints_record_the_run_seed(models, run)
        assert math.isfinite(run["duration_seconds"]) and run["duration_seconds"] > 0
        assert run["hyperparameters_sha256"].startswith("sha256:")
        assert "parent_run_id" not in run  # nothing was reused from another run
        if parent_dir is None:
            # The root loads nothing and records no lineage.
            assert "load_path" not in run and "load_mode" not in run
        else:
            # The handoff: the child entered on exactly the checkpoint its
            # parent's verdict certified (warm_start_from edge), across a
            # stage boundary.
            assert entry.warm_start_from == chain[chain.index(entry) - 1].id
            assert Path(run["load_path"]) == parent_dir / parent_verdict["checkpoint"]
            assert run["load_mode"] == "initialize_next_stage"
            assert run["parent_checkpoint_sha256"] == parent_verdict["checkpoint_sha256"]
            assert run["parent_task_sha256"] == parent_verdict["task_sha256"]
        parent_dir, parent_verdict = stage_dir, verdict

    # curriculum_results.csv: one row per trained stage, through the shared
    # writer (reporting.csv_output.write_results_csv in append mode), so the
    # header is the sorted hyperparameter columns then CSV_METRIC_COLUMNS.
    rows = _rows(run_dir)
    assert [row["stage"] for row in rows] == ["1", "2"]
    assert [row["stage_passed"] for row in rows] == ["True", "False"]
    # The CSV records the time learn() took, a part of the node's recorded duration (to 0.1 s).
    for row, entry in zip(rows, chain):
        run = _read(run_dir / stage_dirname(MODEL_ID, entry.reference) / "stage_config.json")["run"]
        assert 0 <= float(row["training_duration_seconds"]) <= run["duration_seconds"] + 0.05
    assert {
        (row["species"], row["embodiment"], row["algorithm"], row["run_dir"], row["seed"], row["n_envs"])
        for row in rows
    } == {(MODEL_ID.species, MODEL_ID.embodiment, "PPO", run_dir.name, "0", "1")}
    assert {(row["plant_species"], row["plant_embodiment"]) for row in rows} == {
        (MODEL_ID.species, MODEL_ID.embodiment)
    }
    assert rows[0]["reward_threshold"] == "-1000000000"
    header = _header(run_dir)
    assert header[-len(CSV_METRIC_COLUMNS) :] == CSV_METRIC_COLUMNS
    assert header[: -len(CSV_METRIC_COLUMNS)] == sorted(header[: -len(CSV_METRIC_COLUMNS)])


def test_a_cli_run_serves_as_the_next_runs_trunk(ladder):
    """The verdicts the CLI writes are what --trunk-from reuses (D-A5, §4.2): the
    certified ancestors are recorded under ancestors/, never trained, and only
    the target is trained here."""
    trunk, trunk_result = ladder
    _assert_succeeded(trunk_result)
    run_dir = trunk.parent / "child"
    # Another seed than the trunk's 0 (argparse keeps the last --seed): a warm start that kept its parent's
    # seed would record 0.
    result = _run_cli(run_dir, "--trunk-from", str(trunk), "--seed", "1")
    _assert_succeeded(result)
    _assert_no_cloud_imports(result)

    target_dir = stage_dirname(MODEL_ID, 2)
    assert {path.name for path in run_dir.iterdir()} == {
        "ancestors",
        target_dir,
        "plant_identity.json",
        "curriculum_results.csv",
    }
    assert sorted(path.name for path in (run_dir / "ancestors").iterdir()) == ["hold"]
    for stage_id in ("hold",):
        assert (run_dir / "ancestors" / stage_id / "ancestor.json").is_file()
        assert (run_dir / "ancestors" / stage_id / "gate_verdict.json").is_file()
        # A record, never the checkpoint.
        assert not list((run_dir / "ancestors" / stage_id).glob("*.zip"))

    parent_verdict = _read(trunk / stage_dirname(MODEL_ID, 1) / "gate_verdict.json")
    run = _read(run_dir / target_dir / "stage_config.json")["run"]
    assert run["seed"] == 1  # not the trunk's 0, so a warm start that keeps its parent's seed is caught
    assert Path(run["load_path"]) == trunk / stage_dirname(MODEL_ID, 1) / parent_verdict["checkpoint"]
    assert run["parent_checkpoint_sha256"] == parent_verdict["checkpoint_sha256"]
    assert run["parent_run_id"] == trunk.name
    # The locomote stage is judged on its command panel after the stage (decision D-D62); a 64-step policy fails it.
    verdict = _read(run_dir / target_dir / "gate_verdict.json")
    assert verdict["passed"] is False and verdict["judged_by"] == COMMAND_TRACKING_POST_TRAINING_JUDGED_BY
    # Warm-started from the other run's checkpoint (seed 0), and re-seeded under this run's seed 1 (D-D11).
    _assert_checkpoints_record_the_run_seed(run_dir / target_dir / "models", run)

    # A reused node writes no curriculum_results.csv row.
    assert [row["stage"] for row in _rows(run_dir)] == ["2"]


def test_a_failed_gate_stops_the_cli_curriculum_after_recording_it(tmp_path):
    run_dir = tmp_path / "stopped"
    closed_stance = RUN_SHAPE + OPEN_GATES + ("hold.curriculum.min_avg_reward=1000000000",)
    result = _run_cli(run_dir, overrides=closed_stance)
    # The run itself succeeds: the failure is recorded, not raised.
    _assert_succeeded(result)
    _assert_no_cloud_imports(result)
    assert "Stopping curriculum" in result.stderr

    stance_dir = stage_dirname(MODEL_ID, 1)
    assert {path.name for path in run_dir.iterdir()} == {stance_dir, "plant_identity.json", "curriculum_results.csv"}
    verdict = _read(run_dir / stance_dir / "gate_verdict.json")
    assert verdict["passed"] is False and verdict["failures"]
    assert verdict["gate"]["thresholds"]["min_avg_reward"] == 1_000_000_000
    # The pair is still saved and hash-bound, so the node can be re-judged.
    assert verdict["checkpoint_sha256"] == sha256_file(run_dir / stance_dir / verdict["checkpoint"])
    assert [(row["stage"], row["stage_passed"]) for row in _rows(run_dir)] == [("1", "False")]


def test_the_cli_curriculum_judges_a_stance_gate_at_the_overridden_horizon(tmp_path):
    """Cleanup CU-10a: a ``hold_quality/v1`` node passes at ``--override env.max_episode_steps=32``.

    Its 40 evaluation episodes end at 32 steps, short of the TOML's horizon; the
    callback must count them as full-horizon for any of them to supply a duty.
    """
    toml = load_all_stages(STANCE_MODEL_ID)[1]
    assert toml["curriculum_kwargs"]["gate_kind"] == "hold_quality/v1"
    assert toml["env_kwargs"]["max_episode_steps"] > 32  # the override shortens the TOML's horizon

    run_dir = tmp_path / "hold"
    result = _run_cli(run_dir, "--target", "hold", overrides=RUN_SHAPE + STANCE_AT_32_STEPS, model_id=STANCE_MODEL_ID)
    _assert_succeeded(result)
    _assert_no_cloud_imports(result)
    assert "Curriculum training complete!" in result.stderr

    stance_dir = run_dir / stage_dirname(STANCE_MODEL_ID, 1)
    assert {path.name for path in run_dir.iterdir()} == {
        stance_dir.name,
        "plant_identity.json",
        "curriculum_results.csv",
    }
    configs = _expected_configs(*RUN_SHAPE, *STANCE_AT_32_STEPS, model_id=STANCE_MODEL_ID)
    assert configs[1]["env_kwargs"]["max_episode_steps"] == 32
    cur_kwargs = configs[1]["curriculum_kwargs"]

    verdict = _read(stance_dir / "gate_verdict.json")
    # The manager's evaluation line (horizon fraction, duty and its bound) is
    # the diagnosis when the gate does not pass.
    evaluations = [line for line in result.stderr.splitlines() if "Stage 1 eval:" in line]
    assert verdict["passed"] is True and verdict["failures"] == [], evaluations
    assert ModelId.from_record(verdict) == STANCE_MODEL_ID
    assert verdict["stage"] == 1 and verdict["stage_id"] == "hold"
    assert verdict["judged_by"] == CURRICULUM_MANAGER_JUDGED_BY
    assert verdict["gate_kind"] == "hold_quality/v1"
    assert verdict["gate_sha256"] == gate_config_sha256(gate_config_view(cur_kwargs))
    thresholds = verdict["gate"]["thresholds"]
    assert thresholds["settle_steps"] == 6
    # Judged at the TOML's criteria, not opened ones.
    for key in ("min_full_horizon_fraction", "max_unsupported_duty", "max_unsupported_duty_ucb", "min_eval_episodes"):
        assert thresholds[key] == toml["curriculum_kwargs"][key], key
    assert verdict["checkpoint_sha256"] == sha256_file(stance_dir / verdict["checkpoint"])
    assert verdict["task_sha256"] == _read(stance_dir / "task_fingerprint.json")["task_sha256"]
    assert [(row["stage"], row["stage_passed"]) for row in _rows(run_dir)] == [("1", "True")]

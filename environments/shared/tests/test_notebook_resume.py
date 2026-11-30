"""``notebook_resume.plan_node_resume``: the SB3 notebook's RESUME cell (section 5), called directly.

The cell is one call of the function, then its own ``train_stage`` on what the plan returns; the cell itself is
executed in ``test_sb3_notebook_pins.py`` (``TestResumeCell``) and ``test_resume_record_integrity.py``. Here the
function is called with a budget and a cadence of the test's own, and the library functions it reaches when called
(``config.get_git_commit``, ``result_bundle.refuse_write_into_complete_run`` and
``result_bundle.refuse_trunk_other_than_recorded``) are replaced where a test needs to see or stop the call.
"""

from __future__ import annotations

import dataclasses
import json
import pickle
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

import pytest

from environments.shared import config, notebook_resume, result_bundle
from environments.shared.model_id import ModelId
from environments.shared.notebook_resume import NodeResume, plan_node_resume
from environments.shared.notebook_session import certification_tree
from environments.shared.stage_manifest import load_stage_manifest, stage_dirname, stage_label

COMPSOGNATHUS_LONGIPES_ROBOT = ModelId("compsognathus_longipes", "robot")
MANIFEST = load_stage_manifest(COMPSOGNATHUS_LONGIPES_ROBOT)
WALK = MANIFEST.chain_for(MANIFEST.resolve_behavior("walk").id)
BUDGET = 1_000_000
CADENCE = 100_000


def _write_pair(zip_path: Path, vecnorm_path: Path) -> None:
    """An intact checkpoint pair as the plan checks one: SB3's outer members and an unpickling sidecar."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("data", "{}")
        archive.writestr("policy.pth", b"")
    vecnorm_path.write_bytes(pickle.dumps({}))


def _models(run_dir: Path, reference: "int | str" = 2) -> Path:
    return run_dir / stage_dirname(COMPSOGNATHUS_LONGIPES_ROBOT, reference) / "models"


def _periodic(run_dir: Path, steps: int, reference: "int | str" = 2) -> Path:
    label = stage_label(reference)
    models = _models(run_dir, reference)
    _write_pair(models / f"{label}_{steps}_steps.zip", models / f"{label}_vecnormalize_{steps}_steps.pkl")
    return models / f"{label}_{steps}_steps.zip"


def _files(root: Path) -> dict[str, bytes]:
    return {str(path.relative_to(root)): path.read_bytes() for path in sorted(root.rglob("*")) if path.is_file()}


def _plan(run_dir: Path, resume_stage: "int | str" = "locomotion", **overrides: Any) -> NodeResume | None:
    """``plan_node_resume`` as the RESUME cell calls it, for a PPO walk session of the Compsognathus robot."""
    arguments: dict[str, Any] = {
        "manifest": MANIFEST,
        "chain": WALK,
        "behavior": "walk",
        "model_id": COMPSOGNATHUS_LONGIPES_ROBOT,
        "run_dir": run_dir,
        "log_base": run_dir.parents[3],
        "algorithm": "ppo",
        "budget": lambda stage: BUDGET,
        "cadence": CADENCE,
    }
    arguments.update(overrides)
    return plan_node_resume(resume_stage, **arguments)


@pytest.fixture
def run_dir(tmp_path: Path) -> Path:
    run_dir = COMPSOGNATHUS_LONGIPES_ROBOT.path(tmp_path / "logs") / "ppo" / "20261130_000000"
    run_dir.mkdir(parents=True)
    return run_dir


@pytest.fixture
def guards(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, tuple[Any, ...], dict[str, Any]]]:
    """Record the two write guards the plan calls last, through the module attributes it looks up when called."""
    calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []
    for name in ("refuse_write_into_complete_run", "refuse_trunk_other_than_recorded"):
        monkeypatch.setattr(result_bundle, name, lambda *args, name=name, **kwargs: calls.append((name, args, kwargs)))
    return calls


# ---------------------------------------------------------------------------------------------- the plan
def test_the_plan_is_frozen_and_names_the_node_the_steps_left_and_the_pair(run_dir, capsys, guards):
    checkpoint = _periodic(run_dir, 300_000)
    budgets: list[Any] = []
    plan = _plan(run_dir, 2, budget=lambda stage: budgets.append(stage) or BUDGET)
    assert plan == NodeResume(
        node=MANIFEST.resolve("locomotion"),
        stage=2,
        timesteps=700_000,
        checkpoint=checkpoint,
        vecnorm=checkpoint.with_name("stage2_vecnormalize_300000_steps.pkl"),
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        plan.timesteps = 1  # type: ignore[misc, union-attr]
    assert budgets == [2], "the budget is read once, by the node's stage reference"
    assert capsys.readouterr().out.splitlines() == [
        f"Resuming 'locomotion' (stage 2) from {_models(run_dir)}",
        f"Newest intact periodic checkpoint: {checkpoint}",
        f"Matched VecNormalize:              {checkpoint.with_name('stage2_vecnormalize_300000_steps.pkl')}",
        "Checkpoint steps: 300,000 of 1,000,000 — remaining budget: 700,000",
    ]


def test_the_two_write_guards_come_last_with_the_session_trunk_and_the_certification_tree(run_dir, guards):
    _periodic(run_dir, 300_000)
    trunk = run_dir.parent / "20261101_000000"
    plan = _plan(run_dir, "locomotion", trunk_dir=trunk)
    assert plan is not None
    entry = MANIFEST.resolve("locomotion")
    assert guards == [
        ("refuse_write_into_complete_run", (run_dir,), {"what": "Resuming 2"}),
        (
            "refuse_trunk_other_than_recorded",
            (run_dir,),
            {
                "trunk_dir": trunk,
                "log_dir": certification_tree(run_dir.parents[3], COMPSOGNATHUS_LONGIPES_ROBOT, "ppo"),
                "what": "Resuming 2",
                "resumed": entry,
            },
        ),
    ]


def test_a_run_directory_given_as_text_is_planned_the_same(run_dir, guards):
    _periodic(run_dir, 300_000)
    plan = _plan(run_dir, "locomotion")
    assert (
        plan_node_resume(
            "locomotion",
            manifest=MANIFEST,
            chain=WALK,
            behavior="walk",
            model_id=COMPSOGNATHUS_LONGIPES_ROBOT,
            run_dir=str(run_dir),
            log_base=str(run_dir.parents[3]),
            algorithm="ppo",
            budget=lambda stage: BUDGET,
            cadence=CADENCE,
        )
        == plan
    )
    assert guards[2:] == [(name, (str(run_dir),), kwargs) for name, _, kwargs in guards[:2]], (
        "the guards get the run directory as given, and the same certification tree"
    )


@pytest.mark.parametrize("held", ["verdict", "final pair"])
def test_a_finished_node_returns_none_after_one_line_and_reaches_no_guard(run_dir, capsys, guards, held):
    _periodic(run_dir, 300_000)
    stage_dir = run_dir / stage_dirname(COMPSOGNATHUS_LONGIPES_ROBOT, 2)
    if held == "verdict":
        (stage_dir / "gate_verdict.json").write_text(
            json.dumps(
                {
                    "schema": result_bundle.GATE_VERDICT_SCHEMA,
                    **COMPSOGNATHUS_LONGIPES_ROBOT.record(),
                    "passed": False,
                    "failures": ["x"],
                }
            )
        )
    else:
        _write_pair(stage_dir / "models" / "stage2_final.zip", stage_dir / "models" / "stage2_final_vecnorm.pkl")
    before = _files(run_dir)
    assert _plan(run_dir, "locomotion") is None
    [line] = capsys.readouterr().out.splitlines()
    held_text = "a gate verdict" if held == "verdict" else "its final pair stage2_final.zip"
    assert line.startswith(f"Nothing to resume: 'locomotion' already holds {held_text} in {stage_dir}")
    assert guards == [] and _files(run_dir) == before


# ---------------------------------------------------------------------------------------------- refusals, in order
def test_a_node_off_the_chain_is_refused_before_the_budget_is_read(run_dir, guards):
    def budget(stage):
        raise AssertionError("the budget is read after the chain refusals")

    with pytest.raises(RuntimeError, match=r"'recovery', which is not on the chain of behavior 'walk'"):
        _plan(run_dir, "recovery", budget=budget)
    assert guards == []


@pytest.mark.parametrize("retrain_from", ["stance", "locomotion"])
def test_a_node_retrain_from_covers_is_refused_before_the_budget_is_read(run_dir, guards, retrain_from):
    def budget(stage):
        raise AssertionError("the budget is read after the chain refusals")

    with pytest.raises(RuntimeError, match=rf"which RETRAIN_FROM \(it resolved to '{retrain_from}'\) covers"):
        _plan(run_dir, "locomotion", budget=budget, retrain_node=MANIFEST.resolve(retrain_from))
    assert guards == []


@pytest.mark.parametrize("algorithm", ["sac", "SAC"])
def test_another_algorithm_is_refused_before_anything_is_printed(run_dir, capsys, guards, algorithm):
    _periodic(run_dir, 300_000)
    with pytest.raises(RuntimeError, match=rf"ALGORITHM='{algorithm}': an interrupted SAC node cannot be continued"):
        _plan(run_dir, "locomotion", algorithm=algorithm)
    assert capsys.readouterr().out == "" and guards == []


@pytest.mark.parametrize(("cadence", "refused"), [(CADENCE, False), (CADENCE - 1, True)])
def test_a_broken_final_pair_is_resumed_over_within_the_cadence_and_refused_beyond_it(
    run_dir, capsys, guards, cadence, refused
):
    """The cadence is the argument, not a constant: 100,000 steps short of the budget is within a 100,000-step
    cadence (a final save a reclaim cut short) and beyond a 99,999-step one (an early stop)."""
    _periodic(run_dir, BUDGET - 100_000)
    (_models(run_dir) / "stage2_final.zip").write_bytes(b"truncated")
    before = _files(run_dir)
    if refused:
        with pytest.raises(RuntimeError, match=r"100,000 steps short of the 1,000,000-step budget, beyond the 99,999"):
            _plan(run_dir, 2, cadence=cadence)
        assert guards == []
    else:
        plan = _plan(run_dir, 2, cadence=cadence)
        assert plan is not None and plan.timesteps == 100_000
        assert "WARNING: the final pair of 'locomotion' is incomplete" in capsys.readouterr().out
        assert [name for name, _, _ in guards] == ["refuse_write_into_complete_run", "refuse_trunk_other_than_recorded"]
    assert _files(run_dir) == before


@pytest.mark.parametrize("final", [None, "truncated"])
def test_a_spent_budget_without_an_intact_final_pair_is_refused_before_the_guards(run_dir, guards, final):
    _periodic(run_dir, BUDGET)
    if final:
        (_models(run_dir) / "stage2_final.zip").write_bytes(b"truncated")
    lost = "was never saved" if final is None else "is incomplete"
    with pytest.raises(RuntimeError, match=rf"already covers the 1,000,000-step budget .* {lost}"):
        _plan(run_dir, 2)
    assert guards == []


def test_no_checkpoint_and_no_intact_checkpoint_are_refused_differently(run_dir, capsys, guards):
    _models(run_dir).mkdir(parents=True)
    with pytest.raises(RuntimeError, match=r"^No periodic checkpoint stage2_\*_steps\.zip in "):
        _plan(run_dir, 2)
    assert capsys.readouterr().out.splitlines()[1:] == [], "nothing is warned about"
    _periodic(run_dir, 300_000)
    (_models(run_dir) / "stage2_vecnormalize_300000_steps.pkl").unlink()
    with pytest.raises(FileNotFoundError, match=r"Skipped: stage2_300000_steps\.zip: missing matched VecNormalize"):
        _plan(run_dir, 2)
    assert "WARNING: skipping stage2_300000_steps.zip" in capsys.readouterr().out
    assert guards == []


def test_the_real_guards_refuse_a_complete_run_and_write_nothing(run_dir):
    _periodic(run_dir, 300_000)
    (run_dir / "artifact_manifest.json").write_text(json.dumps({"status": "complete"}))
    before = _files(run_dir)
    with pytest.raises(result_bundle.ResultBundleError, match=r"Resuming 2 would write into run"):
        _plan(run_dir, 2)
    assert _files(run_dir) == before


# ---------------------------------------------------------------------------------------------- warnings
def test_the_commit_the_node_recorded_is_compared_with_the_checkout_read_when_called(
    run_dir, capsys, guards, monkeypatch
):
    _periodic(run_dir, 300_000)
    stage_dir = run_dir / stage_dirname(COMPSOGNATHUS_LONGIPES_ROBOT, 2)
    (stage_dir / "stage_config.json").write_text(json.dumps({"git_commit": "e" * 40}))
    (run_dir / "provenance.json").write_text(json.dumps({"target_deliverable": "1"}))
    monkeypatch.setattr(config, "get_git_commit", lambda: "f" * 40)
    _plan(run_dir, 2)
    lines = capsys.readouterr().out.splitlines()
    assert lines[1].startswith("WARNING: this run's provenance.json records the target deliverable '1', and ")
    assert lines[2].startswith(f"WARNING: 'locomotion' recorded git_commit {'e' * 40} in its stage_config.json")
    assert lines[2].endswith("this notebook needs a commit that has environments/shared/notebook_session.py.")
    assert lines[3].startswith("Newest intact periodic checkpoint: ")
    monkeypatch.setattr(config, "get_git_commit", lambda: "e" * 40)
    (run_dir / "provenance.json").unlink()
    _plan(run_dir, 2)
    assert "WARNING" not in capsys.readouterr().out


# ---------------------------------------------------------------------------------------------- the module
def test_the_module_imports_without_stable_baselines3_torch_or_colab():
    """The RESUME cell imports the module in a runtime whose SB3 the setup cell checked; importing it must not need
    one: nothing here trains or loads a policy."""
    blocked = ("stable_baselines3", "torch", "google", "google.colab", "IPython")
    code = (
        "import sys\n"
        + "".join(f"sys.modules[{name!r}] = None\n" for name in blocked)
        + "import environments.shared.notebook_resume as module\n"
        + "assert callable(module.plan_node_resume)\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=Path(__file__).resolve().parents[3])
    assert notebook_resume.NodeResume.__dataclass_params__.frozen  # type: ignore[attr-defined]

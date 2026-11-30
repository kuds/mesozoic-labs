"""The SB3 notebook's session library: ``notebook_session``, ``notebook_runtime.place_log_base``,
``reporting.run_index.print_index_head`` and the explicit ``RUN_ID`` rules of ``run_tree``.

The storage and resolve cells are a few calls of these functions; the cells themselves are executed in
``test_run_id_rules.py``, ``test_screen_run_tree.py``, ``test_write_guards.py`` and ``test_sb3_notebook_pins.py``.
Here each function is called directly, with the library functions it reaches at call time
(``result_bundle.initialize_result_bundle``, ``plant_contract.current_plant_identity``, ``ancestors.select_trunk``)
replaced where a test needs to see or stop the call.
"""

from __future__ import annotations

import dataclasses
import json
import re
import sys
import types
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from environments.shared import notebook_runtime, notebook_session
from environments.shared.model_id import ModelId
from environments.shared.reporting.run_index import print_index_head
from environments.shared.run_tree import (
    RunIdNamesake,
    RunModel,
    new_run_id_characters_ok,
    new_run_id_start_ok,
    refuse_run_id_of_another_model,
    run_id_namesakes,
)
from environments.shared.species_names import model_display_name, model_ids
from environments.shared.stage_manifest import RECIPE_STATUS_LEGEND, RECIPE_STATUSES, load_stage_manifest

MODEL_IDS = model_ids()
TYRANNOSAURUS_REX = ModelId("tyrannosaurus_rex", "anatomical")
VELOCIRAPTOR_MONGOLIENSIS = ModelId("velociraptor_mongoliensis", "anatomical")
COMPSOGNATHUS_LONGIPES_ROBOT = ModelId("compsognathus_longipes", "robot")
PPO_TREES = "ppo/, ppo_screen/ and ppo_quick_test/"
CERTIFY_KNOBS = 'RUN_KIND = "certify" and QUICK_TEST = False'


def _model(model_id: ModelId, log_base: Path) -> RunModel:
    return RunModel(model_id.species, model_id.embodiment, model_display_name(model_id), model_id.path(log_base))


def _run(log_base: Path, model_id: ModelId, tree: str, run_id: str) -> Path:
    run_dir = model_id.path(log_base) / tree / run_id
    run_dir.mkdir(parents=True)
    return run_dir


def _rules(log_base: Path, run_id: str, *, model_id: ModelId = VELOCIRAPTOR_MONGOLIENSIS, tree: str = "ppo") -> None:
    """``refuse_run_id_of_another_model`` as the storage cell calls it, for a PPO session of *model_id* in *tree*."""
    models = [
        _model(model_id, log_base),
        _model(TYRANNOSAURUS_REX, log_base),
        _model(COMPSOGNATHUS_LONGIPES_ROBOT, log_base),
    ]
    refuse_run_id_of_another_model(
        run_id,
        model=models[0],
        algorithm="ppo",
        run_dir=model_id.path(log_base) / tree / run_id,
        namesakes=run_id_namesakes(run_id, models=models, algorithm="ppo"),
    )


# ---------------------------------------------------------------------------------------------- run_tree: the rules
def test_run_tree_stays_standard_library_only():
    """The rules take the models' names and directories as arguments, so ``run_tree`` imports nothing of the project:
    the Drive summary and the run index import it without the environments."""
    import ast
    import inspect

    from environments.shared import run_tree

    tree = ast.parse(inspect.getsource(run_tree))
    imported = {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    imported |= {node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    assert all(node.level == 0 for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)), "no relative import"
    assert {name for name in imported if name.split(".")[0] not in sys.stdlib_module_names} == set(), imported


@pytest.mark.parametrize(
    ("run_id", "characters", "start"),
    [
        ("stance6_r10LTSB_s60", True, True),
        ("20260924_120000", True, True),
        ("A1", True, True),
        ("pilot-4", True, True),
        ("-s42", True, False),
        ("_s42", True, False),
        ("café_s42", False, True),
        ("stance screen LTSB s52", False, True),
        ("a\n", False, True),
        ("", False, False),
    ],
)
def test_a_new_id_is_ascii_letters_digits_underscores_and_hyphens_starting_with_a_letter_or_digit(
    run_id, characters, start
):
    assert new_run_id_characters_ok(run_id) is characters
    assert new_run_id_start_ok(run_id) is start


def test_namesakes_are_found_in_every_models_trees_for_both_algorithms_in_order(tmp_path):
    for model_id, tree in (
        (VELOCIRAPTOR_MONGOLIENSIS, "sac_screen"),
        (VELOCIRAPTOR_MONGOLIENSIS, "ppo"),
        (TYRANNOSAURUS_REX, "ppo_quick_test"),
        (TYRANNOSAURUS_REX, "sac"),
    ):
        _run(tmp_path, model_id, tree, "x_s42")
    session = _model(VELOCIRAPTOR_MONGOLIENSIS, tmp_path)
    other = _model(TYRANNOSAURUS_REX, tmp_path)
    found = run_id_namesakes("x_s42", models=[session, other, session], algorithm="PPO")
    assert [(namesake.model, namesake.path.parent.name, namesake.algorithm) for namesake in found] == [
        (session, "ppo", "ppo"),
        (session, "sac_screen", "sac"),
        (other, "ppo_quick_test", "ppo"),
        (other, "sac", "sac"),
    ]
    assert (
        found[3].reach
        == f"SPECIES = 'tyrannosaurus_rex', EMBODIMENT = 'anatomical', ALGORITHM = 'sac', {CERTIFY_KNOBS}"
    )
    assert found[2].named() == (
        f"{found[2].path}, a run of Tyrannosaurus rex (Anatomical) (reached with SPECIES = 'tyrannosaurus_rex', "
        "EMBODIMENT = 'anatomical', ALGORITHM = 'ppo', QUICK_TEST = True)"
    )
    assert run_id_namesakes("", models=[session], algorithm="ppo") == []
    assert isinstance(found[0], RunIdNamesake)


def test_the_memo_a_fresh_id_and_a_run_of_this_model_alone_pass(tmp_path):
    _rules(tmp_path, "")
    _rules(tmp_path, "brand_new_s42")
    _run(tmp_path, VELOCIRAPTOR_MONGOLIENSIS, "ppo", "mine_s42")
    _run(tmp_path, VELOCIRAPTOR_MONGOLIENSIS, "sac", "mine_s42")
    _rules(tmp_path, "mine_s42")  # re-entered: only this model's runs have the id
    _run(tmp_path, VELOCIRAPTOR_MONGOLIENSIS, "sac", "sac_only_s42")
    _rules(tmp_path, "sac_only_s42")  # new in ppo/: only this model's SAC run has it
    assert not (VELOCIRAPTOR_MONGOLIENSIS.path(tmp_path) / "ppo" / "sac_only_s42").exists(), "the rules write nothing"


def test_another_models_run_in_this_algorithms_trees_refuses_a_new_id_with_the_message_as_before(tmp_path):
    """The refusal of decision D-D75 (1), byte for byte as the storage cell wrote it."""
    other = _run(tmp_path, TYRANNOSAURUS_REX, "ppo", "stance6_r10LTSB_s60")
    with pytest.raises(ValueError) as refusal:
        _rules(tmp_path, "stance6_r10LTSB_s60")
    assert str(refusal.value) == (
        f"RUN_ID='stance6_r10LTSB_s60' names no run of Velociraptor mongoliensis (Anatomical) in its {PPO_TREES} "
        f"trees under {VELOCIRAPTOR_MONGOLIENSIS.path(tmp_path)}, but it names {other}, a run of Tyrannosaurus rex "
        "(Anatomical) (reached with SPECIES = 'tyrannosaurus_rex', EMBODIMENT = 'anatomical', ALGORITHM = 'ppo', "
        f"{CERTIFY_KNOBS}). SPECIES and EMBODIMENT select the model, never RUN_ID: to re-enter or resume one of those "
        "runs, set the knobs named to match it in the configuration cell and run it and this cell again; to start a "
        "new run of Velociraptor mongoliensis (Anatomical), choose a RUN_ID that no model uses. Nothing has been "
        "written."
    )


def test_rule_a_another_models_run_under_the_other_algorithm_refuses_a_new_id(tmp_path):
    other = _run(tmp_path, COMPSOGNATHUS_LONGIPES_ROBOT, "sac_screen", "robot_pilot_s42")
    with pytest.raises(ValueError, match=r"names no run of Velociraptor mongoliensis \(Anatomical\) in its") as refusal:
        _rules(tmp_path, "robot_pilot_s42")
    assert (
        f"but it names {other}, a run of Compsognathus longipes (Robot) (reached with SPECIES = "
        "'compsognathus_longipes', EMBODIMENT = 'robot', ALGORITHM = 'sac', RUN_KIND = \"screen\" and QUICK_TEST = "
        "False)."
    ) in str(refusal.value)


@pytest.mark.parametrize(("tree", "trunk_from"), [("ppo", "x_s42"), ("ppo_screen", "../ppo_screen/x_s42")])
def test_rule_b_a_run_of_this_model_is_not_re_entered_while_another_models_run_has_its_id(tmp_path, tree, trunk_from):
    own = _run(tmp_path, VELOCIRAPTOR_MONGOLIENSIS, tree, "x_s42")
    own_sac = _run(tmp_path, VELOCIRAPTOR_MONGOLIENSIS, "sac", "x_s42")
    other = _run(tmp_path, TYRANNOSAURUS_REX, "sac_quick_test", "x_s42")
    with pytest.raises(ValueError) as refusal:
        _rules(tmp_path, "x_s42", tree=tree)
    assert str(refusal.value) == (
        f"RUN_ID='x_s42' names {own}, a run of Velociraptor mongoliensis (Anatomical), and also {own_sac}, a run of "
        "Velociraptor mongoliensis (Anatomical) (reached with SPECIES = 'velociraptor_mongoliensis', EMBODIMENT = "
        f"'anatomical', ALGORITHM = 'sac', {CERTIFY_KNOBS}); {other}, a run of Tyrannosaurus rex (Anatomical) (reached "
        "with SPECIES = 'tyrannosaurus_rex', EMBODIMENT = 'anatomical', ALGORITHM = 'sac', QUICK_TEST = True). "
        "SPECIES and EMBODIMENT select the model, never RUN_ID, so a run is not re-entered while a run of another "
        "model has its id: to carry on with this run's work, start a new run of Velociraptor mongoliensis "
        f"(Anatomical) with a RUN_ID that no model uses and TRUNK_FROM = {trunk_from!r} (the chain loop reuses that "
        "run's certified nodes). Nothing has been written."
    )


def test_rule_c_a_new_id_of_other_characters_is_refused_as_before_and_a_run_with_them_is_re_entered(tmp_path):
    with pytest.raises(ValueError) as refusal:
        _rules(tmp_path, "stance5.LTSB")
    ppo = VELOCIRAPTOR_MONGOLIENSIS.path(tmp_path) / "ppo"
    assert str(refusal.value) == (
        f"RUN_ID='stance5.LTSB' names no run of this model in its {PPO_TREES} trees, and a new RUN_ID may use only "
        "letters (A-Z, a-z), digits (0-9), '_' and '-'; only a run that "
        f"already exists under {ppo} is re-entered whatever its characters. Choose a new RUN_ID of only those "
        "characters (such as 'stance5_LTSB'), or set the knobs that reach the run you mean. Nothing has been written."
    )
    with pytest.raises(ValueError, match=r"\(such as 'a_b'\)"):
        _rules(tmp_path, "-a.b")  # the characters first; the id offered passes the first-character rule too
    _run(tmp_path, VELOCIRAPTOR_MONGOLIENSIS, "ppo", "stance screen LTSB s52")
    _rules(tmp_path, "stance screen LTSB s52")


def test_rule_d_a_new_id_starts_with_a_letter_or_digit_and_a_run_that_does_not_is_re_entered(tmp_path):
    sac = _run(tmp_path, VELOCIRAPTOR_MONGOLIENSIS, "sac", "-s42")
    with pytest.raises(ValueError) as refusal:
        _rules(tmp_path, "-s42")
    ppo = VELOCIRAPTOR_MONGOLIENSIS.path(tmp_path) / "ppo"
    assert str(refusal.value) == (
        f"RUN_ID='-s42' names no run of this model in its {PPO_TREES} trees, and a new RUN_ID starts with a letter "
        f"(A-Z, a-z) or a digit (0-9); only a run that already exists under {ppo} is re-entered whatever its first "
        f"character. It names {sac}, a run of Velociraptor mongoliensis (Anatomical) (reached with SPECIES = "
        f"'velociraptor_mongoliensis', EMBODIMENT = 'anatomical', ALGORITHM = 'sac', {CERTIFY_KNOBS}). Choose a new "
        "RUN_ID that starts with a letter or a digit (such as 's42'), or set the knobs that reach the run you mean. "
        "Nothing has been written."
    )
    with pytest.raises(ValueError, match=r"starts with a letter or a digit, or set the knobs"):
        _rules(tmp_path, "__")  # nothing is left to offer
    _run(tmp_path, VELOCIRAPTOR_MONGOLIENSIS, "ppo", "-s42")
    _rules(tmp_path, "-s42")


# ---------------------------------------------------------------------------------------------- resolve_run_dir
class _Clock:
    def __init__(self) -> None:
        self.ticks = 0

    def __call__(self) -> datetime:
        self.ticks += 1
        return datetime(2026, 1, 1, 0, 0, self.ticks)


def _resolve(log_base: Path, run_id: str = "", **overrides: Any) -> tuple[str, Path]:
    kwargs: dict[str, Any] = {
        "log_base": log_base,
        "model_id": TYRANNOSAURUS_REX,
        "algorithm": "ppo",
        "run_kind": "certify",
        "quick_test": False,
        "trunk_from": "",
        "seed": 42,
        "active_run_dir": None,
        "active_run_id": "",
        "now": _Clock(),
        **overrides,
    }
    return notebook_session.resolve_run_dir(run_id, **kwargs)


def test_resolve_run_dir_mints_keeps_and_overrides_the_run_and_creates_nothing(tmp_path, capsys):
    ppo = TYRANNOSAURUS_REX.path(tmp_path) / "ppo"
    run_id, run_dir = _resolve(tmp_path)
    assert (run_id, run_dir) == ("20260101_000001", ppo / "20260101_000001")
    assert not tmp_path.joinpath("tyrannosaurus_rex").exists(), "the caller creates the run directory"
    assert capsys.readouterr().out == f"Run directory: {run_dir} (new run)\n"
    # The memo keeps the run in its own tree, and only there.
    assert _resolve(tmp_path, active_run_dir=run_dir, active_run_id=run_id) == (run_id, run_dir)
    quick = _resolve(tmp_path, quick_test=True, active_run_dir=run_dir, active_run_id=run_id)
    assert quick == ("20260101_000001", TYRANNOSAURUS_REX.path(tmp_path) / "ppo_quick_test" / "20260101_000001")
    # An explicit id wins over the memo.
    assert _resolve(tmp_path, "pilot_s42", active_run_dir=run_dir, active_run_id=run_id) == (
        "pilot_s42",
        ppo / "pilot_s42",
    )


@pytest.mark.parametrize("run_id", ["..", ".", "a/b", " x", "x "])
def test_resolve_run_dir_refuses_what_is_no_run_id(tmp_path, run_id):
    with pytest.raises(
        ValueError, match=rf"RUN_ID={re.escape(repr(run_id))} is not a run id: it names a run directory"
    ):
        _resolve(tmp_path, run_id)
    assert not tmp_path.joinpath("tyrannosaurus_rex").exists()


def test_resolve_run_dir_checks_the_seed_on_the_resolved_directory_at_call_time(tmp_path, monkeypatch):
    from environments.shared import result_bundle

    checked: list = []
    monkeypatch.setattr(
        result_bundle, "refuse_widened_seed_mismatch", lambda run_dir, *, seed: checked.append((run_dir, seed))
    )
    _, run_dir = _resolve(tmp_path, "pilot_s42", seed=44)
    assert checked == [(run_dir, 44)]


def test_resolve_run_dir_prints_the_banner_for_an_explicit_id(tmp_path, capsys):
    run_dir = _run(tmp_path, TYRANNOSAURUS_REX, "ppo", "-s42")
    (run_dir / "01_stance").mkdir()
    own_sac = _run(tmp_path, TYRANNOSAURUS_REX, "sac", "-s42")
    _resolve(tmp_path, "-s42")
    assert capsys.readouterr().out == "\n".join(
        [
            "",
            "!" * 72,
            "RUN_ID '-s42' RE-ENTERS the existing run of Tyrannosaurus rex (Anatomical): species tyrannosaurus_rex, "
            "embodiment anatomical, algorithm PPO, run tree ppo/ (certification).",
            "Note: this id starts with a character a new RUN_ID may not start with (only a letter or a digit); it is "
            "re-entered because this tree already holds that run.",
            f"Note: {own_sac}, a run of Tyrannosaurus rex (Anatomical), has this id too (reached with SPECIES = "
            f"'tyrannosaurus_rex', EMBODIMENT = 'anatomical', ALGORITHM = 'sac', {CERTIFY_KNOBS}).",
            "SPECIES and EMBODIMENT select the model, never RUN_ID: stop here if this is not the run the id is meant for.",
            "!" * 72,
            f"Run directory: {run_dir} (re-entering run '-s42': holds 01_stance; bundle status none)",
            "",
        ]
    )


# ---------------------------------------------------------------------------------------------- the provenance
def test_initialize_session_provenance_records_the_seeds_plant_and_run_through_the_library(tmp_path, monkeypatch):
    from environments.shared import plant_contract, result_bundle
    from environments.shared.constants import PUBLICATION_SEED_START
    from environments.shared.train_base import eval_env_seed

    identity = types.SimpleNamespace(to_dict=lambda: {"plant": "test"})
    monkeypatch.setattr(plant_contract, "current_plant_identity", lambda model_id: identity)
    calls: list = []

    def initialize(directory, **kwargs):
        calls.append((directory, kwargs))
        return directory / "provenance.json"

    monkeypatch.setattr(result_bundle, "initialize_result_bundle", initialize)
    recorded = notebook_session.initialize_session_provenance(
        tmp_path / "r",
        run_id="r",
        model_id=TYRANNOSAURUS_REX,
        algorithm="ppo",
        seed=7,
        n_envs=4,
        in_colab=True,
        repository_root=tmp_path,
    )
    assert recorded == (eval_env_seed(7), 3007, "Google Colab", identity, tmp_path / "r" / "provenance.json")
    assert recorded.checkpoint_selection_seed == 1007 and recorded.provenance_path == tmp_path / "r" / "provenance.json"
    [(directory, kwargs)] = calls
    assert directory == tmp_path / "r"
    assert kwargs == {
        "model_id": TYRANNOSAURUS_REX,
        "algorithm": "ppo",
        "backend": "stable-baselines3",
        "seed": 7,
        "evaluation_seeds": [1007, 3007],
        "seed_roles": {
            "training": 7,
            "checkpoint_selection_evaluation": 1007,
            "publication_evaluation": 3007,
            "certification_panel": PUBLICATION_SEED_START,
        },
        "evaluation_episodes": 30,
        "parallel_envs": 4,
        "hardware": "Google Colab",
        "plant_identity": {"plant": "test"},
        "run_id": "r",
        "repository_root": tmp_path,
    }
    local = notebook_session.initialize_session_provenance(
        tmp_path / "r",
        run_id="r",
        model_id=TYRANNOSAURUS_REX,
        algorithm="ppo",
        seed=7,
        n_envs=4,
        in_colab=False,
        repository_root=tmp_path,
    )
    assert local.hardware_label == "local"


# ---------------------------------------------------------------------------------------------- TRUNK_FROM
def _provenance_run(run_dir: Path, model_id: ModelId = TYRANNOSAURUS_REX, algorithm: str = "PPO") -> Path:
    run_dir.mkdir(parents=True)
    (run_dir / "provenance.json").write_text(
        json.dumps(
            {**model_id.record(), "algorithm": algorithm, "backend": "stable-baselines3", "run_id": run_dir.name}
        ),
        encoding="utf-8",
    )
    return run_dir


def _trunk(log_base: Path, trunk_from: str, run_id: str = "20261001_000000") -> "tuple[Path | None, bool]":
    run_dir = TYRANNOSAURUS_REX.path(log_base) / "ppo" / run_id
    return notebook_session.resolve_trunk_from(
        trunk_from, log_base=log_base, model_id=TYRANNOSAURUS_REX, algorithm="PPO", run_dir=run_dir, run_id=run_id
    )


def test_resolve_trunk_from_resolves_an_id_a_relative_path_and_an_absolute_path(tmp_path, capsys):
    trunk = _provenance_run(TYRANNOSAURUS_REX.path(tmp_path) / "ppo" / "20260921_000000")
    screen = _provenance_run(TYRANNOSAURUS_REX.path(tmp_path) / "ppo_screen" / "pilot3")
    assert _trunk(tmp_path, trunk.name) == (trunk, False)
    assert capsys.readouterr().out == f"Trunk run:     {trunk} (run_id '20260921_000000')\n"
    assert _trunk(tmp_path, "../ppo_screen/pilot3") == (screen, False)
    assert _trunk(tmp_path, str(trunk)) == (trunk, False)
    assert _trunk(tmp_path, "") == (None, False) and _trunk(tmp_path, "auto") == (None, True)


def test_resolve_trunk_from_refuses_this_run_a_run_without_provenance_and_another_identity(tmp_path):
    own = _provenance_run(TYRANNOSAURUS_REX.path(tmp_path) / "ppo" / "20261001_000000")
    with pytest.raises(
        RuntimeError, match=r"is the run RUN_ID resolved to \('20261001_000000'\); a trunk is an EARLIER"
    ):
        _trunk(tmp_path, own.name)
    _provenance_run(TYRANNOSAURUS_REX.path(tmp_path) / "ppo_screen" / "pilot3")
    with pytest.raises(
        RuntimeError, match=r"(?s)is not a run with a provenance\.json.*pilot3 has that id, a screen run"
    ):
        _trunk(tmp_path, "pilot3")
    _provenance_run(TYRANNOSAURUS_REX.path(tmp_path) / "ppo" / "sac_run", algorithm="SAC")
    with pytest.raises(
        RuntimeError, match=r"was trained as .*'algorithm': 'SAC'.* the same model .*algorithm and backend"
    ):
        _trunk(tmp_path, "sac_run")
    _provenance_run(TYRANNOSAURUS_REX.path(tmp_path) / "ppo" / "other_model", model_id=VELOCIRAPTOR_MONGOLIENSIS)
    with pytest.raises(RuntimeError, match=r"'species': 'velociraptor_mongoliensis'"):
        _trunk(tmp_path, "other_model")


# ---------------------------------------------------------------------------------------------- the chain
class _ProbeEnv:
    """An environment class whose spaces the resolve cell prints; it records that it was closed."""

    closed: list = []

    def __init__(self) -> None:
        self.observation_space = types.SimpleNamespace(shape=(3,))
        self.action_space = types.SimpleNamespace(shape=(2,))
        self.model = types.SimpleNamespace(nu=2)

    def close(self) -> None:
        _ProbeEnv.closed.append(True)


def _configs(model_id: ModelId) -> dict:
    from environments.shared.config import load_all_stages

    return load_all_stages(model_id)


def test_resolve_chain_resolves_the_behavior_writes_the_critic_phase_and_prints_the_chain(capsys):
    configs = _configs(VELOCIRAPTOR_MONGOLIENSIS)
    manifest = load_stage_manifest(VELOCIRAPTOR_MONGOLIENSIS)
    _ProbeEnv.closed.clear()
    resolved = notebook_session.resolve_chain(
        VELOCIRAPTOR_MONGOLIENSIS,
        configs,
        behavior="walk",
        retrain_from="stance",
        critic_phase=True,
        env_class=_ProbeEnv,
    )
    assert resolved == (
        manifest,
        manifest.resolve("locomotion"),
        manifest.chain_for("locomotion"),
        manifest.resolve("stance"),
    )
    assert resolved.chain is not None and _ProbeEnv.closed == [True]
    for node in resolved.chain:
        assert configs[node.reference]["ppo_kwargs"]["critic_phase"] is True
    out = capsys.readouterr().out
    assert out.startswith(
        "Critic phase on: [ppo] critic_phase = true on ['stance', 'locomotion']\n"
        "Model: Velociraptor mongoliensis (Anatomical)\nEnvironment: _ProbeEnv\nObservation space: (3,)\n"
        "Action space: (2,)\nNumber of actuators: 2\n\n"
        "Behavior 'walk' -> deliverable 'locomotion'; chain: stance -> locomotion\n"
        "RETRAIN_FROM 'stance': it and every node below it train here (no reuse)\n"
    )
    # The whole table, each node's status from the manifest; RETRAIN_FROM = "stance" trains both nodes here, so each
    # gets the notice its status calls for (the committed labels are the maintainer's to change).
    stance, walk = manifest.resolve("stance"), manifest.resolve("locomotion")
    notices = "".join(
        f"\n{notice}\n"
        for notice in (notebook_session.recipe_status_notice(stance), notebook_session.recipe_status_notice(walk))
        if notice is not None
    )
    assert out.endswith(
        "RETRAIN_FROM 'stance': it and every node below it train here (no reuse)\n\n"
        "   #  id           name                           parent       recipe   deliverable  status  gate\n"
        f"*  1  stance       Stance                         -            stance   yes          {stance.status:<7} "
        "stance_quality_heading/v1\n"
        f"*  2  locomotion   Locomotion                     stance       walk     yes          {walk.status:<7} "
        "command_tracking/v1\n"
        "  (* = on this behavior's chain)\n"
        f"  ({RECIPE_STATUS_LEGEND})\n" + notices
    )
    assert walk.status in RECIPE_STATUSES and stance.status in RECIPE_STATUSES


def _labelled(model_id: ModelId, monkeypatch: pytest.MonkeyPatch, **labels: "tuple[str, str, str | None] | None"):
    """*model_id*'s committed manifest with each node id in *labels* given ``(status, reason, doc)`` (None: no
    status), served to ``resolve_chain`` in place of the committed one."""
    from environments.shared import stage_manifest

    committed = load_stage_manifest(model_id)
    stages = []
    for entry in committed.stages:
        status, reason, doc = labels.get(entry.id) or (None, None, None)
        stages.append(dataclasses.replace(entry, status=status, status_reason=reason, status_doc=doc))
    manifest = dataclasses.replace(committed, stages=tuple(stages))
    monkeypatch.setattr(stage_manifest, "load_stage_manifest", lambda asked: manifest if asked == model_id else None)
    return manifest


def _resolve_behavior(model_id: ModelId, behavior: str, retrain_from: str = "") -> "notebook_session.ResolvedChain":
    return notebook_session.resolve_chain(
        model_id,
        _configs(model_id),
        behavior=behavior,
        retrain_from=retrain_from,
        critic_phase=False,
        env_class=_ProbeEnv,
    )


HELD = ("held", "Waits on a named change.", "docs/NEXT_STEPS.md#3-recommended-training-sessions")
PILOT = ("pilot", "Its bars are provisional.", None)
TUNED = ("tuned", "Settled.", "docs/NEXT_STEPS.md")


def test_resolve_chain_prints_each_status_and_warns_before_a_held_node_trains_without_refusing(monkeypatch, capsys):
    manifest = _labelled(TYRANNOSAURUS_REX, monkeypatch, stance=TUNED, recovery=HELD, locomotion=PILOT)
    resolved = _resolve_behavior(TYRANNOSAURUS_REX, "recover")
    assert resolved.target == manifest.resolve("recovery") and resolved.chain == manifest.chain_for("recovery")
    out = capsys.readouterr().out
    table = out[out.index("   #  id") :]
    assert table == (
        "   #  id           name                           parent       recipe   deliverable  status  gate\n"
        "*  1  stance       Stance                         -            stance   yes          tuned   "
        "stance_quality_heading/v1\n"
        "*  2  recovery     Recovery                       stance       recover  yes          held    "
        "recovery_quality/v1\n"
        "   3  locomotion   Locomotion                     stance       walk     yes          pilot   "
        "command_tracking/v1\n"
        "  (* = on this behavior's chain)\n"
        "  (status: tuned = settled, trains to certify; pilot = provisional, a result may need retraining; "
        "held = waits on a named change, not trained for a result)\n"
        "\n"
        "WARNING: this session trains 'recovery', whose recipe is held. Waits on a named change. See "
        "docs/NEXT_STEPS.md#3-recommended-training-sessions. A held recipe is not trained for a result: treat this "
        "run as a trial. This is a warning, not a refusal.\n"
    )


def test_a_held_ancestor_is_warned_of_only_when_retrain_from_trains_it_here(monkeypatch, capsys):
    """One behavior a session: a reused ancestor shows its status in the table and gets no warning; one that
    RETRAIN_FROM covers trains here, and is warned of before the target, in chain order."""
    _labelled(TYRANNOSAURUS_REX, monkeypatch, stance=HELD, recovery=PILOT, locomotion=TUNED)
    _resolve_behavior(TYRANNOSAURUS_REX, "walk")
    out = capsys.readouterr().out
    assert "*  1  stance       Stance                         -            stance   yes          held    " in out
    assert "WARNING" not in out and "Note:" not in out, "the tuned walk trains; the held stance is reused"
    _resolve_behavior(TYRANNOSAURUS_REX, "recover", retrain_from="stance")
    out = capsys.readouterr().out
    warning, note = out.index("WARNING: this session trains 'stance'"), out.index("Note: 'recovery' is a pilot")
    assert out.index("(* = on this behavior's chain)") < warning < note
    assert out.count("WARNING") == 1 and out.count("Note:") == 1, "locomotion is off the chain"


def test_a_node_without_a_status_shows_a_dash_and_gets_no_notice(monkeypatch, capsys):
    _labelled(VELOCIRAPTOR_MONGOLIENSIS, monkeypatch)
    _resolve_behavior(VELOCIRAPTOR_MONGOLIENSIS, "walk", retrain_from="stance")
    out = capsys.readouterr().out
    assert "*  1  stance       Stance                         -            stance   yes          -       " in out
    assert "*  2  locomotion   Locomotion                     stance       walk     yes          -       " in out
    assert out.endswith(f"  (* = on this behavior's chain)\n  ({RECIPE_STATUS_LEGEND})\n")


def test_recipe_status_notice_warns_of_a_held_recipe_notes_a_pilot_and_says_nothing_of_a_tuned_one():
    entry = load_stage_manifest(VELOCIRAPTOR_MONGOLIENSIS).resolve("locomotion")

    def notice(label: "tuple[str, str, str | None] | None") -> "str | None":
        status, reason, doc = label or (None, None, None)
        labelled = dataclasses.replace(entry, status=status, status_reason=reason, status_doc=doc)
        return notebook_session.recipe_status_notice(labelled)

    assert notice(HELD) == (
        "WARNING: this session trains 'locomotion', whose recipe is held. Waits on a named change. See "
        "docs/NEXT_STEPS.md#3-recommended-training-sessions. A held recipe is not trained for a result: treat this run "
        "as a trial. This is a warning, not a refusal."
    )
    assert notice(("held", "Waits.", None)) == (
        "WARNING: this session trains 'locomotion', whose recipe is held. Waits. A held recipe is not trained for a "
        "result: treat this run as a trial. This is a warning, not a refusal."
    )
    assert notice(PILOT) == (
        "Note: 'locomotion' is a pilot recipe. Its bars are provisional. It trains, but a result may need retraining."
    )
    assert notice(TUNED) is None and notice(None) is None


@pytest.mark.parametrize("model_id", MODEL_IDS, ids=lambda m: f"{m.species}-{m.embodiment}")
def test_every_committed_held_target_is_warned_of_with_its_reason_and_doc(model_id, capsys):
    """Executed on the committed manifests: each behavior's target prints its committed status's notice."""
    manifest = load_stage_manifest(model_id)
    for label in manifest.recipe_labels:
        target = manifest.resolve_behavior(label)
        _resolve_behavior(model_id, label)
        out = capsys.readouterr().out
        notice = notebook_session.recipe_status_notice(target)
        if target.status == "held":
            assert notice is not None and f"\n{notice}\n" in out
            assert target.status_reason in notice and str(target.status_doc) in notice
        assert ("WARNING" in out) == (target.status == "held") and ("Note:" in out) == (target.status == "pilot")


def test_resolve_chain_refuses_a_retrain_node_off_the_chain_before_building_an_environment(capsys):
    configs = _configs(VELOCIRAPTOR_MONGOLIENSIS)
    before = json.dumps(configs, default=str, sort_keys=True)
    _ProbeEnv.closed.clear()
    with pytest.raises(RuntimeError) as refusal:
        notebook_session.resolve_chain(
            VELOCIRAPTOR_MONGOLIENSIS,
            configs,
            behavior="stance",
            retrain_from="locomotion",
            critic_phase=False,
            env_class=_ProbeEnv,
        )
    assert str(refusal.value) == (
        "RETRAIN_FROM='locomotion' is not on the chain of behavior 'stance' (['stance']); name one of its nodes or "
        "leave it empty"
    )
    assert _ProbeEnv.closed == [] and capsys.readouterr().out == ""
    assert json.dumps(configs, default=str, sort_keys=True) == before, "critic_phase off leaves the configs as loaded"


# ---------------------------------------------------------------------------------------------- the trunk
def _settle(log_base: "Path | None", run_dir: "Path | None", **overrides: Any) -> tuple:
    manifest = load_stage_manifest(VELOCIRAPTOR_MONGOLIENSIS)
    kwargs: dict[str, Any] = {
        "manifest": manifest,
        "chain": manifest.chain_for("locomotion"),
        "target": manifest.resolve("locomotion"),
        "retrain_node": None,
        "stage_configs": {},
        "algorithm": "PPO",
        "log_base": log_base,
        "run_dir": run_dir,
        "trunk_dir": None,
        "auto_trunk": False,
        "plant_identity": None,
        "quick_test": False,
        **overrides,
    }
    return notebook_session.settle_trunk(VELOCIRAPTOR_MONGOLIENSIS, **kwargs)


def test_settle_trunk_selects_under_auto_through_the_library_and_records_the_trunk(tmp_path, monkeypatch, capsys):
    from environments.shared import ancestors

    log_dir = VELOCIRAPTOR_MONGOLIENSIS.path(tmp_path) / "ppo"
    trunk = log_dir / "20260921_000000"
    run_dir = log_dir / "20261001_000000"
    run_dir.mkdir(parents=True)
    asked: list = []
    selection = types.SimpleNamespace(run_dir=trunk, describe=lambda: "Trunk selection: (test)")

    def select(directory, **kwargs):
        asked.append((directory, kwargs))
        return selection

    monkeypatch.setattr(ancestors, "select_trunk", select)
    identity = object()
    assert _settle(tmp_path, run_dir, auto_trunk=True, plant_identity=identity) == (trunk, selection)
    [(directory, kwargs)] = asked
    assert directory == log_dir and kwargs["exclude"] == (run_dir,) and kwargs["plant_identity"] is identity
    assert kwargs["algorithm"] == "PPO" and kwargs["retrain_from"] is None
    assert json.loads((run_dir / "trunk_run.json").read_text(encoding="utf-8"))["trunk_from"] == "20260921_000000"
    out = capsys.readouterr().out
    assert out.startswith(
        "\nTrunk selection: (test)\n\nOne behavior a session: the chain loop trains only 'locomotion'"
    )
    assert out.rstrip("\n").splitlines()[-1].startswith("Trunk record:")


def test_settle_trunk_without_the_storage_cell_records_nothing_and_a_quick_test_has_no_note(tmp_path, capsys):
    assert _settle(None, None, trunk_dir=tmp_path / "pinned") == (tmp_path / "pinned", None)
    assert "One behavior a session" in capsys.readouterr().out
    assert _settle(None, None, quick_test=True) == (None, None)
    assert capsys.readouterr().out == ""
    assert list(tmp_path.iterdir()) == []


def test_settle_trunk_refuses_a_complete_run_before_it_records_anything(tmp_path):
    from environments.shared.result_bundle import DEFAULT_MANIFEST_NAME, ResultBundleError

    run_dir = VELOCIRAPTOR_MONGOLIENSIS.path(tmp_path) / "ppo" / "20260920_010912"
    run_dir.mkdir(parents=True)
    (run_dir / DEFAULT_MANIFEST_NAME).write_text(json.dumps({"status": "complete"}))
    with pytest.raises(ResultBundleError, match="would judge or train 'stance', 'locomotion' here"):
        _settle(tmp_path, run_dir)
    assert not (run_dir / "trunk_run.json").exists()


# ---------------------------------------------------------------------------------------------- where the logs go
@pytest.fixture
def drive(monkeypatch, tmp_path):
    """A fake ``google.colab`` whose ``drive.mount`` records its calls; the Drive log base is under *tmp_path*."""
    mounted: list = []
    module = types.ModuleType("google.colab")
    module.drive = types.SimpleNamespace(mount=mounted.append)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "google.colab", module)
    monkeypatch.setattr(notebook_runtime, "DRIVE_LOG_BASE", tmp_path / "drive" / "logs")
    return mounted


def test_place_log_base_mounts_drive_in_colab(drive, tmp_path, capsys):
    placed = notebook_runtime.place_log_base(
        use_google_drive=True, in_colab=True, repo_root=tmp_path, run_on_vm_disk=False
    )
    assert placed == (tmp_path / "drive" / "logs", True) and placed[0].is_dir() and drive == ["/content/drive"]
    assert capsys.readouterr().out == f"Google Drive mounted. Logs will be saved to: {tmp_path / 'drive' / 'logs'}\n"
    # An earlier pass kept a run on the VM's disk: Drive is mounted, but the runtime is never released.
    assert notebook_runtime.place_log_base(
        use_google_drive=True, in_colab=True, repo_root=tmp_path, run_on_vm_disk=True
    ) == (tmp_path / "drive" / "logs", False)
    assert "Note: an earlier pass of this cell kept a run on this VM's disk" in capsys.readouterr().out


def test_place_log_base_keeps_the_logs_in_the_checkout_otherwise(drive, tmp_path, capsys):
    assert notebook_runtime.place_log_base(
        use_google_drive=True, in_colab=False, repo_root=tmp_path, run_on_vm_disk=False
    ) == (tmp_path / "logs", False)
    assert capsys.readouterr().out == (
        "Warning: USE_GOOGLE_DRIVE is True but not running in Colab. Using local storage.\n"
        f"Logs will be saved to: {tmp_path / 'logs'}\n"
    )
    assert notebook_runtime.place_log_base(
        use_google_drive=False, in_colab=True, repo_root=str(tmp_path), run_on_vm_disk=False
    ) == (tmp_path / "logs", False)
    out = capsys.readouterr().out
    assert "WARNING: USE_GOOGLE_DRIVE is False, so every result of this session lives ONLY on this Colab" in out
    assert drive == [] and not (tmp_path / "logs").exists(), "nothing is mounted or created off Drive"


# ---------------------------------------------------------------------------------------------- the run index
def test_print_index_head_prints_the_first_lines_and_survives_an_unreadable_index(tmp_path, capsys):
    print_index_head(tmp_path)
    assert capsys.readouterr().out == ""
    index = tmp_path / "reports" / "INDEX.md"
    index.parent.mkdir()
    index.write_text("\n".join(f"line {number}" for number in range(1, 16)) + "\n", encoding="utf-8")
    print_index_head(tmp_path)
    expected = "\n".join(f"line {number}" for number in range(1, 13))
    assert capsys.readouterr().out == f"\nRun index ({index}), first lines:\n{expected}\n... (3 more lines)\n"
    print_index_head(tmp_path, lines=20)
    assert "more lines" not in capsys.readouterr().out
    index.write_bytes(b"\xff\xfe not UTF-8")
    print_index_head(tmp_path)
    assert capsys.readouterr().out.startswith(f"Run index:     {index} cannot be read (")

"""The one stage-level task fingerprint derivation (cleanup CU-8a).

``task_fingerprint.stage_task_fingerprint`` is how every site derives a
stage's task digest: ``train_base.train`` and ``train_curriculum``,
``ancestors.select_trunk``, the recovery freeze, the widen tool, the recovery
calibration and its restamp script, and the SB3 notebook's chain loop.  These
tests hold it to the committed digests (the golden snapshot and both recovery
profiles) in every form a caller uses, keep ``FINGERPRINT_BACKEND`` defined
once, and keep ``derive_stage_task_fingerprint`` referenced only by the helper
and the digest harness, which stays an independent oracle of the golden.
"""

from __future__ import annotations

import ast
import json
from functools import cache
from pathlib import Path
from typing import Any, Iterator

import pytest

from environments.shared import task_fingerprint
from environments.shared.config import load_all_stages, load_stage_config
from environments.shared.model_id import ModelId
from environments.shared.plant_contract import PlantIdentity, current_plant_identity
from environments.shared.species_names import model_ids
from environments.shared.stage_manifest import load_stage_manifest

from .notebook_cells import code_cells, strip_magics

REPO_ROOT = Path(__file__).resolve().parents[3]
GOLDEN = REPO_ROOT / "configs" / "digest_snapshot.generated.txt"
ENVIRONMENTS = REPO_ROOT / "environments"
NOTEBOOKS = sorted((REPO_ROOT / "notebooks").glob("*.ipynb"))
#: The only non-test code that may name ``derive_stage_task_fingerprint``: its own module (the
#: definition and the helper's call) and the digest harness, whose literal-backend call is the
#: oracle the golden's ``task_sha256`` lines pin.
DERIVATION_MODULES = {
    "environments/shared/task_fingerprint.py",
    "environments/shared/harnesses/digest_snapshot.py",
}


def _golden_task_digests() -> dict[tuple[ModelId, str], str]:
    """``(model, stage id) -> task_sha256`` from the committed digest snapshot (species and embodiment columns)."""
    digests: dict[tuple[ModelId, str], str] = {}
    for line in GOLDEN.read_text(encoding="utf-8").splitlines():
        fields = line.split("\t")
        if len(fields) == 6 and fields[0] == "stage" and fields[4] == "task_sha256":
            digests[(ModelId(fields[1], fields[2]), fields[3])] = fields[5]
    return digests


GOLDEN_TASKS = _golden_task_digests()
STAGES = [(model_id, entry.id) for model_id in model_ids() for entry in load_stage_manifest(model_id).stages]


@cache
def _identity(model_id: ModelId) -> PlantIdentity:
    return current_plant_identity(model_id)


@cache
def _stage_configs(model_id: ModelId) -> dict[Any, dict[str, Any]]:
    return load_all_stages(model_id)


def _non_test_trees() -> Iterator[tuple[str, ast.AST]]:
    """``(name, tree)`` for every non-test module under ``environments/`` and every notebook code cell."""
    for path in sorted(ENVIRONMENTS.rglob("*.py")):
        if "tests" in path.relative_to(ENVIRONMENTS).parts:
            continue
        yield path.relative_to(REPO_ROOT).as_posix(), ast.parse(path.read_text(encoding="utf-8"))
    for notebook in NOTEBOOKS:
        for index, source in code_cells(notebook):
            yield f"{notebook.relative_to(REPO_ROOT).as_posix()} cell {index}", ast.parse(strip_magics(source))


def test_the_backend_constant_is_the_committed_value_defined_once():
    """The value enters every ``task_sha256``; one definition means no second copy can drift."""
    assert task_fingerprint.FINGERPRINT_BACKEND == "stable-baselines3"
    definitions = []
    for name, tree in _non_test_trees():
        for node in ast.walk(tree):
            targets: list[ast.expr] = []
            if isinstance(node, ast.Assign):
                targets = list(node.targets)
            elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
                targets = [node.target]
            for target in targets:
                for leaf in ast.walk(target):
                    if (isinstance(leaf, ast.Name) and leaf.id == "FINGERPRINT_BACKEND") or (
                        isinstance(leaf, ast.Attribute) and leaf.attr == "FINGERPRINT_BACKEND"
                    ):
                        definitions.append(name)
    assert definitions == ["environments/shared/task_fingerprint.py"]


def test_only_the_helper_and_the_digest_oracle_name_the_low_level_derivation():
    """One derivation: every site calls ``stage_task_fingerprint``.  A reference of any kind counts
    (a call, a bare name passed as a callable as the digest harness does, an attribute, an import),
    so a site that goes back to ``derive_stage_task_fingerprint`` directly fails here."""
    name = "derive_stage_task_fingerprint"
    referencing = set()
    for where, tree in _non_test_trees():
        for node in ast.walk(tree):
            if (
                (isinstance(node, ast.Name) and node.id == name)
                or (isinstance(node, ast.Attribute) and node.attr == name)
                or (isinstance(node, ast.ImportFrom) and any(alias.name == name for alias in node.names))
                or (isinstance(node, ast.Constant) and node.value == name)
            ):
                referencing.add(where.split(" cell ")[0])
    assert referencing == DERIVATION_MODULES


def test_the_golden_names_every_manifest_stage():
    """The equality test below covers every stage of every model's manifest (21 stages of six models
    today), each exactly once and each with a committed digest."""
    assert len(STAGES) == len(set(STAGES)) == len(GOLDEN_TASKS)
    assert set(STAGES) == set(GOLDEN_TASKS)
    assert {model_id for model_id, _ in STAGES} == set(model_ids())


@pytest.mark.parametrize(("model_id", "stage_id"), STAGES, ids=[f"{m.species}-{m.embodiment}-{i}" for m, i in STAGES])
def test_every_form_of_the_helper_is_the_committed_digest(model_id, stage_id):
    """An id or a reference, an in-memory config or the committed one, the identity object or its
    dict: all give the digest the golden records, which is the low-level derivation's under the
    literal backend, the committed ``[env]`` block and the current plant.  (A helper that hashed the
    id would move every numbered stage's digest.)"""
    entry = load_stage_manifest(model_id).by_id(stage_id)
    reference = entry.reference
    identity = _identity(model_id)
    helper = task_fingerprint.stage_task_fingerprint
    by_id = helper(model_id, stage_id)
    by_reference = helper(model_id, reference)
    in_memory = helper(model_id, reference, stage_config=_stage_configs(model_id)[reference], plant_identity=identity)
    as_mapping = helper(model_id, stage_id, plant_identity=identity.to_dict())
    env_kwargs = load_stage_config(model_id, reference).get("env_kwargs", {})
    derived = task_fingerprint.derive_stage_task_fingerprint(
        model_id=model_id,
        stage=reference,
        backend="stable-baselines3",
        env_kwargs=env_kwargs,
        plant_identity=identity.to_dict(),
        # The walk's live command (decision D-D62) is a section of its task; "none" stages derive none.
        command_manifest=task_fingerprint.stage_command_manifest(model_id, env_kwargs),
    )
    assert (derived.get("command") is not None) == (stage_id == "locomotion")
    assert by_id == by_reference == in_memory == as_mapping == derived
    assert derived["task_sha256"] == GOLDEN_TASKS[(model_id, stage_id)]
    assert derived["stage"] == reference and derived["backend"] == task_fingerprint.FINGERPRINT_BACKEND


@pytest.mark.parametrize(
    "model_id",
    [ModelId("compsognathus_longipes", "anatomical"), ModelId("compsognathus_longipes", "robot")],
    ids=lambda m: f"{m.species}-{m.embodiment}",
)
def test_the_measured_recovery_env_gives_each_committed_profile_digest(model_id):
    """The recovery calibration and its restamp derive from the profile's MEASURED ``[env]`` block
    (``env_kwargs=``); on the committed profiles that is the digest each one records."""
    profile = json.loads(
        (model_id.path(REPO_ROOT / "configs") / "recovery_calibration.json").read_text(encoding="utf-8")
    )
    measured = profile["recovery_env_kwargs"]
    helper = task_fingerprint.stage_task_fingerprint
    assert helper(model_id, "recovery", env_kwargs=measured)["task_sha256"] == profile["task_sha256"]
    assert (
        helper(model_id, "recovery", env_kwargs=measured, plant_identity=profile["plant_identity"])["task_sha256"]
        == profile["task_sha256"]
    )


def test_the_helper_hands_the_derivation_exactly_its_five_inputs(monkeypatch):
    """The reference, the one backend, the chosen ``[env]`` block and the identity as a dict — and no
    ``command_manifest``: the low-level derivation is looked up when the helper runs, so a test that
    replaces it sees the call."""
    derived: list[dict[str, Any]] = []

    def derive(**kwargs):
        derived.append(kwargs)
        return {"task_sha256": "sha256:derived"}

    monkeypatch.setattr(task_fingerprint, "derive_stage_task_fingerprint", derive)
    identity = {"physics_sha256": "sha256:plant"}
    assert task_fingerprint.stage_task_fingerprint(
        ModelId("tyrannosaurus_rex", "anatomical"),
        "stance",
        stage_config={"env_kwargs": {"push_prob": 0.25}},
        plant_identity=identity,
    ) == {"task_sha256": "sha256:derived"}
    task_fingerprint.stage_task_fingerprint(
        ModelId("tyrannosaurus_rex", "anatomical"), "recovery", env_kwargs={"a": 1}, plant_identity=identity
    )
    task_fingerprint.stage_task_fingerprint(
        ModelId("tyrannosaurus_rex", "anatomical"), 1, stage_config={"name": "no env block"}, plant_identity=identity
    )
    assert derived == [
        {
            "model_id": ModelId("tyrannosaurus_rex", "anatomical"),
            "stage": 1,
            "backend": "stable-baselines3",
            "env_kwargs": {"push_prob": 0.25},
            "plant_identity": identity,
        },
        {
            "model_id": ModelId("tyrannosaurus_rex", "anatomical"),
            "stage": "recovery",
            "backend": "stable-baselines3",
            "env_kwargs": {"a": 1},
            "plant_identity": identity,
        },
        {
            "model_id": ModelId("tyrannosaurus_rex", "anatomical"),
            "stage": 1,
            "backend": "stable-baselines3",
            "env_kwargs": {},
            "plant_identity": identity,
        },
    ]
    assert derived[0]["plant_identity"] is not identity, "the identity mapping is copied, never aliased"


def test_the_helper_derives_the_command_section_from_the_env_block(monkeypatch):
    """Consolidation PR-9 (the CU-8a amendment) and decision D-D60: the helper derives a live stage's command
    manifest from its [env] block (its [commands] table) and forwards it; a "none" stage's derivation still
    receives exactly its five inputs, and a manifest passed in must be the derived one."""
    from environments.shared.direction_commands import DirectionCommandConfig, DirectionCommandController

    derived: list[dict[str, Any]] = []

    def derive(**kwargs):
        derived.append(kwargs)
        return {"task_sha256": "sha256:derived"}

    monkeypatch.setattr(task_fingerprint, "derive_stage_task_fingerprint", derive)
    model_id = ModelId("tyrannosaurus_rex", "anatomical")
    identity = {"physics_sha256": "sha256:plant"}
    config = DirectionCommandConfig(cruise_speed=0.5)
    manifest = DirectionCommandController(config).manifest()
    live = {"command_mode": "heading_and_speed", "command_config": config}
    task_fingerprint.stage_task_fingerprint(model_id, "stance", env_kwargs={}, plant_identity=identity)
    task_fingerprint.stage_task_fingerprint(model_id, "locomotion", env_kwargs=live, plant_identity=identity)
    task_fingerprint.stage_task_fingerprint(
        model_id, "locomotion", env_kwargs=live, plant_identity=identity, command_manifest=manifest
    )
    assert "command_manifest" not in derived[0] and len(derived[0]) == 5
    assert derived[1]["command_manifest"] == manifest and derived[2] == derived[1]
    with pytest.raises(task_fingerprint.TaskFingerprintError, match="command_mode is 'none'"):
        task_fingerprint.stage_task_fingerprint(
            model_id, "stance", env_kwargs={}, plant_identity=identity, command_manifest=manifest
        )
    other = DirectionCommandController(DirectionCommandConfig(cruise_speed=0.75)).manifest()
    with pytest.raises(task_fingerprint.TaskFingerprintError, match="controller manifest"):
        task_fingerprint.stage_task_fingerprint(
            model_id, "locomotion", env_kwargs=live, plant_identity=identity, command_manifest=other
        )
    assert len(derived) == 3


def test_a_live_stage_is_derived_with_its_manifest_and_refused_without_a_config():
    """The helper's real derivation (no monkeypatch): a live [env] gets its command section from its own command
    config, with or without the manifest passed in, and a live mode without a DirectionCommandConfig is refused
    rather than hashed without its section.  The core stays strict: compute_task_fingerprint refuses a live [env]
    without the manifest."""
    from environments.shared.direction_commands import DirectionCommandConfig, DirectionCommandController

    model_id = ModelId("tyrannosaurus_rex", "anatomical")
    config = DirectionCommandConfig(cruise_speed=0.5, speed_range=(0.25, 0.5), stop_probability=0.2)
    manifest = DirectionCommandController(config).manifest()
    env = {**load_stage_config(model_id, "locomotion")["env_kwargs"], "command_mode": "heading_and_speed"}
    live = task_fingerprint.stage_task_fingerprint(
        model_id, "locomotion", env_kwargs={**env, "command_config": config}, command_manifest=manifest
    )
    assert live["command"] == json.loads(json.dumps(manifest)) and live["env"]["command_mode"] == "heading_and_speed"
    assert live == task_fingerprint.stage_task_fingerprint(
        model_id, "locomotion", env_kwargs={**env, "command_config": config}
    )
    assert live["task_sha256"] != task_fingerprint.stage_task_fingerprint(model_id, "locomotion")["task_sha256"]
    for missing in (None, "cruise_speed = 0.5"):
        with pytest.raises(task_fingerprint.TaskFingerprintError, match="needs a command_config"):
            task_fingerprint.stage_task_fingerprint(
                model_id, "locomotion", env_kwargs={**env, "command_config": missing}
            )
    with pytest.raises(task_fingerprint.TaskFingerprintError, match="exactly when command_mode is not 'none'"):
        task_fingerprint.compute_task_fingerprint(
            model_id=model_id,
            stage="locomotion",
            backend=task_fingerprint.FINGERPRINT_BACKEND,
            env_kwargs={**env, "command_config": config},
            plant_identity=None,
            perturbation_manifest=None,
        )


def test_a_stage_config_and_a_measured_env_together_are_refused(monkeypatch):
    """The task has one ``[env]`` block: naming two sources is a caller error, refused before any lookup."""

    def never(*args, **kwargs):
        raise AssertionError("refused before anything is derived")

    monkeypatch.setattr(task_fingerprint, "derive_stage_task_fingerprint", never)
    with pytest.raises(TypeError, match="stage_config or env_kwargs, not both"):
        task_fingerprint.stage_task_fingerprint(
            ModelId("tyrannosaurus_rex", "anatomical"),
            "recovery",
            stage_config={"env_kwargs": {}},
            env_kwargs={},
            plant_identity={},
        )


@pytest.mark.parametrize("stage", ["no-such-stage", "1", True, 99])
def test_a_stage_the_manifest_does_not_name_is_refused_not_hashed(stage):
    """Canonicalising through the manifest refuses what it does not name (``"1"`` is no id and a
    bool is no legacy number), instead of hashing it into a digest no run records."""
    from environments.shared.stage_manifest import StageManifestError

    with pytest.raises(StageManifestError):
        task_fingerprint.stage_task_fingerprint(
            ModelId("tyrannosaurus_rex", "anatomical"), stage, stage_config={}, plant_identity={}
        )


def test_a_parent_recorded_under_a_retired_stage_id_names_its_replacement(monkeypatch):
    """Decision D-D82 (5) and (6): a parent whose fingerprint records a stage id renamed since is refused naming the
    id in use, not told to load "that parent's checkpoint", which no reader takes under the new id.  Synthetic
    names: no committed id moves."""
    from environments.shared import stage_manifest

    monkeypatch.setitem(stage_manifest.RETIRED_STAGE_IDS, "old_recovery", ("recovery", "D-T1"))
    model_id = ModelId("tyrannosaurus_rex", "anatomical")

    def check(stage: str) -> None:
        task_fingerprint.validate_declared_parent(
            {"species": model_id.species, "embodiment": model_id.embodiment, "stage": stage},
            declared_parent=1,
            model_id=model_id,
            child_stage=2,
            artifact="parent.zip",
        )

    with pytest.raises(task_fingerprint.TaskFingerprintError) as refused:
        check("old_recovery")
    assert str(refused.value) == (
        f"parent.zip records {model_id} stage 'old_recovery': 'old_recovery' was renamed to 'recovery' "
        "(decision D-T1); use 'recovery'; results saved under a retired stage id are not migrated"
    )
    # A recorded stage that is no retired id keeps today's text.
    with pytest.raises(task_fingerprint.TaskFingerprintError, match="Load that parent's checkpoint") as refused:
        check("stnce")
    assert "renamed" not in str(refused.value)

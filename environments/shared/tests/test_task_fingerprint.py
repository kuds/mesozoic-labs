"""Tests for environments.shared.task_fingerprint.

The fingerprint's job is to make "same task" a checkable claim: a resumed
checkpoint must provably continue the task it was trained on, and a
warm-start across a task boundary must leave a lineage record instead of
silence.
"""

from __future__ import annotations

import json

import pytest

from environments.shared.model_id import ModelId
from environments.shared.task_fingerprint import (
    MODEL_TASK_ATTRIBUTE,
    MODEL_TASK_LINEAGE_ATTRIBUTE,
    TaskFingerprintError,
    attach_task_fingerprint,
    attach_task_lineage,
    compute_task_fingerprint,
    derive_stage_task_fingerprint,
    read_checkpoint_attribute,
    read_checkpoint_task_fingerprint,
    validate_declared_parent,
    validate_model_task,
    validate_recorded_task,
    write_task_fingerprint,
)

VELOCIRAPTOR_MONGOLIENSIS = ModelId("velociraptor_mongoliensis", "anatomical")
TYRANNOSAURUS_REX = ModelId("tyrannosaurus_rex", "anatomical")

_PLANT = {
    "physics_sha256": "sha256:aaaa",
    "policy_interface_sha256": "sha256:bbbb",
    "model_path": "environments/tyrannosaurus_rex/anatomical/assets/tyrannosaurus_rex_anatomical.xml",
}
_ENV = {"alive_bonus": 1.0, "healthy_z_range": (0.70, 1.30), "max_episode_steps": 1000}


def _fingerprint(**overrides):
    kwargs = dict(
        model_id=TYRANNOSAURUS_REX,
        stage=1,
        backend="stable-baselines3",
        env_kwargs=_ENV,
        plant_identity=_PLANT,
        perturbation_manifest=None,
    )
    kwargs.update(overrides)
    return compute_task_fingerprint(**kwargs)


class TestCompute:
    def test_deterministic_and_key_order_independent(self):
        a = _fingerprint()
        b = _fingerprint(env_kwargs=dict(reversed(list(_ENV.items()))))
        assert a["task_sha256"] == b["task_sha256"]

    def test_every_task_defining_axis_moves_the_hash(self):
        base = _fingerprint()["task_sha256"]
        assert _fingerprint(stage=2)["task_sha256"] != base
        assert _fingerprint(backend="jax-mjx")["task_sha256"] != base
        assert _fingerprint(env_kwargs={**_ENV, "alive_bonus": 0.5})["task_sha256"] != base
        assert _fingerprint(plant_identity={**_PLANT, "physics_sha256": "sha256:cccc"})["task_sha256"] != base
        assert _fingerprint(perturbation_manifest={"force_n": 165.5, "interval_s": 2.0})["task_sha256"] != base

    def test_perturbation_block_records_the_schedule_implementation(self):
        payload = _fingerprint(perturbation_manifest={"force_n": 165.5})
        assert "push_schedule/v1" in payload["perturbation"]["schedule_implementation"]

    def test_sidecar_round_trips(self, tmp_path):
        payload = _fingerprint()
        path = write_task_fingerprint(tmp_path / "task_fingerprint.json", payload)
        assert json.loads(path.read_text()) == payload


class TestResumeSameStage:
    def test_matching_fingerprint_resumes_cleanly(self):
        current = _fingerprint()
        assert validate_recorded_task(current, current, mode="resume_same_stage") is None

    def test_robot_cannot_resume_a_touch_reward_checkpoint(self, monkeypatch):
        from environments.compsognathus_longipes.robot.env import CompsognathusLongipesRobotEnv

        robot = ModelId("compsognathus_longipes", "robot")
        current = _fingerprint(model_id=robot)
        assert current["reward_implementation"] == "sole-floor-min/v1"
        monkeypatch.delattr(CompsognathusLongipesRobotEnv, "REWARD_IMPLEMENTATION")
        recorded = _fingerprint(model_id=robot)
        with pytest.raises(TaskFingerprintError, match="reward_implementation"):
            validate_recorded_task(recorded, current, mode="resume_same_stage")

    def test_guided_robot_cannot_resume_a_checkpoint_of_another_walk(self, monkeypatch):
        from environments.triceratops_horridus.robot.env import TriceratopsHorridusRobotEnv

        robot = ModelId("triceratops_horridus", "robot")
        guided = {"reference_drive": 0.5}
        current = _fingerprint(model_id=robot, env_kwargs=guided)
        assert current["guide"] == {"implementation": TriceratopsHorridusRobotEnv.GUIDE_IMPLEMENTATION}
        assert "guide" not in _fingerprint(model_id=robot, env_kwargs={})
        monkeypatch.setattr(TriceratopsHorridusRobotEnv, "GUIDE_IMPLEMENTATION", "another-walk/v1")
        recorded = _fingerprint(model_id=robot, env_kwargs=guided)
        with pytest.raises(TaskFingerprintError, match="guide"):
            validate_recorded_task(recorded, current, mode="resume_same_stage")

    def test_mismatch_is_fatal_and_names_the_sections(self):
        recorded = _fingerprint()
        current = _fingerprint(perturbation_manifest={"force_n": 165.5})
        with pytest.raises(TaskFingerprintError, match="perturbation"):
            validate_recorded_task(recorded, current, mode="resume_same_stage")

    def test_missing_fingerprint_fails_closed_by_default(self):
        with pytest.raises(TaskFingerprintError, match="no task fingerprint"):
            validate_recorded_task(None, _fingerprint(), mode="resume_same_stage")

    @pytest.mark.parametrize("mode", ["resume_same_stage", "initialize_next_stage"])
    @pytest.mark.parametrize("change", [{"task_sha256": None}, {"stage": 2}, {"task_sha256": "sha256:" + "0" * 64}])
    def test_task_digest_must_match_the_recorded_payload(self, mode, change):
        recorded = {**_fingerprint(), **change}
        with pytest.raises(TaskFingerprintError, match="task_sha256"):
            validate_recorded_task(recorded, _fingerprint(), mode=mode)

    def test_unknown_mode_is_fatal(self):
        with pytest.raises(TaskFingerprintError, match="unknown load mode"):
            validate_recorded_task(None, _fingerprint(), mode="warm_start")


class TestInitializeNextStage:
    def test_boundary_crossing_returns_lineage(self):
        parent = _fingerprint(stage=1)
        child = _fingerprint(stage=2, perturbation_manifest={"force_n": 165.5})
        lineage = validate_recorded_task(parent, child, mode="initialize_next_stage")
        assert lineage == {
            "mode": "initialize_next_stage",
            "parent_task_sha256": parent["task_sha256"],
            "child_task_sha256": child["task_sha256"],
            "parent_species": "tyrannosaurus_rex",
            "parent_embodiment": "anatomical",
            "parent_stage": 1,
        }

    def test_unfingerprinted_parent_is_refused(self):
        with pytest.raises(TaskFingerprintError, match="no task fingerprint"):
            validate_recorded_task(None, _fingerprint(stage=2), mode="initialize_next_stage")


class TestModelAttachment:
    def test_attach_validate_round_trip(self):
        class Model:
            pass

        model = Model()
        current = _fingerprint()
        attach_task_fingerprint(model, current)
        assert getattr(model, MODEL_TASK_ATTRIBUTE) == current
        assert validate_model_task(model, current, mode="resume_same_stage") is None

    def test_lineage_travels_on_the_child(self):
        class Model:
            pass

        model = Model()
        attach_task_lineage(model, {"mode": "initialize_next_stage", "parent_task_sha256": "sha256:x"})
        assert getattr(model, MODEL_TASK_LINEAGE_ATTRIBUTE)["parent_task_sha256"] == "sha256:x"

    def test_invalid_metadata_type_is_fatal(self):
        class Model:
            pass

        model = Model()
        setattr(model, MODEL_TASK_ATTRIBUTE, "not-a-mapping")
        with pytest.raises(TaskFingerprintError, match="invalid task fingerprint"):
            validate_model_task(model, _fingerprint(), mode="resume_same_stage")


class TestDeriveStageFingerprint:
    def test_push_free_stage_has_no_perturbation_block(self):
        payload = derive_stage_task_fingerprint(
            model_id=ModelId("tyrannosaurus_rex", "anatomical"),
            stage=1,
            backend="stable-baselines3",
            env_kwargs=_ENV,
            plant_identity=_PLANT,
        )
        assert payload["perturbation"] is None

    def test_pushed_stage_derives_the_real_force_constants(self):
        pytest.importorskip("mujoco")
        payload = derive_stage_task_fingerprint(
            model_id=ModelId("tyrannosaurus_rex", "anatomical"),
            stage=1,
            backend="stable-baselines3",
            env_kwargs={**_ENV, "perturbation_capture_velocity_multiple": 1.5},
            plant_identity=_PLANT,
        )
        # Same derivation as BaseDinoEnv: the r13 T-Rex constants (159.7 N on r12, 165.5 from r7 through r11).
        assert payload["perturbation"]["force_n"] == pytest.approx(143.7, abs=2.0)
        assert payload["perturbation"]["interval_s"] == 2.0
        push_free = derive_stage_task_fingerprint(
            model_id=ModelId("tyrannosaurus_rex", "anatomical"),
            stage=1,
            backend="stable-baselines3",
            env_kwargs=_ENV,
            plant_identity=_PLANT,
        )
        assert payload["task_sha256"] != push_free["task_sha256"]

    def test_pushed_stage_without_model_path_is_fatal(self):
        with pytest.raises(TaskFingerprintError, match="model_path"):
            derive_stage_task_fingerprint(
                model_id=ModelId("tyrannosaurus_rex", "anatomical"),
                stage=1,
                backend="stable-baselines3",
                env_kwargs={"perturbation_capture_velocity_multiple": 1.5},
                plant_identity={"physics_sha256": "sha256:aaaa"},
            )

    def test_pushed_stage_resolves_model_path_from_any_cwd(self, tmp_path, monkeypatch):
        """The identity's repo-relative model_path must not depend on cwd.

        Regression: Colab adds the clone to sys.path without chdir-ing into
        it, so the first pushed-stage fingerprint (the notebook's recover
        cell) crashed on ParseXML before the stage directory existed —
        run-all halted at the hold/recover boundary with no artifact to
        show why, twice.
        """
        pytest.importorskip("mujoco")
        kwargs = dict(
            model_id=TYRANNOSAURUS_REX,
            stage="recover",
            backend="stable-baselines3",
            env_kwargs={**_ENV, "perturbation_capture_velocity_multiple": 1.5},
            plant_identity=_PLANT,
        )
        at_root = derive_stage_task_fingerprint(**kwargs)
        monkeypatch.chdir(tmp_path)
        elsewhere = derive_stage_task_fingerprint(**kwargs)
        assert elsewhere["task_sha256"] == at_root["task_sha256"]

    def test_pushed_stage_names_a_missing_model_clearly(self):
        with pytest.raises(TaskFingerprintError, match="cannot find the plant model"):
            derive_stage_task_fingerprint(
                model_id=ModelId("tyrannosaurus_rex", "anatomical"),
                stage="recover",
                backend="stable-baselines3",
                env_kwargs={"perturbation_capture_velocity_multiple": 1.5},
                plant_identity={"model_path": "environments/tyrannosaurus_rex/assets/no_such_model.xml"},
            )


class TestStageConfigWiring:
    def test_save_stage_config_writes_the_sidecar(self, tmp_path):
        from environments.shared.config import save_stage_config

        payload = _fingerprint()
        save_stage_config(
            tmp_path,
            1,
            {"name": "balance", "description": "", "env_kwargs": dict(_ENV)},
            "PPO",
            model_id=TYRANNOSAURUS_REX,
            task_fingerprint=payload,
        )
        sidecar = json.loads((tmp_path / "task_fingerprint.json").read_text())
        assert sidecar == payload
        embedded = json.loads((tmp_path / "stage_config.json").read_text())["task_fingerprint"]
        assert embedded["task_sha256"] == payload["task_sha256"]


def _checkpoint(path, data):
    """An SB3-shaped archive: the ``data`` member holds the model's JSON attributes."""
    import zipfile

    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("data", json.dumps(data))
    return path


class TestCheckpointReaders:
    """Attributes are read off the archive, never through a model load; absence is None."""

    def test_reads_the_recorded_fingerprint_from_a_stem_or_a_zip(self, tmp_path):
        fingerprint = _fingerprint(stage=2)
        _checkpoint(tmp_path / "best_model.zip", {MODEL_TASK_ATTRIBUTE: fingerprint, "other": 1})
        assert read_checkpoint_task_fingerprint(tmp_path / "best_model.zip") == fingerprint
        assert read_checkpoint_task_fingerprint(tmp_path / "best_model") == fingerprint
        assert read_checkpoint_attribute(str(tmp_path / "best_model"), "other") == 1

    def test_every_absence_reads_as_none_never_a_guess(self, tmp_path):
        assert read_checkpoint_task_fingerprint(tmp_path / "missing.zip") is None
        (tmp_path / "policy.pkl").write_bytes(b"not a zip")
        assert read_checkpoint_task_fingerprint(tmp_path / "policy.pkl") is None
        import zipfile

        with zipfile.ZipFile(tmp_path / "no_data.zip", "w") as archive:
            archive.writestr("pytorch_variables.pth", b"weights")
        assert read_checkpoint_attribute(tmp_path / "no_data.zip", MODEL_TASK_ATTRIBUTE) is None
        _checkpoint(tmp_path / "untagged.zip", {"other": 1})
        assert read_checkpoint_task_fingerprint(tmp_path / "untagged.zip") is None
        # A fingerprint that is not an object is not a fingerprint.
        _checkpoint(tmp_path / "scalar.zip", {MODEL_TASK_ATTRIBUTE: "sha256:abc"})
        assert read_checkpoint_task_fingerprint(tmp_path / "scalar.zip") is None


class TestDeclaredParent:
    """BEHAVIOR_RECIPES_PLAN §8 invariant 4: an initialize_next_stage load crosses the declared edge."""

    def _check(self, recorded, *, declared_parent, child_stage, model_id=TYRANNOSAURUS_REX):
        validate_declared_parent(
            recorded,
            declared_parent=declared_parent,
            model_id=model_id,
            child_stage=child_stage,
            artifact="parent.zip",
        )

    def test_a_parent_recorded_as_the_declared_edge_is_accepted(self):
        # T-Rex locomote (legacy 2) declares warm_start_from = hold (legacy 1).
        self._check(_fingerprint(stage=1), declared_parent=1, child_stage=2)
        # A semantic edge compares by id: recover declares hold too.
        self._check(_fingerprint(stage=1), declared_parent=1, child_stage="recover")
        # And a semantic parent compares by its id.
        self._check(_fingerprint(stage="recover"), declared_parent="recover", child_stage=2)

    def test_a_parent_from_another_node_is_refused(self):
        with pytest.raises(TaskFingerprintError, match="declares warm_start_from = 1 \\(hold\\)"):
            self._check(_fingerprint(stage=3), declared_parent=1, child_stage=2)
        with pytest.raises(TaskFingerprintError, match="records tyrannosaurus_rex/anatomical stage 'recover'"):
            self._check(_fingerprint(stage="recover"), declared_parent=1, child_stage=2)

    def test_a_root_accepts_only_an_earlier_checkpoint_of_itself(self):
        # Decision D-A3: re-initialising hold from an earlier hold run.
        self._check(_fingerprint(stage=1), declared_parent=None, child_stage=1)
        with pytest.raises(TaskFingerprintError, match="is a root node"):
            self._check(_fingerprint(stage=2), declared_parent=None, child_stage=1)

    def test_another_models_checkpoint_is_refused_before_the_stage_is_read(self):
        with pytest.raises(
            TaskFingerprintError,
            match="records species 'tyrannosaurus_rex' and embodiment 'anatomical', not velociraptor_mongoliensis/anatomical",
        ):
            self._check(_fingerprint(stage=1), declared_parent=1, child_stage=2, model_id=VELOCIRAPTOR_MONGOLIENSIS)

    def test_the_other_embodiments_checkpoint_and_one_naming_half_its_model_are_refused(self):
        """Decision D-D33 (review H3): the lineage names the model by both fields, never by the species alone."""
        robot = ModelId("compsognathus_longipes", "robot")
        anatomical = {**_fingerprint(stage=1), **ModelId("compsognathus_longipes", "anatomical").record()}
        with pytest.raises(
            TaskFingerprintError,
            match="records species 'compsognathus_longipes' and embodiment 'anatomical', not compsognathus_longipes/robot",
        ):
            self._check(anatomical, declared_parent=1, child_stage=2, model_id=robot)
        halved = {key: value for key, value in anatomical.items() if key != "embodiment"}
        with pytest.raises(TaskFingerprintError, match="does not name its model.*embodiment"):
            self._check(halved, declared_parent=1, child_stage=2, model_id=robot)

    def test_a_bool_or_missing_stage_never_matches(self):
        recorded = dict(_fingerprint(stage=1))
        recorded["stage"] = True
        with pytest.raises(TaskFingerprintError):
            self._check(recorded, declared_parent=1, child_stage=2)
        del recorded["stage"]
        with pytest.raises(TaskFingerprintError):
            self._check(recorded, declared_parent=1, child_stage=2)

    def test_an_unfingerprinted_parent_is_refused_before_crossing_the_edge(self):
        with pytest.raises(TaskFingerprintError, match="no task fingerprint"):
            self._check(None, declared_parent=1, child_stage=2)

    def test_a_parent_with_the_right_stage_and_wrong_digest_is_refused(self):
        recorded = {**_fingerprint(stage=1), "task_sha256": "sha256:" + "0" * 64}
        with pytest.raises(TaskFingerprintError, match="task_sha256"):
            self._check(recorded, declared_parent=1, child_stage=2)

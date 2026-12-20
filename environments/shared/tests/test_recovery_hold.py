"""Current-plant recovery calibration. All policy weights and quiet samples here are synthetic."""

from __future__ import annotations

import json
from contextlib import nullcontext

import pytest

from environments.shared import recovery_calibration as calibration
from environments.shared import recovery_hold as hold
from environments.shared.curriculum.gate_resolver import GateResolutionError
from environments.shared.curriculum.stance_heading_gate import HEADING_GRID_DEG
from environments.shared.harnesses import freeze_recovery_gate
from environments.shared.model_id import ModelId
from environments.shared.reporting.stance_report import write_stance_heading_report
from environments.shared.result_bundle.gate_verdict import write_gate_verdict
from environments.shared.scripts import assemble_recovery_profile as assembler

from .stance_heading_helpers import heading_report
from .stance_v2_helpers import handoff_pair

MODEL = ModelId("tyrannosaurus_rex", "anatomical")
SETTLE_STEPS, HORIZON = 200, 1000


@pytest.fixture(scope="module")
def identity():
    return hold._reference_identity(MODEL)


def test_certified_reference_checks_current_heading_panel_and_both_files(tmp_path, identity):
    with pytest.raises(ValueError, match="certified Hold"):
        hold.measure_hold_reference(tmp_path, model_id=MODEL)
    curriculum = hold.load_stage_config(MODEL, "hold")["curriculum_kwargs"]
    rewards = {(index, yaw): {"reward": 3000.0} for index in range(40) for yaw in HEADING_GRID_DEG}
    report = heading_report(tmp_path, curriculum, task_sha256=identity["hold_task_sha256"], defects=rewards)
    write_stance_heading_report(tmp_path, report)
    config_path = tmp_path / "stage_config.json"
    config_path.write_text(json.dumps({**json.loads(config_path.read_text()), "algorithm": "PPO"}))
    checkpoint, stats = handoff_pair(tmp_path)
    write_gate_verdict(
        tmp_path,
        model_id=MODEL,
        stage=1,
        stage_id="hold",
        gate_kind=curriculum["gate_kind"],
        gate_schema_version=curriculum["gate_schema_version"],
        passed=True,
        failures=[],
        task_sha256=identity["hold_task_sha256"],
        judged_by="test",
        checkpoint=checkpoint,
        normalization=stats,
        gate_config=hold.gate_config_view(curriculum),
    )
    policy, normalization, source = hold._certified_pair(tmp_path, identity)
    assert (policy, normalization, source["algorithm"]) == (checkpoint, stats, "ppo")
    other = ModelId("allosaurus_fragilis", "anatomical")
    with pytest.raises(ValueError, match="allosaurus_fragilis"):
        hold._certified_pair(tmp_path, {**identity, **other.record()})
    with pytest.raises(ValueError, match="another gate"):
        hold._certified_pair(tmp_path, {**identity, "hold_gate_sha256": "stale"})
    for path in (checkpoint, stats):
        saved = path.read_bytes()
        path.write_bytes(b"changed")
        with pytest.raises(ValueError, match="differs"):
            hold._certified_pair(tmp_path, identity)
        path.write_bytes(saved)
    (tmp_path / hold.STANCE_HEADING_PANEL_CSV).unlink()
    with pytest.raises(ValueError, match="missing"):
        hold._certified_pair(tmp_path, identity)


class QuietHold:
    perturbation_capture_velocity_multiple = 0.0
    max_episode_steps = HORIZON
    dt = 0.01
    action_space = None
    falls = False

    def reset(self, *, seed):
        self.step_number = 0
        return None, {}

    def step(self, action):
        self.step_number += 1
        end = self.step_number == HORIZON
        return None, 0, end and self.falls, end, {}

    def sample(self):
        if self.step_number <= SETTLE_STEPS:
            return [0.75, 0.4, 0.45, 0.0]
        return [1.0 + (-1) ** self.step_number * 0.01, 0.02, 0.03, 2.0]


@pytest.fixture(scope="module")
def measured(identity):
    env = QuietHold()
    with pytest.MonkeyPatch.context() as patch:
        source = {
            key: "sha256:" + "1" * 64
            for key in ("checkpoint_sha256", "normalization_sha256", "report_sha256", "panel_sha256")
        }
        patch.setattr(hold, "_certified_pair", lambda *a: ("unused", "unused", {"algorithm": "ppo", **source}))
        patch.setattr(hold, "build_env", lambda *a: nullcontext(env))
        patch.setattr(hold, "posture_sample", lambda env: env.sample())
        patch.setattr(freeze_recovery_gate, "policy_controller", lambda *a, **kw: lambda obs: None)
        measurement = hold.measure_hold_reference(None, model_id=MODEL)
        env.falls = True
        with pytest.raises(ValueError, match="step 1000"):
            hold.measure_hold_reference(None, model_id=MODEL)
    assert len(measurement["episodes"]) == 20
    assert sum(len(row["samples"]) for row in measurement["episodes"]) == 16000
    return {**measurement, "provenance": {"source_sha256": {}}}


def test_archived_samples_are_the_only_source_of_the_judge(tmp_path, monkeypatch, measured):
    configs = tmp_path / "configs"
    monkeypatch.setattr(calibration, "CONFIGS_ROOT", configs)
    raw = tmp_path / "quiet.json"
    raw.write_text(json.dumps(measured))
    path, artifact, _ = assembler.write_recovery_profile(
        MODEL, raw, artifact="quiet.json.gz", calibration_id="synthetic", configs_root=configs, repository_root=tmp_path
    )
    judge = calibration.load_recovery_calibration(MODEL)
    assert judge.height_reference_m == pytest.approx(1.0)
    assert judge.safe_set == pytest.approx(
        {"height_error_max_m": 0.015, "tilt_max_rad": 0.03, "planar_speed_max_mps": 0.045, "min_foot_force_n": 0.0}
    )
    assert judge.evaluation_spec()["required_paired_nulls"] == ["zero_action", "brace"]
    saved = path.read_bytes()
    for edit in ({"height_reference_m": 0.9267}, {"safe_set": {**judge.safe_set, "tilt_max_rad": 0.0825}}):
        path.write_text(json.dumps({**judge.profile, **edit}))
        with pytest.raises(GateResolutionError, match="differs from the measured"):
            calibration.load_recovery_calibration(MODEL)
    path.write_bytes(saved)
    artifact.write_bytes(b"corrupt")
    with pytest.raises(GateResolutionError, match="requires verified"):
        calibration.load_recovery_calibration(MODEL)


@pytest.mark.parametrize(
    "key",
    [
        "species",
        "embodiment",
        "plant_identity",
        "hold_task_sha256",
        "hold_gate_sha256",
        "task_sha256",
        "control_dt_s",
        "source",
    ],
)
def test_assembly_refuses_stale_or_incomplete_measurements(key, measured):
    with pytest.raises(assembler.AssemblyError, match="invalid certified Hold"):
        assembler.assemble_recovery_profile(
            MODEL,
            json.dumps({**measured, key: "stale"}).encode(),
            measurement_artifact="quiet.json.gz",
            calibration_id="test",
        )


@pytest.mark.parametrize(
    "edit", [{"seed": 3042}, {"terminated": True}, {"length": 999}, {"samples": []}, {"truncated": False}]
)
def test_assembly_requires_the_complete_quiet_seed_block(edit, measured):
    episodes = measured["episodes"]
    edited = {**measured, "episodes": [{**episodes[0], **edit}, *episodes[1:]]}
    with pytest.raises(assembler.AssemblyError, match="invalid quiet Hold"):
        assembler.assemble_recovery_profile(
            MODEL, json.dumps(edited).encode(), measurement_artifact="quiet.json.gz", calibration_id="test"
        )


@pytest.mark.parametrize(
    ("model", "settle"),
    [
        (MODEL, 200),
        (ModelId("brachiosaurus_altithorax", "anatomical"), 100),
        (ModelId("triceratops_horridus", "anatomical"), 75),
        (ModelId("triceratops_horridus", "robot"), 24),
    ],
)
def test_quiet_window_uses_the_selected_hold(model, settle):
    assert hold._quiet_window(model) == (settle, 1000)

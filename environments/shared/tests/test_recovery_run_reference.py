"""Use synthetic quiet samples to check real per-model Recover definitions and archived judges."""

from __future__ import annotations

import json

import pytest

from environments.shared import recovery_calibration as calibration
from environments.shared import recovery_hold as hold
from environments.shared.config import build_env
from environments.shared.curriculum.gate_resolver import GateResolutionError
from environments.shared.file_io import sha256_file
from environments.shared.model_id import ModelId
from environments.shared.run_layout import (
    ARTIFACT_LAYOUT,
    ARTIFACT_LAYOUT_KEY,
    DEFAULT_PROVENANCE_NAME,
    RECOVERY_REFERENCE_FILENAME,
    STAGE_CONFIG_FILENAME,
    stage_file,
)
from environments.shared.scripts import calibrate_recovery
from environments.shared.species_names import model_ids


@pytest.mark.parametrize("model", [m for m in model_ids() if not hold.uses_fixed_command_calibration(m)], ids=str)
def test_reference_travels_with_run_and_rejects_drift(tmp_path, model, monkeypatch):
    parent = tmp_path / "parent" / "stages" / "01_hold"
    models = parent / "checkpoints"
    models.mkdir(parents=True)
    policy, stats = models / "selected.zip", models / "selected.pkl"
    policy.write_bytes(b"checkpoint")
    stats.write_bytes(b"normalization")
    recover = tmp_path / "run" / "stages" / "recover"
    recover.mkdir(parents=True)
    (tmp_path / "run" / DEFAULT_PROVENANCE_NAME).write_text(json.dumps({ARTIFACT_LAYOUT_KEY: ARTIFACT_LAYOUT}))
    source = {
        "algorithm": "ppo",
        "checkpoint_sha256": sha256_file(policy),
        "normalization_sha256": sha256_file(stats),
        "report_sha256": "sha256:" + "1" * 64,
        "panel_sha256": "sha256:" + "2" * 64,
    }
    settle, horizon = hold._quiet_window(model)
    with build_env(model, "recover") as env:
        reference = float(env.data.qpos[2])

        def measure(model_id, stage_dir):
            assert model_id == model and stage_dir == parent
            block = [[reference + 0.001 * (-1) ** i, 0.02, 0.03, 0] for i in range(horizon - settle)]
            return {
                "schema": hold.REFERENCE_SCHEMA,
                **hold._reference_identity(model),
                "source": source,
                "control_dt_s": env.dt,
                "settle_steps": settle,
                "episodes": [
                    dict(seed=s, terminated=False, truncated=True, length=horizon, samples=block)
                    for s in hold.QUIET_SEEDS
                ],
                "provenance": {"source_sha256": {}},
            }

        monkeypatch.setattr(calibrate_recovery, "certified_hold_measurement", measure)
        judge, payload = calibration.calibration_for_freeze(
            model, "recover", recover, env=env, policy_zip=policy, vecnorm=stats, algorithm="ppo"
        )
    path = stage_file(recover, RECOVERY_REFERENCE_FILENAME)
    assert path.parent == recover / "config" and not path.exists()
    path.parent.mkdir()
    path.write_bytes(payload)
    brace = dict(algorithm="ppo", checkpoint_sha256=sha256_file(policy), vecnormalize_sha256=sha256_file(stats))
    resolution = {"evaluation_spec": judge.evaluation_spec(), "null_provenance": {"brace": brace}}
    assert calibration.frozen_calibration(model, recover, resolution).evaluation_spec() == judge.evaluation_spec()
    assert judge.height_reference_m == pytest.approx(reference, abs=0.001)
    brace["vecnormalize_sha256"] = "sha256:" + "3" * 64
    with pytest.raises(GateResolutionError, match="normalization"):
        calibration.frozen_calibration(model, recover, resolution)
    brace["vecnormalize_sha256"] = sha256_file(stats)
    stage_file(recover, STAGE_CONFIG_FILENAME).write_text(json.dumps({"run": {"parent_checkpoint_sha256": "other"}}))
    with pytest.raises(GateResolutionError, match="recorded Recover parent"):
        calibration.frozen_calibration(model, recover, resolution)
    path.write_bytes(b"corrupted")
    with pytest.raises(GateResolutionError, match="cannot read"):
        calibration.frozen_calibration(model, recover, resolution)


def test_missing_certified_parent_cannot_freeze_a_reference(tmp_path):
    model = ModelId("allosaurus_fragilis", "anatomical")
    with build_env(model, "recover") as env, pytest.raises(GateResolutionError, match="certified Hold"):
        calibration.calibration_for_freeze(
            model,
            "recover",
            tmp_path,
            env=env,
            policy_zip=tmp_path / "missing.zip",
            vecnorm=tmp_path / "missing.pkl",
            algorithm="ppo",
        )
    assert not stage_file(tmp_path, RECOVERY_REFERENCE_FILENAME).exists()

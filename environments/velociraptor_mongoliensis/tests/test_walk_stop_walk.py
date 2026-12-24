"""Exercise walk, stop and restart through the live command path and floor recorder."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from environments.shared.command_frame import command_slice
from environments.shared.scripts.walk_stop_walk import first_dwell_step
from environments.velociraptor_mongoliensis.scripts import walk_stop_walk as probe


def test_first_dwell_requires_a_full_continuous_second():
    assert first_dwell_step([], 0.01) is None
    assert first_dwell_step([True] * 100, 0.01) == 0
    assert first_dwell_step([True] * 99 + [False] + [True] * 100, 0.01) == 100
    # With non-integral samples per second, rounding down would accept a short dwell.
    assert first_dwell_step([True] * 3, 0.30) is None


@pytest.mark.parametrize(
    ("mode", "seed", "responses"),
    [
        ("zero", 14044, [False, True, False]),
        ("nonstop", 14044, [True, False, True]),
        ("switch", 14044, [True, True, True]),
        # Abruptly dropping the leg commands can topple the walker. Seed 14042 showed it on physics r6 and completes the
        # sequence on r7.
        ("switch", 17077, [True, False, False]),
    ],
)
def test_scripted_controls(mode, seed, responses, capsys):
    probe.main(["--mode", mode, "--speed", "0.235", "--seeds", str(seed)])
    result = json.loads(capsys.readouterr().out)["runs"][0]
    walk, stop, restart = result["segments"]
    assert [s["phase"] for s in result["segments"]] == ["walk", "stop", "restart"]
    assert [s["response_observed"] for s in result["segments"]] == responses
    assert result["sequence_observed"] == all(responses)
    if seed == 17077:
        assert not result["full_horizon"]
        assert not stop["complete"]
        assert restart["pelvis_tracking_status"] == "not_observed"
        assert restart["observed_s"] == 0
        assert "after_settle" not in restart
    else:
        assert result["full_horizon"]
        assert [s["observed_s"] for s in result["segments"]] == [3.5, 3, 3.5]
        if mode == "zero":
            # Below the velocity tolerance, tracking alone calls zero action a restart.
            assert restart["after_settle"]["tracking_fraction"] == 1
            assert walk["after_settle"]["touchdowns"] == {"r": 0, "l": 0}
        elif mode == "nonstop":
            assert stop["after_settle"]["displacement_m"] > 0.4
        else:
            assert stop["after_settle"]["all_limb_support_fraction"] == 1
            assert restart["after_settle"]["forward_mps"] > 0.15


def test_checkpoint_receives_updated_normalized_command_at_each_boundary(monkeypatch, capsys):
    commands = []
    closed = []

    def predict(obs, *, deterministic):
        assert deterministic
        commands.append(obs[command_slice(len(obs))][0])
        return np.zeros(17), None

    def load(path, vecnorm_path, factory, *, plant_identity):
        assert path == "model.zip" and vecnorm_path is None
        assert plant_identity is not None
        stats = SimpleNamespace(normalize_obs=lambda obs: obs * 2, close=lambda: closed.append(True))
        return SimpleNamespace(predict=predict), stats, "model_vecnorm.pkl"

    monkeypatch.setattr(probe, "load_sb3_checkpoint", load)
    probe.main(["--checkpoint", "model.zip", "--speed", "0.94"])
    report = json.loads(capsys.readouterr().out)
    assert report["vecnormalize"] == "model_vecnorm.pkl"
    assert closed == [True]
    assert not report["runs"][0]["sequence_observed"]
    assert len(commands) == 1000
    assert min(commands[:350]) > 0.75
    assert commands[350:650] == [0] * 300
    assert min(commands[650:]) > 0.75

"""One reset per load case, paired sensitivity probes and replay output isolation."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mujoco")

from environments.shared import robot_hardware
from environments.shared.config import load_stage_config
from environments.shared.model_id import ModelId
from environments.shared.reporting import robot_load_replay as replay
from environments.shared.scripts.robot_load_replay import main
from environments.shared.species_registry import env_class

TRIKE = ModelId("triceratops_horridus", "robot")
COMPY = ModelId("compsognathus_longipes", "robot")


def test_longer_trial_preserves_the_stage_torque_prefix(monkeypatch):
    # Use a short stage for CI. The hash covers every physics step, including the last interval of the stage.
    config = load_stage_config(TRIKE, "locomote")
    config["env_kwargs"]["max_episode_steps"] = 5
    monkeypatch.setattr(replay, "load_stage_config", lambda *_: config)

    def run(duration):
        return replay.build_robot_load_replay(TRIKE, "locomote", controller="guide", duration_s=duration)["trials"][0]

    ordinary, extended = run(0.1), run(0.3)
    assert ordinary["steps"] == 5 and extended["steps"] == 15
    assert ordinary["truncated"] and extended["truncated"]
    assert extended["stage_prefix_steps"] == ordinary["stage_prefix_steps"] == 5
    assert extended["stage_prefix_torque_sha256"] == ordinary["stage_prefix_torque_sha256"]
    assert extended["initial_speed_mps"] == ordinary["initial_speed_mps"] > 0


def test_a_fall_ends_exposure_and_never_restarts(monkeypatch):
    with env_class(COMPY)(**load_stage_config(COMPY, "hold")["env_kwargs"]) as env:
        original = env.reset
        seeds = []

        def reset(*, seed):
            seeds.append(seed)
            return original(seed=seed)

        monkeypatch.setattr(env, "reset", reset)
        monkeypatch.setattr(env, "_is_terminated", lambda: (True, {"termination_reason": "tilt"}))
        trial = replay._trial(
            env,
            COMPY,
            seed=4,
            duration_s=60,
            settle_steps=40,
            policy=None,
            fixed=np.zeros(env.model.nu),
            scenario="baseline",
            value=0,
        )
    assert seeds == [4]
    assert trial["fell"] and trial["terminated"] and not trial["truncated"]
    assert trial["steps"] == 1 and trial["termination_reason"] == "tilt"
    assert trial["elapsed_s"] == 0.02
    assert all(row["duration_s"] == 0.02 and row["rolling_1s_rms_nm"] is None for row in trial["drives"])
    assert replay._differences({"steps": 10, "elapsed_s": 0.2}, trial)["drives"] is None


def test_replay_rejects_a_training_environment_without_changing_its_role():
    from environments.shared.episode_start import mark_training_rollouts

    with env_class(COMPY)(**load_stage_config(COMPY, "hold")["env_kwargs"]) as env:
        mark_training_rollouts(env, True)
        with pytest.raises(ValueError, match="fresh evaluation"):
            replay._trial(
                env,
                COMPY,
                seed=4,
                duration_s=60,
                settle_steps=40,
                policy=None,
                fixed=np.zeros(env.model.nu),
                scenario="baseline",
                value=0,
            )
        assert env.training_rollouts


def test_play_takes_up_a_full_gap_on_reversal():
    env = SimpleNamespace(data=SimpleNamespace(ctrl=np.zeros(1)), _scale_action=lambda x: x)
    replay._target_play(env, 2.0)
    delivered = [np.degrees(env._scale_action(np.radians([target]))[0]) for target in (0.5, 3.0, 2.0, 1.0, 0.0)]
    np.testing.assert_allclose(delivered, [0, 2, 2, 2, 1])


def test_comparisons_change_one_parameter_at_a_time(tmp_path, monkeypatch):
    # Offline replays opt in explicitly, even in a process configured for training.
    monkeypatch.setenv("MESOZOIC_ROBOT_BENCH", str(tmp_path / "does_not_exist.json"))
    argv = [
        "--species",
        TRIKE.species,
        "--embodiment",
        "robot",
        "--stage",
        "locomote",
        "--controller",
        "guide",
        "--duration-s",
        "0.2",
        "--out-dir",
        str(tmp_path),
        "--seed",
        "3042",
        "--stiffness-scale",
        "0.8",
        "--backlash-deg",
        "1",
        "--payload-kg",
        "0.5",
        "--delay-ms",
        "20",
    ]
    assert main(argv) == 0
    report = json.loads((tmp_path / replay.REPLAY_FILENAME).read_text())
    assert report["schema"] == replay.REPLAY_SCHEMA
    assert report["calibration"] is None
    assert report["hardware_reason"] is None
    hardware = robot_hardware.resolve_hardware(TRIKE, 2)
    assert hardware and report["hardware_digest"] == hardware.digest
    assert report["rating_profile"]["physics_revision"] == report["source_plant"]["physics_revision"]
    assert report["fixed_action"] == [0, 0.5, 0] * 4
    trials = report["trials"]
    for trial in trials:
        assert trial["power"]["power_status"] == "unavailable" and trial["power"]["power_reason"]
        assert trial["power"]["energy_wh"] is None
        assert all(row["phase_peak_a"] is None and row["case_peak_c"] is None for row in trial["drives"])
    assert [t["scenario"] for t in trials] == ["baseline", "stiffness_scale", "backlash_deg", "payload_kg", "delay_ms"]
    assert len({t["initial_speed_mps"] for t in trials}) == 1
    assert len({t["stage_prefix_torque_sha256"] for t in trials}) == 5
    assert [t["payload_kg"] for t in trials] == [0, 0, 0, 0.5, 0]
    assert [t["total_mass_kg"] - trials[0]["total_mass_kg"] for t in trials] == pytest.approx([0, 0, 0, 0.5, 0])
    assert [t["delay_ms"] for t in trials] == [10, 10, 10, 10, 20]
    assert [t["target_play_gap_deg"] for t in trials] == [0, 0, 1, 0, 0]
    ankle = [next(j for j in t["joints"] if j["joint"] == "fl_ankle")["stiffness_nm_per_rad"] for t in trials]
    assert ankle == pytest.approx(np.array([1, 0.8, 1, 1, 1]) * 2.032)
    assert trials[1]["spring_group"] == "ankle"
    assert trials[1]["stiffness_scale"] == trials[1]["ankle_stiffness_scale"] == 0.8
    for trial in trials[1:]:
        assert trial["parts"] and len(trial["drives"]) == 12
        delta = trial["delta_vs_baseline"]["drives"]["fl_roll"]
        assert trial["delta_vs_baseline"]["power"]["energy_wh"] is None
        assert delta["case_peak_c"] is None
        assert delta["rolling_5s_rms_nm"] is None
        assert delta["rms_nm"] == trial["drives"][0]["rms_nm"] - trials[0]["drives"][0]["rms_nm"]


def test_replay_resolves_one_profile_and_scales_only_the_named_group(tmp_path, monkeypatch):
    path = tmp_path / "hardware.toml"
    original = robot_hardware.profile_path(TRIKE).read_text()
    path.write_text(original.replace("[spring_groups]", '[spring_groups]\ncrest = ["neck_pitch"]'))
    profile = robot_hardware.load_hardware(path, TRIKE, 2)
    calls = []

    def resolve(model_id, revision):
        calls.append((model_id, revision))
        return profile

    monkeypatch.setattr(robot_hardware, "resolve_hardware", resolve)
    report = replay.build_robot_load_replay(
        TRIKE, "hold", controller="zero", duration_s=0.04, stiffness_scale=0.5, spring_group="crest"
    )
    assert calls == [(TRIKE, 2)]
    assert report["hardware_profile"] == profile.record()
    assert report["hardware_digest"] == profile.digest
    baseline, scaled = report["trials"]
    assert scaled["spring_group"] == "crest" and scaled["stiffness_scale"] == 0.5
    assert scaled["ankle_stiffness_scale"] == 1.0
    expected = {row["joint"]: row["stiffness_nm_per_rad"] for row in baseline["joints"]}
    expected["neck_pitch"] *= 0.5
    assert {row["joint"]: row["stiffness_nm_per_rad"] for row in scaled["joints"]} == expected


@pytest.mark.parametrize("missing", [True, False])
def test_unavailable_hardware_preserves_raw_measurements_and_refuses_dependent_trials(monkeypatch, tmp_path, missing):
    def incompatible(profile, model, labels):
        raise ValueError("wrong actuator")

    if missing:
        monkeypatch.setattr(robot_hardware, "resolve_hardware", lambda *_: None)
    else:
        monkeypatch.setattr(robot_hardware, "validate_bindings", incompatible)
    report = replay.build_robot_load_replay(TRIKE, "hold", controller="zero", duration_s=0.04)
    assert report["hardware_profile"] is report["hardware_digest"] is None
    assert ("Missing" if missing else "wrong actuator") in report["hardware_reason"]
    assert report["rating_profile"]["drives"] == {}
    trial = report["trials"][0]
    assert trial["joints"] and not trial["parts"]
    assert len(trial["drives"]) == 12
    for row in trial["drives"]:
        assert row["peak_nm"] is not None and row["rating_status"] == "unavailable"

    monkeypatch.setattr(replay, "_trial", lambda *a, **k: pytest.fail("profile check should precede the baseline"))
    with pytest.raises(ValueError, match="hardware profile"):
        replay.build_robot_load_replay(TRIKE, "hold", controller="zero", stiffness_scale=0.8)
    with pytest.raises(ValueError, match="hardware profile"):
        replay.build_robot_load_replay(TRIKE, "hold", controller="zero", bench_path=tmp_path / "bench.json")


def test_replay_reuses_one_calibration_without_changing_the_simulation(tmp_path, monkeypatch):
    from environments.shared import robot_calibration
    from environments.shared.tests.robot_bench_fixture import bench_bundle

    path = tmp_path / "bench.json"
    calls = []

    # Explicit test double. The CLI must refuse synthetic bench data in normal use.
    def load_fixture(source, model_id, physics_revision, *, hardware):
        calls.append((source, model_id, physics_revision))
        return robot_calibration.fit_calibration(bench_bundle(), model_id, physics_revision, hardware=hardware)

    monkeypatch.setattr(robot_calibration, "load_bench", load_fixture)
    before = replay.build_robot_load_replay(TRIKE, "locomote", controller="guide", duration_s=0.04)
    argv = [
        "--species",
        TRIKE.species,
        "--embodiment",
        "robot",
        "--stage",
        "locomote",
        "--controller",
        "guide",
        "--duration-s",
        "0.04",
        "--delay-ms",
        "15",
        "--bench",
        str(path),
        "--out-dir",
        str(tmp_path),
    ]
    assert main(argv) == 0
    report = json.loads((tmp_path / replay.REPLAY_FILENAME).read_text())
    assert calls == [(path, TRIKE, report["source_plant"]["physics_revision"])]
    profile = report["calibration"]
    assert profile["evidence"] == "synthetic"
    assert profile["hardware_digest"] == report["hardware_digest"]
    assert report["trials"][0]["stage_prefix_torque_sha256"] == before["trials"][0]["stage_prefix_torque_sha256"]
    assert len(report["trials"]) == 2
    for trial in report["trials"]:
        assert trial["power"]["profile_id"] == profile["profile_id"]


def test_deltas_include_only_estimates_supported_in_both_scenarios():
    def trial(current, temperature):
        return dict(
            steps=5,
            elapsed_s=0.1,
            power=dict(peak_bus_a=current),
            drives=[dict(actuator="fl_roll", case_peak_c=temperature)],
        )

    baseline = trial(10, 40)
    changes = replay._differences(baseline, trial(8, 42))
    assert changes["power"]["peak_bus_a"] == -2
    assert changes["drives"]["fl_roll"]["case_peak_c"] == 2
    unavailable = replay._differences(baseline, trial(None, None))
    assert unavailable["power"]["peak_bus_a"] is None
    assert unavailable["drives"]["fl_roll"]["case_peak_c"] is None


def test_replay_rejects_synthetic_evidence_before_running(tmp_path, monkeypatch):
    from environments.shared.tests.robot_bench_fixture import bench_bundle

    path = tmp_path / "bench.json"
    path.write_text(json.dumps(bench_bundle()))
    monkeypatch.setattr(replay, "_trial", lambda *a, **k: pytest.fail("started before calibration"))
    with pytest.raises(ValueError):
        replay.build_robot_load_replay(TRIKE, "hold", controller="zero", bench_path=path)


def test_refuse_output_inside_run_before_replay(tmp_path, monkeypatch, capsys):
    (tmp_path / "provenance.json").write_text("{}")
    monkeypatch.setattr(replay, "build_robot_load_replay", lambda *a, **k: pytest.fail("guard was too late"))
    with pytest.raises(SystemExit):
        main(["--species", COMPY.species, "--embodiment", "robot", "--controller", "zero", "--out-dir", str(tmp_path)])
    assert "inside the run directory" in capsys.readouterr().err
    assert not (tmp_path / replay.REPLAY_FILENAME).exists()


def test_unsupported_scenarios_and_mismatched_artifacts_are_refused(tmp_path):
    with pytest.raises(ValueError, match="requires --stiffness-scale"):
        replay.build_robot_load_replay(TRIKE, "hold", controller="zero", spring_group="ankle")
    with pytest.raises(ValueError, match="No configured spring group"):
        replay.build_robot_load_replay(COMPY, "hold", controller="zero", stiffness_scale=0.5)
    with pytest.raises(ValueError, match="guided Triceratops"):
        replay.build_robot_load_replay(COMPY, "hold", controller="guide")
    with pytest.raises(ValueError, match="Duration"):
        replay.build_robot_load_replay(COMPY, "hold", controller="zero", duration_s=0.019)
    with pytest.raises(ValueError, match="nonnegative"):
        replay.build_robot_load_replay(TRIKE, "hold", controller="zero", backlash_deg=float("nan"))
    with pytest.raises(ValueError, match="matching"):
        replay.build_robot_load_replay(TRIKE, "hold", controller="checkpoint", model_path="best_model.zip")
    (tmp_path / "stage1_vecnormalize_100_steps.pkl").touch()
    with pytest.raises(ValueError, match="does not match"):
        replay.build_robot_load_replay(
            TRIKE,
            "hold",
            controller="checkpoint",
            model_path=str(tmp_path / "stage1_100_steps.zip"),
            vecnorm_path=str(tmp_path / "stage1_vecnormalize_200_steps.pkl"),
        )

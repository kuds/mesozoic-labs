"""From the actual control samples to task evidence and human-readable statistics."""

import csv
import json
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from environments.shared.config import env_kwargs_record, load_stage_config
from environments.shared.diagnostics import DiagnosticsCallback
from environments.shared.evaluation import _log_eval_results, eval_policy
from environments.shared.metrics import LocomotionMetrics
from environments.shared.model_id import ModelId
from environments.shared.reporting import save_evaluation_episodes, save_result_bundle
from environments.shared.result_bundle import ResultBundleError, audit_result_bundle
from environments.shared.result_bundle.evidence import _course_eligibility, _evaluation_evidence_aggregates
from environments.shared.scripts.compare_run_diagnostics import Run, compare
from environments.shared.species_names import model_ids
from environments.shared.species_registry import get_species_config

from .result_bundle_helpers import _complete_bundle_inputs, _plant_identity

ALLOSAURUS = ModelId("allosaurus_fragilis", "anatomical")


@pytest.mark.parametrize("model_id", model_ids())
@pytest.mark.parametrize("stage", ["hold", "locomote", "follow_direction"])
def test_action_differences_and_positions_share_the_control_clock(model_id, stage):
    spec = get_species_config(model_id)
    with spec.env_class(**load_stage_config(model_id, stage)["env_kwargs"]) as env:
        env.reset(seed=3042)
        origin = previous = env.data.qpos[:2].copy()
        path = 0.0
        action = np.full(env.model.nu, 0.5, np.float32)
        for index, sample in enumerate((action, -action)):
            *_, info = env.step(sample)
            position = env.data.qpos[:2].copy()
            path += np.linalg.norm(position - previous)
            previous = position
            assert info["action_dim"] == env.model.nu
            assert info["control_dt_s"] == env.dt
            assert info["distance_traveled"] == pytest.approx(path)
            assert info["xy_displacement_m"] == pytest.approx(np.linalg.norm(position - origin))
            if index == 0:
                assert "clipped_action_delta" not in info and "filtered_action_delta" not in info
                first_filtered = env._action_filter_state
        assert info["clipped_action_delta"] == env.model.nu
        cutoff = env.action_filter_cutoff_hz
        alpha = env.dt / (env.dt + 1 / (2 * np.pi * cutoff)) if cutoff else 1.0
        if model_id == ModelId("triceratops_horridus", "robot"):
            # The robot maps policy corrections through a guide before filtering.
            assert info["filtered_action_delta"] == pytest.approx(
                np.sum((env._action_filter_state - first_filtered) ** 2)
            )
            assert info["filtered_action_delta"] != info["clipped_action_delta"]
        else:
            assert info["filtered_action_delta"] == pytest.approx(env.model.nu * alpha**2)
        env.reset(seed=3042)
        *_, info = env.step(action)
        assert "clipped_action_delta" not in info and "filtered_action_delta" not in info


@pytest.mark.parametrize("stage", ["hold", "locomote", "follow_direction"])
def test_saved_course_eligibility_matches_the_actual_seeded_vecenv(tmp_path, stage):
    pytest.importorskip("stable_baselines3")
    from environments.shared.train_base import create_vec_env

    config = load_stage_config(ALLOSAURUS, stage)
    config["env_kwargs"]["max_episode_steps"] = 3
    spec = get_species_config(ALLOSAURUS)
    env = create_vec_env(spec, {stage: config}, stage, 1, 3042)
    env.training = env.norm_reward = False
    policy = MagicMock()
    policy.predict.return_value = np.zeros((1, env.action_space.shape[0]), np.float32), None
    try:
        rewards, lengths, velocities, flags, distances = eval_policy(policy, env, spec.success_keys, n_episodes=4)
    finally:
        env.close()
    assert flags == ([None] * 4 if stage == "hold" else [0, None, 0, 0])
    path = save_evaluation_episodes(
        tmp_path,
        rewards=rewards,
        lengths=lengths,
        forward_velocities=velocities,
        distances=distances,
        successes=flags,
        course_panel=True,
        checkpoint_label="selected",
        task_sha256="sha256:" + "a" * 64,
        evaluation_seed=3042,
    )
    record = {"reward_weights": env_kwargs_record(config["env_kwargs"])}
    expected = _course_eligibility(ALLOSAURUS, record, (4, [3042], 3042))

    def read():
        return _evaluation_evidence_aggregates(
            path,
            checkpoint_label="selected",
            expected_episodes=4,
            evaluation_seeds=[3042],
            stage=stage,
            course_eligibility=expected,
        )

    values = read()
    assert values["course_eligible_starts"] == (0 if stage == "hold" else 3)
    assert values["course_completions"] == 0
    assert values["success_rate"] == (None if stage == "hold" else 0.0)

    with path.open(newline="") as source:
        rows = list(csv.DictReader(source))

    def rewrite():
        with path.open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    rows[1]["task_success"] = "True"
    rewrite()
    with pytest.raises(ResultBundleError, match="eligible course start"):
        read()
    rows[1]["course_eligible"] = "True"
    rewrite()
    with pytest.raises(ResultBundleError, match="reset request"):
        read()
    for row in rows:
        row.pop("course_eligible")
    rewrite()
    with pytest.raises(ResultBundleError, match="must record course_eligible"):
        read()


def test_cli_signed_motion_tilt_peaks_and_empty_course_panel(caplog):
    metrics = LocomotionMetrics(dt=0.02, success_keys=["course_complete"])
    for _ in range(100):
        metrics.record_step(
            {
                "forward_vel": -1.5,
                "distance_traveled": 5.0,
                "xy_displacement_m": 2.0,
                "course_eligible": False,
                "tilt_angle": 0.9,
            }
        )
    first = metrics.compute()
    assert first["signed_forward_progress_m"] == pytest.approx(-3.0)
    assert "success_rate" not in first
    agg = metrics.aggregate_episodes([first, {**first, "max_tilt_angle": 0.1}])
    with caplog.at_level(logging.INFO):
        _log_eval_results(SimpleNamespace(height_label="Pelvis"), agg, 2)
    assert "Signed forward progress (active reference) -3.000" in caplog.text
    assert "Episode XY path length 5.000" in caplog.text
    assert "Net XY displacement from spawn 2.000" in caplog.text
    assert "Peak tilt 0.900 rad (mean episode peak 0.500 rad)" in caplog.text
    assert "Course completion unavailable (0 eligible starts)" in caplog.text
    metrics.reset()
    for speed in (-0.99, 1.0):
        metrics.record_step({"forward_vel": speed})
    assert "velocity_consistency" not in metrics.compute()
    assert metrics.compute()["std_forward_velocity"] == pytest.approx(0.995)


def test_allosaurus_publication_uses_each_panels_eligible_denominator(tmp_path, stable_provenance):
    results, configs = _complete_bundle_inputs(tmp_path, algorithm="PPO", model_id=ALLOSAURUS)
    for entry in results:
        stage = entry["stage"]
        folder = tmp_path / f"stage{stage}"
        path = folder / "stage_config.json"
        config = json.loads(path.read_text())
        config["reward_weights"] = env_kwargs_record(load_stage_config(ALLOSAURUS, stage)["env_kwargs"])
        path.write_text(json.dumps(config))
        for role, prefix in (("selected", "best_model_"), ("final", "")):
            panel_path = folder / f"evaluation_{role}.csv"
            with panel_path.open(newline="") as source:
                rows = list(csv.DictReader(source))
            finished = int(stage == 2 and role == "selected")
            for index, row in enumerate(rows):
                eligible = stage == 2 and index != 1
                row.update(
                    evaluation_seed="3042",
                    course_eligible=str(eligible),
                    task_success=str(bool(finished and not index)) if eligible else "",
                )
                if finished:
                    row["distance_traveled"] = "8.0"
            with panel_path.open("w", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            entry[f"{prefix}course_eligible_starts"] = 2 if stage == 2 else 0
            entry[f"{prefix}course_completions"] = finished
            entry["best_model_success_rate" if prefix else "mean_success_rate"] = finished / 2 if stage == 2 else None
            if finished:
                entry["best_model_distance"] = 8.0
    save_result_bundle(
        results,
        configs,
        ALLOSAURUS,
        "PPO",
        42,
        tmp_path,
        backend="stable-baselines3",
        backend_version="test",
        parallel_envs=4,
        evaluation_episodes=3,
        evaluation_seeds=[3042],
        plant_identity=_plant_identity(ALLOSAURUS),
        run_id="allosaurus-fragilis-course-test",
    )
    audit = audit_result_bundle(tmp_path)
    assert audit["status"] == "canonical-valid", audit["errors"]
    summary = json.loads((tmp_path / "summary.json").read_text())["stages"]
    assert summary["1"]["mean_success_rate"] is summary["1"]["selected_model_success_rate"] is None
    assert summary["2"]["mean_success_rate"] == 0.0
    assert summary["2"]["selected_model_success_rate"] == 0.5
    with (tmp_path / "collected_results.csv").open(newline="") as source:
        hold, walk = csv.DictReader(source)
    assert hold["course_eligible_starts"] == "0" and hold["mean_success_rate"] == ""
    assert (walk["selected_model_course_completions"], walk["selected_model_course_eligible_starts"]) == ("1", "2")


def test_action_comparison_uses_within_episode_pairs_across_rollouts(tmp_path, capsys):
    callback = DiagnosticsCallback(log_dir=tmp_path, save_interval_seconds=0.0)
    pytest.importorskip("stable_baselines3")
    model = MagicMock(policy=SimpleNamespace(squash_output=False))
    del model.rollout_buffer
    callback.init_callback(model)
    for step in range(1, 4):
        # A second worker begins another episode at step two.
        infos = [{"control_dt_s": 0.02, "action_dim": 2} for _ in range(2)]
        if step >= 2:
            infos[0].update(clipped_action_delta=8.0, filtered_action_delta=0.5)
        if step == 3:
            infos[1].update(clipped_action_delta=0.0, filtered_action_delta=0.0)
        raw = np.array([[2, -2], [3, 3]]) if step == 1 else np.array([[-2, 2], [-2, -2]])
        if step == 3:
            raw[0] *= -1
        callback.locals = {"infos": infos, "actions": raw, "clipped_actions": np.clip(raw, -1, 1)}
        callback.num_timesteps = step * 2
        callback._on_step()
        if step > 1:
            callback._on_rollout_end()
    run = Run("example", tmp_path)
    assert run.signal("policy_action_delta", True) == pytest.approx((4.0, np.sqrt(8)))
    assert run.signal("clipped_action_delta", True) == pytest.approx((2.0, np.sqrt(2)))
    assert run.signal("filtered_action_delta", True) == pytest.approx((0.5, np.sqrt(0.125)))
    compare([run])
    assert "action_dim=2, control interval=20 ms" in capsys.readouterr().out
    np.savez(tmp_path / "diagnostics.npz", action_delta=[25.0], timesteps=[1000])
    assert Run("legacy", tmp_path).signal("action_delta", True) == (None, None)

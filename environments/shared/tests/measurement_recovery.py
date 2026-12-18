"""Synthetic recovery traces on each plant's actual schedules. No policy or calibration claims."""

from __future__ import annotations

import csv
from dataclasses import replace
from pathlib import Path

import pytest
from scipy.stats import beta

from environments.shared.config import build_env, load_stage_config
from environments.shared.constants import HANDOFF_SELECTION_SEED_START
from environments.shared.curriculum.gate_resolver import (
    build_gate_resolution,
    evaluate_recovery_selection,
    thresholds_from_resolution,
)
from environments.shared.model_id import ModelId
from environments.shared.recovery_calibration import load_recovery_calibration
from environments.shared.recovery_evaluation import (
    DEFAULT_SAFE_SET,
    RecoveryBinding,
    roll_recovery_panel,
    write_recovery_evidence,
    zero_action_controller,
)
from environments.shared.recovery_evidence import read_policy_recovery_panel
from environments.shared.recovery_hold import HOLD_REFERENCE_MODEL
from environments.shared.reporting import save_results_csv, write_stage_summary
from environments.shared.reporting.summaries import _canonical_stage_summary
from environments.shared.task_fingerprint import stage_task_fingerprint

START = HANDOFF_SELECTION_SEED_START


def _roll(env, controller, modes, limits, safe, height):
    """Keep the real seeded resets. Script only the response to each first shove."""
    dwell, window = limits.dwell_steps, limits.t_recover_steps
    duration = round(env.perturbation_duration / env.dt)
    horizon = env.max_episode_steps
    traces = {}

    def step(_action):
        seed = env.np_random_seed
        mode = modes[seed - START]
        t = env._step_count
        if t == 0:
            starts = env._push_schedule_starts.copy()
            target = height if height is not None else env.data.qpos[2]
            traces[seed] = (starts, target, env._push_schedule_directions.copy())
        starts, target, _ = traces[seed]
        end = int(starts[0]) + duration
        # Interrupt the initial dwell on its last sample. Both velocity components
        # are below the speed limit but their magnitude exceeds it.
        moving = end + dwell - 1 <= t < end + window + (mode == "late")
        env.data.qvel[:2] = 0.8 * safe["planar_speed_max_mps"] if moving else 0
        env.data.qpos[2] = target + (2 * safe["height_error_max_m"] if t == 0 else 0)
        env.data.qpos[3:7] = (0.8, 0.6, 0, 0) if t == 1 else (1, 0, 0, 0)
        env._step_count += 1
        truncated = env._step_count == horizon
        fell = (mode == "early" and t == 1) or (mode == "fall" and truncated)
        return None, 0.25, fell, truncated, {"termination_reason": "fall"} if fell else {}

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(env, "step", step)
        patch.setattr(env, "_foot_contact_forces", lambda: (10.0, 8.0))
        panel = roll_recovery_panel(
            env,
            zero_action_controller(env.action_space.shape[0]),
            controller_id=controller,
            episodes=len(modes),
            seed=START,
            t_recover_steps=window,
            dwell_steps=dwell,
            safe_set=safe,
            height_reference=height,
        )

    expected_shoves = []
    for i, (episode, mode) in enumerate(zip(panel.episodes, modes, strict=True)):
        seed = START + i
        starts, _, directions = traces[seed]
        first_end = int(starts[0]) + duration
        entry = first_end + window + (mode == "late")
        interrupted = first_end + dwell - 1
        samples = ["1"] * horizon
        samples[:2] = ["0", "0"]  # Height error, then excessive tilt.
        samples[interrupted:entry] = ["0"] * (entry - interrupted)
        mask = "".join(samples[:2] if mode == "early" else samples)
        assert episode.panel_seed == seed and episode.safe_mask == mask
        assert episode.reward == len(mask) / 4
        assert episode.success is (mode == "clean")
        assert episode.full_horizon is (mode in {"clean", "late"})
        assert episode.terminated is (mode in {"early", "fall"}) and episode.truncated is (mode != "early")
        before = len(expected_shoves)
        for start, direction in zip(starts, directions, strict=True):
            end = int(start) + duration
            if start >= len(mask) or end + dwell > horizon:
                continue
            recovered_at = mask.find("1" * dwell, end, end + window + dwell)
            expected_shoves.append((seed, start, end, recovered_at, direction))
        assert episode.n_pushes == len(expected_shoves) - before
        assert episode.n_recovered == episode.n_pushes - (mode == "late")
    for shove, (seed, start, end, recovered_at, direction) in zip(panel.shoves, expected_shoves, strict=True):
        assert (shove.panel_seed, shove.start_step, shove.end_step) == (seed, start, end)
        assert (shove.direction_x, shove.direction_y) == pytest.approx(direction)
        assert shove.force_n * env.perturbation_duration == pytest.approx(env.perturbation_manifest()["impulse_ns"])
        assert shove.recovery_step == recovered_at and shove.recovered is (recovered_at >= 0)
    return panel


def check_recovery(model: ModelId, stage: str, tmp_path: Path) -> None:
    config = load_stage_config(model, stage)
    curriculum = config["curriculum_kwargs"]
    limits = thresholds_from_resolution({"capability_spec": curriculum})
    n = limits.min_eval_episodes
    assert n == 40
    with build_env(model, stage) as env:
        # T. rex has no current certified Hold calibration. Use the provisional
        # diagnostic predicate at reset height and only the paired selection judge.
        if model == HOLD_REFERENCE_MODEL:
            safe, height = DEFAULT_SAFE_SET, None
        else:
            profile = load_recovery_calibration(model, stage, env=env)
            safe, height = profile.safe_set, profile.height_reference_m
        horizon = env.max_episode_steps
        modes = ["early", "fall"] + ["late"] * 6 + ["clean"] * 32
        policy = _roll(env, "policy", modes, limits, safe, height)
        nulls = {
            "zero_action": _roll(env, "zero_action", ["early"] * n, limits, safe, height),
            "brace": _roll(env, "brace", (["clean"] + ["early"] * 7) * 5, limits, safe, height),
        }

    resolution = build_gate_resolution(
        task_fingerprint=stage_task_fingerprint(model, stage),
        thresholds=limits,
        null_evidence=nulls,
        panel_seed_start=START,
        evaluation_spec={"required_paired_nulls": list(nulls)},
    )
    pair = {"checkpoint_sha256": "sha256:" + "a" * 64, "normalization_sha256": "sha256:" + "b" * 64}
    binding = RecoveryBinding.from_resolution(resolution, **pair)
    write_recovery_evidence(tmp_path, replace(policy, binding=binding))
    outcomes = read_policy_recovery_panel(
        tmp_path, resolution=resolution, **pair, horizon=horizon, panel_seed_start=START
    )
    assert outcomes == {START + i: mode == "clean" for i, mode in enumerate(modes)}
    controls = {name: panel.successes_by_seed() for name, panel in nulls.items()}
    result = evaluate_recovery_selection(resolution, outcomes, controls)
    # Independent exact beta quantiles. The harder brace comparison has
    # 28 wins, 1 loss and 11 ties. Ties stay in both denominators.
    lower = beta.ppf(0.05, 32, 9)
    paired = beta.ppf(0.025, 28, 13) - beta.ppf(0.975, 2, 39)
    expected = {
        "recovery_episodes": n,
        "recovery_successes": 32,
        "recovery_success_fraction": 32 / n,
        "recovery_success_lcb": lower,
        "recovery_paired_delta_lcb": paired,
    }
    assert result.measurements(outcomes) == pytest.approx(expected, abs=1e-12)
    assert result.passed
    tied = evaluate_recovery_selection(resolution, outcomes, {**controls, "brace": outcomes})
    assert not tied.passed and any("brace: paired_success_delta_lcb" in failure for failure in tied.failures)
    # 20/40 against two winless controls clears the T. rex 0.30 bar but misses
    # both Compsognathus 0.50 bars. The paired bound clears all three targets.
    half = {seed: seed >= START + 20 for seed in outcomes}
    borderline = evaluate_recovery_selection(resolution, half, dict.fromkeys(controls, controls["zero_action"]))
    assert borderline.success_lcb == pytest.approx(beta.ppf(0.05, 20, 21))
    assert borderline.passed is (model == HOLD_REFERENCE_MODEL)

    row = {
        "stage": stage,
        "name": config["name"],
        "description": config["description"],
        "timesteps": 0,
        "duration_seconds": 0,
        "gate_kind": curriculum["gate_kind"],
        "publication_gate_passed": result.passed,
        **result.measurements(outcomes),
    }
    summary = _canonical_stage_summary(row)
    path = save_results_csv([row], {stage: config}, model, "PPO", 42, tmp_path)
    with path.open(newline="", encoding="utf-8") as source:
        (export,) = csv.DictReader(source)
    assert summary["stage_passed"] and export["stage_passed"] == "True"
    for key, value in expected.items():
        assert summary[key] == float(export[key]) == round(value, 4)
    text = write_stage_summary(tmp_path, row, model, "PPO").read_text(encoding="utf-8")
    assert "Verdict:      PASS" in text
    assert f"Recovered every push and survived  32/40 episodes  ·  LCB95 {lower:.4f}" in text
    assert f"Lowest paired success difference LCB95 across required controls  {paired:.4f}" in text

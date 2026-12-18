"""Tests for the pushed-panel harness (W4 part 2) and gate resolver (W5).

Structure over outcomes: whether a statue survives a 165 N shove is a
physics question for the calibration runs; what these tests pin is that
the harness judges exactly the scheduled pushes, that identical seeds mean
identical pushes across controllers (the pairing the design rests on), that
the historical T-Rex brace null holds exactly the post-settle mean it is
defined as, and that the resolver blocks on absence and staleness instead
of skipping.
"""

from __future__ import annotations

import csv
import json
from dataclasses import replace

import numpy as np
import pytest

from environments.shared.curriculum.gate_resolver import (
    GateResolutionError,
    build_gate_resolution,
    evaluate_recovery_gate_from_resolution,
    paired_differences_from_resolution,
    require_gate_resolution,
    thresholds_from_resolution,
    write_gate_resolution,
)
from environments.shared.curriculum.recovery_gate import RecoveryGateThresholds, binomial_ucb
from environments.shared.recovery_evaluation import (
    BRACE_SETTLE_SEEDS,
    BRACE_SETTLE_STEPS,
    RecoveryBinding,
    brace_controller,
    roll_recovery_panel,
    write_recovery_evidence,
    zero_action_controller,
)
from environments.shared.recovery_evidence import read_policy_recovery_panel

_SHORT_PUSH = {
    "perturbation_capture_velocity_multiple": 1.5,
    "perturbation_interval": 0.3,
    "perturbation_jitter": 0.05,
    "perturbation_duration": 0.1,
}


def _pushed_env():
    from environments.tyrannosaurus_rex.anatomical.env import TyrannosaurusRexAnatomicalEnv

    return TyrannosaurusRexAnatomicalEnv(reset_noise_scale=0.0, max_episode_steps=120, **_SHORT_PUSH)


def _roll(env, controller_id, episodes=2, seed=3042):
    return roll_recovery_panel(
        env,
        zero_action_controller(env.action_space.shape[0]),
        controller_id=controller_id,
        episodes=episodes,
        seed=seed,
        t_recover_steps=20,
        dwell_steps=10,
    )


class TestPanelHarness:
    def test_every_in_horizon_push_is_judged(self):
        env = _pushed_env()
        evidence = _roll(env, "policy")
        assert len(evidence.episodes) == 2
        for record in evidence.episodes:
            episode_shoves = [s for s in evidence.shoves if s.episode == record.episode]
            # Shove rows exist for exactly the in-horizon pushes, and the
            # episode row's counts reconcile with them.
            assert record.n_pushes == len(episode_shoves) > 0
            assert record.n_recovered == sum(1 for s in episode_shoves if s.recovered)
            for shove in episode_shoves:
                assert 0 <= shove.start_step < 120
                assert shove.end_step == shove.start_step + env._push_duration_steps
                assert shove.force_n == pytest.approx(env._push_force_n)
                assert shove.recovery_step == -1 or shove.recovery_step >= shove.end_step

    def test_a_fall_at_the_horizon_fails_even_after_recovery(self, monkeypatch):
        with _pushed_env() as env:
            monkeypatch.setattr(
                env,
                "_is_terminated",
                lambda: (
                    (True, {"termination_reason": "fall"}) if env._step_count == env.max_episode_steps else (False, {})
                ),
            )
            monkeypatch.setattr("environments.shared.recovery_evaluation._safe_step", lambda *args: True)
            episode = _roll(env, "policy", episodes=1).episodes[0]
            assert episode.n_recovered == episode.n_pushes > 0
            assert episode.terminated and episode.truncated and episode.termination_reason == "fall"
            assert not episode.full_horizon and not episode.success

    def test_short_horizon_with_no_judged_push_never_succeeds(self):
        with _pushed_env() as env:
            env.max_episode_steps = 20
            episode = _roll(env, "policy", episodes=1).episodes[0]
            assert episode.full_horizon and not episode.n_pushes and not episode.success

    def test_same_seed_means_identical_evidence(self):
        a = _roll(_pushed_env(), "policy")
        b = _roll(_pushed_env(), "policy")
        assert a == b

    def test_pairing_identical_schedules_across_controllers(self):
        """The design's load-bearing property: same seeds, same pushes."""
        policy = _roll(_pushed_env(), "policy")
        null = _roll(_pushed_env(), "zero_action")

        def schedule(ev):
            return [(s.episode, s.push_index, s.start_step, s.direction_x, s.direction_y) for s in ev.shoves]

        assert schedule(policy) == schedule(null)

    def test_push_free_env_is_refused(self):
        from environments.tyrannosaurus_rex.anatomical.env import TyrannosaurusRexAnatomicalEnv

        env = TyrannosaurusRexAnatomicalEnv(reset_noise_scale=0.0, max_episode_steps=120)
        with pytest.raises(ValueError, match="perturbation-enabled"):
            _roll(env, "policy")

    @pytest.mark.parametrize("structured", [False, True])
    def test_evidence_csvs_round_trip(self, tmp_path, structured):
        evidence = _roll(_pushed_env(), "policy")
        stage = tmp_path / "02_recover"
        if structured:
            (tmp_path / "provenance.json").write_text(json.dumps({"artifact_layout": "stages/v1"}))
            stage = tmp_path / "stages" / stage.name
        paths = write_recovery_evidence(stage, evidence)
        assert {p.parent for p in paths.values()} == {stage / "evaluation" if structured else stage}
        with paths["shoves"].open() as source:
            rows = list(csv.DictReader(source))
        assert len(rows) == len(evidence.shoves)
        assert {"controller_id", "panel_seed", "push_index", "recovered", "recovery_step"} <= set(rows[0])


class _ScriptedEnv:
    """A stand-in env whose observation is (seed, steps taken) and whose episodes end on schedule.

    ``terminate_at`` / ``truncate_at`` map a reset seed to the step count at
    which that episode reports ``terminated`` / ``truncated``.
    """

    def __init__(self, *, terminate_at=None, truncate_at=None):
        self.terminate_at = dict(terminate_at or {})
        self.truncate_at = dict(truncate_at or {})
        self.resets: list[int] = []
        self.steps_taken: dict[int, int] = {}

    def reset(self, *, seed):
        self.resets.append(seed)
        self.steps_taken[seed] = 0
        return (seed, 0), {}

    def step(self, action):
        seed = self.resets[-1]
        self.steps_taken[seed] += 1
        taken = self.steps_taken[seed]
        terminated = taken >= self.terminate_at.get(seed, taken + 1)
        truncated = taken >= self.truncate_at.get(seed, taken + 1)
        return (seed, taken), 0.0, terminated, truncated, {}


def _step_and_seed_policy(obs):
    """Commands (steps taken so far, seed index): every sample is traceable to its seed and step."""
    seed, taken = obs
    return np.array([float(taken), float(seed - BRACE_SETTLE_SEEDS[0])])


class TestBraceController:
    """The historical T-Rex brace null (first-runs record §3.1), which the freeze producer rolls."""

    def test_the_settle_panel_is_the_recorded_one(self):
        assert BRACE_SETTLE_SEEDS == (5042, 5043, 5044, 5045, 5046)
        assert BRACE_SETTLE_STEPS == 200
        # Off-panel: the frozen 40-episode panel starts at seed 3042.
        assert not set(BRACE_SETTLE_SEEDS) & set(range(3042, 3042 + 40))

    def test_it_holds_the_mean_of_the_post_settle_actions(self):
        env = _ScriptedEnv()
        held = brace_controller(env, _step_and_seed_policy)

        assert env.resets == list(BRACE_SETTLE_SEEDS)
        assert env.steps_taken == {seed: 2 * BRACE_SETTLE_STEPS for seed in BRACE_SETTLE_SEEDS}
        # Steps 200..399 of every seed: mean step 299.5, mean seed index 2.
        np.testing.assert_array_equal(held(None), [299.5, 2.0])
        # Held means held: the observation is ignored and the command never changes.
        np.testing.assert_array_equal(held(("anything", 7)), held(None))
        assert held(None).dtype == np.float64

    def test_an_episode_that_ends_contributes_only_the_steps_it_reached(self):
        first, second, *rest = BRACE_SETTLE_SEEDS
        env = _ScriptedEnv(terminate_at={first: 250}, truncate_at={second: 150})
        held = brace_controller(env, _step_and_seed_policy)

        # Termination and truncation both end the seed; the next seed still runs.
        assert env.resets == list(BRACE_SETTLE_SEEDS)
        assert env.steps_taken == {first: 250, second: 150, **{seed: 400 for seed in rest}}
        samples = [[step, 0.0] for step in range(200, 250)] + [
            [step, float(seed - first)] for seed in rest for step in range(200, 400)
        ]
        np.testing.assert_allclose(held(None), np.mean(np.array(samples), axis=0), rtol=0, atol=1e-12)

    def test_no_post_settle_sample_is_refused(self):
        env = _ScriptedEnv(terminate_at={seed: BRACE_SETTLE_STEPS for seed in BRACE_SETTLE_SEEDS})
        with pytest.raises(ValueError):
            brace_controller(env, _step_and_seed_policy)


def _resolution(tmp_path, evidence, *, paired_delta=None, min_episodes=2):
    fingerprint = {"task_sha256": "sha256:task-a", "species": "tyrannosaurus_rex", "embodiment": "anatomical"}
    thresholds = RecoveryGateThresholds(
        min_recovery_success_lcb=0.01,
        t_recover_steps=20,
        dwell_steps=10,
        min_eval_episodes=min_episodes,
        min_paired_success_delta_lcb=paired_delta,
    )
    resolution = build_gate_resolution(
        task_fingerprint=fingerprint,
        thresholds=thresholds,
        null_evidence={"zero_action": evidence},
        panel_seed_start=3042,
    )
    write_gate_resolution(tmp_path, resolution)
    return resolution


class TestGateResolver:
    def test_round_trip_and_null_manifest_summary(self, tmp_path):
        evidence = _roll(_pushed_env(), "zero_action")
        resolution = _resolution(tmp_path, evidence)
        loaded = require_gate_resolution(tmp_path, current_task_sha256="sha256:task-a")
        assert loaded == resolution
        entry = loaded["null_manifest"]["zero_action"]
        assert entry["n_episodes"] == 2
        # The frozen headline is the exact bound, never the raw fraction.
        assert entry["success_ucb95"] == pytest.approx(binomial_ucb(entry["n_successes"], 2), abs=1e-9)
        assert thresholds_from_resolution(loaded).t_recover_steps == 20

    def test_old_paired_statistic_cannot_be_reused_even_with_an_intact_digest(self, tmp_path, monkeypatch):
        from environments.shared.curriculum import gate_resolver

        with monkeypatch.context() as old:
            old.setattr(
                gate_resolver, "PAIRED_BOUND_METHOD", "student-t one-sided LCB on per-seed differences, alpha 0.05"
            )
            _resolution(tmp_path, _roll(_pushed_env(), "zero_action"), paired_delta=0.2)
        with pytest.raises(GateResolutionError, match="Re-freeze the paired nulls"):
            require_gate_resolution(tmp_path, current_task_sha256="sha256:task-a")

    def test_frozen_schedule_replays_real_deliveries_and_dwell(self, tmp_path, monkeypatch):
        monkeypatch.setattr("environments.shared.config.build_env", lambda *_: _pushed_env())
        with _pushed_env() as env:
            resolution = _resolution(tmp_path, _roll(env, "zero_action"))
            rolled = _roll(env, "policy")
        pair = {"checkpoint_sha256": "sha256:" + "a" * 64, "normalization_sha256": "sha256:" + "b" * 64}
        binding = RecoveryBinding.from_resolution(resolution, **pair)
        write_recovery_evidence(tmp_path, replace(rolled, binding=binding))
        assert (
            read_policy_recovery_panel(tmp_path, resolution=resolution, **pair, horizon=120, panel_seed_start=3042)
            == rolled.successes_by_seed()
        )

    def test_missing_resolution_blocks(self, tmp_path):
        with pytest.raises(GateResolutionError, match="have not been measured"):
            require_gate_resolution(tmp_path, current_task_sha256="sha256:task-a")

    def test_stale_resolution_blocks_and_demands_recalibration(self, tmp_path):
        evidence = _roll(_pushed_env(), "zero_action")
        _resolution(tmp_path, evidence)
        with pytest.raises(GateResolutionError, match="Recalibrate"):
            require_gate_resolution(tmp_path, current_task_sha256="sha256:task-B")

    def test_paired_differences_come_from_the_frozen_panel(self, tmp_path):
        evidence = _roll(_pushed_env(), "zero_action")
        resolution = _resolution(tmp_path, evidence)
        null_seeds = {int(s) for s in resolution["null_manifest"]["zero_action"]["successes_by_seed"]}
        policy_outcomes = {seed: True for seed in null_seeds}
        differences = paired_differences_from_resolution(resolution, policy_outcomes, null_controller_id="zero_action")
        assert len(differences) == len(null_seeds)
        with pytest.raises(GateResolutionError, match="not in the frozen null manifest"):
            paired_differences_from_resolution(resolution, policy_outcomes, null_controller_id="brace")
        with pytest.raises(GateResolutionError, match="do not match"):
            paired_differences_from_resolution(resolution, {9999: True}, null_controller_id="zero_action")

    def test_a_resolution_without_a_current_judge_is_diagnostic_only(self, tmp_path):
        evidence = _roll(_pushed_env(), "zero_action")
        resolution = _resolution(tmp_path, evidence, paired_delta=0.9)
        null_seeds = {int(s) for s in resolution["null_manifest"]["zero_action"]["successes_by_seed"]}
        with pytest.raises(GateResolutionError, match="missing recovery evaluation_spec"):
            evaluate_recovery_gate_from_resolution(
                tmp_path,
                current_task_sha256="sha256:task-a",
                policy_successes_by_seed=dict.fromkeys(null_seeds, True),
            )

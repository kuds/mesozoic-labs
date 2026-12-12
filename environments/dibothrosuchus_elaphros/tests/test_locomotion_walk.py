"""The Dibothrosuchus locomote stage, its command-tracking gate and its collapse backstop.

The initial diagonal touchdowns can leave an alternation ratio of one for the
rest of a stationary episode. Locomote records this diagnostic with zero
reward weight. The gait clause still judges walking from floor contacts.

The shared calibration tests cover the early-stopping floor (D-D65).
The unsteered ReferenceWalk runs on the first 20 cruise seeds from 3042
through _roll_panel, once with the committed commands and once with _matched
(0.157 m/s along the spawn heading). The matched walk clears the floor.
The reference walks slower than the committed cruising range.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np

import environments.shared.species_registry as species_registry
from environments.dibothrosuchus_elaphros.scripts.reference_walk import ReferenceWalk
from environments.shared.command_tracking_panel import plan_command_panel, roll_command_panel
from environments.shared.config import build_env, load_stage_config
from environments.shared.curriculum.command_tracking_gate import (
    SPEED_SETTLE_S,
    classify_cruise_episode,
    gait_failures,
    reason_key,
    thresholds_from_curriculum,
)
from environments.shared.curriculum.early_stopping import collapse_settings_from_config
from environments.shared.model_id import ModelId

DIBOTHROSUCHUS_ELAPHROS = ModelId("dibothrosuchus_elaphros", "anatomical")

#: The tracking window (D-D64) and the reference walk's measured speed in m/s.
TRACKING_WINDOW_S = 0.80
REFERENCE_WALK_SPEED = 0.157


def _walk():
    return load_stage_config(DIBOTHROSUCHUS_ELAPHROS, "locomote")


def test_historical_alternation_reward_could_change_whether_a_stander_armed_the_floor():
    """The old 2.0 weight paid 295 of 321 cruises a full bonus, 26 a half bonus.
    Replay the historical D-D65 floor and family means together.
    """
    floor = 1.31 * 2286.0
    full, half = 2148.35, 1149.42

    def level(stands, half_episodes):
        cruise = (30 - stands - half_episodes) * full + half_episodes * half
        return (cruise + stands * 4977.44) / 30

    assert level(8, 0) < floor
    assert level(9, 0) > floor > level(9, 1)
    assert level(10, 2) > floor > level(10, 3)
    assert level(11, 4) > floor


def _roll_panel(monkeypatch, stage, thresholds, plan, *, walk, keep_steps=False):
    """Roll *plan* through roll_command_panel: the reference walk (unsteered) on the cruise episodes when *walk*, the
    zero action on every other episode."""
    holder = {}
    original = species_registry.env_class

    def capturing(model_id):
        base = original(model_id)

        def build(**kwargs):
            holder["env"] = base(**kwargs)
            return holder["env"]

        return build

    class Predict:
        def reset(self):
            env = holder["env"]
            self.walker = ReferenceWalk(env) if walk and np.any(env._command) else None

        def __call__(self, obs):
            env = holder["env"]
            if self.walker is None:
                return np.zeros(env.action_space.shape, np.float32)
            return self.walker.action(env.data, env.dt)

    monkeypatch.setattr(species_registry, "env_class", capturing)
    return roll_command_panel(
        DIBOTHROSUCHUS_ELAPHROS, stage, predict=Predict(), thresholds=thresholds, plan=plan, keep_steps=keep_steps
    )


def test_the_reference_walk_clears_the_gait_clause_and_walks_under_half_the_slowest_command(monkeypatch):
    """The reference walk on the walk panel's cruise seed 3042 (and the statue on its stand seed 3052), through
    roll_command_panel and the gait clause the stage declares, the optional lead-swap bar included: the clause costs
    a genuine lateral-sequence walk nothing.  Its 0.158 m/s is under half the speed range's floor, so the speed
    ratio bar refuses the episode whatever the cruise command."""
    stage = _walk()
    command = stage["env_kwargs"]["command_config"]
    thresholds = thresholds_from_curriculum(
        {**stage["curriculum_kwargs"], "min_cruise_episodes": 1, "min_stand_episodes": 1}
    )
    plan = plan_command_panel(thresholds, command)
    assert plan.seeds == (3042, 3052)
    rollout = _roll_panel(monkeypatch, stage, thresholds, plan, walk=True)
    cruise = next(episode for episode in rollout.episodes if episode.family == "cruise")
    gait = dict(cruise.gait_metrics)
    assert cruise.full_horizon
    assert thresholds.gait.bar("min_lead_swaps_per_stride") == 1.0
    assert gait_failures(cruise, thresholds.gait) == []
    assert 1.95 <= gait["lead_swaps_per_stride"] <= 2.1
    assert gait["flight_fraction"] == 0.0 and gait["pair_alternation_index"] == 1.0
    assert 0.15 <= gait["displacement_speed_mps"] <= 0.17 < thresholds.min_cruise_speed_ratio * command.speed_range[0]
    assert cruise.speed_ratio < thresholds.min_cruise_speed_ratio
    assert "min_cruise_speed_ratio" in {reason_key(reason) for reason in classify_cruise_episode(cruise, thresholds)}


# ── the tracking window (decision D-D64) ─────────────────────────────────────


def _matched(stage, speed=REFERENCE_WALK_SPEED):
    """The locomote stage with its cruise command matched to *speed*, along the spawn heading (offset 0)."""
    command = dataclasses.replace(
        stage["env_kwargs"]["command_config"], speed_range=(speed, speed), initial_heading_offset_max=0.0
    )
    return {**stage, "env_kwargs": {**stage["env_kwargs"], "command_config": command}}


def _qualities_after_settle(rows, command):
    """A cruise episode's tracking quality after SPEED_SETTLE_S on the window (the env's term over its weight) and
    per step (the same Gaussian of the rows' own per-step velocity and yaw-rate errors)."""
    parameters = command.tracking_parameters()
    late = [row for row in rows if row["time_s"] > SPEED_SETTLE_S + 1e-9]
    windowed = [row["reward_tracking"] / parameters["weight"] for row in late]
    per_step = []
    for row in late:
        velocity_error = math.hypot(row["actual_v_x"] - row["command_v_x"], row["actual_v_y"] - row["command_v_y"])
        yaw_rate_error = row["actual_yaw_rate"] - row["command_yaw_rate"]
        per_step.append(
            math.exp(
                -((velocity_error / parameters["velocity_sigma"]) ** 2)
                - (yaw_rate_error / parameters["yaw_rate_sigma"]) ** 2
            )
        )
    return float(np.mean(windowed)), float(np.mean(per_step))


def test_the_walk_scores_a_moving_command_on_one_reference_stride():
    """The window is the reference walk's own stride (WalkCycle.period, 0.80 s at 0.157 m/s, far under the cruise
    range's 0.45 m/s floor, so an upper bound of the stride the end-state task asks for): 80 control steps."""
    stage = _walk()
    command = stage["env_kwargs"]["command_config"]
    assert command.tracking_window_s == TRACKING_WINDOW_S == ReferenceWalk.cycle.period
    assert REFERENCE_WALK_SPEED < 0.5 * command.cruise_speed == command.speed_range[0]
    env = build_env(DIBOTHROSUCHUS_ELAPHROS, "locomote")
    try:
        assert env.unwrapped._tracking_window.size == round(TRACKING_WINDOW_S / env.unwrapped.dt) == 80
    finally:
        env.close()


def test_the_reference_walk_clears_the_tracking_bars_at_a_command_it_matches(monkeypatch):
    """The reference walk under a command matched to its 0.157 m/s along the spawn heading, on the matched panel's
    first three cruise seeds: on the stride window it is in tolerance on every step after the settle, settles its
    heading and clears every cruise bar, the gait clause included.  Per step the same trajectory reads a tracking
    quality of about 0.72 (the within-stride sway).  Each episode clears the collapse floor on its cruise return alone (decision D-D65 (1))."""
    stage = _matched(_walk())
    command = stage["env_kwargs"]["command_config"]
    thresholds = thresholds_from_curriculum(
        {**stage["curriculum_kwargs"], "min_cruise_episodes": 3, "min_stand_episodes": 1}
    )
    plan = plan_command_panel(thresholds, command)
    rollout = _roll_panel(monkeypatch, stage, thresholds, plan, walk=True, keep_steps=True)
    assert rollout.measurement.tracking_window_s == TRACKING_WINDOW_S
    cruise = [(episode, rows) for episode, rows in zip(rollout.episodes, rollout.steps) if episode.family == "cruise"]
    assert len(cruise) == 3
    floor = collapse_settings_from_config(dict(stage["curriculum_kwargs"]))["peak_floor"]
    for episode, rows in cruise:
        assert classify_cruise_episode(episode, thresholds) == ()
        assert episode.tracking_fraction_after_settle == 1.0 and episode.first_event_settled
        assert episode.speed_ratio >= 0.95 and episode.longest_stop_s <= 0.2
        windowed, per_step = _qualities_after_settle(rows, command)
        assert windowed >= 0.99 and per_step <= 0.75
        assert math.fsum(row["reward"] for row in rows) > floor


def test_the_statue_still_fails_every_cruise_episode_on_the_window(monkeypatch):
    """The zero action on the committed locomote stage's first three cruise seeds: nothing in tolerance after the
    settle, no heading settled, and a tracking term of a few thousandths a step (the statue's whole-panel 0.0016)."""
    stage = _walk()
    thresholds = thresholds_from_curriculum(
        {**stage["curriculum_kwargs"], "min_cruise_episodes": 3, "min_stand_episodes": 1}
    )
    plan = plan_command_panel(thresholds, stage["env_kwargs"]["command_config"])
    rollout = _roll_panel(monkeypatch, stage, thresholds, plan, walk=False, keep_steps=True)
    cruise = [(episode, rows) for episode, rows in zip(rollout.episodes, rollout.steps) if episode.family == "cruise"]
    assert len(cruise) == 3
    for episode, rows in cruise:
        reasons = {reason_key(reason) for reason in classify_cruise_episode(episode, thresholds)}
        assert {"min_cruise_tracking_fraction", "heading_settle", "min_cruise_speed_ratio"} <= reasons
        assert episode.tracking_fraction_after_settle == 0.0
        assert math.fsum(row["reward_tracking"] for row in rows) / len(rows) < 0.005

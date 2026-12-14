"""Exercise the registered land models' flat-ground follow schedules without training a policy."""

from dataclasses import replace
from itertools import pairwise

import numpy as np
import pytest

from environments.shared.command_tracking_panel import plan_command_panel
from environments.shared.config import load_stage_config
from environments.shared.constants import HANDOFF_SELECTION_SEED_START, PUBLICATION_SEED_START
from environments.shared.curriculum.command_tracking_gate import (
    FollowThresholds,
    panel_measurement,
    reduce_command_episode,
    thresholds_from_curriculum,
)
from environments.shared.direction_commands import wrap_angle
from environments.shared.species_names import model_ids
from environments.shared.species_registry import env_class
from environments.shared.stage_manifest import load_stage_manifest

pytestmark = pytest.mark.parametrize("model_id", model_ids(backend="stable-baselines3"), ids=str)


def test_follow_keeps_the_walkers_command_interface_and_gait(model_id):
    entry = load_stage_manifest(model_id).resolve_behavior("follow")
    assert entry.id == "follow_direction" and entry.warm_start_from == "locomote" and entry.deliverable
    walk = load_stage_config(model_id, "locomote")
    follow = load_stage_config(model_id, entry.id)
    env = follow["env_kwargs"]
    commands = env["command_config"]
    assert commands.turn_increment_max == pytest.approx(np.pi / 6)
    assert commands.speed_range == (commands.cruise_speed / 2, commands.cruise_speed)
    assert commands.stop_probability == 0.15
    expected = replace(
        walk["env_kwargs"]["command_config"],
        turn_increment_max=commands.turn_increment_max,
        straight_probability=0.25,
        switch_interval_s=6.0,
        switch_jitter_s=1.0,
        cruise_ramp_start_fraction=1.0,
        cruise_ramp_timesteps=0,
    )
    assert env == {**walk["env_kwargs"], "command_config": expected, "max_episode_steps": env["max_episode_steps"]}
    gate = thresholds_from_curriculum(follow["curriculum_kwargs"])
    assert isinstance(gate, FollowThresholds)
    assert gate.gait == thresholds_from_curriculum(walk["curriculum_kwargs"]).gait


@pytest.mark.parametrize("seed_start", [HANDOFF_SELECTION_SEED_START, PUBLICATION_SEED_START])
def test_follow_panels_schedule_planar_turns_stops_and_restarts(model_id, seed_start):
    stage = load_stage_config(model_id, "follow_direction")
    commands = stage["env_kwargs"]["command_config"]
    gate = thresholds_from_curriculum(stage["curriculum_kwargs"])
    assert isinstance(gate, FollowThresholds)
    plan = plan_command_panel(gate, commands, seed_start=seed_start)
    stops = turns = restarts = 0
    with env_class(model_id)(**stage["env_kwargs"]) as env:
        horizon = env.max_episode_steps * env.dt
        assert horizon == pytest.approx(25.0)
        for index, seed in enumerate(plan.seeds):
            obs, _ = env.reset(seed=seed)
            controller = env.direction_controller
            assert controller.manifest()["policy_components"] == ["v_x_cmd", "v_y_cmd", "yaw_rate_cmd"]
            state = env._reset_command_state
            np.testing.assert_allclose(obs[-3:], state.normalized)
            *_, info = env.step(np.zeros(env.action_space.shape, dtype=np.float32))
            assert info["command_v_y"] == 0
            assert (info["command_v_x"], info["command_yaw_rate"]) == pytest.approx(state.physical[[0, 2]])
            controller.update(horizon, state.current_heading)
            events = controller.events
            assert len(events) >= 4
            for before, after in pairwise(events):
                assert 5 <= after["start_time_s"] - before["start_time_s"] <= 7
                assert abs(wrap_angle(after["desired_heading"] - before["desired_heading"])) <= np.pi / 6
                restarts += before["desired_speed"] == 0 < after["desired_speed"]
            # After one real step, let the gate determine eligibility from the remaining planned requests.
            episode = reduce_command_episode(
                [dict(info, time_s=env.dt)],
                episode=index,
                seed=seed,
                dt=env.dt,
                horizon=env.max_episode_steps,
                planned_events=events,
                initial_heading=state.current_heading,
                measurement=panel_measurement(commands, gate),
            )
            stops += episode.stop_exposed
            turns += episode.turn_exposed
    assert min(stops, turns) >= gate.min_follow_command_episodes
    assert restarts > 0

"""Open-water behavior, command and measurement contracts, independent of the learner."""

import json

import gymnasium as gym
import mujoco
import numpy as np
import pytest

from examples.nanaimoteuthis_haggarti.hold import FinHoldEnv
from examples.shared.swimming import BEHAVIORS, FOLLOW_COMMAND_SCHEMA, SPECIES, SwimmingEnv
from examples.shared.train_marine import Task


@pytest.mark.parametrize("species", SPECIES)
@pytest.mark.parametrize("endurance,seconds", [(False, 10), (True, 20)])
def test_hold_control_clock_and_endurance(species, endurance, seconds):
    factory = Task(species).factory
    with factory(endurance=endurance) as operating, factory(endurance=endurance, timestep_s=0.001) as reference:
        for env, count in ((operating, 5), (reference, 10)):
            assert env.decision_dt == 0.01
            assert env.max_steps == seconds * 100
            assert env.horizon_s == seconds
            assert env.substeps == count
            assert env.model.opt.timestep * count == env.decision_dt
            env.reset(seed=9001)
            env.max_steps = 1
            *_, terminated, truncated, info = env.step(np.zeros(4))
            assert truncated and not terminated and not info["is_success"]
    with pytest.raises(ValueError, match="2 ms"):
        factory(timestep_s=0.004)
    with pytest.raises(ValueError, match="Hold only"):
        SwimmingEnv(species, "recover", endurance=True)


@pytest.mark.parametrize("species", SPECIES)
@pytest.mark.parametrize("behavior", BEHAVIORS)
def test_free_root_and_reproducible_commands(species, behavior):
    env = SwimmingEnv(species, behavior)
    assert env.model.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE
    assert env.model.opt.density > 0 and env.model.nbody > 1
    assert env.action_space.shape == (len(env.action_names),) == (4,)
    assert Task(species, behavior).actions == env.action_names
    assert env.observation_space.shape == ((124,) if species == SPECIES[0] else (340,))
    action = np.full(4, 0.2, np.float32)
    with pytest.raises(gym.error.ResetNeeded):
        env.step(action)
    first, start = env.reset(seed=9001)
    for bad in (np.ones(1), np.zeros(5), np.full(4, np.nan), np.full(4, 2)):
        with pytest.raises(ValueError):
            env.step(bad)
    obs, reward, term, trunc, info = env.step(action)
    assert env.observation_space.contains(obs) and np.isfinite(obs).all()
    assert not term and not trunc and not info["physics_failure"]
    assert reward == sum(info["reward_terms"].values())
    assert env.data.time == pytest.approx(0.01)
    assert env.data.ncon == 0
    if behavior in ("hold", "recover"):
        assert not first[-3:].any()
    else:
        assert first[-3] > 0 and first[-1] < 0
    np.testing.assert_array_equal(first, env.reset(seed=9001)[0])
    np.testing.assert_array_equal(obs, env.step(action)[0])
    if behavior == "follow_direction":
        assert start["target_heading_deg"] < 0 < env.reset(seed=8006)[1]["target_heading_deg"]


@pytest.mark.parametrize("species", SPECIES)
@pytest.mark.parametrize("behavior", ["locomote", "follow_direction"])
def test_live_commands_fill_exactly_the_columns_a_hold_warm_start_neutralizes(species, behavior):
    """From one start, the command is the only input that a moving task changes."""
    from environments.shared.command_frame import command_slice

    with SwimmingEnv(species, behavior) as env, SwimmingEnv(species, "hold") as hold:
        fast, _ = env.reset(seed=5, options={"target_heading_deg": 10.0, "target_speed_m_s": env.cruise})
        slow, _ = env.reset(seed=5, options={"target_heading_deg": -10.0, "target_speed_m_s": env.cruise / 2})
        station, _ = hold.reset(seed=5)
    columns = set(range(len(fast))[command_slice(len(fast))])
    for live in (fast, slow):
        changed = set(np.flatnonzero(live != station))
        assert changed and changed <= columns
    assert set(np.flatnonzero(fast != slow)) <= columns
    assert not station[sorted(columns)].any()


def test_compatible_inputs_for_fin_hold_and_swimming():
    hold = FinHoldEnv()
    swim = SwimmingEnv(SPECIES[0], "locomote")
    assert swim.action_names == tuple(hold.model.joint(i).name for i in hold.model.actuator_trnid[:, 0])
    for seed in (9001, None):
        a, start = hold.reset(seed=seed)
        b, other = swim.reset(seed=seed, options={"target_speed_m_s": 0})
        assert start["seed"] == other["seed"]
        np.testing.assert_array_equal(a, b)
        for action in [np.zeros(4), np.full(4, 0.63)]:
            obs, reward, *_ = hold.step(action)
            other_obs, other_reward, *_ = swim.step(action)
            np.testing.assert_array_equal(obs, other_obs)
            assert reward == pytest.approx(other_reward)


@pytest.mark.parametrize("species", SPECIES)
def test_follow_direction_reports_signed_offsets_and_rejects_unreachable_options(species):
    env = SwimmingEnv(species, "follow_direction")
    for options in (
        {"target_heading_deg": 16},
        {"target_heading_deg": np.nan},
        {"target_elevation_deg": -16},
        {"target_elevation_deg": np.nan},
        {"target_speed_m_s": -1},
        {"target_speed_m_s": np.inf},
        {"target_speed_m_s": 0},
        {"unrecognized": 1},
    ):
        with pytest.raises(ValueError):
            env.reset(options=options)
    level = {"target_elevation_deg": 0, "target_speed_m_s": env.cruise}
    left, info = env.reset(seed=17, options={**level, "target_heading_deg": 5})
    right, other = env.reset(seed=17, options={**level, "target_heading_deg": -5})
    assert info["heading_error_deg"] == pytest.approx(5)
    assert other["heading_error_deg"] == pytest.approx(-5)
    np.testing.assert_array_equal(left[:-3], right[:-3])
    assert left[-1] == -right[-1] > 0 and left[-3] == right[-3] > 0
    assert info["first_failure"] is None and not info["scored"]
    # Removing propulsion cannot pass by staying still with good trim.
    env.steps = round(10 / env.decision_dt) - 1
    env.data.time = env.steps * env.decision_dt
    *_, info = env.step(np.zeros(4))
    assert info["scored"] and info["first_failure"] == "heading" and info["first_failure_s"] == 10
    assert not info["within_limits"] and not info["is_success"]


@pytest.mark.parametrize("species", SPECIES)
def test_follow_elevation_is_independent_of_heading_and_physics_step(species):
    env = SwimmingEnv(species, "follow_direction")
    fine = SwimmingEnv(species, "follow_direction", timestep_s=0.001)
    signs = set()
    for seed in (9001, 8006, 1, 2):
        obs, start = env.reset(seed=seed)
        other, paired = fine.reset(seed=seed)
        np.testing.assert_array_equal(obs[-3:], other[-3:])
        assert start["command_schema"] == FOLLOW_COMMAND_SCHEMA
        assert start["target_elevation_deg"] == paired["target_elevation_deg"]
        assert 5 <= abs(start["target_elevation_deg"]) <= 12
        signs.add((np.sign(obs[-1]), np.sign(obs[-2])))
        if seed in (9001, 8006):
            assert np.sign(obs[-2]) == (1 if seed == 9001 else -1)
    assert len(signs) == 4
    opts = {"target_heading_deg": 0, "target_speed_m_s": env.cruise}
    up, info = env.reset(seed=42, options={**opts, "target_elevation_deg": 10})
    down, other = env.reset(seed=42, options={**opts, "target_elevation_deg": -10})
    np.testing.assert_array_equal(up[:-2], down[:-2])
    assert up[-1] == down[-1] == 0
    assert up[-2] == -down[-2] == pytest.approx(np.sin(np.radians(10)))
    assert up[-3] == pytest.approx(np.cos(np.radians(10)))
    assert info["target_vertical_speed_m_s"] == -other["target_vertical_speed_m_s"]
    assert info["target_horizontal_speed_m_s"] == pytest.approx(env.cruise * up[-3])
    planar = SwimmingEnv(species, "locomote")
    with pytest.raises(ValueError, match="locomote"):
        planar.reset(options={"target_elevation_deg": 10})
    assert planar.reset(seed=42, options=opts)[0][-2] == 0


@pytest.mark.parametrize("species", SPECIES)
@pytest.mark.parametrize("elevation", [-15, 15])
def test_follow_grades_motion_relative_to_the_requested_ray(monkeypatch, species, elevation):
    """Feed a known track through the actual observation, reward, termination and trace code."""
    traces = []
    env = SwimmingEnv(species, "follow_direction", on_episode=traces.append)
    options = {"target_heading_deg": 0, "target_speed_m_s": env.cruise, "target_elevation_deg": elevation}
    env.reset(seed=42, options=options)
    heading = env._bearing()
    horizontal = env.cruise * np.cos(np.radians(elevation))
    vertical = env.cruise * np.sin(np.radians(elevation))
    velocity = np.array([horizontal * np.cos(heading), horizontal * np.sin(heading), vertical])

    def advance(_targets):
        t = (env.steps + 1) * env.decision_dt
        env.mantle.subtree_com[:] = env.origin + velocity * t
        return None, t, {}

    monkeypatch.setattr(env, "_advance", advance)
    for _ in range(env.max_steps):
        obs, _, terminated, truncated, info = env.step(np.zeros(4))
        assert not terminated and info["within_limits"]
        assert obs[-6] == pytest.approx(0)
    assert truncated and info["is_success"] and traces[0]["passed"]
    assert info["peak_vertical_m"] > 4 * env.depth
    assert info["peak_vertical_error_m"] == pytest.approx(0)
    assert info["speed_m_s"] == pytest.approx(env.cruise)
    assert info["velocity_error_m_s"] == pytest.approx(0)
    assert info["vertical_speed_m_s"] == pytest.approx(vertical)
    assert info["reward_terms"]["depth"] == pytest.approx(0.023)
    assert info["reward_terms"]["speed"] == pytest.approx(0.031)
    for axis in ("x", "y", "vertical"):
        assert info[f"{axis}_m"] == pytest.approx(info[f"target_{axis}_m"])

    # A level swim can get the heading, forward speed and initial depth right
    # but still fail a shallow climb. This failure persists after correction.
    env.reset(seed=42, options={**options, "target_elevation_deg": 5})
    velocity[:2] *= np.cos(np.radians(5)) / np.cos(np.radians(elevation))
    velocity[2] = 0
    for _ in range(round(10 / env.decision_dt)):
        obs, _, terminated, truncated, info = env.step(np.zeros(4))
    assert not terminated and not truncated
    assert abs(info["vertical_error_m"]) < env.depth
    assert obs[-6] == pytest.approx(info["vertical_error_m"])
    assert info["first_failure"] == "vertical_speed" and info["first_failure_s"] == 10
    assert info["reward_terms"]["speed"] < 0.031 and info["reward_terms"]["depth"] < 0.023
    velocity[2] = info["target_vertical_speed_m_s"]
    for _ in range(round(2 / env.decision_dt) + 1):
        *_, info = env.step(np.zeros(4))
    assert info["within_limits"] and info["first_failure"] == "vertical_speed"
    velocity[2] = -env.cruise
    _, _, terminated, truncated, info = env.step(np.zeros(4))
    assert terminated and not truncated and not info["is_success"]


@pytest.mark.parametrize("species", SPECIES)
def test_recovery_applies_one_second_of_signed_force_and_checks_return_to_station(species, monkeypatch):
    env = SwimmingEnv(species, "recover")
    zero = np.zeros(4)
    with pytest.raises(ValueError):
        env.reset(options={"target_speed_m_s": 0.01})
    env.reset(seed=9001)
    assert env.push < 0
    forces = []
    advance = env.solver.step

    def capture(data):
        forces.append(env.mantle.xfrc_applied[2])
        advance(data)

    monkeypatch.setattr(env.solver, "step", capture)
    for _ in range(round(2 / env.decision_dt)):
        *_, info = env.step(zero)
    assert info["scored"]
    before = info["vertical_m"]
    for _ in range(round(1 / env.decision_dt)):
        *_, info = env.step(zero)
        assert not info["scored"]
    assert info["vertical_m"] < before and not env.mantle.xfrc_applied.any()
    # The transient is excluded, then the same depth miss sticks after recovery.
    env.data.qpos[2] = env.origin[2] - 2 * env.depth
    *_, info = env.step(zero)
    assert info["first_failure"] is None and not info["within_limits"]
    hz = round(1 / env.model.opt.timestep)
    assert forces == [0] * (2 * hz) + [env.push] * hz + [0] * env.substeps
    env.steps = round(10 / env.decision_dt) - 1
    env.data.time = env.steps * env.decision_dt
    *_, info = env.step(zero)
    assert info["first_failure"] == "depth" and info["first_failure_s"] == 10
    env.data.qpos[2] = env.model.qpos0[2]
    *_, info = env.step(zero)
    assert info["first_failure"] == "depth" and not info["is_success"]
    env.reset(seed=8006)
    assert env.push > 0


@pytest.mark.parametrize("species", SPECIES)
@pytest.mark.parametrize("dt", [0.002, 0.001])
def test_forces_are_observational_and_a_failed_interval_stays_out_of_the_trace(species, dt):
    recorded = []
    env = SwimmingEnv(species, "locomote", timestep_s=dt, on_episode=recorded.append, record_forces=True)
    plain = SwimmingEnv(species, "locomote", timestep_s=dt)
    opts = {"target_speed_m_s": 0.75 * env.cruise, "target_heading_deg": 0}
    obs, info = env.reset(seed=4, options=opts)
    np.testing.assert_array_equal(obs, plain.reset(seed=4, options=opts)[0])
    action = np.full(4, 0.1)
    expected = plain.step(action)
    actual = env.step(action)
    np.testing.assert_array_equal(actual[0], expected[0])
    assert actual[1:] == expected[1:]
    env.data.warning.number[0] = 1
    obs, reward, term, trunc, failure = env.step(action)
    assert failure["physics_failure"] and failure["first_failure"] == "physics_warning"
    assert term and not trunc and reward == -10 and actual[-1]["reward_terms"].keys() == failure["reward_terms"].keys()
    np.testing.assert_array_equal(obs, actual[0])
    (trace,) = recorded
    json.dumps(trace, allow_nan=False)
    assert not trace["passed"] and trace["duration_s"] == 0.01
    assert len(trace["actions"]) == len(trace["samples"]) == 2
    assert "water_vertical_N" not in trace["samples"][0]
    sample = trace["samples"][1]
    assert sample["positive_actuator_work_J"] >= 0
    assert np.isfinite([sample["water_vertical_N"], sample["water_forward_N"]]).all()
    with pytest.raises(gym.error.ResetNeeded):
        env.step(action)


def test_swimmer_validation_and_seeded_hover():
    for args in ((SPECIES[0], "unknown"), ("other", "hold")):
        with pytest.raises(ValueError):
            SwimmingEnv(*args)
    with pytest.raises(ValueError):
        SwimmingEnv(SPECIES[0], "hold", timestep_s=0.003)
    with pytest.raises(ValueError):
        SwimmingEnv(SPECIES[0], "hold", record_forces=True)
    env = SwimmingEnv(SPECIES[0], "locomote")
    obs, info = env.reset(seed=4)
    assert info["target_speed_m_s"] == info["target_heading_deg"] == 0 and not obs[-3:].any()


def test_shortened_trial_cannot_pass_during_settling():
    trace = []
    env = SwimmingEnv(SPECIES[0], "follow_direction", on_episode=trace.append)
    env.max_steps = 1
    env.reset(seed=8006)
    *_, terminated, truncated, info = env.step(np.zeros(4))
    assert truncated and not terminated and not info["is_success"]
    assert not trace[0]["passed"] and trace[0]["first_failure"] == "incomplete"
    assert trace[0]["first_failure_s"] == trace[0]["duration_s"] < trace[0]["horizon_s"]


@pytest.mark.parametrize("species", SPECIES)
def test_hold_reward_preserves_physical_rates_and_single_stop_cost(species):
    from examples.shared.swim_screen import DECISION_S, limits, reward_terms

    sample = dict(vertical_m=0, tilt_deg=0, drift_m=0, within_limits=True, physics_failure=False)
    bounds = limits(species)
    perfect = reward_terms(sample, bounds, False)
    assert sum(perfect.values()) / DECISION_S == pytest.approx(10)
    assert reward_terms(sample, bounds, True)["termination"] == -5
    assert sum(reward_terms({**sample, "physics_failure": True}, bounds, True).values()) == -10

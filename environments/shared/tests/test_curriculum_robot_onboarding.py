"""An uncatalogued biped exercises the same physics recorder, SB3 callbacks and replay as production robots."""

from __future__ import annotations

import csv
from contextlib import nullcontext
from types import SimpleNamespace

import gymnasium as gym
import mujoco
import numpy as np
import pytest

from environments.shared import robot_eval, robot_hardware, species_registry, stage_manifest
from environments.shared.model_id import ModelId
from environments.shared.reporting.robot_load_replay import _trial
from environments.shared.robot_rollout import RobotRolloutCallback, RobotRolloutMonitor

RIG = ModelId("fixture_biped", "robot")
_PROFILE = """
schema = "mesozoic.robot-hardware/v1"
species = "fixture_biped"
embodiment = "robot"
physics_revision = 1
hardware_revision = "fixture-v1"
load_frame = "joint_output"
excluded_parts = ["plate"]

[rails]
main = 12.0

[components.servo]
rail = "main"
source = "Synthetic fixture"
status = "provisional"
scenario = "test"
continuous_output_nm = 1.0

[drives]
eta = { joint = "pivot_a", component = "servo", limb = "l" }
zeta = { joint = "pivot_b", component = "servo", limb = "r", efficiency = 0.8 }

[spring_groups]
ankle = ["ferrule", "bridge"]

[mechanisms]
geometry_revision = "test-frame"
source = "Synthetic fixture"

[[mechanisms.hinges]]
joint = "pivot_b"
bearing = "sleeve"
output = "shaft"
"""

# The two drives are deliberately in the opposite order to their TOML entries and foot sensors.
_XML = """
<mujoco model="test_rig">
  <option timestep="0.001"/>
  <default>
    <joint axis="0 1 0" range="-45 45" damping=".01"/>
    <position kp="12" kv=".1" forcerange="-2 2"/>
  </default>
  <worldbody>
    <geom name="floor" type="plane" size="1 1 .01"/>
    <body pos="0 0 .139">
      <freejoint/>
      <geom name="plate" type="box" size=".02 .11 .02"/>
      <body pos="0 .08 0">
        <joint name="pivot_a"/>
        <geom type="capsule" fromto="0 0 0 0 0 -.12" size=".01"/>
        <body pos="0 0 -.12">
          <joint name="ferrule" stiffness="3"/>
          <geom name="pad_a" type="box" size=".04 .02 .02"/>
          <site name="touch_a" size=".05"/>
        </body>
      </body>
      <body pos="0 -.08 0">
        <joint name="pivot_b"/>
        <geom type="capsule" fromto="0 0 0 0 0 -.12" size=".01"/>
        <body pos="0 0 -.12">
          <joint name="bridge" stiffness="4"/>
          <geom name="pad_b" type="box" size=".04 .02 .02"/>
          <site name="touch_b" size=".05"/>
        </body>
      </body>
    </body>
  </worldbody>
  <sensor>
    <touch name="l_pad" site="touch_a"/><touch name="r_pad" site="touch_b"/>
    <accelerometer name="imu" site="touch_b"/>
  </sensor>
  <actuator><position name="zeta" joint="pivot_b"/><position name="eta" joint="pivot_a"/></actuator>
</mujoco>
"""


class _Biped(gym.Env):
    """Two drives, two passive hinges and a frame with unknown structural ratings."""

    _substep_probe_hook = None
    _command_state = None
    _foot_sensor_groups = ((0,), (1,))
    max_episode_steps = 4
    frame_skip = 5
    training_rollouts = False
    actuation_delay_steps = 0
    episode_physics_factors = None
    nominal_physics = nullcontext

    def __init__(self):
        self.action_space = gym.spaces.Box(-1, 1, (2,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (2,), np.float32)
        self.model = mujoco.MjModel.from_xml_string(_XML)
        self.data = mujoco.MjData(self.model)
        self.dt = self.frame_skip * self.model.opt.timestep

    def _root_subtree_geoms(self):
        return np.flatnonzero(self.model.geom_bodyid != 0)

    def _static_floor_geoms(self):
        return (self.model.geom("floor").id,)

    def _foot_contact_forces(self):
        return tuple(self.data.sensordata[:2])

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self._step_count = 0
        return self.data.actuator_length.astype(np.float32), {}

    def step(self, action):
        self.data.ctrl[:] = action
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
            if self._substep_probe_hook:
                self._substep_probe_hook()
        self._step_count += 1
        return self.data.actuator_length.astype(np.float32), 0.0, False, self._step_count >= self.max_episode_steps, {}


@pytest.fixture
def rig(tmp_path, monkeypatch):
    # Supply the identity and stage a registered model gets from the manifests.
    monkeypatch.setattr(robot_hardware, "REPOSITORY_ROOT", tmp_path)
    path = RIG.path(tmp_path / "configs") / "hardware.toml"
    path.parent.mkdir(parents=True)
    path.write_text(_PROFILE, encoding="utf-8")
    monkeypatch.delenv("MESOZOIC_ROBOT_BENCH", raising=False)
    monkeypatch.delenv("MESOZOIC_ROBOT_ROLLOUTS", raising=False)
    monkeypatch.setattr(species_registry, "env_class", lambda model_id: _Biped)
    monkeypatch.setattr(stage_manifest, "resolve_stage_key", lambda model_id, stage: SimpleNamespace(id=stage))
    monkeypatch.setattr(robot_eval, "_revision", lambda model_id: 1)
    return robot_hardware.load_hardware(path, RIG, 1)


def test_incompatible_drive_is_identified_before_training(rig):
    model = _Biped().model
    robot_hardware.validate_hardware(rig, model)
    model.actuator_gear[0, 0] = 2
    with pytest.raises(ValueError, match="zeta"):
        robot_hardware.validate_hardware(rig, model)


@pytest.mark.parametrize("malformed", [False, True])
def test_rollout_and_scheduled_evaluation(rig, tmp_path, malformed, caplog):
    sb3 = pytest.importorskip("stable_baselines3")
    from stable_baselines3.common.monitor import Monitor

    from environments.shared.eval_diagnostics import StageAwareEvalCallback

    if malformed:
        robot_hardware.profile_path(RIG).write_text("schema = [", encoding="utf-8")
    with RobotRolloutMonitor(_Biped()) as training, Monitor(_Biped()) as evaluation:
        training.unwrapped.training_rollouts = True
        monitor = RobotRolloutCallback()
        panel = StageAwareEvalCallback(
            evaluation,
            stage="hold",
            model_id=RIG,
            ledger_dir=tmp_path,
            eval_freq=2,
            n_eval_episodes=1,
            horizon=evaluation.unwrapped.max_episode_steps,
            control_dt=evaluation.unwrapped.dt,
            verbose=0,
        )
        policy = sb3.PPO(
            "MlpPolicy",
            training,
            n_steps=4,
            batch_size=4,
            n_epochs=1,
            seed=17,
            device="cpu",
            policy_kwargs={"net_arch": [4]},
        )
        policy.learn(4, callback=[monitor, panel])
    assert monitor.summary()["measured_episodes"] == 1
    assert panel.robot_health.latest["measured"] == 1
    with (tmp_path / robot_eval.ROBOT_LEDGER_FILENAME).open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 4
    assert {(row["timesteps"], row["actuator"]) for row in rows} == {
        (step, drive) for step in ("2", "4") for drive in ("eta", "zeta")
    }
    assert all(row["demand_coverage"] == "verified" and row["coverage"] == "measured" for row in rows)
    if malformed:
        assert "raw loads only" in caplog.text
        assert all(not row["hardware_digest"] and row["rating_status"] == "unavailable" for row in rows)
        assert all(not row.get("tracking_peak_foot") for row in rows)
        return
    assert {row["hardware_digest"] for row in rows} == {rig.digest}
    assert {(row["actuator"], row["tracking_peak_foot"]) for row in rows} == {("eta", "l"), ("zeta", "r")}
    with (tmp_path / robot_eval.ROBOT_PART_FILENAME).open() as stream:
        parts = list(csv.DictReader(stream))
    assert {part["part"] for part in parts} == {"shaft", "sleeve"}
    assert all(part["coverage"] == "estimated" and not part["margin"] for part in parts)


def test_continuous_replay_uses_profile_bindings(rig):
    with _Biped() as env:
        trial = _trial(
            env,
            RIG,
            seed=17,
            duration_s=0.04,
            settle_steps=0,
            policy=None,
            fixed=np.array([0.2, -0.1]),
            scenario="stiffness_scale",
            value=0.5,
            hardware=rig,
        )
    assert trial["steps"] == 2 * trial["stage_prefix_steps"] == 8
    assert trial["power"]["power_status"] == "unavailable"
    assert {part["part"] for part in trial["parts"]} == {"shaft", "sleeve"}
    assert all(part["peak_load"] is not None and part["margin"] is None for part in trial["parts"])
    drives = {row["actuator"]: row for row in trial["drives"]}
    assert drives["zeta"]["continuous_nm"] == 0.8
    assert drives["eta"]["continuous_nm"] == 1
    assert drives["zeta"]["peak_nm"] == 2
    assert drives["zeta"]["tracking_peak_foot"] == "r"
    assert drives["eta"]["tracking_peak_foot"] == "l"
    assert drives["eta"]["rolling_1s_rms_nm"] is None
    joints = {row["joint"]: row for row in trial["joints"]}
    assert joints["ferrule"]["stiffness_nm_per_rad"] == 1.5
    assert joints["bridge"]["stiffness_nm_per_rad"] == 2
    assert joints["bridge"]["peak_spring_nm"] > 0

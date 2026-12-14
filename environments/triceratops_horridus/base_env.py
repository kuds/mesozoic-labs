"""Level-ground standing and command-driven walking for Triceratops horridus (decisions D32, D50-D53).

The species base: the task, the rewards and every method the plant contract hashes (``_cache_ids``, ``_get_obs``,
``_scale_action``), with the termination and the per-episode reset, shared by the species' embodiments, so a later
anatomical model moves no qualname of the robot's.  An embodiment (``robot/env.py``) sets ``embodiment``,
``MODEL_PATH``, ``FOOT_SUPPORT``, ``REWARD_PROBE`` and ``action_filter_cutoff_hz``; this class is never instantiated
itself.

Observation (``quadrupedal-heading-free/v1``, 59 values on the robot; configs/plant_versions.toml note 25): the joint
positions and velocities (``qpos[7:]``, ``qvel[6:]``), the torso's projected gravity from the free root's own
quaternion, the IMU gyro, the torso's velocity in its gravity-aligned heading frame (privileged: no sensor on the robot
gives it, as in the build), the IMU accelerometer, the four foot loads (N, one touch sensor each, in ``FEET`` order)
and the 3-wide body-relative command, last (zeros under ``command_mode = "none"``).  Nothing in it reads the world
heading.

Actions: one per actuator, a residual about the ``home`` controls (``home-keyframe-residual/v1``).

The task has no target, no course and no success event (decision D50): the hold stage holds the spawn, and the
locomote stage follows the whole-episode command of its ``[commands]`` table through the base class's tracking term,
with the hold stage's weights on a stand episode (the stand block, decision D-D62).  Nothing ends an episode but a fall.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from environments.shared.actuation_delay import ACTUATION_DELAY_ENV_KEYS
from environments.shared.base_env import BaseDinoEnv
from environments.shared.direction_commands import DirectionCommandConfig
from environments.shared.episode_physics import EPISODE_PHYSICS_ENV_KEYS
from environments.shared.heading_observation import heading_free_root_segments
from environments.shared.observation_noise import OBSERVATION_NOISE_ENV_KEYS
from environments.shared.reward_functions import reward_target_centered_height

#: The four feet in observation and info order (the Brachiosaurus's order): front right, front left, rear right,
#: rear left.  Each foot is one touch sensor ``<foot>_normal_load`` on its sole's load-cell site.
FEET = ("fr", "fl", "rr", "rl")


class TriceratopsHorridusEnv(BaseDinoEnv):
    """Stand, then walk at a commanded speed and heading on level ground, on four feet."""

    #: Set by each embodiment subclass: its embodiment and its MJCF.
    embodiment: str
    MODEL_PATH: Path
    #: The species' training label (species_registry.get_species_config).
    HEIGHT_LABEL = "Torso height"
    #: No success event: no course and no arrival (decision D50), as on six of the seven other models.
    SUCCESS_KEYS: tuple[str, ...] = ()
    supported_training_backends = ("stable-baselines3",)
    action_mapping = "home-keyframe-residual/v1"
    #: The shared opt-in features this species forwards (decisions D32, D33, D37, D38), each off at ``None``, carved
    #: out of the task fingerprint while off (task_fingerprint.inert_opt_in_env_kwargs), so turning them on is the
    #: stage's choice and a stage that leaves them off hashes as before.
    OPT_IN_TASK_KWARGS = (
        ("build_reference", False, ("build_reference",)),
        ("reference_drive", 0.0, ("reference_drive",)),
        ("actuation_delay_range_s", None, ACTUATION_DELAY_ENV_KEYS),
        *((name, None, (name,)) for name in EPISODE_PHYSICS_ENV_KEYS),
        ("observation_noise_std", None, OBSERVATION_NOISE_ENV_KEYS),
    )
    _camera_distance = 1.6
    _camera_azimuth = 120
    _camera_elevation = -15
    _camera_track_body = "torso"

    def __init__(
        self,
        render_mode: str | None = None,
        frame_skip: int = 20,
        timestep: float = 0.001,
        max_episode_steps: int = 1000,
        forward_vel_weight: float = 0.0,
        backward_vel_penalty_weight: float = 0.0,
        forward_vel_max: float = 0.25,
        alive_bonus: float = 1.0,
        energy_penalty_weight: float = 0.01,
        fall_penalty: float = -50.0,
        posture_weight: float = 1.0,
        height_weight: float = 0.5,
        height_tolerance: float = 0.03,
        drift_penalty_weight: float = 0.0,
        heading_weight: float = 0.0,
        lateral_penalty_weight: float = 0.0,
        spin_penalty_weight: float = 0.0,
        smoothness_weight: float = 0.0,
        gait_symmetry_weight: float = 0.0,
        healthy_z_range: tuple[float, float] = (0.19, 0.6),
        max_tilt_angle: float = 0.611,
        reset_noise_scale: float = 0.02,
        perturbation_capture_velocity_multiple: float = 0.0,
        perturbation_interval: float = 2.0,
        perturbation_jitter: float = 0.5,
        perturbation_duration: float = 0.2,
        perturbation_direction: str = "uniform_horizontal",
        command_mode: str = "none",
        command_config: DirectionCommandConfig | None = None,
        # The shared opt-in features, each off by default and forwarded unchanged; the robot's stage TOMLs turn them on
        # (decisions D32, D33, D37, D38).
        actuation_delay_range_s: tuple[float, float] | None = None,
        actuation_delay_eval_s: float | None = None,
        randomize_friction: tuple[float, float] | None = None,
        randomize_body_mass_scale: tuple[float, float] | None = None,
        randomize_actuator_kp_scale: tuple[float, float] | None = None,
        randomize_actuator_force_limit_scale: tuple[float, float] | None = None,
        randomize_total_mass_scale: tuple[float, float] | None = None,
        randomize_payload_kg: tuple[float, float] | None = None,
        observation_noise_std: Mapping[str, float] | None = None,
        observation_noise_eval: bool = False,
        build_reference: bool = False,
        reference_drive: float = 0.0,
    ):
        # Every weight the stand block may swap is a constructor parameter held under its own name and read in step().
        if (build_reference or reference_drive) and self.embodiment != "robot":
            raise ValueError("build_reference requires the 60 cm robot")
        if not 0 <= reference_drive <= 1 or (reference_drive and command_mode == "none"):
            raise ValueError("reference_drive needs a live command and a drive setting in (0, 1]")
        self.reference_drive = reference_drive
        self.build_reference = build_reference
        self.backward_vel_penalty_weight = backward_vel_penalty_weight
        self.forward_vel_max = forward_vel_max
        self.posture_weight = posture_weight
        self.height_weight = height_weight
        self.height_tolerance = height_tolerance
        self.drift_penalty_weight = drift_penalty_weight
        self.heading_weight = heading_weight
        self.lateral_penalty_weight = lateral_penalty_weight
        self.spin_penalty_weight = spin_penalty_weight
        self.smoothness_weight = smoothness_weight
        self.gait_symmetry_weight = gait_symmetry_weight
        # Action history for the smoothness term (cleared by _reset_episode_state).
        self._prev_action: np.ndarray | None = None
        # Diagonal-pair touchdown tracking for the quadruped gait-symmetry term, at 2 N.
        self._init_quadruped_gait_state(contact_threshold=2.0)
        super().__init__(
            model_path=str(self.MODEL_PATH),
            render_mode=render_mode,
            frame_skip=frame_skip,
            max_episode_steps=max_episode_steps,
            forward_vel_weight=forward_vel_weight,
            alive_bonus=alive_bonus,
            energy_penalty_weight=energy_penalty_weight,
            fall_penalty=fall_penalty,
            healthy_z_range=healthy_z_range,
            max_tilt_angle=max_tilt_angle,
            reset_noise_scale=reset_noise_scale,
            perturbation_capture_velocity_multiple=perturbation_capture_velocity_multiple,
            perturbation_interval=perturbation_interval,
            perturbation_jitter=perturbation_jitter,
            perturbation_duration=perturbation_duration,
            perturbation_direction=perturbation_direction,
            command_mode=command_mode,
            command_config=command_config,
            actuation_delay_range_s=actuation_delay_range_s,
            actuation_delay_eval_s=actuation_delay_eval_s,
            randomize_friction=randomize_friction,
            randomize_body_mass_scale=randomize_body_mass_scale,
            randomize_actuator_kp_scale=randomize_actuator_kp_scale,
            randomize_actuator_force_limit_scale=randomize_actuator_force_limit_scale,
            randomize_total_mass_scale=randomize_total_mass_scale,
            randomize_payload_kg=randomize_payload_kg,
            observation_noise_std=observation_noise_std,
            observation_noise_eval=observation_noise_eval,
        )
        # The stage TOMLs declare the physics step because the shared readers of a stage's control step (the result
        # bundle's evidence, the gates, the episode trace, the hold and command-tracking reports, eval_diagnostics)
        # take stage_config.json's timestep, 0.002 s when absent; the model's own step is the only value accepted.
        if float(timestep) != float(self.model.opt.timestep):
            raise ValueError(f"timestep {timestep!r} s is not the model's {float(self.model.opt.timestep)!r} s")
        self.timestep = float(timestep)

    # ------------------------------------------------------------------ plant interface (hashed)
    def _cache_ids(self) -> None:
        """Cache the home keyframe, the torso, floor, IMU and foot-sensor ids and the nominal plant's constants.

        Every name is resolved and a missing one raises.  The body mass and the contact threshold are the nominal
        plant's, read here once: nothing reads a live mass in the observation or the reward, so the per-episode
        physics randomisation moves neither.
        """
        self._cache_home_keyframe("Triceratops horridus")
        self.torso_id = self.model.body("torso").id
        self.floor_geom_id = self.model.geom("floor").id
        self._sensor_quat_start = int(self.model.sensor("imu_orientation").adr[0])
        self._sensor_gyro_start = int(self.model.sensor("imu_angular_velocity").adr[0])
        self._sensor_accel_start = int(self.model.sensor("imu_specific_force").adr[0])
        self._foot_sensor_groups = tuple((int(self.model.sensor(foot + "_normal_load").adr[0]),) for foot in FEET)
        self.target_standing_z = float(self.model.key_qpos[self._reset_keyframe_id, 2])
        self.body_mass = float(self.model.body_subtreemass[self.torso_id])
        self._contact_threshold = 0.02 * self.body_mass * abs(float(self.model.opt.gravity[2]))
        soles = {self.model.geom(foot + "_sole").id for foot in FEET}
        self._body_ground_geoms = set(self._root_subtree_geoms()) - soles

    def _scale_action(self, action: np.ndarray) -> np.ndarray:
        """Each actuator's residual about its home control, scaled by the half range on its side of home."""
        residual = np.clip(action, -1.0, 1.0)
        lo, hi = self.model.actuator_ctrlrange.T
        span = np.where(residual < 0, self._home_ctrl - lo, hi - self._home_ctrl)
        return np.asarray(self._home_ctrl + residual * span)

    def _get_obs(self) -> np.ndarray:
        """The ``quadrupedal-heading-free/v1`` observation, float32, the command last."""
        gravity, velocity = heading_free_root_segments(self.data.qpos, self.data.qvel[:3])
        sensors = self.data.sensordata
        return np.asarray(
            np.concatenate(
                (
                    self.data.qpos[7:],
                    self.data.qvel[6:],
                    gravity,
                    sensors[self._sensor_gyro_start : self._sensor_gyro_start + 3],
                    velocity,
                    sensors[self._sensor_accel_start : self._sensor_accel_start + 3],
                    self._foot_contact_forces(),
                    self._command,
                )
            ),
            dtype=np.float32,
        )

    def _randomized_friction_geoms(self) -> np.ndarray:
        """The four capsule soles: ``randomize_friction`` writes the floor and the soles only, as the build writes
        its floor and soles (design record §6, R5), so the robot's self-contacts keep their authored friction."""
        return np.array([self.model.geom(foot + "_sole").id for foot in FEET], dtype=np.int64)

    # ------------------------------------------------------------------ task
    def _reset_episode_state(self) -> None:
        """Clear the action history and the gait tracking; nothing here draws a random number.

        ``BaseDinoEnv.reset`` has already set the drift anchor and the reference heading from the spawn.
        """
        self._prev_action = None
        self._prev_prev_action = None
        self._reset_quadruped_gait_state()

    def _get_reward_info(self, action: np.ndarray) -> tuple[float, dict[str, float]]:
        """The species reward, one left-associated chain, and its breakdown under the Brachiosaurus's info keys.

        The forward, heading and lateral terms read :meth:`_forward_reference_2d` and the drift term
        :meth:`_drift_anchor_2d`: the spawn's heading and position under ``command_mode = "none"``, the commanded
        heading and the command event's start under the locomote stage's live command (decision D-D62).  The base
        class adds the command-tracking term on a live-command stage.
        """
        info: dict[str, Any] = {}
        torso = self.data.xpos[self.torso_id]
        quat = self.data.sensordata[self._sensor_quat_start : self._sensor_quat_start + 4]
        forward_ref_2d = self._forward_reference_2d()
        vel_2d = self.data.qvel[0:2]

        reward_alive = self._reward_alive()
        info["reward_alive"] = reward_alive
        reward_forward, reward_backward, reward_drift = self._progress_terms(info, vel_2d, forward_ref_2d, torso[:2])
        reward_heading, reward_lateral = self._heading_terms(info, quat, forward_ref_2d, vel_2d)

        reward_posture, tilt_angle = self._compute_posture_reward(quat, self.posture_weight)
        info["tilt_angle"] = tilt_angle
        info["reward_posture"] = reward_posture

        torso_height = self._clearance(torso)
        reward_height, height_error, _ = reward_target_centered_height(
            torso_height, self.target_standing_z, self.height_tolerance, self.height_weight
        )
        info["pelvis_height"] = torso_height
        info["height_error"] = float(height_error)
        info["reward_height"] = float(reward_height)

        pelvis_angular_vel, pelvis_yaw_vel = self._compute_pelvis_diagnostics()
        info["pelvis_angular_vel"] = pelvis_angular_vel
        info["pelvis_yaw_vel"] = pelvis_yaw_vel
        reward_spin, spin_instability = self._compute_angular_velocity_penalty(self.spin_penalty_weight)
        info["spin_instability"] = spin_instability
        info["reward_spin"] = reward_spin

        reward_energy = self._reward_energy(action)
        info["reward_energy"] = reward_energy
        reward_smoothness, action_delta = self._reward_action_smoothness(action)
        info["action_delta"] = action_delta
        info["reward_smoothness"] = reward_smoothness

        # Per-foot MIN across the substeps (BaseDinoEnv._aggregated_foot_contact_forces), the front pair under the
        # biped keys, as on the Brachiosaurus.
        fr_contact, fl_contact, rr_contact, rl_contact = self._aggregated_foot_contact_forces()
        info["r_foot_contact"] = float(fr_contact)
        info["l_foot_contact"] = float(fl_contact)
        info["rr_foot_contact"] = float(rr_contact)
        info["rl_foot_contact"] = float(rl_contact)
        reward_gait_sym, alternation_ratio = self._compute_quadruped_gait_symmetry(
            float(fr_contact), float(fl_contact), float(rr_contact), float(rl_contact), self.gait_symmetry_weight
        )
        info["alternation_ratio"] = alternation_ratio
        info["contact_asymmetry"] = alternation_ratio
        info["reward_gait_symmetry"] = reward_gait_sym

        total_reward = (
            reward_alive
            + reward_forward
            + reward_backward
            + reward_drift
            + reward_heading
            + reward_lateral
            + reward_posture
            + reward_height
            + reward_spin
            + reward_energy
            + reward_smoothness
            + reward_gait_sym
        )
        info["reward_total"] = float(total_reward)
        return float(total_reward), info

    def _is_terminated(self) -> tuple[bool, dict[str, Any]]:
        """A non-finite state, the torso's height or tilt out of range, or a floor contact on anything but a sole."""
        if not (np.all(np.isfinite(self.data.qpos)) and np.all(np.isfinite(self.data.qvel))):
            return True, {"termination_reason": "nonfinite_state"}
        terminated, info = self._root_termination(self.torso_id, "torso_height")
        if terminated:
            return True, info
        contact, reason = self._check_floor_contact(self._body_ground_geoms, self.floor_geom_id)
        if contact:
            info["termination_reason"] = reason
            return True, info
        return False, info

"""The species base environment of the anatomical and robot Compsognathus MuJoCo models.

Actions are normalized residuals about the gravity-preloaded ``home`` controls. Both
embodiments read the repository's heading-free bipedal layout (``bipedal-heading-free/v1``,
:meth:`CompsognathusLongipesEnv._get_obs`): joint state, projected gravity, the pelvis
gyro, the heading-frame root velocity, the pelvis accelerometer and the two foot
channels, followed by the 3-dim body-relative command segment (BEHAVIOR_RECIPES_PLAN
§4.6; zeros under ``command_mode = "none"``). That is 51 values on the anatomical model
(since its policy interface r7) and 41 on the robot (since its policy interface r4),
whose foot channels read floor-contact force rather than its touch sensors. The scene
holds the animal and the floor alone: the prey target and its task went with the hunt
(decision D-D59). Camera pixels are available separately; these MLP policies are
simulation baselines, not onboard policies.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import mujoco
import numpy as np

from environments.compsognathus_longipes.model import pelvis_subtree_body_ids
from environments.shared.base_env import BaseDinoEnv
from environments.shared.direction_commands import DirectionCommandConfig
from environments.shared.heading_observation import heading_free_root_segments
from environments.shared.stance_diagnostics import derive_stance_info


class CompsognathusLongipesEnv(BaseDinoEnv):
    """Balance, push recovery and locomotion.

    The species base (decision D-D33): the task, the rewards and the hashed
    policy-interface methods both embodiments share, on the linear
    home-keyframe residual the robot keeps and the heading-free observation
    both read.  An embodiment subclass (``anatomical/env.py``,
    ``robot/env.py``) sets ``embodiment``, ``MODEL_PATH`` and
    ``nominal_pelvis_height``; this class is never instantiated itself.
    """

    #: Set by each embodiment subclass: its embodiment, its MJCF and the
    #: home-keyframe pelvis height the default healthy_z_range is scaled from.
    embodiment: str
    MODEL_PATH: Path
    nominal_pelvis_height: float
    #: The species' training labels (species_registry.get_species_config).
    HEIGHT_LABEL = "Pelvis height"
    #: No success event: target reaching, its only one, was removed with the
    #: hunt and the prey (decision D-D59).
    SUCCESS_KEYS: tuple[str, ...] = ()
    #: The observation's foot channels as floor-contact geom groups, by geom
    #: name, right foot first as in ``_foot_sensor_groups``: each channel sums
    #: its geoms' normal force against the floor (``_cache_ids`` resolves them
    #: into ``_foot_observation_floor_geoms``).  None, the default, keeps the
    #: touch sensors.  The robot names its soles: they collide with each
    #: other, and its touch sensors count sole-on-sole force as support.
    FOOT_OBSERVATION_FLOOR_GEOMS: tuple[tuple[str, ...], ...] | None = None
    supported_training_backends = ("stable-baselines3",)
    action_mapping = "home-keyframe-residual/v1"
    _camera_distance = 1.15
    _camera_azimuth = 135
    _camera_elevation = -18
    _camera_track_body = "pelvis"

    def __init__(
        self,
        render_mode: str | None = None,
        frame_skip: int = 10,
        max_episode_steps: int = 1000,
        forward_vel_weight: float = 0.0,
        forward_vel_max: float = 0.25,
        alive_bonus: float = 1.0,
        energy_penalty_weight: float = 0.02,
        fall_penalty: float = -25.0,
        posture_weight: float = 1.0,
        height_weight: float = 1.0,
        home_pose_weight: float = 0.15,
        smoothness_weight: float = 0.02,
        spin_penalty_weight: float = 0.02,
        drift_penalty_weight: float = 0.5,
        lateral_penalty_weight: float = 0.1,
        heading_weight: float = 0.0,
        gait_symmetry_weight: float = 0.0,
        healthy_z_range: tuple[float, float] | None = None,
        max_tilt_angle: float = 0.7,
        reset_noise_scale: float = 0.01,
        perturbation_capture_velocity_multiple: float = 0.0,
        perturbation_interval: float = 2.0,
        perturbation_jitter: float = 0.5,
        perturbation_duration: float = 0.20,
        perturbation_direction: str = "uniform_horizontal",
        command_mode: str = "none",
        command_config: DirectionCommandConfig | None = None,
    ):
        if render_mode not in (None, "human", "rgb_array"):
            raise ValueError(f"Unsupported render mode: {render_mode!r}")
        if not isinstance(frame_skip, int) or isinstance(frame_skip, bool) or frame_skip <= 0:
            raise ValueError("frame_skip must be a positive integer")
        if not isinstance(max_episode_steps, int) or isinstance(max_episode_steps, bool) or max_episode_steps <= 0:
            raise ValueError("max_episode_steps must be a positive integer")
        if not np.isfinite(forward_vel_max) or forward_vel_max <= 0:
            raise ValueError("forward_vel_max must be finite and positive")
        if not np.isfinite(reset_noise_scale) or not 0 <= reset_noise_scale <= 0.1:
            raise ValueError("reset_noise_scale must be between 0 and 0.1 radians")
        if not np.isfinite(max_tilt_angle) or not 0 < max_tilt_angle < np.pi / 2:
            raise ValueError("max_tilt_angle must be between 0 and pi/2 radians")
        if not np.isfinite(perturbation_capture_velocity_multiple) or perturbation_capture_velocity_multiple < 0:
            raise ValueError("perturbation_capture_velocity_multiple must be finite and nonnegative")
        if perturbation_capture_velocity_multiple > 0:
            for name, value in (
                ("perturbation_interval", perturbation_interval),
                ("perturbation_jitter", perturbation_jitter),
                ("perturbation_duration", perturbation_duration),
            ):
                if not np.isfinite(value):
                    raise ValueError(f"{name} must be finite")

        self.forward_vel_max = forward_vel_max
        self.posture_weight = posture_weight
        self.height_weight = height_weight
        self.home_pose_weight = home_pose_weight
        self.smoothness_weight = smoothness_weight
        self.spin_penalty_weight = spin_penalty_weight
        self.drift_penalty_weight = drift_penalty_weight
        self.lateral_penalty_weight = lateral_penalty_weight
        self.heading_weight = heading_weight
        self.gait_symmetry_weight = gait_symmetry_weight
        self._prev_action: np.ndarray | None = None
        nominal_height = self.nominal_pelvis_height
        height_range = healthy_z_range or (0.60 * nominal_height, 1.45 * nominal_height)
        if len(height_range) != 2 or not 0 < height_range[0] < nominal_height < height_range[1]:
            raise ValueError("healthy_z_range must enclose the model's home pelvis height")

        super().__init__(
            str(self.MODEL_PATH),
            render_mode=render_mode,
            frame_skip=frame_skip,
            max_episode_steps=max_episode_steps,
            forward_vel_weight=forward_vel_weight,
            alive_bonus=alive_bonus,
            energy_penalty_weight=energy_penalty_weight,
            fall_penalty=fall_penalty,
            healthy_z_range=height_range,
            max_tilt_angle=max_tilt_angle,
            reset_noise_scale=reset_noise_scale,
            perturbation_capture_velocity_multiple=perturbation_capture_velocity_multiple,
            perturbation_interval=perturbation_interval,
            perturbation_jitter=perturbation_jitter,
            perturbation_duration=perturbation_duration,
            perturbation_direction=perturbation_direction,
            command_mode=command_mode,
            command_config=command_config,
        )
        self.metadata = {**self.metadata, "render_fps": round(1 / self.dt)}

    def _cache_ids(self) -> None:
        self.pelvis_id = self.model.body("pelvis").id
        self.floor_geom_id = self.model.geom("floor").id
        self._reset_keyframe_id = self.model.key("home").id
        self._home_ctrl = self.model.key_ctrl[self._reset_keyframe_id].copy()
        self._home_qpos = self.model.key_qpos[self._reset_keyframe_id].copy()
        self.target_standing_z = float(self._home_qpos[2])
        self._sensor_gyro_start = int(self.model.sensor("pelvis_gyro").adr[0])
        self._sensor_accel_start = int(self.model.sensor("pelvis_accel").adr[0])
        self._sensor_quat_start = int(self.model.sensor("diagnostic_pelvis_quat").adr[0])
        self._foot_sensor_groups = tuple(
            (int(self.model.sensor(name).adr[0]),) for name in ("r_foot_touch", "l_foot_touch")
        )
        floor_geoms = self.FOOT_OBSERVATION_FLOOR_GEOMS
        self._foot_observation_floor_geoms = (
            None
            if floor_geoms is None
            else tuple(tuple(int(self.model.geom(name).id) for name in group) for group in floor_geoms)
        )
        foot_bodies = {
            int(self.model.site_bodyid[int(self.model.sensor(name).objid[0])])
            for name in ("r_foot_touch", "l_foot_touch")
        }
        dynamic_bodies = set(pelvis_subtree_body_ids(self.model))
        self._body_ground_geoms = {
            i
            for i in range(self.model.ngeom)
            if int(self.model.geom_bodyid[i]) in dynamic_bodies - foot_bodies
            and (self.model.geom_contype[i] or self.model.geom_conaffinity[i])
        }
        self.body_mass = float(self.model.body_mass[list(dynamic_bodies)].sum())
        self._contact_threshold = self.body_mass * abs(float(self.model.opt.gravity[2])) * 0.04
        self._actuated_qpos = self.model.jnt_qposadr[self.model.actuator_trnid[:, 0]].copy()
        self._init_gait_state(contact_threshold=self._contact_threshold)

    def _scale_action(self, action: np.ndarray) -> np.ndarray:
        residual = np.clip(action, -1.0, 1.0)
        minimum, maximum = self.model.actuator_ctrlrange.T
        return cast(
            np.ndarray,
            self._home_ctrl
            + np.where(residual < 0, residual * (self._home_ctrl - minimum), residual * (maximum - self._home_ctrl)),
        )

    def _get_obs(self) -> np.ndarray:
        """The bipedal-heading-free/v1 observation (51 values anatomical, policy interface r7; 41 robot, r4).

        No channel carries the world heading: projected gravity replaces the
        pelvis quaternion and the root's world linear velocity is expressed
        in the gravity-aligned heading frame, both from the free root's own
        quaternion qpos[3:7] (environments/shared/heading_observation.py).
        The gyro and accelerometer stay in their own site frame.  The two
        foot channels are the touch sensors, or, where the embodiment names
        floor-contact geoms (``FOOT_OBSERVATION_FLOOR_GEOMS``, the robot),
        their normal force against the floor alone.  The command is the last
        block (command_frame.command_slice reads obs[-3:]).  The anatomical
        model's layout since its policy interface r4 (D-D31) without the
        target direction and distance; the robot read the world-frame
        bipedal-target/v1 layout through its policy interface r3.
        """
        sensors = self.data.sensordata
        gravity, heading_velocity = heading_free_root_segments(self.data.qpos, self.data.qvel[0:3])
        if self._foot_observation_floor_geoms is None:
            foot_contact = np.array(self._foot_contact_forces())
        else:
            foot_contact = np.array(self._foot_floor_contact_forces())
        return np.asarray(
            np.concatenate(
                [
                    self.data.qpos[7:],
                    self.data.qvel[6:],
                    gravity,
                    sensors[self._sensor_gyro_start : self._sensor_gyro_start + 3],
                    heading_velocity,
                    sensors[self._sensor_accel_start : self._sensor_accel_start + 3],
                    foot_contact,
                    self._command,  # Body-relative command (v_x, v_y, yaw_rate), pre-scaled; zeros unless command_mode != "none"
                ]
            ),
            dtype=np.float32,
        )

    def _get_reward_info(self, action: np.ndarray) -> tuple[float, dict[str, float]]:
        position = self.data.xpos[self.pelvis_id]
        velocity = self.data.qvel[:2]
        # Forward, lateral and heading are read against the episode's forward
        # reference: the spawn's own forward under command_mode "none"
        # (BaseDinoEnv.reset), the commanded heading under a live command; the
        # drift against the drift anchor, the spawn or the command event's
        # start (BaseDinoEnv._forward_reference_2d and _drift_anchor_2d,
        # decision D-D62).
        reference = self._forward_reference_2d()
        anchor = self._drift_anchor_2d()
        forward = float(np.dot(velocity, reference))
        lateral = float(np.dot(velocity, [-reference[1], reference[0]]))
        quaternion = self.data.sensordata[self._sensor_quat_start : self._sensor_quat_start + 4]
        tilt = self._quat_to_tilt(quaternion)
        heading = float(np.dot(self._quat_to_forward_2d(quaternion), reference))
        height = self._clearance(position)
        height_error = (height - self.target_standing_z) / self.target_standing_z
        joint_error = self.data.qpos[self._actuated_qpos] - self._home_qpos[self._actuated_qpos]
        # The support flag stays on the touch sensors on both embodiments,
        # the robot's sole-on-sole force included: the robot's floor-contact
        # support is a reward revision of its own (docs/GAIT_QUALITY_PLAN_2026_09.md
        # PR-G7, gait-r1); only its observation reads the floor.
        right, left = self._aggregated_foot_contact_forces()
        support = float(right + left > self._contact_threshold)
        smoothness, _ = self._reward_action_smoothness(action)
        gait, _ = self._compute_gait_symmetry(right, left, self.gait_symmetry_weight)
        components = {
            "reward_alive": self.alive_bonus * support,
            "reward_forward": self.forward_vel_weight
            * float(np.clip(forward, -self.forward_vel_max, self.forward_vel_max)),
            "reward_energy": -self.energy_penalty_weight * float(np.mean(np.square(action))),
            "reward_posture": self.posture_weight * float(np.exp(-np.square(tilt / 0.25))) * support,
            "reward_height": self.height_weight * float(np.exp(-np.square(height_error / 0.15))) * support,
            "reward_home_pose": -self.home_pose_weight * float(np.mean(np.square(joint_error))),
            "reward_smoothness": smoothness,
            "reward_spin": -self.spin_penalty_weight * float(np.dot(self.data.qvel[3:6], self.data.qvel[3:6])),
            "reward_drift": -self.drift_penalty_weight * float(np.linalg.norm(position[:2] - anchor)),
            "reward_lateral": -self.lateral_penalty_weight * lateral**2,
            "reward_heading": self.heading_weight * heading,
            "reward_gait": gait,
        }
        reward = float(sum(components.values()))
        info = {
            **components,
            "reward_total": reward,
            "forward_vel": forward,
            "pelvis_height": height,
            "tilt_angle": tilt,
            "heading_alignment": heading,
            "r_foot_contact": right,
            "l_foot_contact": left,
            **self._root_gyro_info(),
            "touch_reward_threshold_n": self._contact_threshold,
            "touch_reward_sum_feet_n": right + left,
            "touch_reward_unsupported_duty": 1.0 - support,
            "drift_distance": float(np.linalg.norm(position[:2] - anchor)),
        }
        info.update(derive_stance_info(info))
        return reward, info

    def _is_terminated(self) -> tuple[bool, dict[str, Any]]:
        if not np.all(np.isfinite(self.data.qpos)) or not np.all(np.isfinite(self.data.qvel)):
            return True, {"termination_reason": "nonfinite_state", "success": False}
        height = self._clearance(self.data.xpos[self.pelvis_id])
        quaternion = self.data.sensordata[self._sensor_quat_start : self._sensor_quat_start + 4]
        terminated, reason = self._check_height_tilt_termination(height, self._quat_to_tilt(quaternion))
        if terminated:
            return True, {"termination_reason": reason, "success": False}
        terminated, reason = self._check_floor_contact(self._body_ground_geoms, self.floor_geom_id)
        if terminated:
            return True, {"termination_reason": reason, "success": False}
        return False, {"success": False}

    def _reset_episode_state(self) -> None:
        """Clear the per-episode state: the action history and the gait tracking.

        BaseDinoEnv.reset has already set the drift anchor and the reference
        heading from the spawn; nothing here draws a random number.
        """
        self._prev_action = None
        self._prev_prev_action = None
        self._reset_gait_state()

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        action = np.asarray(action, dtype=np.float64)
        if action.shape != self.action_space.shape or not np.all(np.isfinite(action)):
            raise ValueError(f"Expected a finite action with shape {self.action_space.shape}")
        return super().step(np.clip(action, -1.0, 1.0))

    def render_head_camera(self) -> np.ndarray:
        """Return the single 640×480 RGB camera image, separate from MLP state."""
        renderer: Any = self._renderer
        if renderer is None:
            renderer = mujoco.Renderer(self.model, height=480, width=640)
            self._renderer = renderer
        renderer.update_scene(self.data, camera="head_camera")
        return np.asarray(renderer.render()).copy()

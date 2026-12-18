"""Level-ground standing and forward walking for Allosaurus fragilis."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import numpy as np

from environments.shared.base_env import BaseDinoEnv
from environments.shared.direction_commands import DirectionCommandConfig
from environments.shared.heading_observation import heading_free_root_segments
from environments.shared.reward_functions import (
    ACTION_SATURATION_RAMP_START,
    reward_action_saturation,
    reward_bilateral_support,
    reward_soft_home_pose,
    validate_action_saturation_threshold,
)
from environments.shared.stance_diagnostics import derive_stance_info


class AllosaurusFragilisEnv(BaseDinoEnv):
    """Command hindlimb joint position servos on a free-root, digitigrade biped.

    Since physics and policy interface r3 (configs/plant_versions.toml note
    28) the ten leg actuators are stiff position servos, each saturating at
    its torque limit after 0.1 rad of error, with the holding torque preloaded
    into the home keyframe's targets: action zero is a standing statue, as on
    the Velociraptor and the T. rex.  The action is the
    home-keyframe-residual-softcubic/v1 map of the anatomical Compsognathus:
    each clipped residual becomes ``b = s*a + (1 - s)*a**3`` with ``s =
    residual_linear_slope`` before the piecewise-affine span from the
    preloaded home target to the joint limits, so action zero is the statue,
    +-1 still reaches each joint limit for the locomote stage, and the slope at
    home is ``s``.  A stiff servo turns target noise into torque noise: on
    the linear map the statue's hold was clean on 0 of 6 seeds at white
    action noise sigma 0.02, and on this map (s = 0.05) it is clean on 20 of
    20 at sigma 0.05 and reaches the horizon on 20 of 20 at sigma 0.10,
    PPO's starting exploration (hold.toml).

    The observation follows ``bipedal-heading-free/v1`` (41 values since
    policy interface r2; r1 had 45, with a target direction and distance):
    hinge positions (12) and velocities (12), pelvis projected gravity (3),
    the pelvis gyro (3), the pelvis velocity in its heading frame (3), the
    pelvis accelerometer (3), one touch reading per foot (2) and the command
    (3, last).  Nothing in it reads the world heading.
    """

    MODEL_PATH: Path
    HEIGHT_LABEL = "Pelvis height"
    SUCCESS_KEYS = ("course_complete",)
    #: The walking course: the pelvis completes it once its displacement from
    #: the spawn along the course direction reaches this length less
    #: COURSE_TOLERANCE_M, with a foot bearing weight.  Under command_mode
    #: "none" the course runs along the spawn heading while forward_vel_weight
    #: is positive, and completing it ends the episode as a success.  Under a
    #: live command (decision D-D62) it runs along the commanded heading at
    #: reset whatever forward_vel_weight is, a stand episode has none, and
    #: completing it is an event that does not end the episode: the
    #: command_tracking/v1 locomote gate judges a cruise episode over its whole
    #: horizon (decision D-D61), so a course that ended it would fail every
    #: cruise episode that completed it.  Until policy interface r2 a massless
    #: mocap target sat this far ahead of the spawn, and the course ended
    #: within the tolerance of it.
    COURSE_LENGTH_M = 8.0
    COURSE_TOLERANCE_M = 0.35
    # The default reproduces the original task including its fingerprint.
    # Each hold-quality term below is off at its declared off value: it then
    # adds nothing to the reward and writes no info key, and its settings
    # stay out of the task fingerprint.
    OPT_IN_TASK_KWARGS = (
        ("tracking_progress_fraction", 0.0, ("tracking_progress_fraction",)),
        ("support_conditioned_alive_fraction", 0.0, ("support_conditioned_alive_fraction",)),
        ("bilateral_support_weight", 0.0, ("bilateral_support_weight", "foot_contact_saturation_force")),
        (
            "leg_home_pose_weight",
            0.0,
            (
                "leg_home_pose_weight",
                "leg_home_pose_tolerance",
                "leg_home_pose_broad_fraction",
                "leg_home_pose_broad_scale",
            ),
        ),
        ("action_saturation_weight", 0.0, ("action_saturation_weight", "action_saturation_threshold")),
        ("action_jerk_weight", 0.0, ("action_jerk_weight",)),
        ("floor_impact_weight", 0.0, ("floor_impact_weight", "floor_impact_threshold_bw")),
        ("airborne_substep_weight", 0.0, ("airborne_substep_weight",)),
        ("spin_penalty_weight", 0.0, ("spin_penalty_weight",)),
    )
    #: A foot is airborne on a substep at or below this touch force: the
    #: floor-truth library's CONTACT_THRESHOLD_N, which the hold gate reads.
    _AIRBORNE_THRESHOLD_N = 0.1
    #: The floor-impact term charges a step's peak at most this far above its
    #: threshold, in body weights: a fall's crushing contact reads tens of body
    #: weights, and the fall is the fall penalty's to price (the Velociraptor's
    #: and anatomical Compsognathus's cap).
    _FLOOR_IMPACT_EXCESS_CAP_BW = 1.0
    supported_training_backends = ("stable-baselines3",)
    action_mapping = "home-keyframe-residual-softcubic/v1"
    #: Slope of the shaped residual at home, ``b'(0)``; 1.0 is the linear map.
    residual_linear_slope = 0.05
    _camera_distance = 10.2
    _camera_azimuth = 105
    _camera_elevation = -9
    _camera_track_body = "pelvis"

    def __init__(
        self,
        render_mode: str | None = None,
        frame_skip: int = 5,
        max_episode_steps: int | None = None,
        forward_vel_weight: float = 0.0,
        drift_penalty_weight: float = 0.4,
        energy_penalty_weight: float = 0.03,
        alive_bonus: float = 1.0,
        fall_penalty: float = -50.0,
        healthy_z_range: tuple[float, float] = (1.25, 2.35),
        max_tilt_angle: float = 0.65,
        reset_noise_scale: float = 0.005,
        command_mode: str = "none",
        command_config: DirectionCommandConfig | None = None,
        tracking_progress_fraction: float = 0.0,
        support_conditioned_alive_fraction: float = 0.0,
        # Hold-quality terms, named as on the T. rex and the anatomical
        # Compsognathus.  Every weight defaults to off, and each setting to the
        # value the hold task is calibrated at (hold.toml); see
        # _hold_quality_terms for each term's form.
        bilateral_support_weight: float = 0.0,
        foot_contact_saturation_force: float = 5800.0,
        leg_home_pose_weight: float = 0.0,
        leg_home_pose_tolerance: float = 0.10,
        leg_home_pose_broad_fraction: float = 0.25,
        leg_home_pose_broad_scale: float = 6.0,
        action_saturation_weight: float = 0.0,
        action_saturation_threshold: float = ACTION_SATURATION_RAMP_START,
        action_jerk_weight: float = 0.0,
        floor_impact_weight: float = 0.0,
        floor_impact_threshold_bw: float = 1.4,
        airborne_substep_weight: float = 0.0,
        spin_penalty_weight: float = 0.0,
    ):
        # Gymnasium consumes max_episode_steps for its TimeLimit wrapper.
        # Keep the native walking horizon long enough to reach the course end:
        # a forward-velocity walk, or any live command (the locomote stage zeroes the
        # forward-velocity term, which tracking subsumes; decision D-D62).
        if max_episode_steps is None:
            max_episode_steps = 3000 if forward_vel_weight > 0 or command_mode != "none" else 1000
        fraction = self._reward_scalar(support_conditioned_alive_fraction, "support_conditioned_alive_fraction")
        if not 0.0 <= fraction <= 1.0:
            raise ValueError("support_conditioned_alive_fraction must be in [0, 1]")
        if fraction and (command_mode != "none" or forward_vel_weight):
            raise ValueError("Condition alive only in Hold or via commands.stand_weights for a live stop")
        self.support_conditioned_alive_fraction = fraction
        self.drift_penalty_weight = drift_penalty_weight
        for name, value in (
            ("bilateral_support_weight", bilateral_support_weight),
            ("leg_home_pose_weight", leg_home_pose_weight),
            ("action_saturation_weight", action_saturation_weight),
            ("action_jerk_weight", action_jerk_weight),
            ("floor_impact_weight", floor_impact_weight),
            ("airborne_substep_weight", airborne_substep_weight),
            ("spin_penalty_weight", spin_penalty_weight),
        ):
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative")
        for name, value in (
            ("foot_contact_saturation_force", foot_contact_saturation_force),
            ("leg_home_pose_tolerance", leg_home_pose_tolerance),
            ("floor_impact_threshold_bw", floor_impact_threshold_bw),
        ):
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if not np.isfinite(leg_home_pose_broad_scale) or leg_home_pose_broad_scale <= 1.0:
            raise ValueError("leg_home_pose_broad_scale must exceed 1 (it widens the narrow Gaussian)")
        if not 0.0 <= leg_home_pose_broad_fraction <= 1.0:
            raise ValueError("leg_home_pose_broad_fraction must be in [0, 1]")
        validate_action_saturation_threshold(action_saturation_threshold)
        # Same-named attributes, read at step time: a locomote stand block
        # (decision D-D62) swaps the *_weight ones for a live zero command.
        self.bilateral_support_weight = bilateral_support_weight
        self.foot_contact_saturation_force = foot_contact_saturation_force
        self.leg_home_pose_weight = leg_home_pose_weight
        self.leg_home_pose_tolerance = leg_home_pose_tolerance
        self.leg_home_pose_broad_fraction = leg_home_pose_broad_fraction
        self.leg_home_pose_broad_scale = leg_home_pose_broad_scale
        self.action_saturation_weight = action_saturation_weight
        self.action_saturation_threshold = action_saturation_threshold
        self.action_jerk_weight = action_jerk_weight
        self.floor_impact_weight = floor_impact_weight
        self.floor_impact_threshold_bw = floor_impact_threshold_bw
        self.airborne_substep_weight = airborne_substep_weight
        self.spin_penalty_weight = spin_penalty_weight
        self._prev_action: np.ndarray | None = None
        self._prev_prev_action: np.ndarray | None = None
        self._live_course_complete = False
        super().__init__(
            model_path=str(self.MODEL_PATH),
            render_mode=render_mode,
            frame_skip=frame_skip,
            max_episode_steps=max_episode_steps,
            forward_vel_weight=forward_vel_weight,
            energy_penalty_weight=energy_penalty_weight,
            alive_bonus=alive_bonus,
            fall_penalty=fall_penalty,
            healthy_z_range=healthy_z_range,
            max_tilt_angle=max_tilt_angle,
            reset_noise_scale=reset_noise_scale,
            command_mode=command_mode,
            command_config=command_config,
            tracking_progress_fraction=tracking_progress_fraction,
        )
        self.metadata = {**self.metadata, "render_fps": round(1 / self.dt)}
        # The leg joints the leg_home_pose term holds at the home keyframe,
        # resolved here rather than in _cache_ids, whose tokens are part of
        # this species' policy-interface digest: a reward target is not part
        # of what a checkpoint observes.
        leg_joints = [
            side + "_" + joint for side in ("l", "r") for joint in ("hip_roll", "hip_pitch", "knee", "ankle", "mtp")
        ]
        self._leg_qpos_indices = np.array(
            [int(self.model.jnt_qposadr[self.model.joint(name).id]) for name in leg_joints]
        )
        self._leg_home_qpos = np.asarray(self.model.key_qpos[self._reset_keyframe_id], dtype=np.float64)[
            self._leg_qpos_indices
        ].copy()
        self._body_weight_n = self.body_mass * abs(float(self.model.opt.gravity[2]))
        # Every actuator is a leg servo, so every residual is shaped.  Built
        # here, not in _cache_ids, for the same reason; the mask enters the
        # policy-interface digest as the action mapping's residual_shaping.
        self._shaped_residual_mask = np.ones(self.model.nu, dtype=bool)

    def _cache_ids(self) -> None:
        self._cache_home_keyframe("Allosaurus fragilis")
        self.pelvis_id = self.model.body("pelvis").id
        self.floor_geom_id = self.model.geom("floor").id
        self._sensor_gyro_start = int(self.model.sensor("pelvis_gyro").adr[0])
        self._sensor_accel_start = int(self.model.sensor("pelvis_accel").adr[0])
        self._sensor_quat_start = int(self.model.sensor("pelvis_orientation").adr[0])
        self._foot_sensor_groups = tuple(
            (int(self.model.sensor(name).adr[0]),) for name in ("r_foot_touch", "l_foot_touch")
        )
        self.target_standing_z = float(self.model.key_qpos[self._reset_keyframe_id, 2])
        self.body_mass = float(self.model.body_subtreemass[self.pelvis_id])
        self._contact_threshold = 0.04 * self.body_mass * abs(float(self.model.opt.gravity[2]))
        foot_geoms = {
            self.model.geom(side + suffix).id
            for side in ("l", "r")
            for suffix in ("_pad", "_pad_d2", "_pad_d3", "_pad_d4")
        }
        self._body_ground_geoms = set(self._root_subtree_geoms()) - foot_geoms

    def _scale_action(self, action: np.ndarray) -> np.ndarray:
        """The soft-cubic residual about the home ctrl, its cube taken as two multiplications.

        ``residual**3`` would go through numpy's ``power``, whose float32 and float64 results depend on the SIMD
        code the machine dispatches: a tenth of the float32 cubes differ in their last bit between an AVX-512 host
        and one without.  The stiff servos carry that bit into the root velocities, 1e-9 to 1e-8 relative at the
        first step and up to 2e-7 by the fifth, past the portable pilot replay's 1e-9 tolerance.  Products are
        rounded the same way everywhere.
        """
        residual = np.clip(action, -1.0, 1.0)
        slope = self.residual_linear_slope
        cube = residual * residual * residual
        residual = np.where(self._shaped_residual_mask, slope * residual + (1.0 - slope) * cube, residual)
        lo, hi = self.model.actuator_ctrlrange.T
        span = np.where(residual < 0, self._home_ctrl - lo, hi - self._home_ctrl)
        return cast(np.ndarray, self._home_ctrl + residual * span)

    def _get_obs(self) -> np.ndarray:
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

    def _reset_episode_state(self) -> None:
        """Clear whether a live command's course is complete, and the action history.

        The course starts at the spawn's drift anchor and runs along its
        reference heading (or, under a live command, the commanded heading
        drawn after this hook), which reset() sets before this hook.  The
        action history feeds only the opt-in action_jerk term, and clearing it
        keeps an episode from charging jerk across the boundary.  No reward
        term keeps gait state.
        """
        self._live_course_complete = False
        self._prev_action = None
        self._prev_prev_action = None

    def _get_reward_info(self, action: np.ndarray) -> tuple[float, dict[str, float]]:
        pelvis = self.data.xpos[self.pelvis_id]
        # The spawn's anchors under command_mode "none", the command's under a
        # live one (BaseDinoEnv._drift_anchor_2d and _forward_reference_2d).
        delta = pelvis[:2] - self._drift_anchor_2d()
        forward = float(self.data.qvel[:2] @ self._forward_reference_2d())
        drift = float(np.linalg.norm(delta))
        right, left = self._aggregated_foot_contact_forces()
        supported = max(right, left) > self._contact_threshold
        tilt = self._quat_to_tilt(self.data.qpos[3:7])
        height_error = (self._clearance(pelvis) - self.target_standing_z) / self.target_standing_z
        posture = float(np.exp(-((tilt / 0.30) ** 2 + (height_error / 0.18) ** 2)))
        components = {
            "reward_alive": self.alive_bonus * supported,
            "reward_posture": posture * supported,
            "reward_forward": self.forward_vel_weight * float(np.clip(forward, -1.5, 1.5)),
            "reward_drift": -self.drift_penalty_weight * drift,
            "reward_energy": -self.energy_penalty_weight * float(np.mean(np.square(action))),
        }
        fraction = self.support_conditioned_alive_fraction
        if fraction:
            # Half the reference stance load per foot. Allow a 3:1 split
            # at rest before reducing the bilateral share of the alive bonus.
            saturation = 0.25 * self.body_mass * abs(float(self.model.opt.gravity[2]))
            _, quality = reward_bilateral_support(np.array([right, left]), saturation, 1.0)
            components["reward_alive"] *= 1.0 - fraction * (1.0 - float(quality))
        terms, term_info = self._hold_quality_terms(action, right, left)
        components.update(terms)
        reward = float(sum(components.values()))
        info = {
            **components,
            **term_info,
            "reward_total": reward,
            "forward_vel": forward,
            "pelvis_height": self._clearance(pelvis),
            "tilt_angle": tilt,
            "r_foot_contact": right,
            "l_foot_contact": left,
            **self._root_gyro_info(),
            "drift_distance": drift,
            # Fixed by the reset request, even when the active event changes.
            "course_eligible": self._course_direction_2d() is not None,
            "course_complete": 0.0,
        }
        # The alive/posture condition uses the larger foot minimum.
        # The unqualified diagnostic duties use the common touch rule.
        reward_touch = derive_stance_info(info, contact_threshold=self._contact_threshold)
        info["touch_reward_threshold_n"] = self._contact_threshold
        info["touch_reward_max_foot_n"] = max(right, left)
        info.update({f"touch_reward_{key}": value for key, value in reward_touch.items() if key.endswith("_duty")})
        info.update(derive_stance_info(info))
        return float(reward), info

    def _hold_quality_terms(
        self, action: np.ndarray, right: float, left: float
    ) -> tuple[dict[str, float], dict[str, float]]:
        """The opt-in hold-quality terms: ``(reward components, diagnostics)``, each only while its weight is on.

        * ``reward_bilateral_support``: ``w * min_k clip(F_k / F_sat, 0, 1)``
          on each foot's per-substep minimum touch force, ``F_sat`` =
          ``foot_contact_saturation_force``; full pay needs both feet loaded.
        * ``reward_leg_home_pose``: ``w`` times the mean per-joint Gaussian of
          the ten leg hinges about the home keyframe
          (``reward_soft_home_pose``, with its broad component).
        * ``reward_action_saturation``: ``-w`` times the mean excess of
          ``|a_i|`` over the threshold, scaled to [0, 1].
        * ``reward_action_jerk``: the shared second-difference action jerk.
        * ``reward_floor_impact``: ``-w`` times the step's peak summed foot
          force above ``floor_impact_threshold_bw`` body weights, capped at
          one body weight.
        * ``reward_airborne_substeps``: ``-w`` times the step's share of
          substeps on which both feet read at most 0.1 N.
        * ``reward_spin``: ``-w * min(|root angular velocity| / 10, 1)``.

        The action history advances every step, whether or not the jerk term
        is on, so a stand block that turns it on mid-episode reads real lags.
        """
        terms: dict[str, float] = {}
        info: dict[str, float] = {}
        if self.action_jerk_weight > 0.0:
            reward_jerk, jerk = self._reward_action_jerk(action)
            terms["reward_action_jerk"] = reward_jerk
            info["action_jerk"] = jerk
        self._prev_prev_action = self._prev_action
        self._prev_action = np.array(action, dtype=np.float64, copy=True)
        if self.bilateral_support_weight > 0.0:
            _, quality = reward_bilateral_support(np.array([right, left]), self.foot_contact_saturation_force, 1.0)
            terms["reward_bilateral_support"] = self.bilateral_support_weight * float(quality)
            info["bilateral_support_quality"] = float(quality)
        if self.leg_home_pose_weight > 0.0:
            _, rms_error, quality = reward_soft_home_pose(
                self.data.qpos[self._leg_qpos_indices],
                self._leg_home_qpos,
                self.leg_home_pose_tolerance,
                1.0,
                self.leg_home_pose_broad_fraction,
                self.leg_home_pose_broad_scale,
            )
            terms["reward_leg_home_pose"] = self.leg_home_pose_weight * float(quality)
            info["leg_home_pose_error"] = float(rms_error)
            info["leg_home_pose_quality"] = float(quality)
        if self.action_saturation_weight > 0.0:
            reward_saturation, saturation = reward_action_saturation(
                action, self.action_saturation_weight, self.action_saturation_threshold
            )
            terms["reward_action_saturation"] = float(reward_saturation)
            info["action_saturation"] = float(saturation)
        if self.floor_impact_weight > 0.0 or self.airborne_substep_weight > 0.0:
            block = self._substep_foot_force_block()
            if self.floor_impact_weight > 0.0:
                peak = float(block.sum(axis=1).max()) / self._body_weight_n
                excess = min(max(0.0, peak - self.floor_impact_threshold_bw), self._FLOOR_IMPACT_EXCESS_CAP_BW)
                terms["reward_floor_impact"] = -self.floor_impact_weight * excess
                info["peak_foot_force_bw"] = peak
            if self.airborne_substep_weight > 0.0:
                airborne = int(np.count_nonzero(np.all(block <= self._AIRBORNE_THRESHOLD_N, axis=1)))
                # Divided by the block's rows, as the T. rex and Velociraptor do: a
                # posed state's single instantaneous row then prices like a step.
                terms["reward_airborne_substeps"] = -self.airborne_substep_weight * airborne / block.shape[0]
                info["airborne_substeps"] = float(airborne)
        if self.spin_penalty_weight > 0.0:
            reward_spin, spin = self._compute_angular_velocity_penalty(self.spin_penalty_weight)
            terms["reward_spin"] = float(reward_spin)
            info["spin_instability"] = float(spin)
        return terms, info

    def _is_terminated(self) -> tuple[bool, dict[str, Any]]:
        if not (np.all(np.isfinite(self.data.qpos)) and np.all(np.isfinite(self.data.qvel))):
            return True, {"termination_reason": "nonfinite_state"}
        terminated, info = self._root_termination(self.pelvis_id, "pelvis_height")
        if terminated:
            return True, info
        contact, reason = self._check_floor_contact(self._body_ground_geoms, self.floor_geom_id)
        if contact:
            return True, {**info, "termination_reason": reason}
        if self._rewards_follow_command():
            return self._live_course(info)
        if self.forward_vel_weight > 0:
            # The course ends at a line across the spawn heading, not at a
            # point: lateral offset neither prevents nor causes completion.
            along = float((self.data.xpos[self.pelvis_id, :2] - self._initial_pos_2d) @ self._reference_heading_2d)
            if (
                along >= self.COURSE_LENGTH_M - self.COURSE_TOLERANCE_M
                and max(self._aggregated_foot_contact_forces()) > self._contact_threshold
            ):
                return True, {**info, "termination_reason": "course_complete", "course_complete": 1.0, "success": True}
        return False, info

    def _course_direction_2d(self) -> np.ndarray | None:
        """The unit direction the course runs along, or ``None`` when the episode has no course.

        Under command_mode "none": the spawn heading while forward_vel_weight
        is positive.  Under a live command: the desired heading of the
        episode's first request (the commanded heading at reset), unless that
        request is a stop: a stand episode has no course.
        """
        if not self._rewards_follow_command():
            return self._reference_heading_2d if self.forward_vel_weight > 0 else None
        state = self._reset_command_state
        if state is None or not state.heading_active:
            return None
        return np.array([np.cos(state.desired_heading), np.sin(state.desired_heading)], dtype=np.float64)

    def _live_course(self, info: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        """A live command's course, which never ends the episode: ``(False, info)`` with the course keys.

        ``course_complete`` is 1.0 on the step the pelvis first passes the
        line across the course direction (:meth:`_course_direction_2d`) at
        COURSE_LENGTH_M less COURSE_TOLERANCE_M from the spawn with a foot
        bearing weight, the success event the model's SUCCESS_KEYS name, and
        ``success`` is True from that step on, so an episode that completed
        the course and reached its horizon ends a success; a fall after it
        does not, as the fall's own branch carries no ``success``.  A stand
        episode has no course.
        """
        if self._live_course_complete:
            return False, {**info, "success": True}
        course = self._course_direction_2d()
        if course is None:
            return False, info
        along = float((self.data.xpos[self.pelvis_id, :2] - self._initial_pos_2d) @ course)
        if (
            along >= self.COURSE_LENGTH_M - self.COURSE_TOLERANCE_M
            and max(self._aggregated_foot_contact_forces()) > self._contact_threshold
        ):
            self._live_course_complete = True
            return False, {**info, "course_complete": 1.0, "success": True}
        return False, info

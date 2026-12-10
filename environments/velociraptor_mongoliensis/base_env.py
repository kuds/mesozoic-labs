"""
Velociraptor Gymnasium Environment

A bipedal dinosaur locomotion environment.  The scene holds the animal and the
floor alone: the prey sphere and its observation channels (direction and
distance) left in physics r6 / policy interface r15 with the hunt (decision
D-D59), and the forward reference of the progress and heading terms is the
spawn's own heading (``_reference_heading_2d``, set by BaseDinoEnv.reset), or
under a live command the commanded heading (decision D-D62).

Observation space (bipedal-heading-free/v1 since policy interface r15; heading-free
since r13, the maintainer's decision of 2026-11-06; the life-size plant of
physics r5 and policy interface r14, the maintainer's decision of 2026-11-08;
67 values; the total dimension is generated in the public species catalog):
    - Joint positions (qpos[7:]) — 23 hinge joints excluding root freejoint, in
      qpos order: neck pitch, neck yaw, head pitch; tail 1 pitch, tail 1 yaw,
      tail 2 pitch, tail 3 pitch; then per leg (right, left) hip pitch, hip roll,
      knee, ankle, digit II (MTP-II, passive), sickle claw, digit III and digit IV
      (MTP, passive)
    - Joint velocities (qvel[6:]) — the same 23 joints
    - Pelvis projected gravity (unit down vector in pelvis coordinates) — 3
    - Pelvis angular velocity (gyroscope, its own site frame) — 3
    - Pelvis linear velocity in the gravity-aligned heading frame (forward, left, up) — 3
    - Pelvis acceleration (accelerometer, its own site frame) — 3
    - Foot contact — 6, one channel per load-bearing site since policy interface
      r14: the right foot's MTP pad, digit III and digit IV touch sensors, then
      the left foot's (the per-foot sums they replace are their totals)
    - Body-relative command (v_x_cmd, v_y_cmd, yaw_rate_cmd; zeros under command_mode = "none") — 3

No channel carries the world heading: the three root blocks come from the
free root's own quaternion through environments/shared/heading_observation.py
(docs/HEADING_INVARIANCE_DESIGN_2026_10.md), as on the T-Rex and the
anatomical Compsognathus (D-D31), so turning the whole scene about vertical
leaves the observation unchanged.

Action space (17 position servos since physics r5; the total dimension is
generated in the public species catalog):
    - Actions are residuals around the named XML ``home`` keyframe controls
    - Zero commands home; -1/+1 command each actuator's lower/upper limit
    - Neck: pitch, yaw; head pitch (3)
    - Right leg: hip pitch/roll, knee, ankle (4)
    - Right sickle claw (1, bounded at 4 N.m)
    - Left leg: hip pitch/roll, knee, ankle (4)
    - Left sickle claw (1)
    - Tail: pitch 1, yaw 1, pitch 2, pitch 3 (4)
    The forelimbs are welded passive bodies (no joints, no actuators), and
    digits II-IV hinge passively on springs, as on the T-Rex.

Reward components:
    - Forward velocity
    - Backward velocity penalty
    - Drift penalty (horizontal displacement from spawn)
    - Alive bonus (optionally conditioned in part on bilateral support)
    - Bilateral support (load on the weaker-loaded foot)
    - Fall penalty
    - Energy penalty
    - Tail stability
    - Posture (continuous deviation from the natural pitch, level since physics r5)
    - Nosedive penalty
    - Gait symmetry (alternating foot contacts)
    - Action smoothness (penalize jerky action changes)
    - Action jerk (penalize the second difference of actions, i.e. chatter)
    - Action saturation (penalize commands parked at their range limits)
    - Leg home pose (soft retention of the home keyframe leg stance)
    - Tail home pose (the tail joints around the statue's settled tail; off by default)
    - Neck home pose (the neck and head joints around the statue's settled
      carriage; off by default)
    - Floor impact (summed foot force above a body-weight multiple, the excess
      capped) and airborne substeps, read per physics substep (off by default)
    - Pad load (each metatarsal pad's share of its foot's load, averaged over
      about half a second and priced outside a band; off by default)
    - Spin penalty (penalize pelvis angular velocity)
    - Heading alignment (facing the forward reference: the spawn's heading, or the commanded one)
    - Lateral velocity penalty (anti crab-walk)
    - Speed penalty (penalise absolute speed above threshold)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from environments.shared.base_env import BaseDinoEnv
from environments.shared.direction_commands import DirectionCommandConfig
from environments.shared.heading_observation import heading_free_root_segments
from environments.shared.reward_functions import (
    reward_action_saturation as _reward_action_saturation_pure,
)
from environments.shared.reward_functions import (
    reward_bilateral_support as _reward_bilateral_support_pure,
)
from environments.shared.reward_functions import (
    reward_pad_load as _reward_pad_load_pure,
)
from environments.shared.reward_functions import (
    reward_soft_home_pose as _reward_soft_home_pose_pure,
)


class VelociraptorMongoliensisEnv(BaseDinoEnv):
    """Velociraptor locomotion environment.

    The species base (decision D-D33): the task, the rewards and the hashed
    policy-interface methods (``_get_obs``, ``_scale_action``,
    ``_cache_ids``), shared by every embodiment of the species.  An
    embodiment subclass (``anatomical/env.py``) sets ``embodiment`` and
    ``MODEL_PATH``; this class is never instantiated itself.
    """

    #: Set by each embodiment subclass: its embodiment and its MJCF.
    embodiment: str
    MODEL_PATH: Path
    #: The species' training labels (species_registry.get_species_config).
    HEIGHT_LABEL = "Pelvis height"
    #: No success event: the strike, its only one, was removed with the hunt
    #: (decision D-D59).
    SUCCESS_KEYS: tuple[str, ...] = ()

    # SB3-only since policy-interface revision 11 (plant_versions note 14).
    # The foot observation summed three touch sensors per foot, and the frozen
    # MJX registration (D-D17) reads the toe-d3 sensor alone and is never
    # edited, so the two backends would observe different feet; KNOWN_ISSUES
    # and CLEANUP_PLAN_2026_09 section 4.1 prescribe exactly this exit at the
    # species' next policy-interface revision.  The heading-free observation
    # (r13) and the per-site foot channels (r14) have no MJX builder either.
    supported_training_backends = ("stable-baselines3",)
    action_mapping = "home-keyframe-residual/v1"
    # 2.0 m on the r4 plant, scaled by the footprint radius (every animal
    # geom's horizontal reach from the root plus its bounding radius, at the
    # home keyframe: 0.776 -> 0.901 m on the life-size plant of physics r5),
    # rounded: the whole animal stays in frame.
    _camera_distance = 2.3
    _camera_azimuth = 135
    _camera_elevation = -20
    _camera_track_body = "pelvis"
    #: Opt-in task options carved out of the task fingerprint and of the
    #: effective config ``stage_config.json`` records while off: each entry is
    #: (switch, off value, the kwargs the switch makes inert).  Off, they change
    #: no reward, info key, trajectory or reset draw, so a stage that leaves
    #: them off keeps its task_sha256 (task_fingerprint.inert_opt_in_env_kwargs,
    #: the T-Rex's lateral-lean pattern).  The stance stage turns all four on:
    #: the first three by the maintainer's decision of 2026-11-06, the neck
    #: home pose with the life-size plant (physics r5, the maintainer's
    #: decision of 2026-11-08); locomotion and the behaviors leave all four
    #: off.  The pad-load term (arm C of the 2026-11 stance investigation,
    #: docs/investigations/velociraptor_stance_2026_11/ARM_C_PLAN.md part 3)
    #: is off on every committed stage: only arm C's stance turns it on.
    OPT_IN_TASK_KWARGS = (
        ("tail_home_pose_weight", 0.0, ("tail_home_pose_weight", "tail_home_pose_tolerance")),
        ("floor_impact_weight", 0.0, ("floor_impact_weight", "floor_impact_threshold_bw")),
        ("airborne_substep_weight", 0.0, ("airborne_substep_weight",)),
        ("neck_home_pose_weight", 0.0, ("neck_home_pose_weight", "neck_home_pose_tolerance")),
        (
            "pad_load_weight",
            0.0,
            (
                "pad_load_weight",
                "pad_load_share_lower",
                "pad_load_share_upper",
                "pad_load_window_s",
                "pad_load_min_foot_force",
                "pad_load_nominal_share",
            ),
        ),
    )
    #: The tail joints the tail_home_pose term prices, and their target: the
    #: noise-free statue's post-settle pose (seed 0, steps 200-999;
    #: TestSettledPoseTargetsTrackTheStatue re-measures it).  Since physics r5
    #: each tail pitch joint carries its gravity torque in a springref preload
    #: (the T-Rex's tail since its physics r10, D-D44), so the servos hold
    #: about 0 N.m at home and the statue settles on the keyframe zeros
    #: instead of drooping (r4: 4.5 deg down at tail_1, -0.07851 / 0.0 /
    #: -0.04639 / -0.02307 rad).  Measured on r5 by the protocol above (env
    #: defaults, reset noise 0, seed 0): every joint within 4.3e-7 rad of
    #: zero, and the 5000-step roll's last 1000 steps within 6.9e-7; each
    #: joint 0.209 rad (tail_3: 0.175) clear of its stops.  On the stance
    #: [env] (reset noise 0.05) the 120 statue seeds of 3042-3081, 3082-3121
    #: and 7042-7081 hold their window means (steps 200-999) within 2.9e-4 rad
    #: of it (tail_1_yaw; 1.7e-5 on the pitch joints), pooled within 6e-6.
    _TAIL_HOME_JOINTS = ("tail_1_pitch", "tail_1_yaw", "tail_2_pitch", "tail_3_pitch")
    _TAIL_SETTLED_QPOS = (0.0, 0.0, 0.0, 0.0)
    #: The neck and head joints the neck_home_pose term prices (the T-Rex's
    #: neck_posture joints), and their target: the noise-free statue's
    #: post-settle carriage, measured the way _TAIL_SETTLED_QPOS is.  The neck
    #: and head servos carry a gravity preload in the home ctrl (ctrl - qpos =
    #: tau_g / kp, -4.665 / -4.628 deg on neck_pitch / head_pitch), so the
    #: statue holds the reconstructed carriage, where the T-Rex's unpreloaded
    #: neck settles 12 deg low (its _NECK_SETTLED_QPOS): -2.78e-5 / 0.0 /
    #: 1.69e-5 rad (steps 200-999; steps 4000-4999 of a 5000-step roll agree
    #: to 7e-7), 0.35 rad or more clear of every stop.  On the stance [env]
    #: the 120 statue seeds above hold their window means within 3.1e-4 rad
    #: of it (neck_yaw; 2.8e-4 neck_pitch, 7e-5 head_pitch), pooled within
    #: 4.3e-5 (neck_pitch).
    _NECK_HOME_JOINTS = ("neck_pitch", "neck_yaw", "head_pitch")
    _NECK_SETTLED_QPOS = (-0.00003, 0.0, 0.00002)
    #: The observation's per-site foot channels (BaseDinoEnv declares the
    #: attribute, None on every other species); set in _cache_ids.
    _foot_observation_groups: tuple[tuple[int, ...], ...]
    # The neck never collides since physics r5 (contype/conaffinity 0, as the
    # T-Rex's); the behavior env ends an episode when either neck capsule
    # penetrates the terrain.  Inert in this env.
    _terrain_contact_probe_geoms = ("neck_geom", "neck_upper_geom")
    #: A foot (or the pair) reads as airborne at or below this touch force, in
    #: N: the floor-truth library's contact threshold (gait.constants
    #: CONTACT_THRESHOLD_N, which a species env may not import).
    _AIRBORNE_TOUCH_N = 0.1
    #: The floor-impact term charges a step's peak at most this far above its
    #: threshold, in body weights (the anatomical Compsognathus's cap): a hop
    #: landing reads 11-12.6 body weights on this plant (the r3 pilots), and an
    #: uncapped charge would out-price the -50 fall penalty within a few
    #: landings, paying the policy to fall sooner rather than land softer.
    _FLOOR_IMPACT_EXCESS_CAP_BW = 1.0

    def __init__(
        self,
        render_mode: str | None = None,
        frame_skip: int = 5,
        max_episode_steps: int = 1000,
        # Reward weights (tune these!)
        forward_vel_weight: float = 1.0,
        forward_vel_max: float = 10.0,
        alive_bonus: float = 0.1,
        energy_penalty_weight: float = 0.001,
        fall_penalty: float = -100.0,
        tail_stability_weight: float = 0.05,
        posture_weight: float = 0.2,
        nosedive_weight: float = 0.0,
        natural_pitch: float = 0.002,
        gait_symmetry_weight: float = 0.0,
        smoothness_weight: float = 0.05,
        heading_weight: float = 0.0,
        lateral_penalty_weight: float = 0.0,
        backward_vel_penalty_weight: float = 0.0,
        drift_penalty_weight: float = 0.0,
        spin_penalty_weight: float = 0.0,
        speed_penalty_weight: float = 0.0,
        speed_penalty_threshold: float = 0.10,
        idle_penalty_weight: float = 0.0,
        idle_velocity_threshold: float = 0.05,
        # Stance-quality terms, named as on TyrannosaurusRexEnv.  Every default is inert:
        # a zero weight (or alive fraction) reproduces the reward that
        # predates them bit for bit.
        bilateral_support_weight: float = 0.0,
        foot_contact_saturation_force: float = 50.0,
        support_conditioned_alive_fraction: float = 0.0,
        action_jerk_weight: float = 0.0,
        action_saturation_weight: float = 0.0,
        action_saturation_threshold: float = 0.9,
        leg_home_pose_weight: float = 0.0,
        leg_home_pose_tolerance: float = 0.35,
        # The T-Rex's D-D27 contact terms and its tail pose term (
        # the maintainer's decision of 2026-11-06), each off by default and carved out of the task fingerprint
        # while off (OPT_IN_TASK_KWARGS): a zero weight reproduces the reward
        # that predates them bit for bit and emits none of their info keys.
        tail_home_pose_weight: float = 0.0,
        tail_home_pose_tolerance: float = 0.05,
        # The neck and head carriage term of the life-size plant (physics r5,
        # the maintainer's decision of 2026-11-08), shaped as the tail term and
        # likewise off by default and carved out while off.
        neck_home_pose_weight: float = 0.0,
        neck_home_pose_tolerance: float = 0.05,
        floor_impact_weight: float = 0.0,
        floor_impact_threshold_bw: float = 3.0,
        airborne_substep_weight: float = 0.0,
        # The pad-load term (arm C of the 2026-11 stance investigation, ARM_C_PLAN.md part 3), likewise off by
        # default and carved out while off: each metatarsal pad's share of its foot's load, both averaged over
        # pad_load_window_s, priced outside [pad_load_share_lower, pad_load_share_upper].
        pad_load_weight: float = 0.0,
        pad_load_share_lower: float = 0.25,
        pad_load_share_upper: float = 0.45,
        pad_load_window_s: float = 0.5,
        pad_load_min_foot_force: float = 14.7,
        pad_load_nominal_share: float = 0.30,
        # Environment settings
        # The pelvis-height fall / launch bounds: the r4 plant's (0.3, 1.0) m,
        # 0.593 / 1.978 of its 0.5055 m statue, scaled with the life-size hip
        # height (0.5488 m at the physics-r5 keyframe, x 1.0856) and rounded to
        # the centimetre.
        healthy_z_range: tuple[float, float] = (0.33, 1.09),
        reset_noise_scale: float = 0.01,
        perturbation_capture_velocity_multiple: float = 0.0,
        perturbation_interval: float = 2.0,
        perturbation_jitter: float = 0.5,
        perturbation_duration: float = 0.20,
        perturbation_direction: str = "uniform_horizontal",
        command_mode: str = "none",
        command_config: DirectionCommandConfig | None = None,
    ):
        model_path = str(self.MODEL_PATH)

        # Raptor-specific reward weights
        self.forward_vel_max = forward_vel_max
        self.tail_stability_weight = tail_stability_weight
        self.posture_weight = posture_weight
        self.nosedive_weight = nosedive_weight
        self.gait_symmetry_weight = gait_symmetry_weight
        self.smoothness_weight = smoothness_weight
        self.heading_weight = heading_weight
        self.lateral_penalty_weight = lateral_penalty_weight
        self.backward_vel_penalty_weight = backward_vel_penalty_weight
        self.drift_penalty_weight = drift_penalty_weight
        self.spin_penalty_weight = spin_penalty_weight
        self.speed_penalty_weight = speed_penalty_weight
        self.speed_penalty_threshold = speed_penalty_threshold
        self.idle_penalty_weight = idle_penalty_weight
        self.idle_velocity_threshold = idle_velocity_threshold
        self.bilateral_support_weight = bilateral_support_weight
        self.foot_contact_saturation_force = foot_contact_saturation_force
        self.support_conditioned_alive_fraction = support_conditioned_alive_fraction
        self.action_jerk_weight = action_jerk_weight
        self.action_saturation_weight = action_saturation_weight
        self.action_saturation_threshold = action_saturation_threshold
        self.leg_home_pose_weight = leg_home_pose_weight
        self.leg_home_pose_tolerance = leg_home_pose_tolerance
        self.tail_home_pose_weight = tail_home_pose_weight
        self.tail_home_pose_tolerance = tail_home_pose_tolerance
        self.neck_home_pose_weight = neck_home_pose_weight
        self.neck_home_pose_tolerance = neck_home_pose_tolerance
        self.floor_impact_weight = floor_impact_weight
        self.floor_impact_threshold_bw = floor_impact_threshold_bw
        self.airborne_substep_weight = airborne_substep_weight
        self.pad_load_weight = pad_load_weight
        self.pad_load_share_lower = pad_load_share_lower
        self.pad_load_share_upper = pad_load_share_upper
        self.pad_load_window_s = pad_load_window_s
        self.pad_load_min_foot_force = pad_load_min_foot_force
        self.pad_load_nominal_share = pad_load_nominal_share

        if not 0.0 <= self.tail_home_pose_weight < np.inf:
            raise ValueError("tail_home_pose_weight must be finite and non-negative")
        if not 0.0 < self.tail_home_pose_tolerance < np.inf:
            raise ValueError("tail_home_pose_tolerance must be a positive, finite angle")
        if not 0.0 <= self.neck_home_pose_weight < np.inf:
            raise ValueError("neck_home_pose_weight must be finite and non-negative")
        if not 0.0 < self.neck_home_pose_tolerance < np.inf:
            raise ValueError("neck_home_pose_tolerance must be a positive, finite angle")
        if not 0.0 <= self.floor_impact_weight < np.inf:
            raise ValueError("floor_impact_weight must be finite and non-negative")
        if not 0.0 < self.floor_impact_threshold_bw < np.inf:
            raise ValueError("floor_impact_threshold_bw must be a positive, finite multiple of body weight")
        if not 0.0 <= self.airborne_substep_weight < np.inf:
            raise ValueError("airborne_substep_weight must be finite and non-negative")
        if not 0.0 <= self.pad_load_weight < np.inf:
            raise ValueError("pad_load_weight must be finite and non-negative")
        if not 0.0 < self.pad_load_share_lower <= self.pad_load_share_upper < 1.0:
            raise ValueError("pad_load_share_lower and pad_load_share_upper must satisfy 0 < lower <= upper < 1")
        if not 0.0 <= self.pad_load_min_foot_force < np.inf:
            raise ValueError("pad_load_min_foot_force must be a finite, non-negative force")
        if not 0.0 <= self.pad_load_nominal_share <= 1.0:
            raise ValueError("pad_load_nominal_share must be in [0, 1]")
        if self.foot_contact_saturation_force <= 0.0:
            raise ValueError("foot_contact_saturation_force must be positive")
        if not 0.0 <= self.support_conditioned_alive_fraction <= 1.0:
            raise ValueError("support_conditioned_alive_fraction must be in [0, 1]")
        if not 0.0 <= self.action_saturation_threshold < 1.0:
            raise ValueError("action_saturation_threshold must be in [0, 1)")
        if self.leg_home_pose_tolerance <= 0.0:
            raise ValueError("leg_home_pose_tolerance must be positive")

        # Natural pitch of the pelvis frame, nose-down positive.  Posture
        # shaping, the nosedive penalty and nosedive termination are measured
        # relative to this angle, so the statue is not charged for the stance
        # it holds.  Measured, not authored: the r2 plant settled at 24.0 deg
        # and its statue paid -95 per episode of nosedive charge for standing
        # still against the 0.35 rad of the time; the r3 / r4 statues leaned
        # 20.10 / 20.02 deg (0.3508 / 0.3494 rad) and 0.35 was right.  The
        # life-size plant of physics r5 authors the trunk level (sacrum
        # horizontal, its home keyframe), and its statue settles 0.002 rad
        # (0.115 deg) nose-down: 0.00202 rad over 40 seeds at reset noise
        # 0.05 (the stance [env], seeds 3042-3081, each seed's mean over steps
        # 200-999, as r4's 0.3494; per seed -0.0021 to 0.0064), 0.00152 over
        # the 120 seeds of 3042-3081, 3082-3121 and 7042-7081, and 0.00234
        # noise-free (TestNaturalPitchTracksStance's protocol: env defaults,
        # reset noise 0, seed 0, 600 zero-action steps).
        # With it the 0.5 nosedive margin of _is_terminated ends an episode at
        # forward_z < -0.502, 30.1 deg nose-down, where the T-Rex stance's
        # 0.503 ends at 31.3 deg.  TestNaturalPitchTracksStance pins the
        # default to the settled stance.
        self._natural_forward_z = -np.sin(natural_pitch)

        # Action history for the smoothness and jerk terms (cleared by
        # _reset_episode_state).
        self._prev_action: np.ndarray | None = None

        # Gait symmetry: track foot touchdown events for alternation reward
        self._init_gait_state()

        # The progress and heading terms' forward reference and the drift
        # penalty's anchor are BaseDinoEnv's _forward_reference_2d and
        # _drift_anchor_2d: under command_mode "none" the spawn's
        # _reference_heading_2d (the unit forward of the spawn's root
        # quaternion) and _initial_pos_2d (the spawn's position), both set by
        # BaseDinoEnv.__init__ and every reset; under a live command the
        # command's heading and its event's start (decision D-D62).

        super().__init__(
            model_path=model_path,
            render_mode=render_mode,
            frame_skip=frame_skip,
            max_episode_steps=max_episode_steps,
            forward_vel_weight=forward_vel_weight,
            alive_bonus=alive_bonus,
            energy_penalty_weight=energy_penalty_weight,
            fall_penalty=fall_penalty,
            healthy_z_range=healthy_z_range,
            reset_noise_scale=reset_noise_scale,
            perturbation_capture_velocity_multiple=perturbation_capture_velocity_multiple,
            perturbation_interval=perturbation_interval,
            perturbation_jitter=perturbation_jitter,
            perturbation_duration=perturbation_duration,
            perturbation_direction=perturbation_direction,
            command_mode=command_mode,
            command_config=command_config,
        )

        # Leg-pose target for the leg_home_pose term: the named home keyframe,
        # which is the standing equilibrium since physics revision 3 (springs
        # anchored there, servos preloaded against gravity) -- the noise-free
        # physics-r5 statue settles within 0.003 deg of it.  The eight
        # servoed leg joints, hips to ankles, as on the T-Rex: since physics r5
        # digits II-IV are passive springs whose angle the ground sets (r4
        # priced its servoed digits III and IV here too), and the sickle claw
        # is not a support joint.  Resolved here rather than in _cache_ids, whose
        # tokens are part of this SB3-only species' policy-interface digest:
        # a reward target is not part of what a checkpoint observes.
        leg_home_joint_names = (
            "r_hip_pitch",
            "r_hip_roll",
            "r_knee",
            "r_ankle",
            "l_hip_pitch",
            "l_hip_roll",
            "l_knee",
            "l_ankle",
        )
        self._leg_home_qpos_indices = self._joint_qpos_indices(leg_home_joint_names)
        self._leg_home_qpos = self.model.key_qpos[self.home_keyframe_id][self._leg_home_qpos_indices].copy()
        # The tail_home_pose term's joints and its statue-measured target
        # (_TAIL_SETTLED_QPOS), resolved here for the same reason as the leg
        # target above.  The term prices JOINT positions: tail_stability reads
        # only the tail-tip angular velocity, which a tail parked motionless
        # against a stop satisfies perfectly (the T-Rex's 2026-08
        # narrow-tolerance run parked three tail joints that way, and this
        # species' r2 audit stance held tail_1_pitch at -15 deg, its stop, on
        # 95% of steps).
        self._tail_home_qpos_indices = self._joint_qpos_indices(self._TAIL_HOME_JOINTS)
        self._tail_home_qpos = np.asarray(self._TAIL_SETTLED_QPOS, dtype=np.float64)
        # The neck_home_pose term's joints and its statue-measured target
        # (_NECK_SETTLED_QPOS), resolved here for the same reason.  The
        # posture term reads only the pelvis frame, so a policy could carry the
        # head anywhere for free; this prices the carriage itself, centred on
        # what the statue holds so the statue keeps full quality.
        self._neck_home_qpos_indices = self._joint_qpos_indices(self._NECK_HOME_JOINTS)
        self._neck_home_qpos = np.asarray(self._NECK_SETTLED_QPOS, dtype=np.float64)
        # The animal's weight in N, for the floor-impact term: the pelvis
        # subtree is the whole animal, so this is the 15.0 kg x 9.81 =
        # 147.15 N (physics r5; r4 13.5 kg, 132.4 N) the floor-truth library
        # and the stance gate's peak-force bars divide by.
        self._body_weight_n = float(self.model.body_subtreemass[self.pelvis_id] * abs(self.model.opt.gravity[2]))
        # The pad-load term's state (reward section 9c).  Its pad sensors are the per-foot groups' leads, the
        # r/l_foot_touch addresses _cache_ids resolved, kept here as the term's own for the same reason as the leg
        # target above.  The window is an exponential moving average per control step, alpha = dt /
        # pad_load_window_s (0.02 at the 0.01 s step and 0.5 s), so it must span at least one step.  Each reset
        # starts the averages at the statue's nominal load: half the body weight under each foot (73.6 N on
        # physics r5), pad_load_nominal_share of it on the pad (the statue stands at 0.300); starting from the
        # first reading would charge every statue 25-35 per episode while it settles (ARM_C_PLAN.md part 3).
        if not self.dt <= self.pad_load_window_s < np.inf:
            raise ValueError(f"pad_load_window_s must be finite and at least one control step ({self.dt:g} s)")
        self._pad_load_alpha = self.dt / self.pad_load_window_s
        self._pad_load_pad_sensors = np.asarray((self._sensor_r_foot, self._sensor_l_foot), dtype=np.intp)
        nominal_foot_force = 0.5 * self._body_weight_n
        # The averages' layout: rows the pad's touch and the whole foot's (pad + d3 + d4), columns right and left.
        self._pad_load_nominal = np.array(
            [[self.pad_load_nominal_share * nominal_foot_force] * 2, [nominal_foot_force] * 2], dtype=np.float64
        )
        self._pad_load_averages = self._pad_load_nominal.copy()
        # The current control step's substeps in that layout, (frame_skip, 2, 2), and the step count they belong
        # to (-1: none since the last reset).
        self._pad_load_record = np.zeros((self.frame_skip, 2, 2), dtype=np.float64)
        self._pad_load_record_step = -1
        # Whether the averages run (_pad_load_tracked): fixed here from the [env] weight and the stand block's,
        # since a stop writes the stand block's over the attribute for the length of a step.
        self._pad_load_on = self.pad_load_weight > 0.0 or self._stand_weights.get("pad_load_weight", 0.0) > 0.0

    def _joint_qpos_indices(self, joint_names: tuple[str, ...]) -> np.ndarray:
        """Resolve scalar hinge-joint qpos addresses, failing on model drift."""
        indices = []
        for name in joint_names:
            joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if joint_id < 0:
                raise ValueError(f"Velociraptor model must define joint {name!r}")
            indices.append(int(self.model.jnt_qposadr[joint_id]))
        return np.asarray(indices, dtype=np.int32)

    def _required_id(self, kind: mujoco.mjtObj, name: str) -> int:
        """Resolve a named MuJoCo element, failing on model drift.

        ``mj_name2id`` returns -1 for a missing name and nothing downstream
        notices: a renamed head geom silently drops out of the termination
        set, and
        ``site_xpos[-1]`` silently reads the model's LAST site.  Every name
        ``_cache_ids`` reads goes through here.
        """
        element_id = mujoco.mj_name2id(self.model, kind, name)
        if element_id < 0:
            raise ValueError(f"Velociraptor model must define {kind.name.removeprefix('mjOBJ_').lower()} {name!r}")
        return int(element_id)

    def _require_sensor_address(self, name: str, address: int) -> None:
        """Fail unless the named sensor starts at *address* of sensordata (the shared IMU block's positions)."""
        actual = int(self.model.sensor_adr[self._required_id(mujoco.mjtObj.mjOBJ_SENSOR, name)])
        if actual != address:
            raise ValueError(f"Velociraptor sensor {name!r} must start at sensordata {address}, not {actual}")

    def _touch_sensor_address(self, name: str) -> int:
        """The sensordata address of the named touch sensor, failing on model drift."""
        sensor_id = self._required_id(mujoco.mjtObj.mjOBJ_SENSOR, name)
        if int(self.model.sensor_type[sensor_id]) != int(mujoco.mjtSensor.mjSENS_TOUCH):
            raise ValueError(f"Velociraptor sensor {name!r} must be a touch sensor")
        return int(self.model.sensor_adr[sensor_id])

    def _cache_ids(self):
        """Cache MuJoCo IDs for bodies, geoms, sites and sensors, every one by name and failing closed."""
        # The raptor policy commands residuals around the biomechanically
        # balanced XML home pose.  Cache the controls once so action zero can
        # preserve that pose without a keyframe lookup on every environment
        # step.
        self._cache_home_keyframe("Velociraptor")
        body, geom, site = mujoco.mjtObj.mjOBJ_BODY, mujoco.mjtObj.mjOBJ_GEOM, mujoco.mjtObj.mjOBJ_SITE

        # Body IDs
        self.pelvis_id = self._required_id(body, "pelvis")
        self.skull_body_id = self._required_id(body, "skull")

        # Geom IDs for contact detection.  The sickle claws are visual
        # (contype/conaffinity 0) since physics r6, so nothing here reads them.
        self.floor_geom_id = self._required_id(geom, "floor")
        # The trunk since physics r5: the dorsal torso, the low belly and the
        # pectoral ribcage capsules (r4 had the torso alone).
        self.torso_geom_id = self._required_id(geom, "torso")
        self.belly_geom_id = self._required_id(geom, "belly")
        self.ribcage_geom_id = self._required_id(geom, "ribcage")
        # The head's colliding geoms, on the separate skull body since physics
        # r5 (the T-Rex's names); the neck capsules and the mandible never
        # collide (contype/conaffinity 0), so they produce no floor contact.
        self.skull_upper_geom_id = self._required_id(geom, "skull_upper")
        self.snout_geom_id = self._required_id(geom, "snout")

        # Tail geom IDs (distal segments that should not contact floor)
        self.tail_3_geom_id = self._required_id(geom, "tail_3_geom")
        self.tail_4_geom_id = self._required_id(geom, "tail_4_geom")
        self.tail_5_geom_id = self._required_id(geom, "tail_5_geom")

        # Geoms that should terminate the episode on ground contact
        self._body_ground_geoms = {
            self.torso_geom_id,
            self.belly_geom_id,
            self.ribcage_geom_id,
            self.skull_upper_geom_id,
            self.snout_geom_id,
            self.tail_3_geom_id,
            self.tail_4_geom_id,
            self.tail_5_geom_id,
        }
        self._head_ground_geoms = {self.skull_upper_geom_id, self.snout_geom_id}
        self._tail_ground_geoms = {self.tail_3_geom_id, self.tail_4_geom_id, self.tail_5_geom_id}

        # Site IDs for sensors
        self.imu_site_id = self._required_id(site, "imu")
        self.r_foot_site_id = self._required_id(site, "r_foot")
        self.l_foot_site_id = self._required_id(site, "l_foot")
        self.tail_tip_site_id = self._required_id(site, "tail_tip")
        self.head_tip_site_id = self._required_id(site, "head_tip")
        # Height terminations sampled at every physics substep by the base
        # step loop (the T-Rex's): _is_terminated reads the per-check MIN so a
        # head dip between the control-step samples still terminates.  Order
        # is consumed by index there.
        self._substep_height_checks = (
            ("site", self.head_tip_site_id),
            ("body", self.skull_body_id),
        )

        # Sensor addresses, resolved by NAME since physics r5 (r4 hard-coded
        # them by position).  The shared IMU block stays at the addresses
        # BaseDinoEnv's _sensor_gyro_start, _sensor_accel_start and
        # _sensor_quat_start (0, 3, 6) declare, which shared code reads.
        self._require_sensor_address("pelvis_gyro", self._sensor_gyro_start)
        self._require_sensor_address("pelvis_accel", self._sensor_accel_start)
        self._require_sensor_address("pelvis_orientation", self._sensor_quat_start)
        # One touch sensor per load-bearing body (a touch sensor sums only the
        # contacts on geoms of its site's own body): the MTP pad on the
        # metatarsus (the r/l_foot site), digit III and digit IV.  At the
        # settled stance their sum is the floor force under the foot (the
        # metatarsus shaft and the raised digit II never touch).
        self._sensor_r_foot = self._touch_sensor_address("r_foot_touch")
        self._sensor_l_foot = self._touch_sensor_address("l_foot_touch")
        self._sensor_r_foot_digits = (
            self._touch_sensor_address("r_toe_d3_touch"),
            self._touch_sensor_address("r_toe_d4_touch"),
        )
        self._sensor_l_foot_digits = (
            self._touch_sensor_address("l_toe_d3_touch"),
            self._touch_sensor_address("l_toe_d4_touch"),
        )
        # Per-foot groups for the base class's substep MIN aggregation, pad
        # first (the pinned group[0] + sum(rest) order).  They feed the
        # contact-shaped rewards and the r/l_foot_contact info keys.
        self._foot_sensor_groups = (
            (self._sensor_r_foot, *self._sensor_r_foot_digits),
            (self._sensor_l_foot, *self._sensor_l_foot_digits),
        )
        # The observation's foot channels since policy interface r14: one per
        # touch sensor, in the per-foot groups' order (right pad, d3, d4, then
        # left), so a policy sees where under each foot its load sits.  #608's
        # per-site channels, which plant_versions note 21 set aside unbuilt and
        # this checkpoint-stranding change adds (note 22); the plant contract
        # records each channel's sensor in the foot_contact segment.
        self._foot_observation_groups = tuple((address,) for group in self._foot_sensor_groups for address in group)

    def _scale_action(self, action: np.ndarray) -> np.ndarray:
        """Map normalized residual actions around the XML home controls.

        The home pose is not generally the midpoint of an actuator's control
        range.  A piecewise-linear mapping therefore preserves all three
        policy-interface anchors:

        * ``-1`` maps to the actuator minimum,
        * ``0`` maps exactly to the home-keyframe control, and
        * ``+1`` maps to the actuator maximum.

        Reward terms continue to receive the normalized residual ``action``
        from :meth:`step`; only the command sent to MuJoCo is transformed.
        """
        residual = np.clip(action, -1.0, 1.0)
        ctrl_range = self.model.actuator_ctrlrange
        ctrl_min = ctrl_range[:, 0]
        ctrl_max = ctrl_range[:, 1]

        below_home = residual * (self._home_ctrl - ctrl_min)
        above_home = residual * (ctrl_max - self._home_ctrl)
        scaled = self._home_ctrl + np.where(residual < 0.0, below_home, above_home)
        return np.asarray(scaled)

    def _get_obs(self) -> np.ndarray:
        """Construct the bipedal-heading-free/v1 observation vector (67 values since policy interface r15).

        Since policy interface r13 (the maintainer's decision of 2026-11-06) no channel carries the
        world heading: the pelvis orientation is projected gravity and the
        pelvis linear velocity is expressed in the gravity-aligned heading
        frame, both from the free root's own quaternion qpos[3:7]
        (environments/shared/heading_observation.py), never from the
        orientation sensor, which is still zero when the constructor calls
        this before any forward pass.  The T-Rex's layout (D-D31), on this
        species' joints and feet, with one foot-contact channel per
        load-bearing site (``_foot_observation_groups``) since policy
        interface r14 (the maintainer's decision of 2026-11-08), and no prey
        channels since r15 (decision D-D59; r14 carried the prey direction
        and distance before the command, 71 values).
        """
        # Joint positions (exclude root freejoint: first 7 values are pos + quat)
        qpos = self.data.qpos[7:].copy()

        # Joint velocities (exclude root freejoint: first 6 values are lin + ang vel)
        qvel = self.data.qvel[6:].copy()

        # Pelvis state from sensors, already in their own site frame (never rotated again)
        pelvis_gyro = self.data.sensordata[self._sensor_gyro_start : self._sensor_gyro_start + 3].copy()
        pelvis_accel = self.data.sensordata[self._sensor_accel_start : self._sensor_accel_start + 3].copy()

        # Foot contact, one channel per touch sensor (MTP pad, digit III,
        # digit IV; right foot first), each its group's sum in the pinned
        # group[0] + sum(rest) order of BaseDinoEnv._foot_contact_forces.
        sensordata = self.data.sensordata
        foot_contact = np.array(
            [
                sensordata[group[0]] + sum(sensordata[index] for index in group[1:])
                for group in self._foot_observation_groups
            ]
        )

        # Heading-free root block: projected gravity and the root's world
        # linear velocity (free joint qvel[0:3]) in the heading frame.
        gravity, heading_velocity = heading_free_root_segments(self.data.qpos, self.data.qvel[0:3])

        obs = np.concatenate(
            [
                qpos,  # Joint positions
                qvel,  # Joint velocities
                gravity,  # Projected gravity (unit down vector, pelvis frame)
                pelvis_gyro,  # Angular velocity
                heading_velocity,  # Linear velocity (forward, left, up)
                pelvis_accel,  # Accelerometer
                foot_contact,  # Foot contacts (6: per site)
                self._command,  # Body-relative command (v_x, v_y, yaw_rate), pre-scaled; zeros unless command_mode != "none"
            ]
        ).astype(np.float32)

        return obs

    def _pad_load_tracked(self) -> bool:
        """Whether the pad-load averages run: the ``[env]`` or a live command's stand block pays the term.

        The averages carry from step to step, so they run on every step of an
        episode while either pays it, not only on the steps that charge it.  A
        stand block holds its weights at a live zero command only, written over
        the attributes for the step (decision D-D62), so inside a stop whose
        block names it ``pad_load_weight`` reads the block's weight.  ``_pad_load_on`` holds the
        answer instead: fixed at construction from the ``[env]`` weight and the
        stand block's, and turned on for the env's life by a weight above 0 set
        through :meth:`set_reward_weight` (a reward ramp).  A weight written over
        the attribute directly is not latched: it counts only on the steps no
        stand block overwrites it, so change the weight through
        :meth:`set_reward_weight`.
        """
        return self._pad_load_on or self.pad_load_weight > 0.0

    def set_reward_weight(self, name: str, value: float) -> None:
        """Set a reward weight between steps (:class:`RewardRampCallback`); see :meth:`_pad_load_tracked`."""
        super().set_reward_weight(name, value)
        if name == "pad_load_weight" and value > 0.0:
            self._pad_load_on = True

    def _accumulate_substep(self, substep: int) -> None:
        # The pad-load term's substep record: each foot's pad touch and its whole-foot touch, the per-foot sum in
        # the base class's pinned order (the value the foot-force block keeps).  At the step's last substep the
        # averages advance by the step's means.  Only reads model and data; skipped while _pad_load_tracked() is
        # False.
        if not self._pad_load_tracked():
            return
        if substep == 0:
            self._pad_load_record_step = self._step_count + 1
        record = self._pad_load_record[substep]
        record[0] = self.data.sensordata[self._pad_load_pad_sensors]
        record[1] = self._foot_contact_forces()
        if substep == self.frame_skip - 1:
            self._pad_load_averages = self._pad_load_advanced(self._pad_load_record.mean(axis=0))

    def _pad_load_advanced(self, readings: np.ndarray) -> np.ndarray:
        """The averages one control step on, from *readings*: a step's mean pad and foot touch, in their layout."""
        averages = self._pad_load_averages
        return averages + self._pad_load_alpha * (readings - averages)

    def _pad_load_shares(self) -> np.ndarray:
        """Each foot's pad share of its averaged load, (right, left): 0 for a foot carrying ``pad_load_min_foot_force`` or less.

        From the averages the current step advanced, when its substeps belong
        to this step; a state scored outside step() (a posed probe, a state
        before the first step) reads the averages one step on with its
        instantaneous touch standing for the step's means, which is not kept.
        """
        if self._pad_load_record_step == self._step_count == self._substep_contact_step:
            averages = self._pad_load_averages
        else:
            readings = np.array(
                [self.data.sensordata[self._pad_load_pad_sensors], self._foot_contact_forces()], dtype=np.float64
            )
            averages = self._pad_load_advanced(readings)
        pad, foot = averages
        return np.divide(pad, foot, out=np.zeros(2), where=foot > self.pad_load_min_foot_force)

    def _get_reward_info(self, action: np.ndarray) -> tuple[float, dict[str, float]]:
        """Compute reward and breakdown for logging."""
        info: dict[str, Any] = {}

        pelvis_pos = self.data.xpos[self.pelvis_id]
        # The forward reference: the spawn's heading under command_mode "none",
        # the commanded heading under a live command (BaseDinoEnv._forward_reference_2d).
        forward_ref_2d = self._forward_reference_2d()
        vel_2d = self.data.qvel[0:2]

        # 1-1c. Forward velocity (along the forward reference), backward velocity penalty and drift penalty
        reward_forward, reward_backward, reward_drift = self._progress_terms(
            info, vel_2d, forward_ref_2d, pelvis_pos[:2]
        )

        # 1d. Bilateral support.  Since physics revision 3 the per-foot touch
        # sum (the MTP pad + d3 + d4 since physics r5; r3 / r4 d3 + metatarsus
        # + d4) IS the floor force under that foot, so
        # the weaker-loaded foot's fraction of the saturation force is a
        # floor-true support quality; saturating it keeps an impact spike
        # from being worth more than quiet support.  Substep-MIN aggregated:
        # the info keys feed the stance diagnostics, and a touchdown that
        # unloads between control-boundary samples must not read as
        # continuous support.
        r_contact, l_contact = self._aggregated_foot_contact_forces()
        info["r_foot_contact"] = float(r_contact)
        info["l_foot_contact"] = float(l_contact)

        _, support_quality = _reward_bilateral_support_pure(
            np.asarray((r_contact, l_contact)),
            self.foot_contact_saturation_force,
            1.0,
        )
        bilateral_support_quality = float(support_quality)
        reward_bilateral_support = self.bilateral_support_weight * bilateral_support_quality
        info["bilateral_support_quality"] = bilateral_support_quality
        info["reward_bilateral_support"] = reward_bilateral_support

        # 2. Alive bonus (shared helper), optionally conditioned in part on
        # bilateral support.  A fraction below 1 leaves recovery headroom
        # after a noisy reset; the zero default is exactly the legacy bonus.
        raw_alive = self._reward_alive()
        alive_fraction = self.support_conditioned_alive_fraction
        alive_gate = (1.0 - alive_fraction) + alive_fraction * bilateral_support_quality
        reward_alive = raw_alive * alive_gate
        info["raw_alive"] = raw_alive
        info["alive_gate"] = alive_gate
        info["reward_alive"] = reward_alive

        # 3. Energy penalty (shared helper)
        reward_energy = self._reward_energy(action)
        info["reward_energy"] = reward_energy

        # 4. Tail stability
        reward_tail, tail_instability = self._compute_tail_stability(self.tail_tip_site_id, self.tail_stability_weight)
        info["tail_instability"] = tail_instability
        info["reward_tail"] = reward_tail

        # 7. Continuous posture reward centred on the natural pitch (the
        # statue's settled pelvis pitch; 0.115 deg nose-down since physics r5).
        # The returned tilt remains absolute (relative to world-up) for
        # diagnostics and termination parity.
        pelvis_quat = self.data.sensordata[self._sensor_quat_start : self._sensor_quat_start + 4]
        reward_posture, tilt_angle = self._compute_lean_aware_posture_reward(
            pelvis_quat,
            self.posture_weight,
            self._natural_forward_z,
        )
        info["tilt_angle"] = tilt_angle
        info["reward_posture"] = reward_posture

        # 8. Nosedive penalty
        reward_nosedive = self._nosedive_term(info, pelvis_quat)

        # 8b. Pelvis height (for LocomotionMetrics tracking)
        info["pelvis_height"] = self._clearance(self.data.xpos[self.pelvis_id])

        # 8b2. Soft leg-pose retention around the home keyframe, hips to
        # ankles (the eight servoed leg joints since physics r5).
        # The mean per-joint Gaussian gives corrective signal without
        # hard-locking a joint, and averaging keeps one joint from dominating.
        _, leg_rms_error, leg_quality = _reward_soft_home_pose_pure(
            self.data.qpos[self._leg_home_qpos_indices],
            self._leg_home_qpos,
            self.leg_home_pose_tolerance,
            1.0,
        )
        leg_home_pose_error = float(leg_rms_error)
        leg_home_pose_quality = float(leg_quality)
        reward_leg_home_pose = self.leg_home_pose_weight * leg_home_pose_quality
        info["leg_home_pose_error"] = leg_home_pose_error
        info["leg_home_pose_quality"] = leg_home_pose_quality
        info["reward_leg_home_pose"] = reward_leg_home_pose

        # 8b3. Tail home pose (off unless tail_home_pose_weight > 0; its info
        # keys exist only then).  The same soft Gaussian as the leg term, on
        # the four servoed tail joints around the statue's settled tail
        # (_TAIL_SETTLED_QPOS).  The tail stability term (4) reads only the
        # tail-tip gyro, so a tail frozen against a stop is optimal for it;
        # this prices the joint positions themselves (the T-Rex's term, 2026-11-06).
        reward_tail_home_pose = 0.0
        if self.tail_home_pose_weight > 0.0:
            _, tail_rms_error, tail_quality = _reward_soft_home_pose_pure(
                self.data.qpos[self._tail_home_qpos_indices],
                self._tail_home_qpos,
                self.tail_home_pose_tolerance,
                1.0,
            )
            reward_tail_home_pose = self.tail_home_pose_weight * float(tail_quality)
            info["tail_home_pose_error"] = float(tail_rms_error)
            info["tail_home_pose_quality"] = float(tail_quality)
            info["reward_tail_home_pose"] = reward_tail_home_pose

        # 8b4. Neck home pose (off unless neck_home_pose_weight > 0; its info
        # keys exist only then).  The same soft Gaussian as the tail term, on
        # the neck and head joints around the statue's settled carriage
        # (_NECK_SETTLED_QPOS; the maintainer's decision of 2026-11-08).
        reward_neck_home_pose = 0.0
        if self.neck_home_pose_weight > 0.0:
            _, neck_rms_error, neck_quality = _reward_soft_home_pose_pure(
                self.data.qpos[self._neck_home_qpos_indices],
                self._neck_home_qpos,
                self.neck_home_pose_tolerance,
                1.0,
            )
            reward_neck_home_pose = self.neck_home_pose_weight * float(neck_quality)
            info["neck_home_pose_error"] = float(neck_rms_error)
            info["neck_home_pose_quality"] = float(neck_quality)
            info["reward_neck_home_pose"] = reward_neck_home_pose

        # 8c. Pelvis angular velocity (for spinning detection in eval metrics)
        pelvis_angular_vel, pelvis_yaw_vel = self._compute_pelvis_diagnostics()
        info["pelvis_angular_vel"] = pelvis_angular_vel
        info["pelvis_yaw_vel"] = pelvis_yaw_vel

        # 8d. Spin penalty
        reward_spin, spin_instability = self._compute_angular_velocity_penalty(self.spin_penalty_weight)
        info["spin_instability"] = spin_instability
        info["reward_spin"] = reward_spin

        # 9. Gait symmetry (reward alternating foot contacts, shared helper),
        # on the substep-MIN foot forces read in 1d.
        reward_gait, alternation_ratio = self._compute_gait_symmetry(
            float(r_contact), float(l_contact), self.gait_symmetry_weight
        )
        info["alternation_ratio"] = alternation_ratio
        info["contact_asymmetry"] = alternation_ratio  # backward compat with metrics
        info["reward_gait"] = reward_gait

        # 9b. Floor impact and airborne substeps (each off unless its weight is
        # positive; its info keys exist only then), from every physics
        # substep's per-foot touch (BaseDinoEnv.step keeps the block beside the
        # MIN the support terms read).  Since physics r3 the per-foot touch sum
        # IS the floor force under that foot, and nothing but the feet touches
        # the floor while the animal stands, so the summed touch is the
        # animal's floor force.  The impact term prices the step's PEAK above
        # floor_impact_threshold_bw body weights, the excess capped at
        # _FLOOR_IMPACT_EXCESS_CAP_BW; the airborne term the share of the
        # step's substeps on which every foot is unloaded.  Both run over the
        # whole episode, settle included, where the support terms' step-level
        # MIN and the gate's window let a stomp or a two-foot hop go unpriced
        # (the T-Rex's D-D27 terms, here in the capped form of the anatomical
        # Compsognathus; the maintainer's decision of 2026-11-06).
        reward_floor_impact = 0.0
        reward_airborne_substeps = 0.0
        if self.floor_impact_weight > 0.0 or self.airborne_substep_weight > 0.0:
            foot_force_block = self._substep_foot_force_block()
            if self.floor_impact_weight > 0.0:
                peak_foot_force_bw = float(foot_force_block.sum(axis=1).max()) / self._body_weight_n
                impact_excess = min(
                    max(0.0, peak_foot_force_bw - self.floor_impact_threshold_bw), self._FLOOR_IMPACT_EXCESS_CAP_BW
                )
                reward_floor_impact = -self.floor_impact_weight * impact_excess
                info["peak_foot_force_bw"] = peak_foot_force_bw
                info["reward_floor_impact"] = reward_floor_impact
            if self.airborne_substep_weight > 0.0:
                airborne_substeps = int(np.count_nonzero(np.all(foot_force_block <= self._AIRBORNE_TOUCH_N, axis=1)))
                reward_airborne_substeps = -self.airborne_substep_weight * airborne_substeps / foot_force_block.shape[0]
                info["airborne_substeps"] = float(airborne_substeps)
                info["reward_airborne_substeps"] = reward_airborne_substeps

        # 9c. Pad load (off unless pad_load_weight > 0; its info keys exist
        # only then; ARM_C_PLAN.md part 3).  Each foot's metatarsal-pad touch
        # and whole-foot touch (pad + d3 + d4), each the mean over the step's
        # substeps, are averaged over about pad_load_window_s from the
        # statue's nominal load at reset (_pad_load_shares).  The pad's share
        # of its foot's averaged load, 0 on a foot carrying
        # pad_load_min_foot_force or less, so a lifted foot pays in full, is
        # charged outside [pad_load_share_lower, pad_load_share_upper],
        # linearly to the full weight at a share of 0 or 1, the mean over the
        # feet (reward_functions.reward_pad_load).  A per-step share or
        # coverage charges the noisy statue nearly as much as a drifted pad;
        # the window tells the drift from the noise.
        reward_pad_load = 0.0
        if self.pad_load_weight > 0.0:
            pad_shares = self._pad_load_shares()
            pad_reward, pad_charge = _reward_pad_load_pure(
                pad_shares, self.pad_load_share_lower, self.pad_load_share_upper, self.pad_load_weight
            )
            reward_pad_load = float(pad_reward)
            info["r_pad_load_share"] = float(pad_shares[0])
            info["l_pad_load_share"] = float(pad_shares[1])
            info["pad_load_charge"] = float(np.mean(pad_charge))
            info["reward_pad_load"] = reward_pad_load

        # 10. Action smoothness (shared helper)
        # Jerk BEFORE smoothness: _reward_action_smoothness rotates the action
        # history, so calling it first would leave the jerk term reading this
        # step's own action as its first lag.
        reward_action_jerk, action_jerk = self._reward_action_jerk(action)
        info["action_jerk"] = action_jerk
        info["reward_action_jerk"] = reward_action_jerk

        reward_smoothness, action_delta = self._reward_action_smoothness(action)
        info["action_delta"] = action_delta
        info["reward_smoothness"] = reward_smoothness

        # 10b. Saturation cost.  A command pinned at a range limit is
        # invisible to the smoothness/jerk penalties above -- it cannot
        # oscillate -- so parking joints at stops was the cheapest way to be
        # smooth.  Price the parked fraction directly.
        reward_action_saturation, action_saturation = _reward_action_saturation_pure(
            action, self.action_saturation_weight, self.action_saturation_threshold
        )
        info["action_saturation"] = float(action_saturation)
        info["reward_action_saturation"] = float(reward_action_saturation)

        # 11-12. Heading alignment and lateral velocity penalty
        reward_heading, reward_lateral = self._heading_terms(info, pelvis_quat, forward_ref_2d, vel_2d)

        # 13. Speed penalty above its threshold, idle penalty below its own
        reward_speed, reward_idle = self._speed_terms(info, vel_2d)

        # Total reward
        total_reward = (
            reward_forward
            + reward_backward
            + reward_drift
            + reward_alive
            + reward_bilateral_support
            + reward_energy
            + reward_tail
            + reward_posture
            + reward_nosedive
            + reward_leg_home_pose
            + reward_spin
            + reward_gait
            + reward_smoothness
            + reward_action_jerk
            + reward_action_saturation
            + reward_heading
            + reward_lateral
            + reward_speed
            + reward_idle
        )
        # Added only when enabled, so the legacy sum keeps its exact order.
        if self.tail_home_pose_weight > 0.0:
            total_reward += reward_tail_home_pose
        if self.neck_home_pose_weight > 0.0:
            total_reward += reward_neck_home_pose
        if self.floor_impact_weight > 0.0:
            total_reward += reward_floor_impact
        if self.airborne_substep_weight > 0.0:
            total_reward += reward_airborne_substeps
        if self.pad_load_weight > 0.0:
            total_reward += reward_pad_load
        info["reward_total"] = total_reward

        return total_reward, info

    def _is_terminated(self) -> tuple[bool, dict[str, Any]]:
        """Check if episode should terminate."""
        # Height/tilt, then nosedive termination (shared).  The 0.5 nosedive
        # margin stays a literal: a constructor knob would add its default to
        # the effective config that task_sha256 hashes.
        terminated, info = self._root_termination(self.pelvis_id, "pelvis_height", 0.5)
        if terminated:
            return True, info

        # Head-height terminations (the T-Rex's, since physics r5 gave the
        # raptor its own skull body and head_tip site), each read at the
        # substep MIN (indices match _substep_height_checks) so a dip that
        # recovers between control-boundary samples still terminates; the info
        # key keeps the boundary sample.  The thresholds are the T-Rex's 0.12 m
        # and 0.45 m at the same fraction of the home height they guard
        # (0.098 of its 1.227 m head tip, 0.367 of its 1.227 m skull origin):
        # 0.098 x 0.724 m = 0.071 and 0.367 x 0.756 m = 0.278 on this plant,
        # rounded.  At 0.07 m with the head level the snout sits 0.047 m and
        # the visual mandible 0.032 m above the floor.
        head_tip_z = self._clearance(self.data.site_xpos[self.head_tip_site_id])
        info["head_tip_z"] = head_tip_z
        if self._aggregated_min_height(0, head_tip_z) < 0.07:
            info["termination_reason"] = "head_contact"
            return True, info
        skull_z = self._clearance(self.data.xpos[self.skull_body_id])
        if self._aggregated_min_height(1, skull_z) < 0.28:
            info["termination_reason"] = "skull_low"
            return True, info

        # Floor contact termination (shared): tail_contact, head_contact for
        # the skull's geoms (the T-Rex's category), body_contact for the trunk.
        terminated, reason = self._check_floor_contact(
            self._body_ground_geoms,
            self.floor_geom_id,
            geom_categories={"tail": self._tail_ground_geoms, "head": self._head_ground_geoms},
        )
        if terminated:
            info["termination_reason"] = reason
            return True, info

        return False, info

    def _reset_episode_state(self) -> None:
        """Clear the per-episode state: the action history, the gait tracking and the pad-load averages.

        BaseDinoEnv.reset has already set the drift anchor and the reference
        heading from the spawn; nothing here draws a random number.
        """
        # The smoothness and jerk terms read no lag on an episode's first step.
        self._prev_action = None
        self._prev_prev_action = None

        # Reset gait symmetry tracking
        self._reset_gait_state()

        # The pad-load averages start at the statue's nominal load, and no substep record is this episode's.
        self._pad_load_averages = self._pad_load_nominal.copy()
        self._pad_load_record_step = -1

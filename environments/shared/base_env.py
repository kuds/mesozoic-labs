"""
Base Gymnasium environment for MuJoCo dinosaur simulations.

Provides the common lifecycle (init, step, reset, render, close) shared
across all dinosaur species. Subclasses override species-specific methods:
  - _cache_ids()
  - _get_reward_info()
  - _is_terminated()
  - _reset_episode_state()
"""

from __future__ import annotations

import contextlib
import inspect
import math
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable, Collection, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import replace
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np

from .action_filter import apply_low_pass as _apply_low_pass
from .action_filter import low_pass_alpha as _low_pass_alpha
from .actuation_delay import ActuationDelay as _ActuationDelay
from .actuation_delay import primed_fifo as _primed_fifo
from .actuation_delay import validate_actuation_delay as _validate_actuation_delay
from .command_frame import COMMAND_MODE_NONE, COMMAND_STREAM_DOMAIN
from .command_frame import validate_command_mode as _validate_command_mode
from .command_frame import zero_command as _zero_command
from .constants import SENSOR_ACCEL_START, SENSOR_GYRO_START, SENSOR_QUAT_START, TAIL_ANGULAR_VEL_MAX
from .direction_commands import (
    DirectionCommandConfig,
    DirectionCommandController,
    DirectionCommandState,
    TrackingWindow,
    gaussian_tracking_reward,
    tracking_metrics,
    tracking_window_sample,
    tracking_window_steps,
    validate_command_task,
    windowed_tracking_metrics,
    wrap_angle,
)
from .episode_physics import EpisodePhysicsRandomizer as _EpisodePhysicsRandomizer
from .episode_physics import validate_episode_physics as _validate_episode_physics
from .episode_start import ACTUATION_DELAY_STREAM_KEY as _ACTUATION_DELAY_STREAM_KEY
from .episode_start import OBSERVATION_NOISE_STREAM_KEY as _OBSERVATION_NOISE_STREAM_KEY
from .episode_start import EpisodeStartHook
from .episode_start import feature_stream as _feature_stream
from .floor_contact.reduction import CONTACT_THRESHOLD_N
from .heading_observation import body_to_world, heading_free_root_segments, root_quaternion, world_to_heading
from .observation_noise import ObservationNoise as _ObservationNoise
from .observation_noise import resolve_observation_noise as _resolve_observation_noise
from .reward_functions import check_height_tilt_termination as _check_height_tilt_pure
from .reward_functions import quat_to_forward_2d as _quat_to_forward_2d_pure
from .reward_functions import quat_to_forward_z as _quat_to_forward_z_pure
from .reward_functions import quat_to_tilt as _quat_to_tilt_pure
from .reward_functions import reward_action_jerk as _reward_action_jerk_pure
from .reward_functions import reward_action_smoothness as _reward_action_smoothness_pure
from .reward_functions import reward_alive as _reward_alive_pure
from .reward_functions import reward_angular_velocity_penalty as _reward_angular_velocity_penalty_pure
from .reward_functions import reward_backward_penalty as _reward_backward_penalty_pure
from .reward_functions import reward_drift_penalty as _reward_drift_penalty_pure
from .reward_functions import reward_energy as _reward_energy_pure
from .reward_functions import reward_forward_velocity as _reward_forward_velocity_pure
from .reward_functions import reward_heading_alignment as _reward_heading_alignment_pure
from .reward_functions import reward_idle_penalty as _reward_idle_penalty_pure
from .reward_functions import reward_lateral_velocity_penalty as _reward_lateral_velocity_penalty_pure
from .reward_functions import reward_lean_aware_posture as _reward_lean_aware_posture_pure
from .reward_functions import reward_nosedive as _reward_nosedive_pure
from .reward_functions import reward_posture as _reward_posture_pure
from .reward_functions import reward_speed_penalty as _reward_speed_penalty_pure
from .reward_step_gates import RewardStepGate
from .stance_diagnostics import LAND_DIAGNOSTICS_REVISION

# Fallback settle target in METRES, used only when a species has no keyframe to
# read an authored contact depth from.  Reset normally settles to the home
# keyframe's OWN clearance so the noise-free reset stays bit-identical and each
# species keeps the resting contact depth its MJCF was authored with.
_RESET_GROUND_CLEARANCE = 0.0

# Upper bound in METRES on the body-to-floor distance probe.  Only the sign and
# small magnitudes matter for settling, so this just has to exceed any plausible
# spawn offset; mj_geomDistance saturates beyond it.
_GROUND_PROBE_DISTANCE = 10.0


class BaseDinoEnv(EpisodeStartHook, ABC):
    """Abstract base class for dinosaur locomotion environments.

    Species hook with a base implementation driven by ``_foot_sensor_groups``:

    ``_foot_contact_forces() -> tuple[float, ...]``
        Instantaneous touch per foot, which can include foot-on-foot contact.
        Reads ``data.sensordata`` in a stable per-species order, summing
        every sensor that sees that foot (T-Rex: plantar pad + three digits;
        brachiosaurus: pad + meta).  **The arity is the number of feet** -- 2
        on the bipeds, 4 on the quadrupeds -- so callers must either sum it
        or check ``len`` before unpacking.  Species declare their sensor
        groups via ``_foot_sensor_groups`` in ``_cache_ids``; a species with
        no groups gets an empty tuple, which is why consumers check the
        arity.  Every species uses this one implementation, and each group
        sums in one pinned order,
        ``sensordata[group[0]] + sum(sensordata[i] for i in group[1:])``:
        the first sensor (the pad) plus the running sum of the rest.  That is
        the association the retired T-Rex and brachiosaurus overrides used,
        so the recorded forces, rewards and termination reasons stay
        bit-identical. Keep the summands as ``np.float64`` until after
        addition. Python 3.12 and later use compensated summation for
        Python floats, which can change the last bit of the result.
        :meth:`step` calls this method once per physics substep to build
        the aggregated value below.

    ``_aggregated_foot_contact_forces() -> tuple[float, ...]``
        The per-foot MIN across the ``frame_skip`` physics substeps of the
        current control step -- what the contact-shaped rewards, the
        ``*_foot_contact`` info keys, and therefore the stance-duty gate
        consume.  Physics runs at 1/``model.opt.timestep`` Hz while control
        runs ``frame_skip`` times slower; reading only the final substep let
        a control-clock-locked hop unload between samples and read as
        continuous support (the seed-43 stage-1 bounce measured exactly one
        unloaded sample per 5).  MIN over per-substep per-foot SUMS -- never
        a sum of per-sensor minima, which under-reports when load shifts
        between pad and digits within a control step.  Falls back to the
        instantaneous read when no step has run (reset, direct calls)."""

    # Ground-settling caches, all derived from the model and so fixed for the
    # lifetime of the instance.  Declared here rather than assigned via getattr
    # so their types are visible; see _settle_root_on_ground.
    _root_subtree_geom_ids: "np.ndarray | None" = None
    _static_floor_geom_ids: "np.ndarray | None" = None
    _home_ground_clearance_m: float | None = None

    # Per-foot touch-sensor groups (sensordata indices), declared per species
    # in _cache_ids; () means "no foot sensors".  Each group lists the pad
    # first: _foot_contact_forces adds group[0] to the running sum of the rest
    # (the pinned order in the class docstring), so keep the pad first and
    # leave no group empty.
    _foot_sensor_groups: "tuple[tuple[int, ...], ...]" = ()
    # The observation's foot-contact channels, as touch-sensor groups
    # (sensordata addresses; each channel is its group's summed touch), for a
    # species whose observation does not carry one summed channel per foot.
    # None means it does: the channels are _foot_sensor_groups.  Only the
    # velociraptor declares them (one channel per touch sensor, since its
    # policy interface r14).  Read by the plant contract's heading-free
    # foot_contact segment and the symmetry module's observation layout; the
    # rewards, the info keys and the substep aggregation above stay per foot.
    _foot_observation_groups: "tuple[tuple[int, ...], ...] | None" = None
    # The observation's foot-contact channels as FLOOR-contact readings, for a
    # species whose touch sensors also count force between its own geoms: per
    # channel, the geom ids whose contacts with ``floor_geom_id`` it sums the
    # normal force of (:meth:`_foot_floor_contact_forces`).  None means the
    # channels are touch sensors (the two attributes above).  Only the
    # Compsognathus robot declares them: its soles collide with each other,
    # and its touch sensors count sole-on-sole force as support
    # (docs/KNOWN_ISSUES.md).  Read by the plant contract's foot_contact
    # segment and the symmetry module's observation layout; the rewards, the
    # info keys and the substep aggregation stay on the touch sensors.
    _foot_observation_floor_geoms: "tuple[tuple[int, ...], ...] | None" = None

    # Substep aggregation state, populated by step()'s frame-skip loop.
    # Tagged with the _step_count it was measured at rather than cleared in
    # reset(): reset() zeroes _step_count anyway, which invalidates the tag,
    # and reset()'s SOURCE is fingerprinted by the plant contract's
    # home_reset interface -- touching it would bump every species' policy
    # interface for a bookkeeping detail.  None / a stale tag both mean "no
    # aggregate for the current step", and consumers fall back to the
    # instantaneous read (__init__ and reset call _get_obs() before any step
    # has run, and several tests score hand-posed states directly).
    _substep_min_foot_forces: "np.ndarray | None" = None
    # Every substep's per-foot force sum, (frame_skip, n_feet), beside the
    # MIN above and under the same tag.  The MIN is what the support terms
    # and the stance-duty gate read; the block is for terms that need the
    # MEAN, the PEAK or the count of airborne substeps (trex's floor-impact
    # and airborne-substep terms since D-D27; the anatomical compsognathus
    # hold's mean-load support terms and its own impact and airborne
    # terms since D-D26), which no MIN can recover.
    _substep_foot_forces: "np.ndarray | None" = None
    _substep_floor_hit_geom: "int | None" = None
    _substep_contact_step: int = -1
    _ground_geom_array: "np.ndarray | None" = None
    # (array, model, table): the boolean table _ground_geom_table built from
    # _ground_geom_array for that model.  Keyed on both objects rather than
    # cleared where the array is: the behavior env's model swap resets the
    # array alone, and either object changing rebuilds the table.  The array
    # is replaced, never edited in place: _ground_geom_table makes it
    # read-only, so an in-place write raises instead of leaving the table stale.
    _ground_geom_lookup: "tuple[np.ndarray, mujoco.MjModel, np.ndarray] | None" = None

    # Site/body height checks aggregated per substep, declared per species in
    # _cache_ids as ("site" | "body", entity_id) pairs; () means "none".  The
    # step loop records each entity's MINIMUM clearance (z minus
    # _ground_height_at, which is z on the plane) across the substeps so the
    # species' height terminations (trex head_tip/skull, dibothrosuchus
    # snout_tip) fire on a between-samples dip, not only on the boundary
    # sample.  Info keys keep reporting the boundary sample.
    _substep_height_checks: "tuple[tuple[str, int], ...]" = ()
    _substep_min_heights: "np.ndarray | None" = None

    # Non-colliding geoms whose penetration into the terrain ends a behavior
    # episode (T. rex's neck).  Read only by the behavior env, which checks
    # them on a separately compiled collision-only copy of the model; the
    # canonical env never collides them.  Declared here, not on the behavior
    # mixin, because the mixin precedes the species class in the MRO.
    _terrain_contact_probe_geoms: "tuple[str, ...]" = ()

    # First-order low-pass on the commanded action, in Hz; 0.0 disables it
    # and preserves the exact legacy step arithmetic.  Part of the PLANT
    # INTERFACE, not the curriculum: a class attribute rather than an
    # __init__ kwarg precisely so stage TOMLs cannot tune it, and the plant
    # contract records the value and the filter implementation when a
    # species enables it (see environments/shared/action_filter.py).
    action_filter_cutoff_hz: float = 0.0

    # Body-relative command frame (BEHAVIOR_RECIPES_PLAN §4.6).  The hook
    # contract: ``_command`` (float32[3], pre-scaled to [-1, 1]) is appended
    # LAST by _get_obs; reset() refreshes it exactly once per
    # episode through ``_draw_episode_command()``, called after the push
    # block and before _get_obs, and step() advances it last through
    # ``_update_command()``.  Under command_mode "none" the hook returns
    # zeros and draws no RNG, so the command adds nothing to the seeded reset
    # draw stream, and step() never updates.  Phase D replaced the HOOK BODY
    # and never reset() itself, whose source is fingerprinted as the
    # home_reset policy interface.  A live mode seeds each episode's schedule
    # from its own stream (``_command_rng``), never from np_random, and step()
    # adds the command-tracking reward, metrics and dwell
    # (``_reward_with_command_tracking``).  Under a live mode the reward
    # terms read their forward reference and drift anchor from the command
    # (``_forward_reference_2d``, ``_drift_anchor_2d``), the idle penalty
    # is not paid at an exactly zero command, and a step taken under an
    # exactly zero command runs with the command config's stand weights
    # (``_stand_block``; decision D-D62).  A live config with a tracking
    # window scores a moving command on the window's trailing means
    # (``_tracking_window``; decision D-D64).  Under "none" all of these are
    # the spawn's anchors and the constructor's weights, and no window
    # exists, exactly as before.
    _command: "np.ndarray"

    # Optional zero-argument callable invoked after EVERY physics substep in
    # step().  Exists so stance_duty_validation.py and the aggregation
    # regression tests can record per-substep kinematic ground truth through
    # the REAL step path instead of replicating the loop on a shadow env
    # that can silently drift from it.  None (the default) costs one
    # comparison per substep.
    _substep_probe_hook: "Callable[[], None] | None" = None

    # The env's role (environments/shared/episode_start.py): False, an
    # evaluation env, unless a trainer marks it through
    # episode_start.mark_training_rollouts (train_base.make_env for
    # create_vec_env(training=True), and train_behaviors.main).  Every opt-in
    # per-episode feature reads it when its episode begins (_begin_episode), so
    # a change takes effect at the next reset.  The role is not episode state:
    # the symmetry module's state mirror never copies it.
    training_rollouts: bool = False

    # The opt-in actuation delay (environments/shared/actuation_delay.py),
    # None (off) unless the species lists actuation_delay_range_s and a stage
    # sets it.  The episode's delay in physics steps and the FIFO of nu-wide
    # ctrl the step loop reads; the FIFO is primed at each episode's first
    # step.  Off, step() pays two `is not None` checks per step (before the
    # ctrl write and before the info keys) and one per substep, and copies
    # nothing.
    _actuation_delay: "_ActuationDelay | None" = None
    _actuation_delay_rng: "np.random.Generator | None" = None
    _actuation_delay_k: "int | None" = None
    _actuation_delay_fifo: "deque[np.ndarray] | None" = None

    # The opt-in per-episode physics randomisation
    # (environments/shared/episode_physics.py), None (off) unless the species
    # lists a randomize_* key and a stage sets one.  It begins each episode
    # first in _begin_episode, restoring the nominal plant and writing the
    # episode's draws into self.model; off, a reset pays two `is not None`
    # checks (_check_episode_may_begin and _begin_episode) and a behavior
    # env's reset two more (its own _check_episode_may_begin and the model
    # selection's restore).
    _episode_physics: "_EpisodePhysicsRandomizer | None" = None

    # The opt-in observation noise (environments/shared/observation_noise.py),
    # None (off) unless the species lists observation_noise_std and a stage
    # sets it.  It begins each episode third in _begin_episode, latching
    # whether the episode is noised (a trainer's rollout env, or any env while
    # observation_noise_eval is true; None before the first reset) and
    # continuing or rebuilding its stream; step() adds it to the observation
    # it returns, after the command recompute (and set_direction to the one
    # it returns).  The reset observation is never
    # noised.  Off, step() pays one `is not None` check and returns the very
    # object _get_obs built.
    _observation_noise: "_ObservationNoise | None" = None
    _observation_noise_rng: "np.random.Generator | None" = None
    _observation_noise_active: "bool | None" = None

    action_mapping = "home-keyframe-residual/v1"
    metadata = {
        "render_modes": ["human", "rgb_array"],
        "render_fps": 50,
    }

    # Subclasses override for camera positioning
    _camera_distance: float = 3.0
    _camera_azimuth: float = 135
    _camera_elevation: float = -20
    _camera_track_body: str | None = None  # Body name to track, or None for fixed

    @staticmethod
    def _reward_scalar(value: float, name: str) -> float:
        """Reject arrays before a one-element weight can turn the step reward into an array."""
        if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
            raise ValueError(f"{name} must be a real numeric scalar")
        return float(value)

    def __init__(
        self,
        model_path: str,
        render_mode: str | None = None,
        frame_skip: int = 5,
        max_episode_steps: int = 1000,
        forward_vel_weight: float = 1.0,
        alive_bonus: float = 0.1,
        energy_penalty_weight: float = 0.001,
        fall_penalty: float = -100.0,
        healthy_z_range: tuple[float, float] = (0.25, 1.0),
        max_tilt_angle: float = 1.047,
        reset_noise_scale: float = 0.01,
        perturbation_capture_velocity_multiple: float = 0.0,
        perturbation_interval: float = 2.0,
        perturbation_jitter: float = 0.5,
        perturbation_duration: float = 0.20,
        perturbation_direction: str = "uniform_horizontal",
        command_mode: str = "none",
        command_config: DirectionCommandConfig | None = None,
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
        tracking_progress_fraction: float = 0.0,
    ):
        super().__init__()

        tracking_progress_fraction = self._reward_scalar(tracking_progress_fraction, "tracking_progress_fraction")
        if not 0.0 <= tracking_progress_fraction < 1.0:
            raise ValueError("tracking_progress_fraction must be in [0, 1) to retain yaw and velocity tracking")
        if tracking_progress_fraction and command_config is None:
            raise ValueError("tracking_progress_fraction requires live direction commands")
        self.tracking_progress_fraction = tracking_progress_fraction

        # Load MuJoCo model
        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.data = mujoco.MjData(self.model)

        # Simulation parameters
        self.frame_skip = frame_skip
        self.dt = self.model.opt.timestep * frame_skip
        self.max_episode_steps = max_episode_steps
        self._step_count = 0

        # Command low-pass state (see the action_filter_cutoff_hz class
        # attribute).  The alpha is fixed by the control cadence; the state
        # is invalidated across reset through _step_count, like the substep
        # aggregates, so the fingerprinted reset() stays untouched.
        self._action_filter_alpha = (
            _low_pass_alpha(self.action_filter_cutoff_hz, self.dt) if self.action_filter_cutoff_hz > 0.0 else 0.0
        )
        self._action_filter_state: np.ndarray | None = None
        self._previous_clipped_command: np.ndarray | None = None

        # The env's role and the opt-in actuation delay (the class attributes
        # above): an evaluation env, and the delay off unless a stage sets
        # actuation_delay_range_s (seconds; validated against the timestep).
        self.training_rollouts = False
        self._configure_actuation_delay(actuation_delay_range_s, actuation_delay_eval_s)

        # Distance tracking (cumulative XY path length)
        self._prev_pos_2d: np.ndarray = np.zeros(2)
        self._distance_traveled: float = 0.0

        # The episode anchors the reward terms read: the drift anchor (the
        # root's spawn position in the plane) and the reference heading (the
        # unit horizontal forward of the spawn's root quaternion).  reset()
        # re-takes both from every spawn, before _reset_episode_state; these
        # defaults, from the model's qpos0, only keep a reward read before the
        # first reset defined.
        self._initial_pos_2d: np.ndarray = self.data.qpos[0:2].copy()
        self._reference_heading_2d: np.ndarray = self._quat_to_forward_2d(self.data.qpos[3:7])

        # Common reward weights
        self.forward_vel_weight = forward_vel_weight
        self.alive_bonus = alive_bonus
        self.energy_penalty_weight = energy_penalty_weight
        self.fall_penalty = fall_penalty

        # Environment settings
        self.healthy_z_range = healthy_z_range
        self.max_tilt_angle = max_tilt_angle
        self.reset_noise_scale = reset_noise_scale

        # Cache body/geom/site IDs (species-specific)
        self._cache_ids()

        # Scheduled external pushes (stage recover / 1b; STAGE1_SPLIT_PLAN
        # §3.3).  Species-generic and OFF by default: with the multiple at
        # 0.0 nothing below runs, no RNG is drawn, and trajectories are
        # byte-identical to the pre-perturbation environment.  Placed after
        # _cache_ids so the species' _reset_keyframe_id selects the pose the
        # force derivation measures.
        self.perturbation_capture_velocity_multiple = perturbation_capture_velocity_multiple
        self.perturbation_interval = perturbation_interval
        self.perturbation_jitter = perturbation_jitter
        self.perturbation_duration = perturbation_duration
        self.perturbation_direction = perturbation_direction
        self._push_schedule_starts: np.ndarray | None = None
        self._push_schedule_directions: np.ndarray | None = None
        if perturbation_capture_velocity_multiple != 0.0:
            from environments.shared.perturbation import (
                derive_push_parameters,
                max_pushes_for,
                validate_push_config,
            )

            schedule_steps = validate_push_config(
                capture_velocity_multiple=perturbation_capture_velocity_multiple,
                interval_s=perturbation_interval,
                jitter_s=perturbation_jitter,
                duration_s=perturbation_duration,
                direction=perturbation_direction,
                control_dt=self.dt,
            )
            self._push_interval_steps = schedule_steps["interval_steps"]
            self._push_jitter_steps = schedule_steps["jitter_steps"]
            self._push_duration_steps = schedule_steps["duration_steps"]
            self._push_max = max_pushes_for(
                max_episode_steps,
                self._push_interval_steps,
                self._push_jitter_steps,
            )
            self._push_params = derive_push_parameters(
                self.model,
                capture_velocity_multiple=perturbation_capture_velocity_multiple,
                duration_s=perturbation_duration,
                keyframe_id=int(getattr(self, "_reset_keyframe_id", 0)),
            )
            self._push_root_body = int(self._push_params.get("push_body_id", self._push_params["root_body_id"]))
            self._push_force_n = float(self._push_params["force_n"])

        # Body-relative command frame (BEHAVIOR_RECIPES_PLAN §4.6).  Task-level
        # like perturbation_*: command_mode and command_config (decision D-D2)
        # enter the task fingerprint through the constructor signature, and the
        # controller's manifest is its command section; never the plant
        # interface.  Under "none" nothing is built or drawn and the segment is
        # constant zero, appended LAST by _get_obs (see the
        # _command class attribute for the hook contract).
        self.command_mode = _validate_command_mode(command_mode, backend="stable-baselines3")
        self.command_config = command_config
        self.direction_controller: DirectionCommandController | None = None
        if self.command_mode != COMMAND_MODE_NONE:
            # A live mode runs exactly the config it is given: the dataclass
            # defaults are T. rex-scale, and "heading" holds cruise_speed.
            if command_config is None:
                raise ValueError(
                    f"command_mode={self.command_mode!r} needs a command_config (a DirectionCommandConfig)"
                )
            self.direction_controller = DirectionCommandController(command_config)
            validate_command_task(self.command_mode, command_config)
        elif command_config is not None:
            raise ValueError("command_config needs a live command_mode ('heading' or 'heading_and_speed'), not 'none'")
        self._command_state: DirectionCommandState | None = None
        # Command tracking (live modes only; decision D-D60): the reward
        # weight, the sigmas and the metric tolerances come from the command
        # config, so they ride in the command manifest and no "none" stage's
        # task fingerprint carries them.  The metrics and the dwell (seconds
        # in tolerance since the event began) are per step and per episode.
        # The tracking window (decision D-D64): with a positive
        # tracking_window_s, the trailing means a moving command is scored on;
        # None under "none" and for a per-step config (tracking_window_s 0).
        self._command_metrics: dict[str, Any] = {}
        self._tracking_dwell_s = 0.0
        self._heading_before = 0.0
        self._tracking_window: TrackingWindow | None = None
        if command_config is not None:
            tracking = command_config.tracking_parameters()
            self.tracking_weight = float(tracking["weight"])
            self.tracking_velocity_sigma = float(tracking["velocity_sigma"])
            self.tracking_yaw_rate_sigma = float(tracking["yaw_rate_sigma"])
            self.tracking_tolerances: dict[str, float] = dict(tracking["tolerances"])
            window_steps = tracking_window_steps(command_config.tracking_window_s, self.dt)
            if window_steps:
                self._tracking_window = TrackingWindow(window_steps)
        # Only species exposing the opt-in constructor kwarg can reserve part
        # of the tracking budget for progress along the requested world heading.
        self._progress_speeds: deque[float] | None = None
        if tracking_progress_fraction:
            self._progress_speeds = deque(maxlen=self._tracking_window.size if self._tracking_window is not None else 1)
        # The command stream's bookkeeping (_command_rng): the reset generator
        # the episode index counts from, and that index.
        self._command_stream_source: np.random.Generator | None = None
        self._command_stream_episode = 0
        free_joints = np.flatnonzero(self.model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
        self._root_body_id = int(self.model.jnt_bodyid[free_joints[0]])
        self._command = _zero_command()
        # Live modes only (decision D-D62).  The config the stage declares,
        # which the task fingerprint records and command_manifest() reports
        # whatever the cruise ramp has swapped in (set_command_config); the
        # episode's first command state (the course a live Allosaurus walks);
        # and the drift anchor of the current command event (the root's
        # planar position when the event began) with that event's id.
        self._declared_command_config = command_config
        self._reset_command_state: DirectionCommandState | None = None
        self._command_anchor_2d: np.ndarray = self._initial_pos_2d.copy()
        self._command_anchor_event = -1
        # The stand block: the command config's stand weights by attribute
        # name, checked against this env's reward weights once its whole
        # constructor has run (_check_stand_weights); empty under "none".
        self._stand_weights: dict[str, float] = {}

        # The opt-in per-episode physics randomisation (the class attribute
        # above): off unless a stage sets a randomize_* range.  Checked here,
        # after _cache_ids and the push derivation, against the model as
        # constructed; it first changes the model when an episode begins.
        self._configure_episode_physics(
            randomize_friction=randomize_friction,
            randomize_body_mass_scale=randomize_body_mass_scale,
            randomize_actuator_kp_scale=randomize_actuator_kp_scale,
            randomize_actuator_force_limit_scale=randomize_actuator_force_limit_scale,
            randomize_total_mass_scale=randomize_total_mass_scale,
            randomize_payload_kg=randomize_payload_kg,
        )

        # Define action space (normalized to [-1, 1])
        self.action_space = gym.spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.model.nu,),
            dtype=np.float32,
        )

        # Define observation space from initial obs
        obs = self._get_obs()
        self.observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=obs.shape,
            dtype=np.float32,
        )

        # The opt-in observation noise (the class attributes above): off unless
        # a stage sets observation_noise_std.  Resolved here, once the
        # observation space exists, against the plant contract's segment table
        # of the model's observation schema.
        self._configure_observation_noise(observation_noise_std, observation_noise_eval)

        # Rendering
        self.render_mode = render_mode
        self._viewer = None
        self._renderer = None
        self._camera = None

        if command_config is not None and command_config.stand_weights:
            self._stand_weights = self._check_stand_weights(command_config.stand_weight_map())

    #: The stand block can swap reward parameters read inside step(), including
    #: ``*_weight``, the alive bonus and its support-conditioned fraction.
    #: Parameters read at construction or reset, such as reset noise, push
    #: schedules and episode horizons, cannot be swapped per step.
    _STAND_WEIGHT_NAMES = frozenset({"alive_bonus", "support_conditioned_alive_fraction"})

    def _check_stand_weights(self, weights: dict[str, float]) -> dict[str, float]:
        """*weights* (the command config's stand block) checked against this env: each a reward weight it holds.

        Refused, naming the weight: a name that is not a constructor
        parameter of this env class with a numeric default and an attribute
        of the same name; a name that is not a reward weight
        (:data:`_STAND_WEIGHT_NAMES` or ``*_weight``); a fraction above 1;
        and a non-zero ``idle_penalty_weight``, which the env never pays at a
        zero command (:meth:`_speed_terms`).
        """
        parameters = inspect.signature(type(self)).parameters
        owner = type(self).__name__
        for name, value in weights.items():
            parameter = parameters.get(name)
            default = None if parameter is None else parameter.default
            numeric = isinstance(default, (int, float)) and not isinstance(default, bool)
            if not numeric or not hasattr(self, name):
                raise ValueError(
                    f"stand_weights names {name!r}, which is not a numeric reward kwarg of {owner} "
                    "(a constructor parameter the env holds as an attribute of the same name)"
                )
            if not (name.endswith("_weight") or name in self._STAND_WEIGHT_NAMES):
                raise ValueError(
                    f"stand_weights names {name!r}: the stand block swaps reward weights (*_weight, "
                    f"{', '.join(sorted(self._STAND_WEIGHT_NAMES))}), not other parameters"
                )
            if name.endswith("_fraction") and value > 1.0:
                raise ValueError(f"stand_weights[{name!r}] must lie in [0, 1], got {value!r}")
            if name == "idle_penalty_weight" and value != 0.0:
                raise ValueError(
                    "stand_weights['idle_penalty_weight'] must be 0: the idle penalty is never paid at a zero "
                    "command, the stand the command asks for"
                )
        return dict(weights)

    def _rewards_follow_command(self) -> bool:
        """Whether the reward and termination rules follow the live command (decision D-D62): under a live mode.

        The switch every command-following rule reads: the forward reference
        and the drift anchor (:meth:`_forward_reference_2d`,
        :meth:`_drift_anchor_2d`), the zero-command test the idle penalty and
        the stand block key on (:meth:`_live_zero_command`) and the
        Allosaurus' course.  False under command_mode "none"; the recipe env
        (``behavior_env.SpeciesBehaviorMixin``), whose tasks predate these
        rules, returns False under its live command too.
        """
        return self.direction_controller is not None

    def _live_zero_command(self) -> bool:
        """Whether a live command is exactly zero: the command the current action was chosen under is a stop.

        Always False under command_mode "none", whose command is zero too:
        nothing keyed on this changes a "none" stage.
        """
        return self._rewards_follow_command() and not np.any(self._command)

    def _stand_block_weights(self) -> dict[str, float]:
        """The weights this step runs under in place of the constructor's: the stand block at a live zero command."""
        if not self._stand_weights or not self._live_zero_command():
            return {}
        return self._stand_weights

    @contextmanager
    def _stand_block(self) -> Iterator[dict[str, float]]:
        """Hold the stand weights in place of the constructor's while the command is a live zero (decision D-D62).

        Each stand weight is written over the attribute of its name and the
        value it held before restored on exit, so every term computed inside
        reads it: a term computed only while its weight is positive (a
        hold-only term a locomote stage's ``[env]`` leaves at 0) is computed, its
        per-substep records included, since :meth:`step` holds the block
        from before the physics substeps to the end of the step.  The weights
        are chosen once, from the command the action was chosen under.
        Yields the weights held (empty: nothing changes).
        """
        weights = self._stand_block_weights()
        saved = {name: getattr(self, name) for name in weights}
        try:
            for name, value in weights.items():
                setattr(self, name, value)
            yield weights
        finally:
            for name, value in saved.items():
                setattr(self, name, value)

    def _reward_weight_in_use(self, name: str) -> bool:
        """Whether the reward weight *name* is nonzero on some step: in the constructor's weights or the stand block's."""
        return float(getattr(self, name, 0.0) or 0.0) != 0.0 or float(self._stand_weights.get(name, 0.0)) != 0.0

    def reward_step_gates(self) -> tuple[RewardStepGate, ...]:
        """The reward terms whose rule reads the episode step count, under this env's configuration (decision D-D83).

        Empty here: no shared reward term reads ``_step_count``.  The shared
        action filter does, to seed itself from the first action
        (``_step_count == 0``), so on a filtered stage the first reward
        prices the unfiltered command; that first-step initialisation, and
        the tracking window's fill, are not step gates (the module docstring
        of :mod:`environments.shared.reward_step_gates` lists what a
        declaration does not cover).  A species env whose
        reward does overrides this, one :class:`~environments.shared.reward_step_gates.RewardStepGate`
        per term, counting a term the stand block alone pays
        (:meth:`_reward_weight_in_use`).  The SB3 notebook's ``CRITIC_PHASE``
        and ``test_reward_step_gates`` read it
        (:mod:`environments.shared.reward_step_gates`).
        """
        return ()

    def _forward_reference_2d(self) -> np.ndarray:
        """The unit horizontal direction the forward, heading and lateral reward terms read as forward.

        Under command_mode "none" (or before a live env's first reset) it is
        the spawn heading, ``_reference_heading_2d`` itself.  Under a live
        mode it is the unit vector of the desired world heading of the
        command the action was chosen under, a stop's included (a stop keeps
        its last requested heading): the walk's forward is the commanded
        heading, which the initial heading offset turns away from the spawn.
        """
        state = self._command_state
        if not self._rewards_follow_command() or state is None:
            return self._reference_heading_2d
        heading = state.desired_heading
        return np.array([np.cos(heading), np.sin(heading)], dtype=np.float64)

    def _drift_anchor_2d(self) -> np.ndarray:
        """The planar point the drift terms measure displacement from.

        Under command_mode "none" (or before a live env's first reset) it is
        the spawn position, ``_initial_pos_2d`` itself.  Under a live mode it
        is the root's planar position when the current command event began:
        the spawn position for the episode's first event, so a whole-episode
        stand holds the spawn as "none" does, and a later stop asks the animal
        to stand where it stopped.
        """
        if not self._rewards_follow_command() or self._command_state is None:
            return self._initial_pos_2d
        return self._command_anchor_2d

    @staticmethod
    def _quat_to_tilt(quat: np.ndarray) -> float:
        """Compute tilt angle (radians) between body up-axis and world up.

        Args:
            quat: MuJoCo quaternion (w, x, y, z).

        Returns:
            Angle in radians between the body's Z-axis and world Z-axis.
            0 means perfectly upright, pi/2 means horizontal.
        """
        return float(_quat_to_tilt_pure(quat))

    def _cache_home_keyframe(self, label: str) -> None:
        """Cache the named ``home`` keyframe as the reset pose and its controls as action zero.

        Sets ``home_keyframe_id``, ``_reset_keyframe_id`` (read by :meth:`reset`) and ``_home_ctrl`` (the
        origin of the shared residual ``_scale_action``); *label* names the species in the error a model
        without the keyframe raises.  Called from the ``_cache_ids`` of T-Rex, velociraptor, brachiosaurus
        and dibothrosuchus, which the policy interface digest does not token-hash; compsognathus inlines its
        own lookup because its ``_cache_ids`` is token-hashed.  Safe to call again: the behavior env re-runs
        ``_cache_ids`` on every model swap.
        """
        self.home_keyframe_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "home")
        if self.home_keyframe_id < 0:
            raise ValueError(f"{label} model must define a named 'home' keyframe")
        self._reset_keyframe_id = self.home_keyframe_id
        self._home_ctrl = self.model.key_ctrl[self.home_keyframe_id].copy()

    # ------------------------------------------------------------------
    # Abstract methods: subclasses MUST implement these
    # ------------------------------------------------------------------

    @abstractmethod
    def _cache_ids(self):
        """Cache MuJoCo IDs for bodies, geoms, and sites."""

    @abstractmethod
    def _get_reward_info(self, action: np.ndarray) -> tuple[float, dict[str, float]]:
        """Compute reward and breakdown dict for logging."""

    @abstractmethod
    def _is_terminated(self) -> tuple[bool, dict[str, Any]]:
        """Check species-specific termination conditions."""

    @abstractmethod
    def _reset_episode_state(self) -> None:
        """Clear the species' per-episode state; called once by every :meth:`reset`.

        Runs after the joint jitter and after reset() has set
        ``_initial_pos_2d`` and ``_reference_heading_2d`` from the spawn (both
        readable here), before the ground settle, the push schedule and the
        command draw.  It clears what an episode must not inherit from the
        last one: the action history (``_prev_action``,
        ``_prev_prev_action``), the gait state (:meth:`_reset_gait_state` or
        :meth:`_reset_quadruped_gait_state`) and any species state such as a
        stance-width target or a policy-action tag.  It draws no random
        number, except that the T. rex draws the joint jitter again while one
        foot is inside the other (``_part_feet``): the reset draw stream is
        the joint and velocity jitter, any such redraw, then the push-schedule
        seed, then the command.
        """

    # ------------------------------------------------------------------
    # Common sensor layout (overridable by subclasses)
    # ------------------------------------------------------------------
    _sensor_gyro_start: int = SENSOR_GYRO_START
    _sensor_accel_start: int = SENSOR_ACCEL_START
    _sensor_quat_start: int = SENSOR_QUAT_START

    def _get_obs(self) -> np.ndarray:
        """Heading-free observation with site-frame IMU readings and the command last.

        The free root supplies the orientation even before the first forward pass.
        Observation channels may split a foot into sites or isolate floor contact.
        Rewards always use per-foot touch sensors.
        """
        sensors = self.data.sensordata
        gravity, velocity = heading_free_root_segments(self.data.qpos, self.data.qvel[:3])
        if self._foot_observation_floor_geoms is not None:
            contacts = self._foot_floor_contact_forces()
        else:
            contacts = self._touch_forces(self._foot_observation_groups or self._foot_sensor_groups)
        return np.concatenate(
            [
                self.data.qpos[7:],
                self.data.qvel[6:],
                gravity,
                sensors[self._sensor_gyro_start : self._sensor_gyro_start + 3],
                velocity,
                sensors[self._sensor_accel_start : self._sensor_accel_start + 3],
                contacts,
                self._command,
            ]
        ).astype(np.float32)

    # ------------------------------------------------------------------
    # Shared reward helpers
    # ------------------------------------------------------------------

    def _reward_alive(self) -> float:
        """Return the alive bonus. Identical across all species."""
        return _reward_alive_pure(self.alive_bonus)

    # Subclass attributes used by shared helpers.  Declared here for type
    # checking; actual values are set in subclass ``__init__``.
    smoothness_weight: float
    _prev_action: "np.ndarray | None"
    # Second-most-recent action, for the frequency-aware jerk term.  Separate
    # from _prev_action because the jerk needs two lags; both are cleared on
    # reset so an episode never charges jerk across an episode boundary.
    _prev_prev_action: "np.ndarray | None" = None
    action_jerk_weight: float = 0.0
    # Read by the reward-term helpers (_progress_terms, _nosedive_term,
    # _heading_terms, _speed_terms), _natural_forward_z also by _root_termination.
    # Annotation only: the species that call them set these in ``__init__``;
    # compsognathus calls none.  The drift anchor _initial_pos_2d and the
    # reference heading _reference_heading_2d are set by __init__ and reset().
    forward_vel_max: float
    backward_vel_penalty_weight: float
    drift_penalty_weight: float
    heading_weight: float
    lateral_penalty_weight: float
    speed_penalty_weight: float
    speed_penalty_threshold: float
    idle_penalty_weight: float
    idle_velocity_threshold: float
    nosedive_weight: float
    _natural_forward_z: float
    _initial_pos_2d: np.ndarray
    _reference_heading_2d: np.ndarray
    # The floor geom, set by every species' _cache_ids; read by the floor-contact helpers.
    floor_geom_id: int

    def _reward_energy(self, action: np.ndarray) -> float:
        """Compute normalised energy penalty. Identical across all species.

        Energy is ``sum(action**2) / n_actuators``, so it ranges [0, 1]
        when actions are in [-1, 1].
        """
        n_actuators: int = self.action_space.shape[0]  # type: ignore[index]
        return float(_reward_energy_pure(action, n_actuators, self.energy_penalty_weight))

    def _reward_action_smoothness(self, action: np.ndarray) -> tuple[float, float]:
        """Compute action-smoothness penalty and raw action delta.

        Returns ``(reward, action_delta)`` where *action_delta* is the
        sum of squared differences from the previous action.  Callers
        must set ``self._prev_action`` before the first call.
        """
        n_actuators: int = self.action_space.shape[0]  # type: ignore[index]
        reward, action_delta = _reward_action_smoothness_pure(
            action, self._prev_action, n_actuators, self.smoothness_weight
        )
        self._prev_prev_action = None if self._prev_action is None else self._prev_action.copy()
        self._prev_action = action.copy()
        return reward, action_delta

    def _reward_action_jerk(self, action: np.ndarray) -> tuple[float, float]:
        """Frequency-aware smoothness penalty and raw action jerk.

        MUST be called BEFORE :meth:`_reward_action_smoothness` in a step, so
        it sees the two prior actions rather than this step's own action as
        its first lag.  Returns ``(reward, action_jerk)``.
        """
        n_actuators: int = self.action_space.shape[0]  # type: ignore[index]
        reward, jerk = _reward_action_jerk_pure(
            action, self._prev_action, self._prev_prev_action, n_actuators, self.action_jerk_weight
        )
        return float(reward), float(jerk)

    # ------------------------------------------------------------------
    # Consolidated reward helpers (extracted from species envs)
    # ------------------------------------------------------------------

    @staticmethod
    def _quat_to_forward_2d(quat: np.ndarray) -> np.ndarray:
        """Extract body forward direction (+X local axis) projected into XY plane.

        Args:
            quat: MuJoCo quaternion (w, x, y, z).

        Returns:
            Normalised 2D forward direction vector.
        """
        return np.asarray(_quat_to_forward_2d_pure(quat))

    @staticmethod
    def _quat_to_forward_z(quat: np.ndarray) -> float:
        """Compute the Z-component of the body's local X-axis (head direction) in world frame.

        Used for nosedive detection: negative values mean the head is
        pointing downward.

        Args:
            quat: MuJoCo quaternion (w, x, y, z).

        Returns:
            Scalar Z-component of forward direction.
        """
        return float(_quat_to_forward_z_pure(quat))

    def _compute_posture_reward(self, quat: np.ndarray, weight: float) -> tuple[float, float]:
        """Compute quadratic tilt penalty.

        Args:
            quat: Pelvis/torso quaternion from sensor data.
            weight: Posture reward weight.

        Returns:
            (reward, tilt_angle) tuple.
        """
        return _reward_posture_pure(quat, self.max_tilt_angle, weight)

    def _compute_lean_aware_posture_reward(
        self,
        quat: np.ndarray,
        weight: float,
        natural_forward_z: float,
    ) -> tuple[float, float]:
        """Compute posture penalty relative to a natural forward lean.

        Returns the absolute tilt angle alongside the target-relative reward
        so termination and diagnostics remain relative to world-up.
        """
        return _reward_lean_aware_posture_pure(
            quat,
            self.max_tilt_angle,
            weight,
            natural_forward_z,
        )

    def _compute_angular_velocity_penalty(
        self, weight: float, max_angvel: float = TAIL_ANGULAR_VEL_MAX
    ) -> tuple[float, float]:
        """Compute angular velocity (spin) penalty from root freejoint.

        Args:
            weight: Penalty weight.
            max_angvel: Normalisation ceiling (rad/s).

        Returns:
            (reward, instability_magnitude) tuple.
        """
        angvel = self.data.qvel[3:6]
        return _reward_angular_velocity_penalty_pure(angvel, weight, max_angvel)

    def _compute_tail_stability(
        self, tail_tip_site_id: int, weight: float, max_angvel: float = TAIL_ANGULAR_VEL_MAX
    ) -> tuple[float, float]:
        """Compute tail tip angular velocity penalty.

        Args:
            tail_tip_site_id: MuJoCo site ID for the tail tip.
            weight: Tail stability weight.
            max_angvel: Normalisation ceiling (rad/s).

        Returns:
            (reward, tail_instability_magnitude) tuple.
        """
        tail_vel = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_SITE, tail_tip_site_id, tail_vel, 0)
        tail_tip_angvel = tail_vel[0:3]
        instability = float(np.linalg.norm(tail_tip_angvel))
        instability_norm = min(instability / max_angvel, 1.0)
        reward = -weight * instability_norm
        return reward, instability

    # ------------------------------------------------------------------
    # Reward terms shared by T-Rex, velociraptor, brachiosaurus and
    # dibothrosuchus (compsognathus computes its own, with different
    # formulas).  Each writes its info keys in the order the species have
    # always recorded them and passes the pure functions' values through
    # unconverted, because the digest harness hashes both the key order and
    # the value types.  The rewards come back unsummed: every species adds
    # them into one left-associated ``+`` chain of its own, and a pre-summed
    # pair would re-associate that chain.
    # ------------------------------------------------------------------

    def _progress_terms(
        self, info: dict[str, Any], vel_2d: np.ndarray, forward_ref_2d: np.ndarray, root_pos_2d: np.ndarray
    ) -> tuple[Any, Any, Any]:
        """Forward velocity along *forward_ref_2d*, the backward penalty and the drift of *root_pos_2d*.

        The drift is measured from :meth:`_drift_anchor_2d` (the spawn under
        command_mode "none").  Records ``forward_vel``, ``reward_forward``,
        ``backward_vel``, ``reward_backward``, ``drift_distance`` and
        ``reward_drift`` in that order; returns ``(reward_forward,
        reward_backward, reward_drift)``.
        """
        reward_forward, forward_vel = _reward_forward_velocity_pure(
            vel_2d, forward_ref_2d, self.forward_vel_max, self.forward_vel_weight
        )
        info["forward_vel"] = forward_vel
        info["reward_forward"] = reward_forward
        reward_backward, backward_vel = _reward_backward_penalty_pure(
            forward_vel, self.forward_vel_max, self.backward_vel_penalty_weight
        )
        info["backward_vel"] = backward_vel
        info["reward_backward"] = reward_backward
        reward_drift, drift_dist = _reward_drift_penalty_pure(
            root_pos_2d, self._drift_anchor_2d(), self.drift_penalty_weight
        )
        info["drift_distance"] = drift_dist
        info["reward_drift"] = reward_drift
        return reward_forward, reward_backward, reward_drift

    def _nosedive_term(self, info: dict[str, Any], quat: np.ndarray) -> Any:
        """Nosedive penalty for pitching beyond the natural lean.

        Records ``forward_z`` and ``reward_nosedive`` in that order; returns the reward.
        """
        reward_nosedive, forward_z = _reward_nosedive_pure(quat, self.nosedive_weight, self._natural_forward_z)
        info["forward_z"] = forward_z
        info["reward_nosedive"] = reward_nosedive
        return reward_nosedive

    def _heading_terms(
        self, info: dict[str, Any], quat: np.ndarray, forward_ref_2d: np.ndarray, vel_2d: np.ndarray
    ) -> tuple[Any, Any]:
        """Heading alignment with *forward_ref_2d* and the lateral (crab-walk) velocity penalty.

        Both use the body's forward direction from *quat*.  Records ``heading_alignment``, ``reward_heading``,
        ``lateral_vel`` and ``reward_lateral`` in that order; returns ``(reward_heading, reward_lateral)``.
        """
        body_forward_2d = self._quat_to_forward_2d(quat)
        reward_heading, heading_alignment = _reward_heading_alignment_pure(
            body_forward_2d, forward_ref_2d, self.heading_weight
        )
        info["heading_alignment"] = heading_alignment
        info["reward_heading"] = reward_heading
        reward_lateral, lateral_vel = _reward_lateral_velocity_penalty_pure(
            vel_2d, body_forward_2d, self.lateral_penalty_weight
        )
        info["lateral_vel"] = lateral_vel
        info["reward_lateral"] = reward_lateral
        return reward_heading, reward_lateral

    def _speed_terms(self, info: dict[str, Any], vel_2d: np.ndarray) -> tuple[Any, Any]:
        """Speed penalty above ``speed_penalty_threshold`` and idle penalty below ``idle_velocity_threshold``.

        Records ``abs_speed``, ``reward_speed`` and ``reward_idle`` in that order (the idle speed is not
        recorded); returns ``(reward_speed, reward_idle)``.  The idle penalty is 0.0 at a live zero command
        (:meth:`_live_zero_command`, decision D-D62): standing still is what that command asks for.  Under
        command_mode "none" it is paid as before.
        """
        reward_speed, abs_speed = _reward_speed_penalty_pure(
            vel_2d, self.speed_penalty_weight, self.speed_penalty_threshold
        )
        info["abs_speed"] = abs_speed
        info["reward_speed"] = reward_speed
        reward_idle: Any = 0.0
        if not self._live_zero_command():
            reward_idle, _ = _reward_idle_penalty_pure(vel_2d, self.idle_penalty_weight, self.idle_velocity_threshold)
        info["reward_idle"] = reward_idle
        return reward_speed, reward_idle

    def _init_gait_state(
        self,
        contact_threshold: float = 0.1,
        max_touchdown_history: int = 20,
    ) -> None:
        """Initialise gait symmetry tracking state.

        Call this in the subclass ``__init__`` (before ``super().__init__``
        is fine) to enable :meth:`_compute_gait_symmetry`.

        Args:
            contact_threshold: Force (N) above which a foot is considered
                in contact.  Matches ``metrics.py`` onset detection default.
            max_touchdown_history: Maximum number of touchdown events to keep
                in the sliding window.
        """
        self._contact_threshold = contact_threshold
        self._max_touchdown_history = max_touchdown_history
        self._prev_r_in_contact = False
        self._prev_l_in_contact = False
        self._touchdown_sequence: list[str] = []

    def _reset_gait_state(self) -> None:
        """Reset gait symmetry tracking for a new episode.

        Call this from the subclass ``_reset_episode_state``.
        """
        self._prev_r_in_contact = False
        self._prev_l_in_contact = False
        self._touchdown_sequence = []

    def _compute_gait_symmetry(
        self,
        r_contact_force: float,
        l_contact_force: float,
        weight: float,
    ) -> tuple[float, float]:
        """Compute gait symmetry reward based on foot touchdown alternation.

        Tracks off→on transitions (touchdowns) and rewards when consecutive
        touchdowns alternate feet: L→R→L = 1.0, L→L→R = 0.5.

        Requires :meth:`_init_gait_state` to have been called.

        Args:
            r_contact_force: Right foot contact sensor reading (N).
            l_contact_force: Left foot contact sensor reading (N).
            weight: Gait symmetry reward weight.

        Returns:
            (reward, alternation_ratio) tuple.
        """
        r_in_contact = r_contact_force > self._contact_threshold
        l_in_contact = l_contact_force > self._contact_threshold
        r_touchdown = r_in_contact and not self._prev_r_in_contact
        l_touchdown = l_in_contact and not self._prev_l_in_contact
        self._prev_r_in_contact = r_in_contact
        self._prev_l_in_contact = l_in_contact

        if r_touchdown:
            self._touchdown_sequence.append("R")
        if l_touchdown:
            self._touchdown_sequence.append("L")
        if len(self._touchdown_sequence) > self._max_touchdown_history:
            self._touchdown_sequence = self._touchdown_sequence[-self._max_touchdown_history :]

        n_touchdowns = len(self._touchdown_sequence)
        if n_touchdowns > 1:
            alternations = sum(
                1 for i in range(1, n_touchdowns) if self._touchdown_sequence[i] != self._touchdown_sequence[i - 1]
            )
            alternation_ratio = alternations / (n_touchdowns - 1)
        else:
            alternation_ratio = 0.0

        reward = weight * alternation_ratio
        return reward, alternation_ratio

    # ── quadrupedal gait symmetry ──────────────────────────────────────

    def _init_quadruped_gait_state(
        self,
        contact_threshold: float = 0.1,
        max_touchdown_history: int = 20,
    ) -> None:
        """Initialise quadrupedal gait symmetry tracking state.

        For quadrupedal animals, gait symmetry is measured by diagonal pair
        alternation.  Diagonal-A = front-right + rear-left, Diagonal-B =
        front-left + rear-right.  A proper walk or trot produces alternating
        diagonal pair touchdowns (A→B→A→B).

        Call this in the subclass ``__init__`` (before ``super().__init__``
        is fine) to enable :meth:`_compute_quadruped_gait_symmetry`.

        Also initialises the bipedal gait state so
        :meth:`_compute_gait_symmetry` remains callable (e.g. for front-pair
        only analysis).

        Args:
            contact_threshold: Force (N) above which a foot is considered
                in contact.
            max_touchdown_history: Maximum number of diagonal touchdown
                events to keep in the sliding window.
        """
        # Reuse bipedal state init (keeps _compute_gait_symmetry working)
        self._init_gait_state(contact_threshold, max_touchdown_history)

        # Quadrupedal diagonal pair tracking
        self._quad_contact_threshold = contact_threshold
        self._quad_max_touchdown_history = max_touchdown_history
        self._prev_diag_a_in_contact = False  # FR + RL
        self._prev_diag_b_in_contact = False  # FL + RR
        self._quad_touchdown_sequence: list[str] = []

    def _reset_quadruped_gait_state(self) -> None:
        """Reset quadrupedal gait symmetry tracking for a new episode.

        Call this from the subclass ``_reset_episode_state``.
        """
        self._reset_gait_state()
        self._prev_diag_a_in_contact = False
        self._prev_diag_b_in_contact = False
        self._quad_touchdown_sequence = []

    def _compute_quadruped_gait_symmetry(
        self,
        fr_contact_force: float,
        fl_contact_force: float,
        rr_contact_force: float,
        rl_contact_force: float,
        weight: float,
    ) -> tuple[float, float]:
        """Compute quadrupedal gait symmetry based on diagonal pair alternation.

        Diagonal pairs for a proper walk/trot:
            - Diagonal A: front-right (FR) + rear-left (RL)
            - Diagonal B: front-left (FL) + rear-right (RR)

        A good quadrupedal gait alternates these diagonal pairs.  This method
        tracks off→on transitions of each diagonal pair (at least one foot in
        the pair touching down while the pair was previously airborne) and
        rewards alternation between A and B touchdowns.

        Args:
            fr_contact_force: Front-right foot contact sensor reading (N).
            fl_contact_force: Front-left foot contact sensor reading (N).
            rr_contact_force: Rear-right foot contact sensor reading (N).
            rl_contact_force: Rear-left foot contact sensor reading (N).
            weight: Gait symmetry reward weight.

        Returns:
            (reward, alternation_ratio) tuple.
        """
        threshold = self._quad_contact_threshold

        # Diagonal pair contact: either foot in the pair is grounded
        diag_a_in_contact = fr_contact_force > threshold or rl_contact_force > threshold
        diag_b_in_contact = fl_contact_force > threshold or rr_contact_force > threshold

        # Detect off→on transitions for each diagonal pair
        diag_a_touchdown = diag_a_in_contact and not self._prev_diag_a_in_contact
        diag_b_touchdown = diag_b_in_contact and not self._prev_diag_b_in_contact

        self._prev_diag_a_in_contact = diag_a_in_contact
        self._prev_diag_b_in_contact = diag_b_in_contact

        if diag_a_touchdown:
            self._quad_touchdown_sequence.append("A")
        if diag_b_touchdown:
            self._quad_touchdown_sequence.append("B")
        if len(self._quad_touchdown_sequence) > self._quad_max_touchdown_history:
            self._quad_touchdown_sequence = self._quad_touchdown_sequence[-self._quad_max_touchdown_history :]

        n_touchdowns = len(self._quad_touchdown_sequence)
        if n_touchdowns > 1:
            alternations = sum(
                1
                for i in range(1, n_touchdowns)
                if self._quad_touchdown_sequence[i] != self._quad_touchdown_sequence[i - 1]
            )
            alternation_ratio = alternations / (n_touchdowns - 1)
        else:
            alternation_ratio = 0.0

        reward = weight * alternation_ratio
        return reward, alternation_ratio

    def _root_gyro_info(self) -> dict[str, float]:
        """Final substep gyro, in the root IMU frame, before the integration update.

        The positive local Z direction follows the right-hand rule. Command
        tracking's actual_yaw_rate instead measures a change of heading.
        """
        gyro = self.data.sensordata[self._sensor_gyro_start : self._sensor_gyro_start + 3]
        norm, z = float(np.linalg.norm(gyro)), float(gyro[2])
        return {
            "root_gyro_z_rad_s": z,
            "root_abs_gyro_z_rad_s": abs(z),
            "root_gyro_norm_rad_s": norm,
            # Historical keys remain for existing step-info readers.
            "pelvis_angular_vel": norm,
            "pelvis_yaw_vel": z,
        }

    # ------------------------------------------------------------------
    # Consolidated termination helpers
    # ------------------------------------------------------------------

    def _ground_height_at(self, xy: np.ndarray) -> float:
        """World z of the ground under ``xy``: the authored plane is z = 0.

        Species height rewards, head/snout clearance and height terminations
        read heights through :meth:`_clearance`, so the behavior env's
        heightfield overrides only this.
        """
        return 0.0

    def _clearance(self, xyz: np.ndarray) -> float:
        """Height of a world point above the ground under it (``z - 0.0`` on the plane)."""
        return float(xyz[2] - self._ground_height_at(xyz[:2]))

    def _check_height_tilt_termination(self, body_z: float, tilt_angle: float) -> "tuple[bool, str | None]":
        """Check common height and tilt termination conditions.

        Args:
            body_z: Height of root body (pelvis/torso).
            tilt_angle: Tilt angle in radians.

        Returns:
            (terminated, reason) where reason is None if not terminated.
        """
        return _check_height_tilt_pure(body_z, tilt_angle, self.healthy_z_range, self.max_tilt_angle)

    def _root_termination(
        self, root_id: int, height_key: str, nosedive_threshold: float | None = None
    ) -> tuple[bool, dict[str, Any]]:
        """Shared opening of the species terminations: root height, tilt, then an optional nosedive.

        Records the clearance of body *root_id* under *height_key*, then ``tilt_angle``, and ends the episode
        through :meth:`_check_height_tilt_termination`.  With a *nosedive_threshold* it then records
        ``forward_z`` and ends the episode as ``nosedive`` when ``forward_z`` is more than the threshold below
        ``_natural_forward_z``; without one (brachiosaurus) ``forward_z`` is not recorded.  A
        ``termination_reason`` follows only on termination.  Returns ``(terminated, info)``, and the caller
        adds its own checks to that *info*.
        """
        info: dict[str, Any] = {}
        root_z = self._clearance(self.data.xpos[root_id])
        info[height_key] = root_z
        quat = self.data.sensordata[self._sensor_quat_start : self._sensor_quat_start + 4]
        tilt_angle = self._quat_to_tilt(quat)
        info["tilt_angle"] = tilt_angle
        terminated, reason = self._check_height_tilt_termination(root_z, tilt_angle)
        if terminated:
            info["termination_reason"] = reason
            return True, info
        if nosedive_threshold is not None:
            forward_z = self._quat_to_forward_z(quat)
            info["forward_z"] = forward_z
            if forward_z < self._natural_forward_z - nosedive_threshold:
                info["termination_reason"] = "nosedive"
                return True, info
        return False, info

    def _foot_contact_forces(self) -> "tuple[float, ...]":
        """Instantaneous per-foot touch-force sums from the current sensordata.

        See the class docstring for the contract, including the pinned
        ``group[0] + sum(group[1:])`` order over ``np.float64`` items.  This
        is the per-substep primitive; the contact-shaped rewards and info
        keys consume :meth:`_aggregated_foot_contact_forces` instead.
        """
        return self._touch_forces(self._foot_sensor_groups)

    def _touch_forces(self, groups: tuple[tuple[int, ...], ...]) -> tuple[float, ...]:
        """Sum each touch group in the same pad-first order for observations and rewards."""
        sensors = self.data.sensordata
        return tuple(float(sensors[group[0]] + sum(sensors[i] for i in group[1:])) for group in groups)

    def _foot_floor_contact_forces(self) -> "tuple[float, ...]":
        """Per channel of ``_foot_observation_floor_geoms``: its geoms' summed floor-contact normal force, in N.

        Reads the current ``data.contact``: each contact between one of a
        channel's geoms and ``floor_geom_id`` adds ``mj_contactForce``'s
        normal component, in contact order; a contact between two of the
        animal's own geoms adds nothing.  All zeros where no contact exists
        (before any forward pass).  The plant contract hashes this method's
        tokens into the policy interface of a model that declares the groups.
        """
        groups = self._foot_observation_floor_geoms
        if groups is None:
            raise ValueError("_foot_floor_contact_forces needs _foot_observation_floor_geoms")
        floor = int(self.floor_geom_id)
        channel_of = {int(geom): channel for channel, group in enumerate(groups) for geom in group}
        totals = [0.0] * len(groups)
        wrench = np.zeros(6)
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            first, second = int(contact.geom1), int(contact.geom2)
            other = second if first == floor else first if second == floor else -1
            channel = channel_of.get(other)
            if channel is not None:
                mujoco.mj_contactForce(self.model, self.data, index, wrench)
                totals[channel] += float(wrench[0])
        return tuple(totals)

    def _aggregated_foot_contact_forces(self) -> "tuple[float, ...]":
        """Per-foot MIN force across the current control step's substeps.

        Falls back to the instantaneous read when no aggregate exists for the
        CURRENT step count (before any step, or after reset zeroes the count)
        so those callers keep the instantaneous-read semantics.  The tag
        cannot see EXTERNAL state mutation: hand-posing ``self.data`` after a
        completed step and scoring directly reads that step's minima, not the
        posed state -- call :meth:`_invalidate_substep_aggregates` after
        out-of-band mutation.
        """
        if self._substep_min_foot_forces is None or self._substep_contact_step != self._step_count:
            return self._foot_contact_forces()
        return tuple(float(value) for value in self._substep_min_foot_forces)

    def _substep_foot_force_block(self) -> np.ndarray:
        """Per-foot touch sensor sum at every substep, ``(frame_skip, n_feet)``.

        A fresh copy, so a caller cannot edit the step's record.  Falls back
        to the instantaneous read as a single row under the same rule as
        :meth:`_aggregated_foot_contact_forces` (no block for the CURRENT step
        count: before any step, after reset, after
        :meth:`_invalidate_substep_aggregates`), so its row MIN always equals
        that method's value.
        """
        if self._substep_foot_forces is None or self._substep_contact_step != self._step_count:
            return np.asarray([self._foot_contact_forces()], dtype=np.float64).reshape(1, -1)
        return self._substep_foot_forces.copy()

    @staticmethod
    def _peak_touch_force_bw(block: np.ndarray, body_weight_n: float) -> float:
        """Peak simultaneous sum of foot touch forces in body weights."""
        return float(block.sum(axis=1).max()) / body_weight_n

    @staticmethod
    def _airborne_touch_substeps(block: np.ndarray) -> int:
        """Count substeps where every foot's touch is at or below the contact threshold."""
        return int(np.count_nonzero(np.all(block <= CONTACT_THRESHOLD_N, axis=1)))

    def _accumulate_substep(self, substep: int) -> None:
        """Species hook, called by :meth:`step` after every physics substep; a no-op here.

        ``substep`` counts from 0 within the control step, so an override
        resets its own per-step state at 0.  It reads ``model`` and
        ``data`` and must not write them: it is where a species gathers a
        per-substep reward quantity that the foot-force block above does
        not carry (the compsognathus support-geom coverage), without
        taking ``_substep_probe_hook``, the slot the floor-truth recorder
        and the validation probes own.
        """

    def _aggregated_min_height(self, check_index: int, instantaneous: float) -> float:
        """MIN clearance of a ``_substep_height_checks`` entry across the last step.

        Returns ``min(aggregate, instantaneous)`` when a fresh aggregate
        exists so a hand-posed-lower state can still terminate, and the bare
        instantaneous value otherwise (before any step, after reset, or for a
        species that declares no checks).  Termination reads this; info keys
        keep the boundary sample.
        """
        if self._substep_min_heights is None or self._substep_contact_step != self._step_count:
            return instantaneous
        return float(min(self._substep_min_heights[check_index], instantaneous))

    def _invalidate_substep_aggregates(self) -> None:
        """Drop the last step's contact aggregates and strike latch.

        The step-count tag cannot detect EXTERNAL state mutation: a caller
        that hand-poses ``self.data`` after a completed step (keyframe reset,
        qpos surgery + ``mj_forward``) and then scores the state directly
        would otherwise read the pre-mutation step's minima and latch.  Call
        this after mutating the state out-of-band; ordinary ``step``/``reset``
        flows never need it (reset zeroes ``_step_count``, which the tag
        already fails against).
        """
        self._substep_min_foot_forces = None
        self._substep_foot_forces = None
        self._substep_floor_hit_geom = None
        self._substep_min_heights = None
        self._substep_contact_step = -1

    def _check_floor_contact(
        self, body_ground_geoms: set, floor_geom_id: int, geom_categories: "dict[str, set] | None" = None
    ) -> "tuple[bool, str | None]":
        """Check if any body geom contacts the floor.

        Consults the step loop's ANY-substep latch first: contacts are
        recomputed by every physics substep, so a strike during substeps
        1..N-1 is invisible to a scan of the final substep's ``data.contact``
        -- a tail slap that resolves within 8 ms used to go unterminated.
        The live scan remains as the fallback for callers outside step()
        (tests, hand-posed states).

        Args:
            body_ground_geoms: Set of geom IDs that should terminate on floor contact.
            floor_geom_id: Floor geom ID.
            geom_categories: Optional mapping of category names to geom ID sets
                for more specific termination reasons (e.g. {"tail": tail_geoms, "head": head_geoms}).
                Falls back to "body_contact" if geom not found in any category.

        Returns:
            (terminated, reason) where reason is None if not terminated.
        """
        latched = self._substep_floor_hit_geom if self._substep_contact_step == self._step_count else None
        if latched is not None and latched in body_ground_geoms:
            if geom_categories:
                for category_name, category_geoms in geom_categories.items():
                    if latched in category_geoms:
                        return True, f"{category_name}_contact"
            return True, "body_contact"
        floor_contact_geom = self._contact_geom(body_ground_geoms, floor_geom_id)
        if floor_contact_geom is not None:
            if geom_categories:
                for category_name, category_geoms in geom_categories.items():
                    if floor_contact_geom in category_geoms:
                        return True, f"{category_name}_contact"
            return True, "body_contact"
        return False, None

    def _contact_geom(self, geoms: "Collection[int]", other_geom: int) -> "int | None":
        """The geom of *geoms* in the first contact that pairs one of them with *other_geom*, or None.

        Scans the live ``data.contact`` in order, so it sees the final physics substep only (for floor
        strikes, step()'s latch covers the earlier substeps), and the first match decides which geom a
        categorised floor contact reports.
        """
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            geom1, geom2 = contact.geom1, contact.geom2
            if geom2 == other_geom and geom1 in geoms:
                return int(geom1)
            if geom1 == other_geom and geom2 in geoms:
                return int(geom2)
        return None

    # ------------------------------------------------------------------
    # Shared methods
    # ------------------------------------------------------------------

    def set_reward_weight(self, name: str, value: float) -> None:
        """Dynamically update a reward weight attribute.

        Used by :class:`RewardRampCallback` to gradually introduce new reward
        components during curriculum stage transitions.
        """
        if not hasattr(self, name):
            raise AttributeError(f"{type(self).__name__} has no attribute '{name}'")
        setattr(self, name, value)

    def perturbation_manifest(self) -> "dict[str, float | str] | None":
        """Per-species derived push parameters, for run provenance.

        ``None`` while perturbation is off.  The same dimensionless multiple
        produces different absolute newtons on different plants, so the
        derived force/impulse and their inputs must be persisted with every
        pushed run (STAGE1_SPLIT_PLAN §3.3).
        """
        if self.perturbation_capture_velocity_multiple <= 0.0:
            return None
        manifest: dict[str, float | str] = dict(self._push_params)
        manifest["interval_s"] = self.perturbation_interval
        manifest["jitter_s"] = self.perturbation_jitter
        manifest["direction"] = self.perturbation_direction
        return manifest

    def _draw_episode_command(self) -> np.ndarray:
        """The per-episode body-relative command (BEHAVIOR_RECIPES_PLAN §4.6).

        Under command_mode "none": zeros, no RNG draw, so the command adds
        nothing to the seeded reset draw stream.  Under a live mode: the
        controller's episode start, seeded from :meth:`_command_rng` (the
        command stream, which draws nothing from ``np_random``), at the root's
        heading; the full state is kept for the reward, and the tracking window
        (decision D-D64) is emptied, so an episode's first step is scored on
        its own sample.  Decision D-D60 replaced THIS body -- never reset(),
        whose source is fingerprinted as the home_reset policy interface
        (plant_contract/policy_layer.py).
        """
        if self.direction_controller is None:
            command: np.ndarray = _zero_command()
            return command
        self._tracking_dwell_s = 0.0
        self._command_metrics = {}
        if self._tracking_window is not None:
            self._tracking_window.clear()
        if self._progress_speeds is not None:
            self._progress_speeds.clear()
        self._command_state = self.direction_controller.reset(self._command_rng(), self._heading())
        # The episode's first request, and the drift anchor of its event: the spawn (decision D-D62).
        self._reset_command_state = self._command_state
        self._command_anchor_2d = self._initial_pos_2d.copy()
        self._command_anchor_event = self._command_state.event_id
        return self._command_state.normalized.copy()

    def _command_rng(self) -> np.random.Generator:
        """The generator a live mode seeds each episode's schedule from: the command stream.

        Independent of the reset draw stream, so a live mode leaves every
        joint, velocity and push-schedule draw -- this episode's and every
        later one's -- exactly as "none" draws them (decision D-D60).  The
        stream is a ``SeedSequence`` of the reset stream's seed (gymnasium's
        ``np_random_seed``), the episode's index since that seed was applied,
        and :data:`~environments.shared.command_frame.COMMAND_STREAM_DOMAIN`.
        A seeded reset gives ``np_random`` a new generator, which restarts the
        index at 0; each unseeded reset advances it.  Called once per reset,
        from :meth:`_draw_episode_command`, so the bookkeeping lives here and
        reset() stays untouched.  A generator assigned to ``np_random``
        directly has no seed (``np_random_seed`` is -1) and is refused.
        """
        source = self.np_random
        if source is self._command_stream_source:
            self._command_stream_episode += 1
        else:
            self._command_stream_source, self._command_stream_episode = source, 0
        seed = self.np_random_seed
        if seed < 0:
            raise RuntimeError(
                "a live command stream derives from the reset seed, and np_random was assigned without one; "
                "seed the environment through reset(seed=...)"
            )
        return np.random.default_rng(
            np.random.SeedSequence([seed, self._command_stream_episode, COMMAND_STREAM_DOMAIN])
        )

    def _update_command(self) -> np.ndarray:
        """Advance a live mode's controller to this step's time and heading; return the new command.

        A new command event moves the drift anchor to the root's planar
        position now, where the event begins (:meth:`_drift_anchor_2d`).
        """
        assert self.direction_controller is not None
        self._command_state = self.direction_controller.update(self._step_count * self.dt, self._heading())
        if self._command_state.event_id != self._command_anchor_event:
            self._command_anchor_2d = self.data.qpos[0:2].copy()
            self._command_anchor_event = self._command_state.event_id
            if self._progress_speeds is not None:
                self._progress_speeds.clear()
        return self._command_state.normalized.copy()

    def _heading(self) -> float:
        """World yaw (rad) at the control boundary, in the observation's heading frame.

        After mj_step, xmat can still describe the pose before the final
        substep. Read the integrated free joint at both ends of the interval
        without rerunning physics or overwriting contact and sensor data.
        """
        forward = world_to_heading(body_to_world(root_quaternion(self.data.qpos)))[0]
        return math.atan2(forward[1], forward[0])

    def set_direction(self, heading: float, speed: float) -> np.ndarray:
        """Set a persistent world heading (radians) and speed (m/s) under a live command mode.

        Overrides the schedule until reset and restarts the tracking dwell.
        Returns the updated observation to use for the next policy action.  In
        an episode the opt-in observation noise noises
        (``observation_noise_active``) it carries one draw of the noise, as
        ``step()``'s observation does, so the policy never acts on a clean
        mid-episode observation; otherwise it is the array ``_get_obs`` built.
        """
        if self.direction_controller is None:
            raise RuntimeError('set_direction needs a live command_mode, not "none"')
        self.direction_controller.set_target(heading, speed, time_s=self._step_count * self.dt)
        self._command = self._update_command()
        self._tracking_dwell_s = 0.0
        obs = self._get_obs()
        if self._observation_noise is not None:
            obs = self._noisy_observation(obs)
        return obs

    def _progress_quality(
        self, state: DirectionCommandState, metrics: dict[str, Any], means: np.ndarray | None
    ) -> float:
        """Optional moving credit. Species may specialize the error while sharing the tracking budget."""
        assert self._progress_speeds is not None
        # Average signed velocity *before* scoring. A sideways sway or
        # back-and-forth motion should earn no net progress. Unlike the
        # tracking window this history starts afresh on every event.
        direction = (math.cos(state.desired_heading), math.sin(state.desired_heading))
        self._progress_speeds.append(float(np.dot(self.data.qvel[:2], direction)))
        speed = sum(self._progress_speeds) / len(self._progress_speeds)
        return max(0.0, 1.0 - abs(speed - state.desired_speed) / state.desired_speed)

    def _reward_with_command_tracking(self, action: np.ndarray) -> tuple[float, dict[str, Any]]:
        """The species reward and, while a command is live, its tracking term, metrics and dwell.

        Under command_mode "none" this is :meth:`_get_reward_info` unchanged.
        Under a live mode the step adds ``tracking_weight`` times
        :func:`~environments.shared.direction_commands.gaussian_tracking_reward`
        of the velocity and yaw-rate errors (``reward_tracking``, also in
        ``reward_total``), scored against the command the action was chosen
        under and measured at the heading the step ends on; the yaw rate is the
        heading change over the step.  The per-sample metrics
        (:func:`~environments.shared.direction_commands.tracking_metrics`, the
        command state's ``as_info`` and ``heading_error_rad``) are kept for the
        step's info, and the dwell grows by ``dt`` while in tolerance.

        On moving requests a positive ``tracking_progress_fraction`` reserves
        that share of the tracking weight for :meth:`_progress_quality`.
        The budget stays fixed and the metrics and dwell keep their original
        definitions. Stops always use the full Gaussian reward.

        With a tracking window (``tracking_window_s > 0``, decision D-D64)
        every step's sample enters the window (a stop's too; it is emptied
        only at reset), and at a moving command the velocity, yaw-rate and
        requested-speed errors, both in-tolerance flags, the dwell and the
        tracking term read the window's means
        (:func:`~environments.shared.direction_commands.windowed_tracking_metrics`):
        a walking gait's within-stride sway, which is not a tracking error,
        cancels over a stride.  The heading error, the ``actual_*`` keys and
        everything at a zero command stay per step, so a stand is judged as
        before and stepping in place cannot average into one.

        At a moving command the term is then a function of the last
        ``tracking_window_s`` of the episode, which the observation does not
        hold (the policy interface is unchanged).  That is acceptable here:
        the window holds the policy's own trajectory and the command, which
        it observes; it is about one stride of the model, of the order of the
        locomote stages' discount horizon (1-2 s) and of the dwell and settle
        scales; it is emptied every
        episode; in steady state it holds the policy's own periodic gait,
        which the observed phase and velocities largely determine, and the
        transients it does not determine are what the gate's window-fill
        allowance excuses; measured on the reference gaits, the part of the
        term the current observation leaves unexplained is comparable to the
        per-step term's: slightly larger by an MLP fit (an RMS quality
        residual of 0.010-0.050 against 0.006-0.039, 0.005-0.013 more by
        model, at most about 0.03 reward a step) and smaller by a ridge fit (a
        residual standard deviation a step after 4 s of 0.053-0.137 against
        0.056-0.285); and it replaces a
        per-step pelvis sway the observation could not predict either (a
        per-step quality of 0.13-0.34 on walks that match the command).
        """
        reward, info = self._get_reward_info(action)
        state = self._command_state
        if state is None:
            return reward, info
        heading = self._heading()
        yaw_rate = float(wrap_angle(heading - self._heading_before) / self.dt)
        metrics = tracking_metrics(
            state, self.data.qvel[:2], yaw_rate, current_heading=heading, **self.tracking_tolerances
        )
        command_info = state.as_info()
        means = None
        if self._tracking_window is not None:
            means = self._tracking_window.push(tracking_window_sample({**command_info, **metrics}))
            metrics = windowed_tracking_metrics(metrics, means, **self.tracking_tolerances)
        self._command_metrics = {**command_info, **metrics}
        self._command_metrics["heading_error_rad"] = (
            float(wrap_angle(state.desired_heading - heading)) if state.heading_active else 0.0
        )
        tracking = gaussian_tracking_reward(
            metrics["tracking_error_v"],
            metrics["tracking_error_yaw"],
            velocity_sigma=self.tracking_velocity_sigma,
            yaw_rate_sigma=self.tracking_yaw_rate_sigma,
        )
        reward += self.tracking_weight * tracking
        info["reward_tracking"] = self.tracking_weight * tracking
        if self._progress_speeds is not None and state.desired_speed > 0.0:
            quality = self._progress_quality(state, metrics, means)
            delta = self.tracking_progress_fraction * (self.tracking_weight * quality - info["reward_tracking"])
            info["tracking_progress_quality"] = quality
            info["reward_tracking"] += delta
            reward += delta
        self._tracking_dwell_s = self._tracking_dwell_s + self.dt if metrics["tracking_in_tolerance"] else 0.0
        info["reward_total"] = reward
        return reward, info

    def command_manifest(self) -> "dict[str, Any] | None":
        """The command controller's provenance; ``None`` while command_mode is "none".

        Mirrors :meth:`perturbation_manifest`: the task fingerprint carries it
        as its ``command`` section (``compute_task_fingerprint(command_manifest=...)``).
        It describes the task the stage declares, the config the env was built
        with (the cruise ramp's end state), whatever :meth:`set_command_config`
        has swapped in since; ``command_config`` is the config drawn from now.
        """
        if self.direction_controller is None:
            return None
        if self.direction_controller.config is self._declared_command_config:
            return self.direction_controller.manifest()
        assert self._declared_command_config is not None
        return DirectionCommandController(self._declared_command_config).manifest()

    def set_command_config(self, config: DirectionCommandConfig) -> None:
        """Draw the live command from *config*, the declared one with other commanded speeds (the cruise ramp).

        *config* may differ from the config the env was built with only in
        ``cruise_speed`` and ``speed_range`` (``DirectionCommandConfig.ramped``
        builds it): the stop probability, the heading offset, the scales, the
        tracking parameters and the stand weights stay the stage's, so the
        stand episodes, the observation scaling and the reward terms do not
        move.  It takes effect at the controller's next draw (the next reset
        for a whole-episode walk; :meth:`DirectionCommandController.replace_config`).
        Called by ``curriculum.cruise_ramp.CruiseRampCallback`` through
        ``env_method`` on every training worker; the evaluation envs keep the
        declared config.
        """
        if self.direction_controller is None:
            raise RuntimeError('set_command_config needs a live command_mode, not "none"')
        declared = self._declared_command_config
        assert declared is not None
        if not isinstance(config, DirectionCommandConfig):
            raise TypeError("config must be a DirectionCommandConfig")
        if replace(config, cruise_speed=declared.cruise_speed, speed_range=declared.speed_range) != declared:
            raise ValueError(
                "set_command_config may change only cruise_speed and speed_range of the declared command config"
            )
        validate_command_task(self.command_mode, config)
        self.command_config = config
        self.direction_controller.replace_config(config)

    def set_training_rollouts(self, enabled: bool) -> None:
        """Set the env's role: a trainer's rollout env (*enabled*) or an evaluation env.

        Called only through :func:`~environments.shared.episode_start.mark_training_rollouts`
        (the two trainer call sites ``test_episode_start.py`` pins).  It takes
        effect at the next reset, for every opt-in feature alike.
        """
        if not isinstance(enabled, (bool, np.bool_)):
            raise TypeError(f"training_rollouts must be a bool, got {enabled!r}")
        self.training_rollouts = bool(enabled)

    def _configure_actuation_delay(self, range_s: Any, eval_s: Any) -> None:
        """Validate and install the opt-in actuation delay against this model's timestep (None: off).

        ``__init__`` calls it with its two delay kwargs; a test subclass of a
        species that does not forward them may call it again after
        ``super().__init__()``, before the first reset.  A delay of at least
        the episode's physics steps (``max_episode_steps x frame_skip`` as
        constructed) is refused: no target would reach the plant within an
        episode, the mark of a value typed in milliseconds.
        """
        self._actuation_delay = _validate_actuation_delay(
            range_s,
            eval_s,
            float(self.model.opt.timestep),
            episode_steps=int(self.max_episode_steps) * int(self.frame_skip),
        )
        self._actuation_delay_rng = None
        self._actuation_delay_k = None
        self._actuation_delay_fifo = None

    @property
    def actuation_delay_steps(self) -> int | None:
        """This episode's actuation delay in physics steps; ``None`` while the delay is off or before the first reset.

        Chosen when the episode begins, so it is valid from the reset on.
        """
        return self._actuation_delay_k if self._actuation_delay is not None else None

    def _configure_episode_physics(self, **ranges: Any) -> None:
        """Validate and install the opt-in per-episode physics randomisation (every key ``None``: off).

        Takes the six ``randomize_*`` keys by name
        (``episode_physics.EPISODE_PHYSICS_ENV_KEYS``).  ``__init__`` calls it
        with its six kwargs; a test subclass of a species that does not
        forward them may call it again after ``super().__init__()``, before
        the first reset.  The ranges are checked here against ``self.model``
        (contact pairs, the floor and the friction hook's geoms, position
        servos, force limits, the payload body's mass), and again on each
        model at the first episode on it; the model is first changed when an
        episode begins, so a species edit made after ``super().__init__()`` is
        part of the nominal plant.  Refused with ``RuntimeError`` inside a
        :meth:`nominal_physics` block, before anything moves: the block's exit
        would write the episode's values back over the plant the new
        randomisation records as nominal.
        """
        if self._episode_physics is not None:
            self._episode_physics.refuse_inside_nominal("reconfiguring the randomisation")
        self._restore_episode_physics()
        config = _validate_episode_physics(**ranges)
        self._episode_physics = None if config is None else _EpisodePhysicsRandomizer(self, config)

    def _randomized_friction_geoms(self) -> "np.ndarray":
        """The animal geoms whose sliding friction ``randomize_friction`` writes, with every static floor geom.

        Every colliding animal geom by default (:meth:`_root_subtree_geoms`), so
        each floor contact takes the episode's coefficient whichever geom's
        friction MuJoCo picks.  A species narrows it (to its soles, say) to
        keep its self-contacts at their authored friction.  It returns a 1-D
        array of integer geom ids, each a colliding animal geom (a boolean
        mask, an id outside the model or any other geom is refused with
        ``ValueError``).  Read when the randomisation is constructed and once
        per model, at the first episode on it.
        """
        return self._root_subtree_geoms()

    def _restore_episode_physics(self) -> None:
        """Every model this env randomised back to its nominal values (nothing while randomisation is off)."""
        if self._episode_physics is not None:
            self._episode_physics.restore_all()

    def nominal_physics(self) -> "contextlib.AbstractContextManager[None]":
        """A block in which ``self.model`` holds its nominal values, the episode's written back after it.

        For a diagnostic that needs the nominal plant after a randomised reset,
        such as plant validation, which refuses the randomised model.  The
        episode's values come back whether the block returns or raises, and
        blocks nest.  Off, or before the first randomised episode, the block
        changes nothing.  Reset no env inside it: a reset inside the block
        raises ``RuntimeError`` before anything of it runs
        (:meth:`_check_episode_may_begin`), and so does reconfiguring the
        randomisation.
        """
        if self._episode_physics is None:
            return contextlib.nullcontext()
        return self._episode_physics.nominal(self)

    @property
    def episode_physics_factors(self) -> "dict[str, Any] | None":
        """This episode's applied draws, by quantity.

        ``None`` while randomisation is off, before the first reset, and after
        an episode whose values could not be written (a refusal when its
        model's record is taken, or a raise while the values are written).  A
        reset refused before it begins (inside a :meth:`nominal_physics`
        block) changes nothing, these factors included.
        """
        return None if self._episode_physics is None else self._episode_physics.factors

    def _check_episode_may_begin(self) -> None:
        """Refuse a reset inside a :meth:`nominal_physics` block with ``RuntimeError``, before anything of it runs.

        ``EpisodeStartHook.reset`` calls it before gymnasium reseeds
        ``np_random``, and the behaviour mixin's ``reset`` before it moves its
        episode counters or selects a pool model, so a refused reset leaves
        the env as it was: its model, data, generators and
        :attr:`episode_physics_factors`.  One ``is not None`` check while
        randomisation is off.
        """
        if self._episode_physics is not None:
            self._episode_physics.refuse_inside_nominal("a reset")

    def _configure_observation_noise(self, std_by_segment: Any, eval_noise: Any) -> None:
        """Validate and install the opt-in observation noise against this env's observation (``None``: off).

        ``__init__`` calls it with its two noise kwargs, once the observation
        space exists; a test subclass of a species that does not forward them
        may call it again after ``super().__init__()``, before the first reset.
        The table's names are the plant contract's observation segments of the
        model's observation schema (``observation_noise.observation_layout``).
        """
        self._observation_noise = _resolve_observation_noise(self, std_by_segment, eval_noise)
        self._observation_noise_rng = None
        self._observation_noise_active = None

    @property
    def observation_noise_active(self) -> bool:
        """Whether this episode's step observations are noised (never the reset observation).

        Latched when the episode begins: true in a trainer's rollout env, or in
        any env while ``observation_noise_eval`` is true.  ``False`` while the
        noise is off and before the first reset.
        """
        return self._observation_noise is not None and bool(self._observation_noise_active)

    def _begin_episode(self, seed: int | None) -> None:
        """Where each opt-in feature begins its episode (``episode_start.EpisodeStartHook``).

        Runs inside :meth:`reset`'s ``super().reset(seed=seed)``, after
        gymnasium seeds ``np_random`` and before the keyframe is loaded.  Each
        feature is behind one ``is not None`` check on a class attribute that
        defaults to ``None``; with every feature off this calls nothing, reads
        no generator and writes nothing.  The physics randomisation begins
        first, so every later feature's episode starts on this episode's plant;
        then the actuation delay, then the observation noise.
        """
        if self._episode_physics is not None:
            self._episode_physics.begin_episode(self, seed)
        if self._actuation_delay is not None:
            self._begin_actuation_delay_episode(seed)
        if self._observation_noise is not None:
            self._begin_observation_noise_episode(seed)

    def _begin_actuation_delay_episode(self, seed: int | None) -> None:
        """Choose this episode's delay k and clear the FIFO (primed again at the first step).

        The stream (``episode_start.feature_stream``) is rebuilt on a seeded
        reset and on the first, and continued across unseeded ones.  k is the
        eval value in an evaluation env when it is not ``None``, ``lo`` when the
        range is one value, and otherwise one uniform draw over the whole steps
        in ``[lo, hi]``: a draw happens only where k comes from the range.
        """
        config = self._actuation_delay
        assert config is not None
        if seed is not None or self._actuation_delay_rng is None:
            self._actuation_delay_rng = _feature_stream(self, seed, _ACTUATION_DELAY_STREAM_KEY)
        lo, hi = config.range_steps
        if not self.training_rollouts and config.eval_steps is not None:
            k = config.eval_steps
        elif lo == hi:
            k = lo
        else:
            k = int(self._actuation_delay_rng.integers(lo, hi + 1))
        self._actuation_delay_k = k
        self._actuation_delay_fifo = None

    def _begin_observation_noise_episode(self, seed: int | None) -> None:
        """Latch whether this episode's step observations are noised, and continue or rebuild the noise's stream.

        Noised in a trainer's rollout env, and in any env while
        ``observation_noise_eval`` is true.  The stream
        (``episode_start.feature_stream``) is rebuilt on a seeded reset and on
        the first, and continued across unseeded ones; it is drawn only while
        an episode is noised, once per step.
        """
        noise = self._observation_noise
        assert noise is not None
        if seed is not None or self._observation_noise_rng is None:
            self._observation_noise_rng = _feature_stream(self, seed, _OBSERVATION_NOISE_STREAM_KEY)
        self._observation_noise_active = bool(self.training_rollouts or noise.eval_noise)

    def _noisy_observation(self, obs: np.ndarray) -> np.ndarray:
        """*obs* with one draw of this episode's noise, or *obs* itself while the episode is not noised."""
        noise, rng = self._observation_noise, self._observation_noise_rng
        if noise is None or rng is None or self._observation_noise_active is None:
            raise RuntimeError(
                "an env with observation noise steps only after reset(), which begins the noise's episode"
            )
        if not self._observation_noise_active:
            return obs
        return noise.apply(obs, rng)

    def _actuation_delay_fifo_for_step(self) -> "deque[np.ndarray]":
        """The FIFO this step appends to: primed from ``data.ctrl`` as reset left it at the episode's first step."""
        if self._actuation_delay_k is None:
            raise RuntimeError("an env with an actuation delay steps only after reset(), which chooses the delay")
        if self._step_count == 0 or self._actuation_delay_fifo is None:
            self._actuation_delay_fifo = _primed_fifo(self.data.ctrl, self._actuation_delay_k)
        return self._actuation_delay_fifo

    def _filter_action(self, action: np.ndarray) -> np.ndarray:
        """Low-pass the commanded action (action_filter_cutoff_hz > 0 only).

        Seeded with the first post-reset action so episodes do not open
        with a transient toward zero; the episode boundary is detected
        through ``_step_count`` (reset() zeroes it) so the fingerprinted
        ``reset()`` stays untouched.  Clips first: the filter state must
        live in the same [-1, 1] box the scaler clips to, or an
        out-of-range burst would decay through several steps instead of
        being cut at the boundary.
        """
        clipped = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        if self._step_count == 0 or self._action_filter_state is None:
            self._action_filter_state = clipped
        else:
            self._action_filter_state = _apply_low_pass(self._action_filter_state, clipped, self._action_filter_alpha)
        return self._action_filter_state.copy()

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        """Execute one environment step.

        A step taken under an exactly zero live command whose config declares
        stand weights runs, physics substeps to the end, with the stand block
        in place of the constructor's weights (:meth:`_stand_block`, decision
        D-D62); every other step, every step under command_mode "none"
        included, runs with the constructor's.
        """
        # Capture the normalized policy command before a species' _step_body
        # can combine it with a task guide (the Triceratops robot). Only the
        # training callback can see SB3's unclipped Gaussian sample.
        self._step_clipped_command = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        if self._stand_weights and self._live_zero_command():
            with self._stand_block():
                return self._step_body(action)
        return self._step_body(action)

    def _ground_geom_table(self, ground_geoms: np.ndarray) -> np.ndarray:
        """A boolean table over geom ids that is True at ``ground_geoms``, for the step's floor-strike scan.

        ``table[g]`` equals ``np.isin(g, ground_geoms)`` for every id a MuJoCo
        contact can carry: 0 to ngeom - 1, and -1, which marks a flex contact
        and reads the one slot past the geoms (False unless -1 is listed).  An
        id no contact can carry, if listed, is left out, as np.isin could never
        match it.  Built once per array and model and cached.

        The table is keyed on the array object, so the array is made read-only:
        a write into it raises instead of leaving the table stale.  An array
        that comes back writeable (a copy.deepcopy, or a pickle below protocol
        5, of a stepped env) is locked again and its table rebuilt.
        """
        cached = self._ground_geom_lookup
        if ground_geoms.flags.writeable:
            ground_geoms.flags.writeable = False
            cached = None
        if cached is not None and cached[0] is ground_geoms and cached[1] is self.model:
            return cached[2]
        ngeom = int(self.model.ngeom)
        table = np.zeros(ngeom + 1, dtype=bool)
        table[ground_geoms[(ground_geoms >= -1) & (ground_geoms < ngeom)]] = True
        self._ground_geom_lookup = (ground_geoms, self.model, table)
        return table

    def _step_body(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        """One environment step, under the reward weights :meth:`step` holds."""
        if self.direction_controller is not None:
            if self._command_state is None:
                raise RuntimeError("reset must be called before step")
            # The heading the tracking yaw rate is measured from.
            self._heading_before = self._heading()
        clipped_command = self._step_clipped_command
        previous_filtered = self._action_filter_state
        if self.action_filter_cutoff_hz > 0.0:
            # Both the dynamics and the action-derived reward terms below
            # consume the filtered command, on the reasoning that raw policy
            # content above the cutoff never reaches the plant.  A
            # first-order pole is not a wall, though: the trex 10 Hz filter
            # passes 24-54% of 12.5-50 Hz content, enough for a +-1
            # bang-bang command to hop the animal (the two physics-r8 trex
            # hold runs), so TyrannosaurusRexAnatomicalEnv can price the pre-filter command
            # instead (its action_penalty_source, which reads the command
            # its _filter_action override keeps).
            action = self._filter_action(action)
        if self._push_schedule_starts is not None:
            # Scheduled external push (stage recover).  Written every
            # control step while enabled: external_push_force returns the
            # zero vector outside every window, so the force self-clears
            # and can never persist past its schedule.  The reward and the
            # observation are deliberately untouched — the push changes the
            # task, not the interface.
            from environments.shared.perturbation import external_push_force

            self.data.xfrc_applied[self._push_root_body, 0:3] = external_push_force(
                self._step_count,
                self._push_schedule_starts,
                self._push_schedule_directions,
                duration_steps=self._push_duration_steps,
                force_newtons=self._push_force_n,
            )
        # Scale action from [-1, 1] to actuator control ranges
        ctrl = self._scale_action(action)
        # The opt-in actuation delay (actuation_delay.py): the FIFO is primed
        # at the episode's first step from data.ctrl as reset left it, before
        # the write below, and this step's target joins it as the float64
        # copy that write stores.  Off, this check is all it costs here.
        delay_fifo: "deque[np.ndarray] | None" = None
        if self._actuation_delay is not None:
            delay_fifo = self._actuation_delay_fifo_for_step()
            delay_target = np.array(ctrl, dtype=np.float64)
        self.data.ctrl[:] = ctrl

        # Step physics, aggregating contact across the substeps: each mj_step
        # recomputes sensordata and data.contact, so after the loop only the
        # final substep survives -- and a control-clock-locked hop can unload
        # (or a tail can strike the floor) entirely between control-boundary
        # samples.  MIN per-foot force feeds the contact-shaped rewards and
        # the stance-duty gate; every substep's row is kept beside it (the
        # foot-force block); the first floor strike is latched for
        # _check_floor_contact.
        min_forces: "np.ndarray | None" = None
        min_heights: "np.ndarray | None" = None
        self._substep_floor_hit_geom = None
        track_feet = bool(self._foot_sensor_groups)
        force_block = np.empty((self.frame_skip, len(self._foot_sensor_groups))) if track_feet else None
        height_checks = self._substep_height_checks
        track_strikes = getattr(self, "_body_ground_geoms", None)
        floor_geom_id = getattr(self, "floor_geom_id", None)
        is_ground_geom: "np.ndarray | None" = None
        if track_strikes and floor_geom_id is not None:
            if self._ground_geom_array is None:
                # The terminating geoms as an array: the source and the key of
                # the boolean table the per-substep scan below indexes (a
                # Python loop over data.contact costs ~50 us per substep on the
                # training hot path).  _ground_geom_table makes it read-only,
                # as the table is keyed on this object.
                self._ground_geom_array = np.fromiter(sorted(track_strikes), dtype=np.int64)
            is_ground_geom = self._ground_geom_table(self._ground_geom_array)
        for substep in range(self.frame_skip):
            if delay_fifo is not None:
                # This physics step's target goes in; the one appended k
                # physics steps ago (the reset ctrl for an episode's first k)
                # reaches the plant.
                delay_fifo.append(delay_target)
                self.data.ctrl[:] = delay_fifo[0]
            mujoco.mj_step(self.model, self.data)
            if self._substep_probe_hook is not None:
                self._substep_probe_hook()
            if track_feet:
                forces = np.asarray(self._foot_contact_forces(), dtype=np.float64)
                min_forces = forces if min_forces is None else np.minimum(min_forces, forces)
                force_block[substep] = forces  # type: ignore[index]
            self._accumulate_substep(substep)
            if height_checks:
                heights = np.fromiter(
                    (
                        self._clearance(self.data.site_xpos[entity_id] if kind == "site" else self.data.xpos[entity_id])
                        for kind, entity_id in height_checks
                    ),
                    dtype=np.float64,
                    count=len(height_checks),
                )
                min_heights = heights if min_heights is None else np.minimum(min_heights, heights)
            if is_ground_geom is not None and self._substep_floor_hit_geom is None:
                pairs = self.data.contact.geom
                if len(pairs):
                    g1, g2 = pairs[:, 0], pairs[:, 1]
                    # Indexing the cached table reads np.isin(g, ground_geoms)
                    # for every id a contact carries, without np.isin's setup
                    # on each of its two calls a substep.  Symmetric on
                    # purpose: MuJoCo lists a plane or heightfield floor as
                    # geom 0 of its contacts today, but the scan does not rely
                    # on that order.
                    hits = ((g2 == floor_geom_id) & is_ground_geom[g1]) | ((g1 == floor_geom_id) & is_ground_geom[g2])
                    hit_indices = np.flatnonzero(hits)
                    if hit_indices.size:
                        # First matching contact, matching the live scan's
                        # iteration order for categorization ties.
                        first = int(hit_indices[0])
                        struck = g1[first] if g2[first] == floor_geom_id else g2[first]
                        self._substep_floor_hit_geom = int(struck)
        self._step_count += 1
        # Tag the aggregates with the step they were measured at; the tag is
        # what invalidates them across reset (which zeroes _step_count).
        self._substep_min_foot_forces = min_forces
        self._substep_foot_forces = force_block
        self._substep_min_heights = min_heights
        self._substep_contact_step = self._step_count

        # Update cumulative distance traveled (XY path length)
        current_pos_2d = self.data.qpos[0:2].copy()
        self._distance_traveled += float(np.linalg.norm(current_pos_2d - self._prev_pos_2d))
        self._prev_pos_2d = current_pos_2d

        # Get observation
        obs = self._get_obs()

        # Compute reward (with the command-tracking term while a command is live)
        reward, reward_info = self._reward_with_command_tracking(action)

        # Check termination
        terminated, term_info = self._is_terminated()
        if terminated:
            if not term_info.get("success"):
                reward += self.fall_penalty
            reward_info["reward_total"] = reward

        truncated = self._is_truncated()

        # Combine info
        info = {**reward_info, **term_info}
        info["step"] = self._step_count
        info["distance_traveled"] = self._distance_traveled
        info["land_diagnostics_revision"] = LAND_DIAGNOSTICS_REVISION
        if track_feet:
            info["touch_min_window_s"] = self.dt
            info["touch_min_substeps"] = self.frame_skip
        info["xy_displacement_m"] = float(np.linalg.norm(current_pos_2d - self._initial_pos_2d))
        info["control_dt_s"] = self.dt
        info["action_dim"] = clipped_command.size
        filtered = action if self.action_filter_cutoff_hz > 0.0 else clipped_command
        info["clipped_action_abs_mean"] = float(np.abs(clipped_command).mean())
        info["filtered_action_abs_mean"] = float(np.abs(filtered).mean())
        # Squared changes summed over actuators, before scaling or delay.
        # Step one has no pair, including after an automatic VecEnv reset.
        if self._step_count > 1 and self._previous_clipped_command is not None:
            clipped_change = clipped_command - self._previous_clipped_command
            info["clipped_action_delta"] = float(np.sum(clipped_change**2))
            filtered_change = clipped_change if previous_filtered is None else filtered - previous_filtered
            info["filtered_action_delta"] = float(np.sum(filtered_change**2))
        self._previous_clipped_command = clipped_command
        if delay_fifo is not None:
            # The steps are exact; the seconds are rounded, since 9 x 0.001 is
            # 0.009000000000000001 in float64.
            delay_steps = len(delay_fifo) - 1
            info["actuation_delay_steps"] = delay_steps
            info["actuation_delay_s"] = round(delay_steps * float(self.model.opt.timestep), 12)

        # SB3 convention: report episode success at episode end.  No
        # in-training reader collects it since decision D-D59
        # (StageAwareEvalCallback never delegates SB3's success collection,
        # so evaluations.npz gains no "successes" array and no gate reads
        # one); a model's success is measured by the post-training panels.
        if (terminated or truncated) and info.get("course_eligible", True):
            info["is_success"] = bool(term_info.get("success", False))

        if self.direction_controller is not None:
            # The reward, the tracking metrics and the dwell scored the command
            # the action was chosen under; the returned observation carries the
            # next one, and a new event restarts the dwell after it is reported.
            executed = self._command_state
            assert executed is not None
            info.update(self._command_metrics)
            info["tracking_dwell_s"] = self._tracking_dwell_s
            self._command = self._update_command()
            current = self._command_state
            if current is not None and current.event_id != executed.event_id:
                self._tracking_dwell_s = 0.0
            obs = self._get_obs()

        # The opt-in observation noise (observation_noise.py), on the returned
        # observation only, after the command recompute: never in the hashed
        # _get_obs or reset, so the reset observation, plant validation and the
        # plant contract's probe stay clean.  Off, this check is all it costs
        # and obs is the very object _get_obs built.
        if self._observation_noise is not None:
            obs = self._noisy_observation(obs)

        # Render if needed
        if self.render_mode == "human":
            self.render()

        return obs, reward, terminated, truncated, info

    def _shape_residual(self, residual: np.ndarray) -> np.ndarray:
        """Shape a clipped residual before converting it to actuator units."""
        return residual

    def _scale_action(self, action: np.ndarray) -> np.ndarray:
        """Map -1, 0 and +1 to the lower limit, home control and upper limit."""
        residual = self._shape_residual(np.clip(action, -1.0, 1.0))
        lo, hi = self.model.actuator_ctrlrange.T
        span = np.where(residual < 0, self._home_ctrl - lo, hi - self._home_ctrl)
        return np.asarray(self._home_ctrl + residual * span)

    def _is_truncated(self) -> bool:
        """Check if episode should be truncated (time limit)."""
        return self._step_count >= self.max_episode_steps

    def _root_subtree_geoms(self) -> "np.ndarray":
        """Geom IDs belonging to the animal, i.e. the free-joint root's subtree.

        Everything the reset translates vertically moves together, and nothing
        else does: a body off the root's subtree is scenery and must not take
        part in ground settling.

        NON-COLLIDING geoms are excluded.  A geom with ``contype == 0`` and
        ``conaffinity == 0`` generates no contacts, so it can never rest on the
        floor -- settling to one would hold the animal's real feet above the
        ground, which is the hover this method exists to prevent.  Every
        species carries some: cosmetic surface detail (``brow_ridge``,
        ``crest``, ``sagittal_crest``, dibothrosuchus' twelve ``scute``\\s) and
        the necks that are deliberately non-collidable on every species (the
        velociraptor's since its physics r5).  None of them is currently the
        lowest geom at any shipped noise level, so this filter is
        behaviour-preserving today; it stops the probe from disagreeing with
        its own definition of "the ground".
        """
        if self._root_subtree_geom_ids is not None:
            return self._root_subtree_geom_ids
        free = [j for j in range(self.model.njnt) if self.model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
        if not free:
            ids = np.empty(0, dtype=np.int32)
        else:
            root = int(self.model.jnt_bodyid[free[0]])
            bodies = {root}
            for b in range(root + 1, self.model.nbody):
                if int(self.model.body_parentid[b]) in bodies:
                    bodies.add(b)
            ids = np.array(
                [
                    g
                    for g in range(self.model.ngeom)
                    if int(self.model.geom_bodyid[g]) in bodies
                    and (int(self.model.geom_contype[g]) != 0 or int(self.model.geom_conaffinity[g]) != 0)
                ],
                dtype=np.int32,
            )
        self._root_subtree_geom_ids = ids
        return ids

    def _static_floor_geoms(self) -> "np.ndarray":
        """Geom IDs of the static ground the animal is expected to stand on.

        HFIELD is accepted here so the probe still reports clearance on one,
        but ``_settle_root_on_ground``'s single-shift exactness argument holds
        only for a horizontal PLANE — over a heightfield the nearest-distance
        pair can change as the root translates, so a species standing on one
        would need an iterative settle.  Every current species floors on a
        plane at z=0.

        Assumptions, stated so a new floor layout is checked against them:
        exactly ONE horizontal floor, and a spawn over it.  This takes the
        minimum ``mj_geomDistance`` over every floor geom, which respects
        finite plane extents; multiple floors at different heights, a tilted
        plane, or a spawn beyond the plane's extent break them.
        """
        if self._static_floor_geom_ids is not None:
            return self._static_floor_geom_ids
        ids = np.array(
            [
                g
                for g in range(self.model.ngeom)
                if int(self.model.geom_bodyid[g]) == 0
                and self.model.geom_type[g] in (mujoco.mjtGeom.mjGEOM_PLANE, mujoco.mjtGeom.mjGEOM_HFIELD)
            ],
            dtype=np.int32,
        )
        self._static_floor_geom_ids = ids
        return ids

    def lowest_ground_clearance(self, data: "mujoco.MjData | None" = None) -> float:
        """Signed distance from the animal's lowest geom to the ground, in METRES.

        Negative means the pose is interpenetrating the floor.  Requires the
        caller to have run ``mj_forward`` (or ``mj_kinematics``) first.
        """
        data = self.data if data is None else data
        body_geoms, floor_geoms = self._root_subtree_geoms(), self._static_floor_geoms()
        if not len(body_geoms) or not len(floor_geoms):
            return float("inf")
        worst = float("inf")
        for g in body_geoms:
            for f in floor_geoms:
                d = mujoco.mj_geomDistance(self.model, data, int(g), int(f), _GROUND_PROBE_DISTANCE, None)
                worst = min(worst, float(d))
        return worst

    def home_ground_clearance(self) -> float:
        """The ground clearance the unperturbed home keyframe was authored with.

        Species author a deliberate resting contact depth into the keyframe --
        T-Rex's plantar pad and digits sit 0.5 mm into the floor, for instance.
        Settling every reset back to *this* value rather than to an arbitrary
        constant keeps the noise-free reset bit-identical, preserves each
        species' authored contact, and still removes the pose-dependent error
        that joint jitter introduces.
        """
        if self._home_ground_clearance_m is not None:
            return self._home_ground_clearance_m
        scratch = mujoco.MjData(self.model)
        if self.model.nkey > 0:
            keyframe = int(getattr(self, "_reset_keyframe_id", 0))
            if not 0 <= keyframe < self.model.nkey:
                keyframe = 0
            mujoco.mj_resetDataKeyframe(self.model, scratch, keyframe)
        else:
            mujoco.mj_resetData(self.model, scratch)
        mujoco.mj_forward(self.model, scratch)
        value = self.lowest_ground_clearance(scratch)
        if not np.isfinite(value):
            value = _RESET_GROUND_CLEARANCE
        self._home_ground_clearance_m = float(value)
        return self._home_ground_clearance_m

    def _settle_root_on_ground(self, clearance: float | None = None) -> float:
        """Translate the root vertically so the animal starts *on* the ground.

        The reset perturbs joint angles and root height independently, but the
        two are not independent in the world: bending the legs changes how far
        the feet sit below the root, so any fixed root height is wrong for most
        sampled poses.  Left uncorrected on T-Rex this spawned the model up to
        0.198 m inside the floor, and the contact solver answered with ~19x body
        weight, launching it 0.5 m into the air to tumble ballistically for ~60
        steps before landing nose-down — an "episode" whose outcome no policy
        could influence.  The same jitter spawned other seeds 0.18 m *above* the
        floor, opening the episode with a free fall instead.

        Because the ground is a horizontal plane, translating the root changes
        every body-to-floor distance by exactly the same amount, so a single
        shift settles the pose exactly — no iteration, no extra RNG draws, and
        the reset stays deterministic in the seed.

        The settle target is the home keyframe's own clearance, so a noise-free
        reset is a no-op and each species keeps its authored resting contact.

        Returns the applied shift in metres (positive = raised).
        """
        target = self.home_ground_clearance() if clearance is None else clearance
        mujoco.mj_forward(self.model, self.data)
        worst = self.lowest_ground_clearance()
        if not np.isfinite(worst):
            return 0.0
        shift = target - worst
        self.data.qpos[2] += shift
        mujoco.mj_forward(self.model, self.data)
        return float(shift)

    def reset(
        self,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[np.ndarray, dict]:
        """Reset environment to initial state."""
        super().reset(seed=seed)

        # Reset MuJoCo state using the species-selected keyframe if available,
        # otherwise the historical first keyframe. Species with a named
        # nominal pose can cache its ID during initialization.
        if self.model.nkey > 0:
            reset_keyframe_id = int(getattr(self, "_reset_keyframe_id", 0))
            if not 0 <= reset_keyframe_id < self.model.nkey:
                raise ValueError("reset keyframe ID is outside the model keyframe range")
            mujoco.mj_resetDataKeyframe(self.model, self.data, reset_keyframe_id)
        else:
            mujoco.mj_resetData(self.model, self.data)

        # Add small random perturbation to initial pose.  The root keeps the
        # keyframe's planar pose and orientation; its height is the ground
        # settle's below.
        if self.np_random is not None:
            noise_scale = self.reset_noise_scale
            self.data.qpos[7:] += self.np_random.uniform(-noise_scale, noise_scale, size=self.data.qpos[7:].shape)
            self.data.qvel[:] += self.np_random.uniform(-noise_scale, noise_scale, size=self.data.qvel.shape)

        # The episode's anchors: the drift anchor and the reference heading,
        # the unit horizontal forward of the spawn's root quaternion.
        self._initial_pos_2d = self.data.qpos[0:2].copy()
        self._reference_heading_2d = self._quat_to_forward_2d(self.data.qpos[3:7])
        # Per-episode species state (action history, gait state, ...).
        self._reset_episode_state()

        # Place the animal ON the ground.  This has to come after the joint
        # jitter, which changes how far the lowest geom sits below the root:
        # the root height is a pure function of the sampled joint pose.
        self._settle_root_on_ground()

        # Forward pass to update derived quantities
        mujoco.mj_forward(self.model, self.data)

        self._step_count = 0
        self._prev_pos_2d = self.data.qpos[0:2].copy()
        self._distance_traveled = 0.0

        if self.perturbation_capture_velocity_multiple > 0.0:
            # New episode, new push schedule.  The seed draw is APPENDED to
            # the reset's existing draw sequence, so the joint and velocity
            # draws above are bit-identical to a perturbation-free reset of
            # the same seed; and mj_resetData above already zeroed
            # xfrc_applied, so no pulse survives a reset — cleared again
            # explicitly to keep the invariant local.  Pairing rests on
            # this line: reset(seed=S) yields the same schedule for the
            # policy and for every null controller.
            from environments.shared.perturbation import push_schedule

            self.data.xfrc_applied[:] = 0.0
            schedule_seed = np.uint32(self.np_random.integers(0, 2**32, dtype=np.uint64))
            self._push_schedule_starts, self._push_schedule_directions = push_schedule(
                schedule_seed,
                max_pushes=self._push_max,
                interval_steps=self._push_interval_steps,
                jitter_steps=self._push_jitter_steps,
            )

        self._command = self._draw_episode_command()

        obs = self._get_obs()
        info = {"step": 0}

        return obs, info

    def _configure_camera(self, camera: mujoco.MjvCamera) -> mujoco.MjvCamera:
        """Aim *camera* the way both render modes view this env, and return it."""
        if self._camera_track_body is not None:
            camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            camera.trackbodyid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, self._camera_track_body)
        camera.distance = self._camera_distance
        camera.azimuth = self._camera_azimuth
        camera.elevation = self._camera_elevation
        return camera

    def _make_camera(self) -> mujoco.MjvCamera:
        """Create a configured MjvCamera for rendering."""
        return self._configure_camera(mujoco.MjvCamera())

    def render(self):
        """Render the environment."""
        if self.render_mode == "human":
            if self._viewer is None:
                # `import mujoco` does not load the viewer submodule, and only a
                # human-mode render needs it. Imported under its own name: a bare
                # `import mujoco.viewer` here would make `mujoco` local to this
                # method and break the rgb_array branch below.
                from mujoco import viewer as mujoco_viewer

                self._viewer = mujoco_viewer.launch_passive(self.model, self.data)
                # The viewer's render thread reads this camera on every frame,
                # so it is changed only under the viewer's lock.
                with self._viewer.lock():
                    self._configure_camera(self._viewer.cam)
            self._viewer.sync()

        elif self.render_mode == "rgb_array":
            if self._renderer is None:
                self._renderer = mujoco.Renderer(self.model, height=480, width=640)
                self._camera = self._make_camera()
            self._renderer.update_scene(self.data, self._camera)
            return self._renderer.render()

    def close(self):
        """Clean up resources."""
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

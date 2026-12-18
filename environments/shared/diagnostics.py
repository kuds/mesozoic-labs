"""DiagnosticsCallback for logging per-component reward breakdowns to TensorBoard.

Extracted from ``train_base.py`` for maintainability.  The callback is
self-contained and depends only on NumPy and the SB3 BaseCallback interface.
"""

import logging
import math
from collections import Counter
from pathlib import Path
from typing import Any

from environments.shared.episode_outcome import is_fall_cause
from environments.shared.gait.constants import SATURATION_ABS
from environments.shared.stance_diagnostics import (
    STANCE_INFO_KEYS,
    has_stance_diagnostics,
    standard_touch_info,
)
from environments.shared.training_diagnostics import termination_fraction_keys

logger = logging.getLogger(__name__)

#: ``diagnostics.npz``'s per-actuator saturation series, each (rollouts, actuators): per training rollout, the share
#: of each actuator's sampled actions at ``>= +SATURATION_ABS`` (high) and ``<= -SATURATION_ABS`` (low).  Neither
#: name begins ``rollout_``, ``term_`` or ``algo_``, prefixes other readers take as their own.
SATURATED_HIGH_KEY = "action_saturated_high_share"
SATURATED_LOW_KEY = "action_saturated_low_share"

# Mean of the squared changes summed over actuators, with an adjacent-pair
# count per rollout. The unqualified action_delta is species reward telemetry.
ACTION_CHANGES = ("policy_action_delta", "clipped_action_delta", "filtered_action_delta")

try:
    import numpy as _np
except ImportError:
    _np = None  # type: ignore[assignment]

_SB3_AVAILABLE = False
try:
    from stable_baselines3.common.callbacks import BaseCallback as _BaseCallback

    _SB3_AVAILABLE = True
except ImportError:
    _BaseCallback = object  # type: ignore[misc,assignment]


def _sanitize(value: float) -> float:
    """Replace NaN/Inf with 0.0 to prevent tensorboardX x2num warnings."""
    if _np is not None and not _np.isfinite(value):
        return 0.0
    return value


def _safe_mean(vals: list) -> float:
    """Return the mean of *vals*, or NaN if the list is empty."""
    if vals:
        return float(_np.mean(vals))
    return float("nan")


def with_terminal_reward(info: dict[str, Any]) -> dict[str, Any]:
    """Include the fall penalty in the raw component ledger without changing step info.

    BaseDinoEnv adds this amount after the species' reward. Use the raw
    total (before VecNormalize or timeout bootstrapping) and every component,
    even ones the charts don't display. A timeout alone costs nothing.
    """
    if "reward_total" not in info or "reward_termination" in info:
        return info
    if "termination_reason" not in info and "is_success" not in info:
        return info
    penalty = 0.0
    if "termination_reason" in info and not info.get("is_success") and not info.get("TimeLimit.truncated"):
        penalty = float(info["reward_total"]) - math.fsum(
            float(value) for key, value in info.items() if key.startswith("reward_") and key != "reward_total"
        )
    return {**info, "reward_termination": penalty}


def with_stance_diagnostics(info: dict[str, Any]) -> dict[str, Any]:
    """Use the same step metrics in rollout logs and post-training summaries.

    Keep reward-side readings authoritative and leave the original step info intact.
    """
    values = dict(info)
    if has_stance_diagnostics(info):
        values.update(standard_touch_info(info))
    return values


def _global_grad_norm(parameters) -> float | None:
    """Global L2 norm over the ``.grad`` tensors of *parameters*.

    Returns ``None`` when no parameter carries a gradient yet (e.g. before the
    first optimizer step).  Used to surface PPO's post-update (clipped)
    gradient norm: it saturates at ``max_grad_norm`` when clipping binds — a
    useful "is the clip ceiling always active?" signal — and collapses toward
    0 if the policy stops learning.
    """
    total_sq = 0.0
    found = False
    for p in parameters:
        grad = getattr(p, "grad", None)
        if grad is None:
            continue
        total_sq += float((grad.detach() ** 2).sum().item())
        found = True
    if not found:
        return None
    return math.sqrt(total_sq)


class DiagnosticsCallback(_BaseCallback):
    """Logs per-component reward breakdowns and training diagnostics to TensorBoard.

    Tracked metrics (under ``diagnostics/`` in TensorBoard):
      - Per-step reward contributions: reward_forward, reward_alive, reward_energy, etc.
        A component that switches off for some commands contributes zero
        for those steps. Sensor means still use only measured samples.
        reward_termination is the residual on an unsuccessful terminal step
        after subtracting every reward term from the environment's raw total.
      - Environment state: forward_vel, pelvis_height, tilt_angle
      - Observation statistics: mean, std, max absolute value (PPO)
      - Action statistics: mean, std, abs_max, and saturation fraction
        (fraction of action components pinned at the control limit) — for
        both PPO and SAC
      - PPO post-update gradient norm
      - Algorithm-specific train/* metrics captured from SB3's logger
        (PPO: clip_fraction, approx_kl, explained_variance, …; SAC:
        critic_loss, actor_loss, ent_coef, …)
      - VecNormalize running variance for observations and returns
      - Termination reason breakdown (fraction per reason)
      - Episode and fall counts per rollout (``terminations/rollout_episodes``
        and ``terminations/rollout_falls``)

    When *log_dir* is provided, per-rollout averages of INFO_KEYS, the
    captured algorithm metrics (under ``algo_*`` keys, on their own
    ``algo_timesteps`` axis), and termination fractions are saved to
    ``diagnostics.npz`` so they can be plotted alongside the evaluation curves
    produced by the notebook's ``plot_training_curves``.

    The counts behind the fractions are saved too, report-only:
    ``rollout_episodes`` (episodes that ended in the rollout) and
    ``rollout_falls`` (excluding successes and terrain exits), aligned with ``timesteps``, and ``rollout_term_count_<reason>``,
    aligned with ``term_timesteps`` like the ``term_<reason>`` fractions and
    back-filled with 0 the same way.  A fraction alone cannot say whether a
    rollout ended two episodes or forty.  The counts are deliberately not
    ``term_count_<reason>``: every ``term_`` key but ``term_timesteps`` is
    read as a termination fraction (``visualization.termination_fraction_keys``,
    ``compare_run_diagnostics.Run.termination_shares``).

    A live command stage (a stage ``[commands]`` table, decision D-D60) also
    records :attr:`COMMAND_TRACKING_KEYS` as rollout means aligned with
    ``timesteps``: ``tracking_in_tolerance`` is the fraction of the
    rollout's training steps within the env's own tracking tolerances, the
    tracking fraction over training that the ``command_tracking/v1`` chart
    draws (decision D-D61), and ``reward_tracking``, the locomote stage's dominant
    reward term, is drawn in the reward decomposition with the
    :attr:`REWARD_KEYS` (``visualization.plot_diagnostics_graphs``).  Unlike
    the INFO_KEYS, these reach ``diagnostics.npz`` and TensorBoard only from
    a run whose env emitted them, so a ``command_mode = "none"`` stage writes
    exactly the keys it wrote before.

    A same-stage continuation keeps the prior session's history
    (:meth:`seed_prior_diagnostics`, which ``seed_resume_eval_state`` calls),
    and the first rewrite of a session that finds a ``diagnostics.npz``
    already there copies it aside first, as ``diagnostics.prior_<UTC>.npz``:
    a rewrite never loses rows, seeded or not.
    """

    #: Record the per-rollout episode and fall counts (the switch the in-suite inertness proof turns off).
    record_rollout_counts = True

    REWARD_KEYS = [
        "reward_forward",
        "reward_backward",
        "reward_drift",
        "reward_alive",
        "reward_energy",
        "reward_tail",
        "reward_posture",
        "reward_nosedive",
        "reward_smoothness",
        "reward_gait",
        "reward_heading",
        "reward_lateral",
        "reward_spin",
        "reward_speed",
        "reward_idle",
        # Species-specific reward components.  The hunt's (strike, bite, food,
        # snap, approach, proximity and target terms) left with it (decision D-D59).
        "reward_height",  # T-Rex, Brachiosaurus
        "reward_gait_symmetry",  # Brachiosaurus
        # T-Rex Stage 1 hold shaping
        "reward_bilateral_support",
        "reward_foot_load_balance",
        "reward_leg_home_pose",
        "reward_head_clearance",
        "reward_neck_posture",
        "reward_tail_home_pose",
        # The velociraptor's opt-in neck and head carriage term (physics r5, the maintainer's decision of
        # 2026-11-08), paid by its hold; the env emits it only while neck_home_pose_weight is above 0.
        "reward_neck_home_pose",
        "reward_foot_flatness",
        "reward_stance_width",
        "reward_floor_impact",
        "reward_airborne_substeps",
        "reward_action_saturation",
        # The second difference of the command (every hold stage pays it: action_jerk_weight), emitted by
        # the env since the T. rex hold shaping and recorded nowhere until it joined this list.
        "reward_action_jerk",
        # The T. rex hold options the committed hold pays since the stance-landing decision of 2026-11-06 (lean,
        # stagger, CoP band). The env emits each only while its weight is above 0, so another stage's run records it
        # as a NaN series.
        "reward_lateral_lean",
        "reward_stance_stagger",
        "reward_stance_cop_band",
        "reward_support_geom_coverage",  # Compsognathus hold shaping
        "reward_home_pose",  # Compsognathus
        "reward_termination",
        "reward_total",
        # Not reward_tracking, the live command's tracking term (decision D-D60): it is one of the
        # COMMAND_TRACKING_KEYS below, recorded only by a run whose env emits it, so a command-free stage's
        # diagnostics.npz holds no series of it; the reward decomposition draws it from there
        # (visualization.plot_diagnostics_graphs).
    ]
    INFO_KEYS = [
        "forward_vel",
        "backward_vel",
        "pelvis_height",
        "tilt_angle",
        "tail_instability",
        "action_delta",
        *ACTION_CHANGES,
        *(f"{key}_count" for key in ACTION_CHANGES),
        "action_dim",
        "control_dt_s",
        "clipped_action_abs_mean",
        "filtered_action_abs_mean",
        # The SECOND difference, alongside the first. The environment has
        # always emitted it (it is what `reward_action_jerk` charges) and this
        # list has always dropped it, so the signal was computed every step and
        # discarded. Their ratio is a frequency: for a narrowband action
        # signal, `jerk/delta = (2 sin(pi f dt))^2`, and unlike either alone it
        # is blind to any constant offset. Recovering the 22.6 Hz tremor in
        # issue #489 needed exactly this and had to invert it out of the
        # per-episode reward terms instead.
        "action_jerk",
        "heading_alignment",
        "lateral_vel",
        "forward_z",
        "r_foot_contact",
        "l_foot_contact",
        "rr_foot_contact",
        "rl_foot_contact",
        "pelvis_angular_vel",
        "pelvis_yaw_vel",
        "drift_distance",
        "spin_instability",
        "distance_traveled",
        "xy_displacement_m",
        "abs_speed",
        "torso_height",  # Brachiosaurus, Dibothrosuchus
        # Fraction of actuators parked past the saturation threshold — the
        # raw signal behind reward_action_saturation.
        "action_saturation",
        *STANCE_INFO_KEYS,
    ]

    #: The live command's per-step tracking keys (``BaseDinoEnv`` emits them only under a live command, D-D60):
    #: the in-tolerance flag at the env's tolerances, the velocity and yaw-rate errors, and the tracking reward term.
    #: Under a tracking window (``tracking_window_s`` > 0, D-D64) a moving command's flag, errors and term are the
    #: window's (the stride mean), a stop's per step.  Recorded only by a run whose env emitted them (above).
    COMMAND_TRACKING_KEYS = ("tracking_in_tolerance", "tracking_error_v", "tracking_error_yaw", "reward_tracking")

    def __init__(
        self,
        log_dir=None,
        verbose=0,
        action_saturation_threshold=SATURATION_ABS,
        save_interval_seconds=60.0,
    ):
        if _SB3_AVAILABLE:
            super().__init__(verbose)
        else:
            super().__init__()
            self.verbose = verbose
            self.locals: dict = {}
            self.model = None
            self.logger = None
            self.num_timesteps = 0
            self.training_env = None
        # |action| at/above this (in the normalized [-1, 1] control space) counts
        # as "saturated" for the diagnostics/raw_action_saturation metric.
        self.action_saturation_threshold = action_saturation_threshold
        self._log_dir = Path(log_dir) if log_dir is not None else None
        self._step_infos = {k: [] for k in self.REWARD_KEYS + self.INFO_KEYS}
        self._rollout_samples = 0
        self._step_actions: list = []
        # The same actions as (samples, actuators) rows (views of the arrays above), for the per-actuator shares.
        self._step_action_rows: list = []
        self._previous_policy_actions: Any = None
        self._rollout_terminations: Counter = Counter()
        self._history_timesteps: list[int] = []
        self._history = {k: [] for k in self.INFO_KEYS}
        self._history_rewards = {k: [] for k in self.REWARD_KEYS}
        # The live command's tracking keys, and whether the env emitted any (only then are they recorded).
        self._step_command = {k: [] for k in self.COMMAND_TRACKING_KEYS}
        self._history_command = {k: [] for k in self.COMMAND_TRACKING_KEYS}
        self._command_tracking_seen = False
        self._history_heading_std: list[float] = []
        self._history_terminations: dict[str, list[float]] = {}
        self._history_term_timesteps: list[int] = []
        # Episodes that ended in the current rollout, and the per-rollout counts (record_rollout_counts).
        self._rollout_episodes = 0
        self._history_rollout_episodes: list[int] = []
        self._history_rollout_falls: list[int] = []
        self._history_rollout_term_counts: dict[str, list[int]] = {}
        # Algorithm-specific metrics (PPO clip_fraction/approx_kl/…,
        # SAC critic_loss/ent_coef/…) captured from SB3's logger.
        self._history_algo_timesteps: list[int] = []
        self._history_algo: dict[str, list[float]] = {}
        self._pending_update: tuple[int, int | None] | None = None
        self._history_action_abs_mean: list[float] = []
        self._history_action_std: list[float] = []
        # Per rollout, each actuator's share of sampled actions at +/- action_saturation_threshold (rows aligned with
        # _history_timesteps; None for a resumed file's row that did not record them).
        self._history_action_saturated_high: list = []
        self._history_action_saturated_low: list = []
        # Throttle for diagnostics.npz rewrites (see _on_rollout_end).
        self.save_interval_seconds = save_interval_seconds
        self._last_save_time: float | None = None
        # Whether this session has set aside a diagnostics.npz it found before its first rewrite (_save_diagnostics).
        self._prior_copied = False

    if not _SB3_AVAILABLE:

        def init_callback(self, model) -> None:
            """Minimal stand-in for ``BaseCallback.init_callback`` when SB3 is absent."""
            self.model = model
            self.logger = getattr(model, "logger", None)  # type: ignore[misc,assignment]
            self.training_env = getattr(model, "get_env", lambda: None)()  # type: ignore[misc,assignment]

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            self._rollout_samples += 1
            stance_info = with_stance_diagnostics(with_terminal_reward(info))
            if "reward_total" in info:
                stance_info.setdefault("reward_termination", 0.0)
            for key in self.REWARD_KEYS + self.INFO_KEYS:
                if key in stance_info:
                    self._step_infos[key].append(float(stance_info[key]))
            for key in self.COMMAND_TRACKING_KEYS:
                if key in info:
                    self._step_command[key].append(float(info[key]))
            if "termination_reason" in info:
                self._rollout_terminations[info["termination_reason"]] += 1
        if self.record_rollout_counts:
            dones = self.locals.get("dones")
            if dones is not None and _np is not None:
                self._rollout_episodes += int(_np.count_nonzero(dones))
        # Accumulate the actions taken this step. self.locals["actions"] is
        # populated by both the on-policy (PPO) and off-policy (SAC) collection
        # loops, so this works uniformly for both algorithms.
        actions = self.locals.get("actions")
        if actions is not None and _np is not None:
            taken = _np.asarray(actions, dtype=float)
            self._step_actions.append(taken.reshape(-1))
            if taken.ndim >= 1 and taken.shape[-1] > 0:
                rows = taken.reshape(-1, taken.shape[-1])
                self._step_action_rows.append(rows)
                # PPO's Gaussian sample is available alongside clipped_actions.
                # SAC supplies only the bounded command. Never infer a latent
                # action for it or count a VecEnv reset as a change.
                prev = self._previous_policy_actions
                policy = getattr(self.model, "policy", None)
                if "clipped_actions" in self.locals and not getattr(policy, "squash_output", False):
                    if prev is not None and prev.shape == rows.shape:
                        for index, info in enumerate(self.locals.get("infos", [])):
                            if "clipped_action_delta" in info and index < len(rows):
                                self._step_infos["policy_action_delta"].append(
                                    float(_np.sum((rows[index] - prev[index]) ** 2))
                                )
                    self._previous_policy_actions = rows.copy()
                else:
                    self._previous_policy_actions = None
        else:
            self._previous_policy_actions = None
        return True

    def _on_rollout_end(self) -> None:
        # Log and save the same per-step contributions. In a stand/cruise
        # mixture an optional term can be present for only a few env steps.
        # A previously active term also contributes zero on an all-cruise
        # rollout. A component never seen in this stage stays unmeasured.
        falls = sum(count for cause, count in self._rollout_terminations.items() if is_fall_cause(cause))
        if self._step_infos["action_dim"]:
            for key in ACTION_CHANGES:
                self._step_infos[f"{key}_count"].append(len(self._step_infos[key]))
        means = {}
        for key, values in self._step_infos.items():
            history = self._history_rewards.get(key)
            if (
                history is not None
                and key != "reward_total"
                and self._rollout_samples
                and (values or (history and math.isfinite(history[-1])))
            ):
                means[key] = float(_np.sum(values)) / self._rollout_samples
            else:
                means[key] = _safe_mean(values)
            if values or math.isfinite(means[key]):
                self.logger.record(f"diagnostics/{key}", _sanitize(means[key]))
        for key, values in self._step_command.items():
            # Unlike a tracking error, the reward is an additive contribution
            # and has the same denominator as the raw total.
            means[key] = (
                float(_np.sum(values)) / self._rollout_samples
                if key == "reward_tracking" and values and self._rollout_samples
                else _safe_mean(values)
            )
            if values:
                self._command_tracking_seen = True
                self.logger.record(f"diagnostics/{key}", _sanitize(means[key]))

        # Even a rollout that emitted no sensor channels advances the
        # training clock and can contribute episode counts and an update.
        if self._rollout_samples or any(self._step_infos[k] for k in self.INFO_KEYS):
            self._history_timesteps.append(self.num_timesteps)
            for key in self.INFO_KEYS:
                self._history[key].append(means[key])
            for key in self.REWARD_KEYS:
                self._history_rewards[key].append(means[key])
            for key in self.COMMAND_TRACKING_KEYS:
                self._history_command[key].append(means[key])
            # Track heading alignment std to distinguish spinning from stable heading
            heading_vals = self._step_infos.get("heading_alignment", [])
            self._history_heading_std.append(float(_np.std(heading_vals)) if len(heading_vals) > 1 else float("nan"))
            if self.record_rollout_counts:
                # Aligned with _history_timesteps, appended in this same branch.
                self._history_rollout_episodes.append(self._rollout_episodes)
                self._history_rollout_falls.append(int(falls))

        self._step_infos = {k: [] for k in self.REWARD_KEYS + self.INFO_KEYS}
        self._rollout_samples = 0
        self._step_command = {k: [] for k in self.COMMAND_TRACKING_KEYS}
        if self.record_rollout_counts and getattr(self, "logger", None) is not None:
            # TensorBoard only: SB3's logger prints every recorded key at each dump.
            self.logger.record("terminations/rollout_episodes", self._rollout_episodes, exclude=("stdout", "log"))
            self.logger.record("terminations/rollout_falls", int(falls), exclude=("stdout", "log"))
        self._rollout_episodes = 0

        total_terminations = sum(self._rollout_terminations.values())
        if total_terminations > 0:
            self._history_term_timesteps.append(self.num_timesteps)
            n_term_points = len(self._history_term_timesteps)
            for reason, count in self._rollout_terminations.items():
                frac = count / total_terminations
                self.logger.record(f"terminations/{reason}", _sanitize(frac))
                # Back-fill newly-seen reasons with 0.0 for prior rollouts so
                # every series stays aligned with term_timesteps (otherwise
                # plots shift whenever a reason skips a rollout).
                series = self._history_terminations.setdefault(reason, [0.0] * (n_term_points - 1))
                series.append(frac)
            # Reasons absent from THIS rollout get an explicit 0.0
            for _reason, series in self._history_terminations.items():
                if len(series) < n_term_points:
                    series.append(0.0)
            if self.record_rollout_counts:
                # The counts behind those fractions, on the same clock and back-filled the same way.
                for reason, count in self._rollout_terminations.items():
                    self._history_rollout_term_counts.setdefault(reason, [0] * (n_term_points - 1)).append(int(count))
                for series_counts in self._history_rollout_term_counts.values():
                    if len(series_counts) < n_term_points:
                        series_counts.append(0)
            self.logger.record("terminations/total_count", total_terminations)
        self._rollout_terminations.clear()

        if hasattr(self.model, "rollout_buffer") and self.model.rollout_buffer.observations is not None:
            obs = self.model.rollout_buffer.observations
            # The policy's observation only: a critic that also reads the episode phase ([ppo] critic_phase)
            # stores it in extra trailing buffer columns, which these statistics leave out.
            width = getattr(getattr(self.model, "observation_space", None), "shape", None)
            if (
                isinstance(width, tuple)
                and len(width) == 1
                and isinstance(obs, _np.ndarray)
                and obs.ndim >= 1
                and obs.shape[-1] > width[0]
            ):
                obs = obs[..., : width[0]]
            self.logger.record("diagnostics/obs_mean", _sanitize(float(_np.mean(obs))))
            self.logger.record("diagnostics/obs_std", _sanitize(float(_np.std(obs))))
            self.logger.record("diagnostics/obs_max_abs", _sanitize(float(_np.max(_np.abs(obs)))))

        # Action statistics + saturation from the actions actually taken this
        # rollout (covers PPO and SAC alike — SAC has no rollout_buffer, so the
        # old buffer-based path logged nothing for it).  Saturation is the
        # fraction of action components pinned at the control limit, the key
        # early-warning of a degenerate bang-bang policy in continuous control.
        if self._step_actions and _np is not None:
            acts = _np.concatenate(self._step_actions)
            self.logger.record("diagnostics/action_mean", _sanitize(float(_np.mean(acts))))
            self.logger.record("diagnostics/action_std", _sanitize(float(_np.std(acts))))
            self.logger.record("diagnostics/action_abs_max", _sanitize(float(_np.max(_np.abs(acts)))))
            # Mean |action|, distinct from action_mean and action_abs_max and
            # more informative than either for a residual interface. Under
            # `home-keyframe-residual/v1` the zero-action statue is exactly
            # `action = 0`, so this is the direct distance from it: signs
            # cancel in action_mean (it sits near 0 even for a large-magnitude
            # policy) and action_abs_max is dominated by whichever joint is
            # most saturated. It separates the two ways an entropy collapse
            # can end -- std falls and the mean settles ON the statue, versus
            # std falls and the mean settles on some other committed pose --
            # which look identical in algo_std alone and mean opposite things.
            abs_mean = float(_np.mean(_np.abs(acts)))
            self.logger.record("diagnostics/action_abs_mean", _sanitize(abs_mean))
            # "raw_" because diagnostics/action_saturation is taken: the env's
            # INFO_KEYS entry of that name (the ramp fraction behind
            # reward_action_saturation, measured on the command the plant
            # integrates -- or, on the T. rex hold and recover stages since D-D27
            # (action_penalty_source = "raw"), on the policy's own clipped
            # command) is recorded at the top of this method, and recording
            # this one under the same key silently overwrote it every rollout.
            # This one reads self.locals["actions"] — SB3's pre-clip, pre-filter
            # Gaussian sample — at the hard SATURATION_ABS (0.99) threshold, so the two disagree
            # by construction.
            saturation = float(_np.mean(_np.abs(acts) >= self.action_saturation_threshold))
            self.logger.record("diagnostics/raw_action_saturation", _sanitize(saturation))
            # Persisted alongside the rollout series so post-hoc analysis sees
            # it without TensorBoard. Aligned to _history_timesteps, which is
            # appended in the same rollout-end pass.
            self._history_action_abs_mean.append(abs_mean)
            self._history_action_std.append(float(_np.std(acts)))
            high, low = self._saturated_shares_by_sign()
            self._history_action_saturated_high.append(high)
            self._history_action_saturated_low.append(low)
        self._step_actions = []
        self._step_action_rows = []

        # SB3 trains *after* this callback. Keep the completed rollout's
        # clock until the first callback after train() returns.
        updates = getattr(self.model, "_n_updates", None)
        self._pending_update = (self.num_timesteps, updates if isinstance(updates, int) else None)

        env = self.training_env
        if hasattr(env, "obs_rms"):
            self.logger.record("diagnostics/vecnorm_obs_var_mean", _sanitize(float(_np.mean(env.obs_rms.var))))
        if hasattr(env, "ret_rms"):
            self.logger.record("diagnostics/vecnorm_ret_var", _sanitize(float(_np.mean(env.ret_rms.var))))

        # Persist once per rollout-end, throttled: _save_diagnostics rewrites
        # the ENTIRE accumulated history, and SAC fires on_rollout_end every
        # train_freq steps (~hundreds of times more often than PPO), which
        # made per-event saves O(n^2) I/O on a growing file — brutal on GCS
        # FUSE mounts.  A final flush happens in _on_training_end.
        import time as _time

        now = _time.monotonic()
        if self._last_save_time is None or now - self._last_save_time >= self.save_interval_seconds:
            self._last_save_time = now
            self._save_diagnostics()

    def _on_training_start(self) -> None:
        # A periodic checkpoint is taken inside collection, before the
        # update at that very same step. A final checkpoint can include it.
        # The restored optimizer counter resolves which history to resume.
        previous = self._history_algo.get("n_updates")
        loaded = getattr(self.model, "_n_updates", None)
        if (
            previous
            and isinstance(loaded, int)
            and self._history_algo_timesteps[-1] == self.num_timesteps
            and previous[-1] > loaded
        ):
            self._history_algo_timesteps.pop()
            for series in self._history_algo.values():
                series.pop()

    def _on_rollout_start(self) -> None:
        self._capture_update()

    def _on_training_end(self) -> None:
        """The final train() has no following rollout. Capture it before flushing."""
        self._capture_update()
        self._save_diagnostics()

    def _capture_update(self) -> None:
        """Consume each completed rollout once, excluding e.g. SAC warm-up without training."""
        if self._pending_update is None:
            return
        step, before = self._pending_update
        self._pending_update = None
        if before is not None and self.model._n_updates <= before:
            return
        self._record_algo_metrics(step)

    def _collect_algo_metrics(self) -> dict:
        """Snapshot SB3's algorithm-specific ``train/*`` metrics.

        SB3 PPO writes ``train/clip_fraction``, ``train/approx_kl``,
        ``train/explained_variance``, ``train/entropy_loss`` … and SAC writes
        ``train/critic_loss``, ``train/actor_loss``, ``train/ent_coef`` … into
        the logger's ``name_to_value`` dict during ``train()``. Read them
        before another iteration can clear the logger.

        Returns the ``train/``-prefixed keys (prefix stripped) that currently
        hold a finite scalar.  Empty when the logger is unavailable (before the
        first update, or under a test mock where ``name_to_value`` is not a
        real dict).
        """
        logger_obj = getattr(self.model, "logger", None)
        name_to_value = getattr(logger_obj, "name_to_value", None)
        if not isinstance(name_to_value, dict):
            return {}
        out: dict[str, float] = {}
        for key, value in name_to_value.items():
            if not isinstance(key, str) or not key.startswith("train/"):
                continue
            # Skip bools (isinstance(True, int) is True) and anything that is
            # not a real scalar.  float() coerces numpy float32/float64 scalars,
            # which SB3 commonly stores, while rejecting strings/arrays/None.
            if isinstance(value, bool):
                continue
            try:
                fval = float(value)
            except (TypeError, ValueError):
                continue
            if _np is not None and not _np.isfinite(fval):
                continue
            out[key[len("train/") :]] = fval
        return out

    def _record_algo_metrics(self, step: int) -> None:
        """Append a snapshot at the step that fed the optimizer, including PPO's clipped gradient norm."""
        metrics = self._collect_algo_metrics()
        # SAC runs several separate optimizers, so one global norm is meaningless.
        if hasattr(self.model, "rollout_buffer") and hasattr(self.model, "policy"):
            try:
                gn = _global_grad_norm(self.model.policy.parameters())
                if gn is not None and math.isfinite(gn):
                    self.logger.record("diagnostics/grad_norm", gn)
                    metrics["grad_norm"] = gn
            except (TypeError, AttributeError):
                logger.debug("grad_norm logging skipped (parameters unavailable)", exc_info=True)
        if not metrics:
            return
        # On a resume, preserved rows from a pre-fix session read NaN here.
        # Their recorded clocks cannot safely be reconstructed from gaps.
        metrics["post_update"] = 1.0
        self._history_algo_timesteps.append(step)
        n = len(self._history_algo_timesteps)
        # Back-fill any newly-seen key with NaN for prior rollouts so every
        # series stays length-aligned with algo_timesteps.
        for key in metrics:
            if key not in self._history_algo:
                self._history_algo[key] = [float("nan")] * (n - 1)
        for key, series in self._history_algo.items():
            series.append(float(metrics[key]) if key in metrics else float("nan"))

    def seed_prior_diagnostics(self, path: "str | Path", *, max_timesteps: int | None = None) -> int:
        """Continue a prior session's ``diagnostics.npz``: keep its rows at or before *max_timesteps*.

        ``seed_resume_eval_state`` calls this before ``learn()`` with the file
        beside the evaluation record it seeds from.  A same-stage
        continuation keeps the checkpoint's step counter, so the prior rows
        and this session's share one axis and the next save rewrites the
        whole stage's history, not this session's alone.  Each clock
        (``timesteps``, ``term_timesteps``, ``algo_timesteps``) keeps its
        own rows up to the resumed step: later rows were recorded by the
        policy the resume discards (the copy :meth:`_save_diagnostics` sets
        aside keeps them).  A series this session records that the prior
        file lacks, or holds misaligned or non-numeric, reads NaN on the
        seeded rows, as a newly seen algorithm metric does; a count series
        (``rollout_episodes``, ``rollout_falls``,
        ``rollout_term_count_<reason>``) keeps integers only while every
        kept row is finite, so a file a seeded session wrote, NaN rows
        included, seeds again.  A series the prior file holds that this
        session does not record is left out of the rewrite (the copy keeps
        it).  A missing or unreadable file, or one whose clocks are not
        finite numbers, seeds nothing and leaves the callback as it was.
        Returns the rows kept on the ``timesteps`` clock.
        """
        source = Path(path)
        if _np is None or not source.is_file():
            return 0
        try:
            with _np.load(source, allow_pickle=False) as data:
                arrays = {key: _np.asarray(data[key]) for key in data.files}
            state = self._prior_diagnostics_state(arrays, max_timesteps)
        except Exception:
            logger.warning(
                "Resume: could not read %s; the rollout diagnostics start with this session's rows.",
                source,
                exc_info=True,
            )
            return 0
        for name, value in state.items():
            setattr(self, name, value)
        keep = len(state["_history_timesteps"])
        length = len(arrays.get("timesteps", ()))
        logger.info(
            "Resume: continued %s with %d rollout row(s) at or before step %s (%d of its rows dropped).",
            source,
            keep,
            "the end" if max_timesteps is None else f"{max_timesteps:,}",
            length - keep,
        )
        return keep

    def _saturated_shares_by_sign(self) -> tuple[Any, Any]:
        """This rollout's per-actuator shares of sampled actions at ``>= +threshold`` and ``<= -threshold``.

        ``gait.reductions.saturated_steps`` (the gate's indicator, at :attr:`action_saturation_threshold`) split by
        the sample's sign, over every sample of the rollout (PPO: the buffer's n_steps x n_envs; SAC: one
        ``train_freq`` block).  The samples are SB3's ``self.locals["actions"]``: under PPO the Gaussian sample
        before the clip, under SAC the tanh-squashed sample (always in bounds, so "pre-clip" does not apply).
        ``(None, None)`` when the rows cannot be stacked (no samples, or widths that differ); NaN rows when a sample
        is not finite.
        """
        rows = self._step_action_rows
        if not rows or len({row.shape[-1] for row in rows}) != 1:
            return None, None
        from environments.shared.gait.reductions import saturated_steps

        stacked = _np.concatenate(rows)
        mask = saturated_steps(stacked, self.action_saturation_threshold)
        if mask is None:
            nan = _np.full(stacked.shape[-1], _np.nan)
            return nan, nan.copy()
        return (mask & (stacked > 0)).mean(axis=0), (mask & (stacked < 0)).mean(axis=0)

    def _prior_diagnostics_state(self, arrays: dict, max_timesteps: int | None) -> dict[str, Any]:
        """The history attributes :meth:`seed_prior_diagnostics` sets from a prior file's *arrays*.

        Built whole before any attribute is set, so a file that fails part way seeds nothing.  Raises
        ``ValueError`` on a clock that is not a one-dimensional array of finite numbers.
        """

        def numeric(name: str) -> Any:
            values = arrays.get(name)
            if values is None or values.ndim != 1 or values.dtype.kind not in "biuf":
                return None
            return values

        def clock(name: str) -> tuple[list[int], int]:
            values = numeric(name)
            if values is None:
                return [], 0
            if not _np.isfinite(values).all():
                raise ValueError(f"the {name} clock holds a non-finite step")
            steps = [int(value) for value in values]
            keep = len(steps) if max_timesteps is None else sum(1 for value in steps if value <= max_timesteps)
            return steps[:keep], len(steps)

        def series(name: str, length: int, keep: int, *, whole: bool = False) -> list:
            values = numeric(name)
            if values is None or len(values) != length:
                return [float("nan")] * keep
            kept = values[:keep]
            # A count reads as integers only while every kept row is known; a seeded file's NaN rows stay NaN.
            if whole and _np.isfinite(kept).all():
                return [int(value) for value in kept]
            return [float(value) for value in kept]

        state: dict[str, Any] = {}
        steps, length = clock("timesteps")
        keep = len(steps)
        state["_history_timesteps"] = steps
        state["_history"] = {key: series(key, length, keep) for key in self.INFO_KEYS}
        state["_history_rewards"] = {key: series(key, length, keep) for key in self.REWARD_KEYS}
        # The live command's tracking series (aligned with timesteps), so a resumed live stage's rewrite keeps
        # the prior rows; _save_diagnostics still writes them only once this session's env has emitted one.
        state["_history_command"] = {key: series(key, length, keep) for key in self.COMMAND_TRACKING_KEYS}
        state["_history_heading_std"] = series("heading_alignment_std", length, keep)
        state["_history_action_abs_mean"] = series("action_abs_mean", length, keep)
        state["_history_action_std"] = series("action_std", length, keep)

        def matrix(name: str) -> list:
            # A per-actuator series is 2-D (rows aligned with timesteps); one the file lacks keeps its rows unknown.
            values = arrays.get(name)
            if values is None or values.ndim != 2 or len(values) != length or values.dtype.kind not in "biuf":
                return [None] * keep
            return [_np.asarray(row, dtype=float) for row in values[:keep]]

        state["_history_action_saturated_high"] = matrix(SATURATED_HIGH_KEY)
        state["_history_action_saturated_low"] = matrix(SATURATED_LOW_KEY)
        if self.record_rollout_counts:
            state["_history_rollout_episodes"] = series("rollout_episodes", length, keep, whole=True)
            state["_history_rollout_falls"] = series("rollout_falls", length, keep, whole=True)

        term_steps, term_length = clock("term_timesteps")
        term_keep = len(term_steps)
        state["_history_term_timesteps"] = term_steps
        reasons = [key.removeprefix("term_") for key in termination_fraction_keys(arrays)]
        state["_history_terminations"] = {
            reason: series(f"term_{reason}", term_length, term_keep) for reason in reasons if term_keep
        }
        if self.record_rollout_counts:
            # A reason the prior file counted nothing for reads NaN, not 0: its rows are unknown, not empty.
            state["_history_rollout_term_counts"] = {
                reason: series(f"rollout_term_count_{reason}", term_length, term_keep, whole=True)
                for reason in state["_history_terminations"]
            }

        algo_steps, algo_length = clock("algo_timesteps")
        algo_keep = len(algo_steps)
        state["_history_algo_timesteps"] = algo_steps
        state["_history_algo"] = {
            key[len("algo_") :]: series(key, algo_length, algo_keep)
            for key in arrays
            if key.startswith("algo_") and key != "algo_timesteps" and algo_keep
        }
        return state

    def _save_diagnostics(self) -> None:
        """Persist accumulated diagnostics to an npz file in the stage dir.

        The session's first rewrite of a ``diagnostics.npz`` already there (a
        resume into the directory it continues, seeded or not) copies that
        file aside first, as ``diagnostics.prior_<UTC>.npz`` beside it; the
        file is never deleted.  A copy that fails skips this rewrite with a
        warning, so the prior file stays, and the next save tries again.
        """
        if self._log_dir is None:
            return
        if not self._prior_copied:
            target = self._log_dir / "diagnostics.npz"
            if target.is_file():
                from datetime import datetime, timezone

                from .file_io import atomic_copy

                stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                aside = self._log_dir / f"diagnostics.prior_{stamp}.npz"
                try:
                    atomic_copy(target, aside)
                except Exception:
                    logger.warning(
                        "Could not copy %s aside to %s; it is not rewritten until the copy succeeds.",
                        target,
                        aside,
                        exc_info=True,
                    )
                    return
                logger.info("Copied the prior session's %s aside to %s before rewriting it.", target, aside.name)
            self._prior_copied = True
        save_dict = {"timesteps": _np.array(self._history_timesteps)}
        for key in self.INFO_KEYS:
            save_dict[key] = _np.array(self._history[key])
        for key in self.REWARD_KEYS:
            arr = self._history_rewards[key]
            if len(arr) == len(self._history_timesteps):
                save_dict[key] = _np.array(arr)
        if len(self._history_heading_std) == len(self._history_timesteps):
            save_dict["heading_alignment_std"] = _np.array(self._history_heading_std)
        if self._command_tracking_seen:
            # Only a run whose env emitted a tracking key (a live command stage); NaN for a rollout without one.
            for key in self.COMMAND_TRACKING_KEYS:
                series = self._history_command[key]
                if len(series) == len(self._history_timesteps):
                    save_dict[key] = _np.array(series)
        for name, series in (
            ("action_abs_mean", self._history_action_abs_mean),
            ("action_std", self._history_action_std),
        ):
            # Length-guarded like every other optional series here: a rollout
            # that collected no actions appends nothing, so the two clocks can
            # legitimately diverge and a mismatched array would silently
            # mis-align against `timesteps`.
            if len(series) == len(self._history_timesteps):
                save_dict[name] = _np.array(series)
        for name, rows in (
            (SATURATED_HIGH_KEY, self._history_action_saturated_high),
            (SATURATED_LOW_KEY, self._history_action_saturated_low),
        ):
            # 2-D, (rollouts, actuators): written only once some row is known, every row the same width, and the
            # rows aligned with timesteps like the series above; an unknown row (a resumed file's) reads NaN.
            widths = {len(row) for row in rows if row is not None}
            if len(rows) == len(self._history_timesteps) and len(widths) == 1:
                width = widths.pop()
                save_dict[name] = _np.array([_np.full(width, _np.nan) if row is None else row for row in rows])
        for name, counts in (
            ("rollout_episodes", self._history_rollout_episodes),
            ("rollout_falls", self._history_rollout_falls),
        ):
            # Empty when record_rollout_counts is off: the length guard then leaves them out.
            if counts and len(counts) == len(self._history_timesteps):
                save_dict[name] = _np.array(counts)
        if self._history_term_timesteps:
            save_dict["term_timesteps"] = _np.array(self._history_term_timesteps)
            for reason, fracs in self._history_terminations.items():
                save_dict[f"term_{reason}"] = _np.array(fracs)
            # Not ``term_count_<reason>``: every ``term_`` key is read as a termination fraction.
            for reason, counts in self._history_rollout_term_counts.items():
                if len(counts) == len(self._history_term_timesteps):
                    save_dict[f"rollout_term_count_{reason}"] = _np.array(counts)
        if self._history_algo_timesteps:
            save_dict["algo_timesteps"] = _np.array(self._history_algo_timesteps)
            for key, series in self._history_algo.items():
                if len(series) == len(self._history_algo_timesteps):
                    save_dict[f"algo_{key}"] = _np.array(series)
        # Atomic write: diagnostics.npz is rewritten on every save and often
        # lives on a Drive/GCS FUSE mount where an in-place rewrite can be
        # left truncated if the runtime dies mid-flush.
        from .file_io import atomic_savez

        atomic_savez(self._log_dir / "diagnostics.npz", **save_dict)

"""Stage-aware Stable-Baselines3 evaluation diagnostics.

The rollout diagnostics in :mod:`environments.shared.diagnostics` describe
what the training workers are doing.  Plateau decisions belong here instead:
they use deterministic evaluation episodes and the same configured metrics
that define each curriculum stage.

Touch shares (report-only, under :attr:`StageAwareEvalCallback.report_extensions`)
-----------------------------------------------------------------------------------
On a model whose feet have a touch layout
(:class:`~environments.shared.rollout_ledger.TouchLayout`: one touch sensor
on the foot's pad and at least one on a hinged digit, the T. rex and the
Velociraptor), every evaluation episode gets the training ledger's touch
shares, with no recorder (the Velociraptor's evaluation runs none):

* ``eval_episodes.csv``: ``<label>_touch_share_<stem>`` per sensor of each
  such foot (``pad``, then each digit's stem, ``toe_d3``), then
  ``<label>_touch_share_digits``: the sensor's sum of post-step touch
  readings over the post-settle window (the steps at or after
  ``settle_steps``, the terminal reading excluded: at ``done`` the VecEnv
  has already reset, so its data is the next episode's) over the sum of all
  the foot's sensors over the same window, and the digits' sum likewise.
  Dimensionless, in [0, 1], with no sign; NaN when the window is empty, the
  foot's sum is not positive or the sensors could not be read.  The columns
  follow the body columns and come before the ``live_`` fall-side and spawn
  columns (:data:`LIVE_SIDE_COLUMNS`, the next section), which are last.
* ``gate_progress.npz``, per evaluation, over the episodes whose cause is
  ``truncated`` (they reached the horizon): ``touch_pad_share_<label>_median``
  (each foot's median pad share, over the episodes whose ``pad`` share is
  finite on that foot), then, over the episodes whose ``pad`` share is
  finite on every such foot, ``touch_pad_share_lighter_median`` and
  ``touch_pad_share_lighter_min`` (per episode the smallest pad share over
  the feet, then its median and its least value over the episodes),
  ``touch_pad_share_abs_r_minus_l_median`` (only for feet labelled ``r``
  and ``l``: the median of ``|r - l|`` of the pad shares) and
  ``touch_pad_share_episodes`` (the count of those episodes, behind the
  cross-foot keys; ``termination_truncated`` less it is the number of
  horizon episodes with a foot unmeasured).  A foot's median is NaN when no
  episode is measured on it, and the cross-foot keys when none is measured
  on every foot (the count is then 0); every key, the count too, is NaN for
  an evaluation whose shares or causes were not captured.  The key
  set is fixed by the feet, so every evaluation of a run carries it; none
  ends in a per-foot rail suffix or starts with a foot label, and no gate,
  plateau statistic or watch reads them.

Fall side and spawn (report-only, under :attr:`StageAwareEvalCallback.report_extensions`)
-----------------------------------------------------------------------------------------
On every model the callback can describe (any in-process evaluation env;
no recorder, so the Velociraptor's and the Brachiosaurus's evaluations have
them too), every evaluation episode gets the training ledger's fall-side
and spawn columns (``rollout_ledger``: the same definitions and code),
each named with :data:`LIVE_COLUMN_PREFIX` before it, written to
``eval_episodes.csv`` as the last columns, after the touch shares
(:data:`LIVE_SIDE_COLUMNS`):

* ``live_root_roll_mean_deg`` and ``live_root_roll_last_deg``: the root's
  roll, ``asin(R[2, 1])`` of its rotation, degrees, + left side up; the
  mean over the post-settle window (the post-step readings at or after
  ``settle_steps``, the terminal one excluded: at ``done`` the VecEnv has
  already reset) and the last reading before the end;
* ``live_com_lateral_mean_m`` and ``live_com_lateral_last_m``: the whole
  animal's centre of mass (``subtree_com`` of the root) less the mean of
  the feet's reference sites, along the heading frame's leftward axis
  ``(-forward_y, forward_x)``, m, + toward the animal's left; the window
  mean and the last reading;
* ``live_spawn_root_vel_fore_aft_mps`` and
  ``live_spawn_root_vel_lateral_mps``: the root free joint's horizontal
  linear velocity (``qvel[0:2]`` of its dofs, world axes) in the state the
  reset that started the episode left, in that state's heading frame, m/s,
  + forward and + toward the animal's left.  SB3's ``evaluate_policy``
  resets the evaluation env itself before its first step, which no
  callback sees, so each sub-env's FIRST episode of every evaluation reads
  NaN here; every later episode of the sub-env carries the spawn read at
  the ``done`` that reset into it (the VecEnv's auto-reset: its data is
  then the next episode's reset state, read only while the env's
  ``_step_count`` is 0).  With one evaluation sub-env, episode 0 of each
  evaluation reads NaN and every other episode carries its spawn.

The means read NaN when the window is empty, the ``_last`` columns when no
reading was taken, and every column when the env could not be read (logged
once).  Per step it copies ``subtree_com`` and ``xquat`` of the root and
the feet's reference sites of each sub-env; the frames and reductions run
once per episode.  The prefix is the collision rule: no other column of
the ledger starts with ``live_``, so none of these ever takes the name of
a recorder-gated column (the body group's ``root_roll_mean_deg`` on a
box-soled model, whose window also holds the terminal reading).  None ends
in a per-foot rail suffix or starts with a foot label.  They are
ledger-only: nothing publishes them to the plateau callback, so they never
reach ``gate_progress.npz``, a gate, a plateau statistic or a watch.

Achieved leg angles (report-only, under :attr:`StageAwareEvalCallback.report_extensions`)
------------------------------------------------------------------------------------------
On every model the callback can describe (any in-process evaluation env; no
recorder, so the Velociraptor's and the Brachiosaurus's evaluations have
them too), ``gate_progress.npz`` gets, per evaluation, the achieved
counterpart of the commanded ``leg_dc_*`` keys, read off ``qpos``
(:func:`achieved_leg_joints`): for every left/right foot pair (the feet
whose labels differ only in the side letter, as :func:`sagittal_leg_dc_pairs`
pairs them) and every joint of :data:`LEG_ACHIEVED_JOINTS` (``hip_pitch``,
``hip_roll``, ``knee``, ``ankle``; a side's hinge is ``<prefix>_<joint>``,
the prefix of its foot's reference site, ``r_hip_roll``):

* ``leg_achieved_<left>_<right>_mean_<joint>_deg``, ``(left + right) / 2``,
  and ``leg_achieved_<left>_minus_<right>_<joint>_deg``, ``left - right``
  (``leg_achieved_l_r_mean_ankle_deg`` and ``leg_achieved_l_minus_r_ankle_deg``
  on a biped), where a side's value is the mean of its hinge's signed offset
  from its angle in the model's ``home`` keyframe (``qpos0`` without one),
  ``sign * (q - q_home)``, in degrees, over the post-step readings at or
  after ``settle_steps`` of every episode of the evaluation, pooled (the
  terminal reading excluded: at ``done`` the VecEnv has already reset).
  The action DC behind ``leg_dc_*`` pools the actions of the same steps of
  the same episodes, plus each episode's terminal step, whose post-step
  state is the next episode's reset.
* The signs make a mirror-symmetric posture read the same on both sides,
  so its left-minus-right is 0 on every model, as ``leg_dc_*`` reads it: a
  hip pitch, knee or ankle hinge is signed by its axis along the leftward
  axis at home (:class:`SagittalLegPair`'s sign: + is a rotation about the
  leftward axis by the right-hand rule, which swings the segment hanging
  below the hinge backward); a hip roll hinge so that + is abduction (the
  hinge swings the foot away from the body's midline), the sign of the
  ledger's ``<foot>_hip_roll_mean_deg``
  (:mod:`~environments.shared.gait.posture_telemetry`: ``axis x (foot site
  - anchor)`` along the side's outward direction).  So the hip roll's mean
  is the stance's widening, and its left-minus-right is negative when both
  feet swing toward the animal's right (the left leg adducted, the right
  one abducted): the Velociraptor's hip roll axes both point forward, so
  both raw angles below home read a negative left-minus-right and a mean
  near 0.  The leftward axis is the horizontal direction from the right
  foot's reference site to the left one's at home, on a scratch ``MjData``.
* NaN: on every evaluation for a joint the model lacks on either side (no
  ``<prefix>_<joint>`` hinge, or one more than about 45 degrees off the axis
  it should turn about: :data:`SAGITTAL_AXIS_MIN_LATERAL` of the leftward
  axis for a sagittal hinge, the posture telemetry's ``AXIS_MIN_ALIGNMENT``
  of the swing for a hip roll); and for every key on an evaluation with no
  post-settle reading (every episode ended inside the settle window), whose
  reads failed (logged once; a failed read costs its episode) or that a
  resume seeded from a file without the keys.

Per post-settle step it copies the readable hinges' ``qpos`` entries of
each sub-env; the signs and the reduction run once per episode.  The key
set is fixed by the feet: eight keys per left/right foot pair on every
evaluation of a run, none on a model without a pair or that the callback
cannot describe.  The prefix :data:`LEG_ACHIEVED_PREFIX` is neither
``leg_dc_`` nor the recorder's ``leg_q_`` (``gait.balance_telemetry``:
per-episode window means averaged over the full-horizon episodes, on
box-soled models only, without the hip roll), so no reader of those
families takes one up; none starts with a foot label or ends in a per-foot
rail suffix.  They go to ``gate_progress.npz`` only (not TensorBoard, not
the ledger), and no gate, plateau statistic, handoff choice, watch or
certificate reads them.

Evaluation timing (report-only, under :attr:`StageAwareEvalCallback.report_extensions`)
----------------------------------------------------------------------------------------
Every ``gate_progress.npz`` row also carries :data:`EVAL_TIMING_KEYS`:

* ``eval_seconds``: the evaluation's wall-clock duration (``time.perf_counter``),
  in seconds, from the start of the evaluation's step (before the
  evaluation env is reseeded and the recorders attached) to the end of the
  capture callback's publishes: SB3's ``evaluate_policy`` and its saves of
  ``evaluations.npz`` and ``best_model``, and every reduction and ledger row
  of this module (a ledger flush on the checkpoint cadence aside).
* ``wall_time_s``: the seconds from this session's training start (the
  capture callback's ``on_training_start``, which ``learn()`` calls once it
  has set the run up) to the end of the evaluation (``time.monotonic``).
  The clock restarts with every session: a resumed run's seeded rows keep
  the prior session's values, and the series drops at the first row of each
  session.  Between two rows of one session, the difference of
  ``wall_time_s`` less the later row's ``eval_seconds`` is the time between
  the two evaluations spent outside the timed span: training plus every
  callback's work after the earlier evaluation's publishes (the capture
  callback's ledger flush on the checkpoint cadence, the plateau callback's
  ``gate_progress.npz`` write, the curriculum's supplementary evaluation,
  checkpoint saves and the watches), so it overstates the training time
  alone.

Both read NaN when unmeasured (no training start seen, an evaluation not
timed, a resume's seeded rows from a file without them).  They are
wall-clock: no two runs share them, so an identity check between two runs
leaves them out.  ``gate_progress.npz`` only; nothing reads them.
"""

from __future__ import annotations

import logging
import math
import time
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from .curriculum.command_evaluation import (
    EVALUATION_COMMAND_FAMILIES_KEY,
    CommandEvaluationPlan,
    info_command_family,
)
from .curriculum.manager import DEFAULT_MIN_EVAL_EPISODES
from .curriculum.stance_gate import required_duty_episodes
from .gait.stance_metrics import SATURATED_ACTUATOR_COLUMNS
from .model_id import ModelId
from .stance_diagnostics import derive_stance_info

logger = logging.getLogger(__name__)

#: The sagittal leg joints whose left-minus-right DC the plateau callback
#: records (``leg_dc_<left>_minus_<right>_<joint>_deg``): the offsets that,
#: with both feet planted, move the OTHER pad's centre of pressure (0.19-0.23
#: pad half-lengths per degree on the T. rex anatomical stance).
SAGITTAL_LEG_JOINTS: tuple[str, ...] = ("hip_pitch", "knee", "ankle")
#: The leg joints whose achieved offset from home ``gate_progress.npz`` records beside the commanded leg DC (the
#: module docstring), in key order: the sagittal ones and the hip roll, which swings the foot sideways.
LEG_ACHIEVED_JOINTS: tuple[str, ...] = ("hip_pitch", "hip_roll", "knee", "ankle")
#: The hip roll among them: signed + abduction, not along the leftward axis.
LEG_ACHIEVED_HIP_ROLL = "hip_roll"
#: The prefix of the achieved leg keys (``leg_achieved_<left>_<right>_mean_<joint>_deg``,
#: ``leg_achieved_<left>_minus_<right>_<joint>_deg``): not ``leg_dc_`` and not the recorder's ``leg_q_``.
LEG_ACHIEVED_PREFIX = "leg_achieved_"
#: ``gate_progress.npz``'s evaluation-timing keys (the module docstring), in order: wall-clock, so an identity check
#: between two runs leaves them out.
EVAL_TIMING_KEYS: tuple[str, ...] = ("eval_seconds", "wall_time_s")

#: The prefix of ``gate_progress.npz``'s per-evaluation termination-cause counts: ``termination_<cause>``
#: (``termination_truncated`` for the episodes that reached their time limit).
TERMINATION_KEY_PREFIX = "termination_"

#: The eval-episode ledger (:mod:`~environments.shared.episode_ledger`): its file, in the stage directory
#: beside ``gate_progress.npz``, and its fixed columns; the screen, saturating-actuator
#: (:data:`~environments.shared.gait.stance_metrics.SATURATED_ACTUATOR_COLUMNS`), spawn, foot, balance and force
#: columns follow, then the head posture and hip roll columns
#: (:meth:`~environments.shared.gait.posture_telemetry.PostureLayout.columns`), then the body columns (commands,
#: tail and body posture, energy, drift and slip, and the body's dynamics:
#: :meth:`~environments.shared.gait.body_telemetry.BodyLayout.columns`), then the touch-share columns (the module
#: docstring), then the fall-side and spawn columns (:data:`LIVE_SIDE_COLUMNS`), last
#: (:meth:`StageAwareEvalCallback._ledger_rows`).
EVAL_LEDGER_FILENAME = "eval_episodes.csv"
EVAL_LEDGER_FIXED_COLUMNS: tuple[str, ...] = (
    "evaluation",
    "timesteps",
    "episode",
    "env",
    "return",
    "length",
    "full_horizon",
    "cause",
)
#: The prefix of ``gate_progress.npz``'s in-training ``stance_quality/v2`` screen keys (and their TensorBoard
#: namespace, ``screen_v2/``): deliberately not the recorded-history gate's ``stance_clean_count``.
SCREEN_KEY_PREFIX = "screen_v2_"
#: The prefix of ``gate_progress.npz``'s pad touch-share keys (the module docstring): no foot label first, so no
#: reader that enumerates a foot's keys by its label takes one for a foot's.
TOUCH_PAD_SHARE_PREFIX = "touch_pad_share_"
#: The prefix of the eval-episode ledger's fall-side and spawn columns (the module docstring): no other column starts
#: with it, so none is ever a recorder-gated column's name (the body group's ``root_roll_mean_deg``).
LIVE_COLUMN_PREFIX = "live_"
#: Those columns, in order: the training ledger's ``rollout_ledger.SIDE_COLUMNS`` and ``SPAWN_COLUMNS``, each behind
#: :data:`LIVE_COLUMN_PREFIX`.
LIVE_SIDE_COLUMNS: tuple[str, ...] = tuple(
    f"{LIVE_COLUMN_PREFIX}{name}"
    for name in (
        "root_roll_mean_deg",
        "root_roll_last_deg",
        "com_lateral_mean_m",
        "com_lateral_last_m",
        "spawn_root_vel_fore_aft_mps",
        "spawn_root_vel_lateral_mps",
    )
)
#: The per-pad-foot fields the ledger keeps, in order (of the pad and roll-rail keys a foot has).
_LEDGER_FOOT_FIELDS: tuple[str, ...] = (
    "sole_cop_fore_aft",
    "sole_cop_fore_aft_gate",
    "digit_share",
    "foot_cop_fore_aft",
    "foot_cop_fore_aft_gate",
    "toe_margin_nm",
    "sole_tilt_deg",
    "sole_corner_lift_m",
)
#: The episode maxima the ledger keeps: ``(column, the per-foot field it is the maximum over the feet of)``,
#: the numbers the gate's four foot rails read.
_LEDGER_EPISODE_MAXIMA: tuple[tuple[str, str], ...] = (
    ("max_sole_cop_fore_aft", "sole_cop_fore_aft_gate"),
    ("max_foot_cop_fore_aft", "foot_cop_fore_aft_gate"),
    ("max_sole_tilt_deg", "sole_tilt_deg"),
    ("max_sole_corner_lift_m", "sole_corner_lift_m"),
)

#: A sagittal joint's axis must lie within about 45 degrees of the animal's
#: lateral axis at the home pose (``|axis . lateral| >= 0.7``) for its pair to
#: be read: the leg DC is a rotation about that axis, and a joint far off it
#: does not pitch the leg.  Every manifest model's hip pitch, knee and ankle
#: read 0.99 or more.
SAGITTAL_AXIS_MIN_LATERAL = 0.7


class SagittalLegPair(NamedTuple):
    """One left/right sagittal joint pair of the leg DC (:func:`sagittal_leg_dc_pairs`).

    ``left`` and ``right`` are actuator indices (an ``action_dc_per_actuator``
    column).  ``left_sign`` and ``right_sign`` are each joint axis's sign
    along the animal's leftward axis at the home pose, +1 or -1: ``sign *
    angle`` is then a rotation about the leftward axis by the right-hand rule
    on either side, so a mirror-symmetric posture reads the same on both and
    their difference is 0.  The compsognathus robot needs them: its left hip
    pitch axis points right and its right one left, while its knees and
    ankles both point right.
    """

    key: str
    left: int
    right: int
    left_sign: float
    right_sign: float


def _in_process_envs(vec_env: Any) -> list[Any] | None:
    """The sub-envs of an in-process VecEnv (a DummyVecEnv, through VecNormalize), or ``None``.

    The floor-truth recorder hooks the env object itself, so a
    SubprocVecEnv's envs, which live in other processes, cannot be recorded.
    """
    current = vec_env
    for _ in range(16):
        if current is None:
            return None
        envs = current.__dict__.get("envs") if hasattr(current, "__dict__") else None
        if isinstance(envs, (list, tuple)) and envs:
            return list(envs)
        current = current.__dict__.get("venv") if hasattr(current, "__dict__") else None
    return None


def sagittal_leg_dc_pairs(env: Any, morphology: Any) -> tuple[SagittalLegPair, ...]:
    """The sagittal joint pairs of every left/right foot pair: :class:`SagittalLegPair`, in foot then joint order.

    The pairs are the feet whose labels differ only in the side letter
    (``l``/``r``; ``fl``/``fr`` and ``rl``/``rr`` on a quadruped), and a
    side's joints are spelled with its reference site's prefix
    (``FOOT_SUPPORT``'s ``foot_site``: ``r_foot`` -> ``r_knee``,
    ``right_foot_touch_volume`` -> ``right_knee``), the rule
    ``stance_diagnostics._biped_side_names`` reads the leg-home columns by.

    A pair is read only when both joints are driven by a direct, unit-gear
    hinge position servo (the stance report's
    ``_is_angular_position_control``: a control value is then a joint angle
    in radians) and both axes lie within :data:`SAGITTAL_AXIS_MIN_LATERAL`
    of the lateral axis; any other joint is left out.  The lateral axis is
    the horizontal direction from the right foot's reference site to the
    left one's in the model's ``home`` keyframe (``qpos0`` without one),
    computed on a scratch ``MjData``: the env's own state is never touched.
    """
    import mujoco

    from .reporting.stance_report import _is_angular_position_control

    unwrapped = getattr(env, "unwrapped", env)
    model = unwrapped.model
    servo_of_joint: dict[str, int] = {}
    for actuator in range(int(model.nu)):
        joint_id = int(model.actuator_trnid[actuator, 0])
        if _is_angular_position_control(model, actuator, joint_id):
            servo_of_joint.setdefault(str(model.joint(joint_id).name), actuator)
    feet = {foot.label: foot for foot in morphology.feet}
    prefix = {label: str(model.site(foot.primary_site).name).split("_", 1)[0] for label, foot in feet.items()}
    data = mujoco.MjData(model)
    home = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    if home >= 0:
        mujoco.mj_resetDataKeyframe(model, data, home)
    mujoco.mj_kinematics(model, data)
    pairs: list[SagittalLegPair] = []
    for left in prefix:
        right = left[:-1] + "r"
        if not left.endswith("l") or right not in prefix:
            continue
        lateral = np.array(data.site_xpos[feet[left].primary_site] - data.site_xpos[feet[right].primary_site])
        lateral[2] = 0.0
        norm = float(np.linalg.norm(lateral))
        if not norm > 0.0:
            continue
        lateral /= norm
        for joint in SAGITTAL_LEG_JOINTS:
            left_actuator = servo_of_joint.get(f"{prefix[left]}_{joint}")
            right_actuator = servo_of_joint.get(f"{prefix[right]}_{joint}")
            if left_actuator is None or right_actuator is None:
                continue
            components = [
                float(np.dot(data.xaxis[int(model.actuator_trnid[actuator, 0])], lateral))
                for actuator in (left_actuator, right_actuator)
            ]
            if min(abs(component) for component in components) < SAGITTAL_AXIS_MIN_LATERAL:
                continue
            pairs.append(
                SagittalLegPair(
                    key=f"leg_dc_{left}_minus_{right}_{joint}_deg",
                    left=left_actuator,
                    right=right_actuator,
                    left_sign=math.copysign(1.0, components[0]),
                    right_sign=math.copysign(1.0, components[1]),
                )
            )
    return tuple(pairs)


def leg_dc_degrees(env: Any, pairs: "tuple[SagittalLegPair, ...]", action_dc: Any) -> dict[str, float]:
    """Each pair's left-minus-right commanded joint offset, in degrees, about the leftward axis.

    *action_dc* is one evaluation's per-actuator action DC
    (``action_dc_per_actuator``).  It is mapped through the env's own
    ``_scale_action`` (as the stance report probes it), less the control of
    action zero, the home control: that is the joint target offset the DC
    commands, in radians on the servos :func:`sagittal_leg_dc_pairs` keeps.
    Each side's offset is signed by its axis along the leftward axis, and the
    right one is subtracted from the left one, so a mirror-symmetric offset
    reads 0 on every model and the zero action reads exactly 0.  The DC is
    mapped, not each step's action, so under a curved map (the anatomical
    compsognathus legs' softcubic residual) this is the target of the mean
    action rather than the mean target, which differ by the curvature times
    the tremor's variance.  A DC that is empty, not finite or not one value
    per actuator gives NaN for every key.  The function reads the map and
    the model only.
    """
    out = {pair.key: float("nan") for pair in pairs}
    if not pairs:
        return out
    unwrapped = getattr(env, "unwrapped", env)
    dc = np.asarray(action_dc, dtype=np.float64).reshape(-1)
    if dc.size != int(unwrapped.model.nu) or not np.isfinite(dc).all():
        return out
    target = np.asarray(unwrapped._scale_action(dc), dtype=np.float64).reshape(-1)
    home = np.asarray(unwrapped._scale_action(np.zeros_like(dc)), dtype=np.float64).reshape(-1)
    offset = target - home
    for pair in pairs:
        out[pair.key] = math.degrees(pair.left_sign * offset[pair.left] - pair.right_sign * offset[pair.right])
    return out


def leg_dc_mean_degrees(env: Any, pairs: "tuple[SagittalLegPair, ...]", action_dc: Any) -> dict[str, float]:
    """Each pair's mirror-even commanded joint offset, ``(left + right) / 2`` in degrees about the leftward axis.

    :func:`leg_dc_degrees`'s counterpart, keyed
    ``leg_dc_<left>_<right>_mean_<joint>_deg``
    (:func:`~environments.shared.gait.balance_telemetry.mirror_even_key`):
    the part of the DC a mirror-symmetric posture holds, which the
    left-minus-right key reads as 0.  The same map, signs and NaN rule.
    """
    from .gait.balance_telemetry import mirror_even_key

    out = {mirror_even_key(pair): float("nan") for pair in pairs}
    if not pairs:
        return out
    unwrapped = getattr(env, "unwrapped", env)
    dc = np.asarray(action_dc, dtype=np.float64).reshape(-1)
    if dc.size != int(unwrapped.model.nu) or not np.isfinite(dc).all():
        return out
    target = np.asarray(unwrapped._scale_action(dc), dtype=np.float64).reshape(-1)
    home = np.asarray(unwrapped._scale_action(np.zeros_like(dc)), dtype=np.float64).reshape(-1)
    offset = target - home
    for pair in pairs:
        out[mirror_even_key(pair)] = math.degrees(
            (pair.left_sign * offset[pair.left] + pair.right_sign * offset[pair.right]) / 2.0
        )
    return out


class AchievedLegJoint(NamedTuple):
    """One left/right leg hinge pair whose achieved offset from home is read off ``qpos`` (:func:`achieved_leg_joints`).

    ``left_address`` and ``right_address`` are the hinges' ``qpos``
    addresses, -1 both when the pair cannot be read (the model lacks the
    hinge on either side, or it turns about another axis), and
    ``left_home`` and ``right_home`` their angles in the ``home`` keyframe
    (rad; NaN when unread).  ``left_sign`` and ``right_sign`` (+1 or -1; NaN
    when unread) make ``sign * (q - home)`` read the same on both sides of a
    mirror-symmetric posture: a sagittal hinge's axis sign along the
    leftward axis (:class:`SagittalLegPair`'s), a hip roll's sign of
    abduction.
    """

    left_label: str
    right_label: str
    joint: str
    left_address: int
    right_address: int
    left_sign: float
    right_sign: float
    left_home: float
    right_home: float

    @property
    def readable(self) -> bool:
        return self.left_address >= 0 and self.right_address >= 0

    @property
    def mean_key(self) -> str:
        """``leg_achieved_<left>_<right>_mean_<joint>_deg``: the mirror-even part, ``(left + right) / 2``."""
        return f"{LEG_ACHIEVED_PREFIX}{self.left_label}_{self.right_label}_mean_{self.joint}_deg"

    @property
    def difference_key(self) -> str:
        """``leg_achieved_<left>_minus_<right>_<joint>_deg``: ``left - right``, the leg DC's sign convention."""
        return f"{LEG_ACHIEVED_PREFIX}{self.left_label}_minus_{self.right_label}_{self.joint}_deg"


def achieved_leg_joints(env: Any, morphology: Any) -> tuple[AchievedLegJoint, ...]:
    """Every left/right foot pair's :data:`LEG_ACHIEVED_JOINTS`: :class:`AchievedLegJoint`, in foot then joint order.

    The pairs and the hinges' names are :func:`sagittal_leg_dc_pairs`'
    (the feet whose labels differ only in the side letter; a side's hinge
    is ``<prefix>_<joint>``, the prefix of its foot's reference site), but a
    hinge needs no actuator: its angle is read off ``qpos``.  Every pair
    gets every joint, so the key set is fixed by the feet; a joint is
    unread (-1 addresses) unless both sides have a hinge of that name that
    turns about the axis it should, at the model's ``home`` keyframe
    (``qpos0`` without one) on a scratch ``MjData`` (the env's own state is
    never touched):

    * a sagittal hinge (hip pitch, knee, ankle): its axis within
      :data:`SAGITTAL_AXIS_MIN_LATERAL` of the leftward axis, the horizontal
      direction from the right foot's reference site to the left one's;
      signed by its axis along that axis, as :func:`sagittal_leg_dc_pairs`
      signs it;
    * the hip roll: the foot's swing ``axis x (foot site - anchor)`` along
      the side's outward direction (+ leftward for the left foot, rightward
      for the right one) at least ``AXIS_MIN_ALIGNMENT`` of the swing's
      length (:mod:`~environments.shared.gait.posture_telemetry`'s rule);
      signed so that + is abduction.

    A pair whose feet coincide horizontally at home has no leftward axis:
    each of its joints is unread.
    """
    import mujoco

    from .gait.posture_telemetry import AXIS_MIN_ALIGNMENT

    unwrapped = getattr(env, "unwrapped", env)
    model = unwrapped.model
    feet = {foot.label: foot for foot in morphology.feet}
    prefix = {label: str(model.site(foot.primary_site).name).split("_", 1)[0] for label, foot in feet.items()}
    data = mujoco.MjData(model)
    home = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    if home >= 0:
        mujoco.mj_resetDataKeyframe(model, data, home)
    mujoco.mj_kinematics(model, data)
    hinge = int(mujoco.mjtJoint.mjJNT_HINGE)
    nan = float("nan")

    def side(label: str, joint_name: str, lateral: "np.ndarray | None", outward: float) -> tuple[int, float]:
        """``(qpos address, sign)`` of *label*'s hinge *joint_name*; ``(-1, nan)`` when it cannot be read."""
        joint = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix[label]}_{joint_name}"))
        if joint < 0 or int(model.jnt_type[joint]) != hinge or lateral is None:
            return -1, nan
        if joint_name == LEG_ACHIEVED_HIP_ROLL:
            site = data.site_xpos[feet[label].primary_site]
            swing = np.cross(data.xaxis[joint], site - data.xanchor[joint])
            length = float(np.linalg.norm(swing))
            along = outward * float(np.dot(swing, lateral))
            if not length > 0.0 or abs(along) < AXIS_MIN_ALIGNMENT * length:
                return -1, nan
        else:
            along = float(np.dot(data.xaxis[joint], lateral))
            if abs(along) < SAGITTAL_AXIS_MIN_LATERAL:
                return -1, nan
        return int(model.jnt_qposadr[joint]), math.copysign(1.0, along)

    joints: list[AchievedLegJoint] = []
    for left in prefix:
        right = left[:-1] + "r"
        if not left.endswith("l") or right not in prefix:
            continue
        offset = np.array(data.site_xpos[feet[left].primary_site] - data.site_xpos[feet[right].primary_site])
        offset[2] = 0.0
        norm = float(np.linalg.norm(offset))
        lateral = offset / norm if norm > 0.0 else None
        for name in LEG_ACHIEVED_JOINTS:
            left_address, left_sign = side(left, name, lateral, 1.0)
            right_address, right_sign = side(right, name, lateral, -1.0)
            if left_address < 0 or right_address < 0:
                joints.append(AchievedLegJoint(left, right, name, -1, -1, nan, nan, nan, nan))
                continue
            joints.append(
                AchievedLegJoint(
                    left,
                    right,
                    name,
                    left_address,
                    right_address,
                    left_sign,
                    right_sign,
                    float(data.qpos[left_address]),
                    float(data.qpos[right_address]),
                )
            )
    return tuple(joints)


def _screen_thresholds(curriculum_kwargs: Mapping[str, Any]) -> Any:
    """The ``stance_quality/v2`` thresholds the in-training screen judges on, or ``None``.

    The stage's own ``StanceV2Thresholds`` when it declares
    ``stance_quality/v2`` or ``stance_quality_heading/v1`` (both judge v2's
    keys); ``None`` for any other kind, and, with one warning, for a block
    the reader refuses (the run's config check refuses it first).
    """
    from .curriculum.stance_gate_v2 import STANCE_GATE_V2_KIND, StanceV2Thresholds
    from .curriculum.stance_heading_gate import STANCE_HEADING_GATE_KIND

    if curriculum_kwargs.get("gate_kind") not in (STANCE_GATE_V2_KIND, STANCE_HEADING_GATE_KIND):
        return None
    try:
        return StanceV2Thresholds.from_curriculum(curriculum_kwargs)
    except ValueError:
        logger.warning("In-training v2 screen: the stage's thresholds cannot be read; no screen.", exc_info=True)
        return None


def screen_scalar_keys(thresholds: Any) -> tuple[str, ...]:
    """``gate_progress.npz``'s screen keys for *thresholds*: fixed by the stage's declaration, not by the data.

    ``screen_v2_episodes``, ``_clean_count``, ``_clean_lcb``,
    ``_yaw0_bars_met``, ``_hop_or_fall_episodes`` (only with
    ``max_hop_or_fall_episodes`` declared), then
    ``screen_v2_fail_<criterion>_count`` per criterion the gate counts
    (``horizon``, then every declared episode criterion): the count of
    episodes failing it, NaN for a criterion the screen skips (the
    statue-relative ``min_foot_load_share_statue_ratio``, which the screen
    never judges).  The count is a suffix so that no key ends in a
    per-foot rail suffix (``..._sole_cop_fore_aft``), which the posture
    readers would take for a foot.
    """
    from .curriculum.stance_gate_v2 import EPISODE_CRITERION_KEYS, HORIZON_REASON

    keys = [f"{SCREEN_KEY_PREFIX}{name}" for name in ("episodes", "clean_count", "clean_lcb", "yaw0_bars_met")]
    if getattr(thresholds, "max_hop_or_fall_episodes", None) is not None:
        keys.append(f"{SCREEN_KEY_PREFIX}hop_or_fall_episodes")
    criteria = [HORIZON_REASON, *(key for key in EPISODE_CRITERION_KEYS if getattr(thresholds, key, None) is not None)]
    keys += [f"{SCREEN_KEY_PREFIX}fail_{criterion}_count" for criterion in criteria]
    return tuple(keys)


def touch_pad_share_keys(labels: "tuple[str, ...]") -> tuple[str, ...]:
    """``gate_progress.npz``'s pad touch-share keys for the feet *labels* (the module docstring), in order.

    Each foot's median, the lighter pad's median and least value, the median
    ``|r - l|`` when the feet include ``r`` and ``l``, then the count; none
    without a foot.
    """
    if not labels:
        return ()
    prefix = TOUCH_PAD_SHARE_PREFIX
    keys = [f"{prefix}{label}_median" for label in labels]
    keys += [f"{prefix}lighter_median", f"{prefix}lighter_min"]
    if "r" in labels and "l" in labels:
        keys.append(f"{prefix}abs_r_minus_l_median")
    keys.append(f"{prefix}episodes")
    return tuple(keys)


try:
    from stable_baselines3.common.callbacks import BaseCallback as _BaseCallback
    from stable_baselines3.common.callbacks import EvalCallback as _EvalCallback

    _SB3_AVAILABLE = True
except ImportError:
    _BaseCallback = object  # type: ignore[misc,assignment]
    _EvalCallback = object  # type: ignore[misc,assignment]
    _SB3_AVAILABLE = False


class StageAwareEvalCallback(_EvalCallback):  # type: ignore[misc]
    """SB3 ``EvalCallback`` with stage-aware velocity and duty capture.

    Stable-Baselines3 prints a success rate whenever an environment emits
    terminal ``info["is_success"]``.  The dinosaur environments keep emitting
    that standard field, but this callback never collects it: no gate kind
    reads an in-training success sample since decision D-D59 removed
    ``min_success_rate`` and ``task_success/v1`` with the hunt nodes, so the
    evaluation prints no success rate rather than a misleading ``0.00%``.  A
    model's success event (its ``SUCCESS_KEYS``) is measured by the
    post-training panels instead.

    Mean forward velocity is also captured for every evaluation episode so
    the plateau diagnostic can follow the Stage 2 locomotion gate without
    launching another evaluation pass.

    Per-episode **unsupported duty** is captured the same way, for the
    ``stance_quality/v1`` advancement gate.  It has to come from this pass
    rather than from the small supplementary evaluation: the gate's bound is
    specified at the full evaluation panel size, and reducing it to the
    10-episode supplementary sample would throw away most of the power the
    bound exists to provide.

    The duty signal is :func:`~environments.shared.stance_diagnostics.derive_stance_info`'s
    ``unsupported_duty`` at its default 0.1 N contact threshold -- deliberately
    *not* the reward's 42 N ``min_support_force``.  Every calibration point the
    gate's ceiling rests on is measured at 0.1 N: the statue's 0.000 and run
    ``20260801_021545``'s 0.319.  Switching thresholds here would silently
    shift duty upward and invalidate the 0.02 ceiling.

    Given its *model_id*, it also records **per-foot pad telemetry** for each
    evaluation episode: the floor-truth recorder
    (:class:`~environments.shared.gait.recorder.SubstepContactRecorder`) is
    attached to the evaluation env for the evaluation only -- never to the
    training envs, whose rollouts it would slow by about a third -- and each
    episode is reduced by
    :func:`~environments.shared.gait.pad_telemetry.episode_pad_telemetry`
    (each box-soled foot's signed fore-aft centre of pressure, the gate's own
    per-foot statistic, and the digits' share of the foot's load; on a foot
    that declares a support span, the whole-foot centre of pressure, its
    rocking and its moment margins; and each digit's load share and, on a
    hinged digit, where along it the load sits).  It reads
    the physics and never writes it, so the evaluation is the one an
    unrecorded callback runs, and anything that goes wrong with it costs the
    telemetry, not the run.  The model is also described once for the
    **sagittal leg DC** (:attr:`leg_dc_pairs`), and after each evaluation
    its per-actuator action DC is mapped through the env's action map into
    each pair's left-minus-right commanded joint offset, in degrees about
    the leftward axis (:func:`leg_dc_degrees`, :attr:`evaluations_leg_dc`).
    The same recorded episodes give each box sole's **roll rails**
    (:func:`~environments.shared.gait.pad_telemetry.episode_rail_telemetry`:
    its window-mean tilt and corner lift, whose maxima over the feet are the
    gate's ``max_sole_tilt_deg`` and ``max_sole_corner_lift_m``), kept with
    the pad values (:attr:`foot_rail_keys`): the pad feet, so no model
    records them without a recorder it already attaches.

    Every evaluation episode's **termination cause** is kept too
    (:attr:`evaluations_termination_causes`): the env's
    ``termination_reason`` for an episode it terminated (``"terminated"``
    when it gave none), and ``"truncated"`` for one that reached its time
    limit, read from the episode's last ``info`` as the stance report reads
    it.

    Behind one switch, :attr:`report_extensions` (on; the in-suite inertness
    proof turns it off to reproduce the callback without them), it also
    keeps, all report-only:

    * the **eval-episode ledger**, ``eval_episodes.csv`` beside
      ``gate_progress.npz`` (:mod:`~environments.shared.episode_ledger`):
      one row per evaluation episode, its outcome beside its foot, balance
      and force values, the actuator behind its
      ``max_actuator_saturation_fraction``, its head posture and hip roll
      (:mod:`~environments.shared.gait.posture_telemetry`) and its body
      columns (:mod:`~environments.shared.gait.body_telemetry`: commands,
      tail and body posture, energy, drift and slip, joint stops, centre of
      mass and centroidal momentum, base wrenches, head rate; the recorder
      also captures the head-tip and tail-tip sites and the body dynamics
      for them), rewritten on the checkpoint cadence
      (:attr:`ledger_flush_every_calls`) and at training end, or after every
      evaluation when the callback is built without that cadence;
    * the **in-training v2 screen** (:attr:`evaluations_screen_v2`): on a
      stage that declares ``stance_quality/v2``'s keys and runs the
      recorder, ``evaluate_stance_v2_gate(..., in_training=True)`` on the
      evaluation's own episodes -- the gate's bars at yaw 0 without the
      statue-relative criteria, never a verdict;
    * the **balance and force fields** (:attr:`balance_keys`,
      :mod:`~environments.shared.gait.balance_telemetry`) of each episode,
      recorded with the recorder's opt-in balance capture and kept with the
      pad values, and each evaluation's per-actuator force fraction
      (:attr:`evaluations_actuator_force_frac`);
    * the **mirror-even leg DC** beside the left-minus-right one
      (:func:`leg_dc_mean_degrees`), and the reward terms **split** into
      the full-horizon and the fallen episodes'
      (:attr:`evaluations_reward_terms_split`);
    * the **touch shares** of each foot with a touch layout
      (:attr:`touch_share_columns`, :attr:`evaluations_touch_share`; the
      module docstring): one copy of the layout's ``sensordata`` entries
      per post-settle step of each sub-env, summed per episode, with no
      recorder, so a model whose evaluation runs none (the Velociraptor)
      has them too;
    * the **fall side and spawn** of every episode on every model it can
      describe (:attr:`live_columns`, the module docstring): the root's
      roll and the lateral centre of mass over the post-settle window and
      at the last reading, from one copy of the root's ``subtree_com`` and
      ``xquat`` and the feet's reference sites per step of each sub-env,
      and the spawn's horizontal root velocity, read at the ``done`` that
      reset into the episode (NaN on each sub-env's first episode of an
      evaluation); ledger columns only, with no recorder;
    * the **achieved leg angles** beside the commanded leg DC
      (:attr:`leg_achieved_joints`, :attr:`evaluations_leg_achieved`; the
      module docstring): each left/right leg hinge's offset from home, from
      one copy of the readable hinges' ``qpos`` entries per post-settle step
      of each sub-env, pooled over the evaluation's post-settle steps as the
      action DC is, with no recorder;
    * the **evaluation timing** (:attr:`evaluations_timing`, the module
      docstring): each evaluation's wall-clock duration, and the seconds
      from the session's training start to its end.

    Each group is reduced in its own guard, after the pad capture's: a
    failure costs that group's values (NaN), never the pad and rail fields,
    another group, or the run.

    On a **live-command stage** (*command_evaluation*, a
    :class:`~environments.shared.curriculum.command_evaluation.CommandEvaluationPlan`;
    decision D-D62) the evaluation env is reseeded with the plan's seed before
    every evaluation, so every evaluation rolls the same episodes: the seeded
    reset restarts the command stream, and the families (cruise or stand) of
    the evaluation's episodes are the plan's at every evaluation, where an
    env seeded once would draw a new stand count each time and SB3's
    ``best_model`` would rank the draw.  Each episode's family, read from its
    first step's command (``desired_speed`` exactly zero: stand), is kept in
    :attr:`evaluations_command_families`, aligned with ``evaluations_results``,
    for the family-aware ``robust_best_model`` score, and added to the
    ``evaluations.npz`` SB3 has just written (its ``command_families`` key,
    :meth:`_persist_command_families`), so a reader of the record scores each
    evaluation as the tracker did; an evaluation whose families differ from
    the plan's is logged.  Under command_mode "none" (*command_evaluation*
    ``None``) nothing of this runs, but a floor-truth stance or a frozen-null
    recovery (decision D-D80) passes *evaluation_seed*
    (``train_base.in_training_evaluation_seed``): the evaluation env is
    reseeded with it before every evaluation all the same, so every
    evaluation rolls the same episodes (spawn jitter, on a pushed stage the
    push schedules, and the opt-in physics draw and delay, which the env
    draws at reset) and ``best_model`` and ``robust_best_model`` rank
    checkpoints scored on the same draws.  On either kind of stage an opt-in
    observation noise, drawn every step, repeats only while the earlier
    episodes of the evaluation last as many steps as before
    (``train_base.in_training_evaluation_seed``).  Nothing else changes: no
    families are recorded.
    """

    #: Declared at class scope so an instance built without ``__init__`` (the
    #: suite's ``object.__new__`` callbacks) still has them: the model whose
    #: feet the pad telemetry reads (``None``: none is recorded), and what its
    #: first evaluation resolved -- the pad keys
    #: (:meth:`~environments.shared.gait.pad_telemetry.PadLayout.episode_keys`,
    #: empty for a model with no box sole) and the sagittal leg DC pairs
    #: (:class:`SagittalLegPair`).  Both stay empty for good when the model
    #: cannot be described, so every evaluation of a run carries the same
    #: keys.
    model_id: "ModelId | None" = None
    foot_pad_keys: tuple[str, ...] = ()
    #: The roll-rail keys of the model's box-soled feet
    #: (:meth:`~environments.shared.gait.pad_telemetry.RailLayout.episode_keys`),
    #: resolved with the pad keys; their per-episode values are kept in the
    #: same :attr:`evaluations_foot_pad` records.
    foot_rail_keys: tuple[str, ...] = ()
    leg_dc_pairs: tuple[SagittalLegPair, ...] = ()
    _foot_resolved = False
    _warned_foot_telemetry = False
    #: The single switch for the report-only extensions (the class docstring); the in-suite inertness proof
    #: patches it to ``False`` on the class.
    report_extensions = True
    #: The stage horizon and control step (the screen's), and its ``stance_quality/v2`` thresholds (``None``:
    #: no screen).
    horizon = 1000
    control_dt = 0.01
    screen_thresholds: Any = None
    #: The balance and force keys of the model's episodes (:meth:`~environments.shared.gait.balance_telemetry.
    #: BalanceLayout.episode_keys`), resolved with the pad keys; empty for a model with no box sole.
    balance_keys: tuple[str, ...] = ()
    #: The head posture and hip roll columns of the model's episodes
    #: (:meth:`~environments.shared.gait.posture_telemetry.PostureLayout.columns`), resolved with the pad keys under
    #: :attr:`report_extensions`; ledger-only, and empty when the model cannot be described or its evaluation runs no
    #: recorder (no box sole).
    posture_columns: tuple[str, ...] = ()
    #: The body columns of the model's episodes (:meth:`~environments.shared.gait.body_telemetry.BodyLayout.columns`),
    #: resolved with the posture columns under :attr:`report_extensions`; ledger-only, after the posture columns, and
    #: empty when the model cannot be described or its evaluation runs no recorder.
    body_columns: tuple[str, ...] = ()
    #: The touch-share columns of the model's episodes
    #: (:attr:`~environments.shared.rollout_ledger.TouchLayout.columns`) and the labels of their feet, resolved with the
    #: pad keys under :attr:`report_extensions`; ledger columns after the body columns, and the feet of
    #: ``gate_progress.npz``'s :func:`touch_pad_share_keys`.  Empty when no foot has a touch layout or the model cannot
    #: be described.
    touch_share_columns: tuple[str, ...] = ()
    touch_share_feet: tuple[str, ...] = ()
    #: The fall-side and spawn columns (:data:`LIVE_SIDE_COLUMNS`), resolved with the pad keys under
    #: :attr:`report_extensions` on every model the callback can describe, recorder or not; ledger columns after the
    #: touch-share columns, last.  Empty when the model cannot be described.
    live_columns: tuple[str, ...] = ()
    #: The achieved leg joints (:func:`achieved_leg_joints`, the module docstring), resolved with the pad keys under
    #: :attr:`report_extensions` on every model the callback can describe; their keys are ``gate_progress.npz``'s,
    #: never a ledger column's.  Empty when the model has no left/right foot pair or cannot be described.
    leg_achieved_joints: tuple[AchievedLegJoint, ...] = ()
    _ledger: Any = None
    #: The ``CheckpointCallback``'s ``save_freq`` (already divided by ``n_envs``): ``eval_episodes.csv`` is
    #: rewritten on the calls a periodic checkpoint is saved on (this callback runs before the checkpoint's, so
    #: the rows up to it are on disk first) and at training end (:meth:`flush_records`), as ``train_episodes.csv``
    #: is.  A whole rewrite after every evaluation was about 3.7 GB to Drive over a 12M T. rex stance.  ``None``
    #: rewrites it after every evaluation, as before.
    ledger_flush_every_calls: int | None = None
    _balance_disabled = False
    #: A live-command stage's evaluation plan (``None``: a command-free stage, no families recorded).
    command_evaluation: "CommandEvaluationPlan | None" = None
    #: The seed a command-free stage's evaluation env is reseeded with before every evaluation (D-D80; ``None``:
    #: not reseeded, each evaluation draws on from the last).  Ignored under a plan, which carries its own seed.
    evaluation_seed: "int | None" = None

    def __init__(
        self,
        eval_env: Any,
        *,
        stage: "int | str",
        settle_steps: int = 0,
        model_id: "ModelId | None" = None,
        horizon: int = 1000,
        control_dt: float = 0.01,
        screen_thresholds: Any = None,
        ledger_dir: "str | Path | None" = None,
        command_evaluation: "CommandEvaluationPlan | None" = None,
        ledger_flush_every_calls: int | None = None,
        evaluation_seed: "int | None" = None,
        **kwargs: Any,
    ) -> None:
        if (
            command_evaluation is not None
            and evaluation_seed is not None
            and evaluation_seed != command_evaluation.seed
        ):
            raise ValueError(
                f"evaluation_seed {evaluation_seed} is not the command evaluation plan's seed {command_evaluation.seed}"
            )
        if not _SB3_AVAILABLE:
            raise ImportError(
                "stable-baselines3 is required for StageAwareEvalCallback. Install with: pip install stable-baselines3"
            )
        if ledger_flush_every_calls is not None and int(ledger_flush_every_calls) < 1:
            raise ValueError("ledger_flush_every_calls must be at least 1")
        super().__init__(eval_env, **kwargs)
        self.ledger_flush_every_calls = None if ledger_flush_every_calls is None else int(ledger_flush_every_calls)
        self.stage = stage
        self.command_evaluation = command_evaluation
        self.evaluation_seed = None if evaluation_seed is None else int(evaluation_seed)
        if command_evaluation is not None and len(command_evaluation.families) != self.n_eval_episodes:
            raise ValueError(
                f"the command evaluation plan holds {len(command_evaluation.families)} episodes but the evaluation "
                f"rolls {self.n_eval_episodes}"
            )
        # Per evaluation of a live stage, each episode's command family, aligned with `evaluations_results`
        # (empty on a command-free stage), and during an evaluation each sub-env's current episode's family.
        self.evaluations_command_families: list[list[str]] = []
        self._current_eval_command_families: list[str] = []
        self._episode_command_families: dict[int, str] = {}
        self.settle_steps = int(settle_steps)
        self.model_id = model_id
        self.horizon = int(horizon)
        self.control_dt = float(control_dt) if control_dt and control_dt > 0 else 0.01
        self.screen_thresholds = screen_thresholds
        # Per evaluation, the in-training v2 screen's result (None: unmeasured, or no screen), each
        # evaluation's per-actuator force fraction (`[]` on a model whose recorder does not run) and its
        # reward terms split into the full-horizon and the fallen episodes' means.
        self.evaluations_screen_v2: list[dict[str, Any] | None] = []
        self.evaluations_actuator_force_frac: list[list[float]] = []
        self.evaluations_reward_terms_split: list[dict[str, dict[str, float]]] = []
        self._balance_layouts: list[Any] = []
        # Per sub-env, its PostureLayout and BodyLayout (None: not described), beside `_foot_setup`.
        self._posture_layouts: list[Any] = []
        self._body_layouts: list[Any] = []
        # Per evaluation, each touch-share column's per-episode values (`touch_share_columns`), aligned with
        # `evaluations_length` like the pad values; `{}` for a model with no touch layout.  Per sub-env, its
        # (unwrapped env, its model, TouchLayout, sensordata index array), None when it is not read.
        self.evaluations_touch_share: list[dict[str, list[float]]] = []
        self._touch_layouts: list[Any] = []
        # Per sub-env, (unwrapped env, its model, root body, reference sites, root free dof), None when it is not
        # read: the fall side and spawn (`live_columns`), kept for the ledger only.
        self._live_layouts: list[Any] = []
        # Per evaluation, the achieved leg angles by key (`leg_achieved_joints`; `{}` for a model with no foot pair)
        # and the evaluation's timing (`EVAL_TIMING_KEYS`).  Per sub-env, (unwrapped env, its model, its
        # AchievedLegJoint tuple, the readable hinges' qpos addresses, their home angles), None when it is not read.
        self.evaluations_leg_achieved: list[dict[str, float]] = []
        self.evaluations_timing: list[dict[str, float]] = []
        self._leg_achieved_layouts: list[Any] = []
        self._ledger = None
        if self.report_extensions:
            from .episode_ledger import EpisodeLedger

            self._ledger = EpisodeLedger(
                None if ledger_dir is None else Path(ledger_dir) / EVAL_LEDGER_FILENAME,
                fixed_columns=EVAL_LEDGER_FIXED_COLUMNS,
            )
        # Per evaluation, the pad telemetry's per-episode values by key
        # (`foot_pad_keys`, then the roll rails' `foot_rail_keys`),
        # positionally aligned with `evaluations_length` like the duties; `{}`
        # for a model with no box sole.
        self.evaluations_foot_pad: list[dict[str, list[float]]] = []
        # Per evaluation, each episode's termination cause, aligned with `evaluations_length`.
        self.evaluations_termination_causes: list[list[str]] = []
        self._current_eval_termination_causes: list[str] = []
        # Per evaluation, each sagittal pair's left-minus-right commanded joint offset in degrees
        # (`leg_dc_pairs`, `leg_dc_degrees`); `{}` for a model with no pair.
        self.evaluations_leg_dc: list[dict[str, float]] = []
        self._current_eval_foot_pad: dict[str, list[float]] = {}
        # Per sub-env: (unwrapped env, its model, Morphology, PadLayout), and
        # during an evaluation the attached recorders and the episodes each
        # sub-env still owes SB3's evaluate_policy.
        self._foot_setup: list[tuple[Any, Any, Any, Any]] = []
        # Per sub-env, its RailLayout (the box-soled feet), beside `_foot_setup`.
        self._rail_layouts: list[Any] = []
        self._pad_recorders: dict[int, Any] = {}
        self._pad_quota: dict[int, int] = {}
        self._pad_failed = False
        self.evaluations_forward_velocities: list[list[float]] = []
        self.evaluations_unsupported_duties: list[list[float]] = []
        # Not a gate criterion -- captured so a run GENERATES the data needed
        # to set one honestly. The three stance shares sum to 1, so a falling
        # unsupported duty says nothing about whether the feet are being
        # planted; that time can land in single support instead. Bounding
        # bilateral duty is the obvious fix, but the only reference point
        # available today is the statue's 0.998, and the statue never shifts
        # weight. A competent active policy legitimately spends some time in
        # single support, and how much is unmeasured. Recording it every
        # evaluation is what turns that into evidence instead of a guess.
        self.evaluations_bilateral_duties: list[list[float]] = []
        # Action statistics for the DETERMINISTIC policy, which is what the
        # gate scores. `diagnostics.npz` records actions from training
        # rollouts, so every number in it carries exploration noise; the
        # quantities that matter here -- how far the commanded target sits from
        # the home control (action = 0), and how much the policy shakes about it -- are
        # properties of the mean action and are unrecoverable from a noisy
        # sample. Issue #489 had to invert them out of per-episode reward
        # totals under a narrowband assumption. These measure them.
        #
        # Per actuator, not per group: grouping is an analysis decision, and
        # resolving joint names through the VecEnv wrappers is exactly the kind
        # of best-effort lookup that silently returns nothing. Recording the
        # full vector keeps the grouping offline and impossible to get wrong
        # here.
        self.evaluations_action_dc: list[list[float]] = []
        self.evaluations_action_ac_rms: list[list[float]] = []
        self.evaluations_action_delta: list[float] = []
        self.evaluations_action_jerk: list[float] = []
        # Per-episode reward decomposition. Only `mean_reward` was kept, so
        # comparing two runs meant comparing their final checkpoints and
        # nothing in between -- there was no way to ask WHEN a policy adopted
        # the pose it ended up with.
        self.evaluations_reward_terms: list[dict[str, float]] = []
        self._episode_forward_sums: dict[int, float] = {}
        self._episode_forward_counts: dict[int, int] = {}
        self._current_eval_forward_velocities: list[float] = []
        self._episode_steps: dict[int, int] = {}
        self._episode_unsupported: dict[int, int] = {}
        self._episode_bilateral: dict[int, int] = {}
        self._episode_measured: dict[int, int] = {}
        self._current_eval_unsupported_duties: list[float] = []
        self._current_eval_bilateral_duties: list[float] = []
        # Action accumulators, over the post-settle window so the reset
        # transient does not inflate the AC term -- the same window the duty
        # uses, and for the same reason.
        self._action_sum: Any = None
        self._action_sq_sum: Any = None
        self._action_delta_sum = 0.0
        self._action_jerk_sum = 0.0
        self._action_count = 0
        # Counted separately from the samples: a difference needs two and a
        # second difference three, and episode boundaries reset the history.
        # Dividing all three by the sample count biases their ratio, and that
        # ratio is what becomes a frequency.
        self._action_delta_count = 0
        self._action_jerk_count = 0
        self._prev_action: dict[int, Any] = {}
        self._prev_prev_action: dict[int, Any] = {}
        # Reward terms accumulate over the WHOLE episode: they are episode
        # returns, and truncating them to the post-settle window would make
        # them incomparable with `stance_gate_report.py`'s breakdown.
        self._reward_term_sums: dict[str, float] = {}
        self._reward_term_episodes = 0

    def _reset_forward_velocity_capture(self) -> None:
        self._episode_forward_sums.clear()
        self._episode_forward_counts.clear()
        self._current_eval_forward_velocities = []
        self._episode_steps.clear()
        self._episode_unsupported.clear()
        self._episode_bilateral.clear()
        self._episode_measured.clear()
        self._current_eval_unsupported_duties = []
        self._current_eval_bilateral_duties = []
        self._current_eval_termination_causes = []
        self._action_sum = None
        self._action_sq_sum = None
        self._action_delta_sum = 0.0
        self._action_jerk_sum = 0.0
        self._action_count = 0
        self._action_delta_count = 0
        self._action_jerk_count = 0
        self._prev_action.clear()
        self._prev_prev_action.clear()
        self._reward_term_sums.clear()
        self._reward_term_episodes = 0
        # The extensions' per-evaluation state (report_extensions): the ledger-only per-episode values
        # (the screen's and the spawn's), the screen's per-episode metrics, the per-episode actuator force
        # fractions, each episode's sub-env, and the reward terms by episode and by kind.
        self._current_eval_ledger_only: dict[str, list[Any]] = {}
        self._current_eval_screen: list[Any] = []
        self._current_eval_actuator_frac: list[Any] = []
        self._current_eval_episode_envs: list[int] = []
        self._episode_term_sums: dict[int, dict[str, float]] = {}
        self._episode_term_steps: dict[int, int] = {}
        self._split_term_sums: dict[str, dict[str, float]] = {"full_horizon": {}, "fall": {}}
        self._split_term_episodes: dict[str, int] = {"full_horizon": 0, "fall": 0}

    def _capture_action(self, locals_: dict[str, Any], env_index: int, after_settle: bool) -> None:
        """Accumulate deterministic-policy action statistics for one step.

        Wrapped defensively because ``actions`` is a local of SB3's
        ``evaluate_policy``, not part of any documented callback contract: a
        version that renames it must cost this diagnostic, not the run.
        """
        try:
            actions = locals_.get("actions")
            if actions is None:
                return
            action = np.asarray(actions)
            action = action[env_index] if action.ndim > 1 else action
            action = np.asarray(action, dtype=np.float64).ravel()
            if not action.size:
                return
            prev = self._prev_action.get(env_index)
            prev_prev = self._prev_prev_action.get(env_index)
            if after_settle:
                if self._action_sum is None or self._action_sum.shape != action.shape:
                    self._action_sum = np.zeros_like(action)
                    self._action_sq_sum = np.zeros_like(action)
                self._action_sum += action
                self._action_sq_sum += action * action
                self._action_count += 1
                # Both differences are summed over actuators, matching the
                # `Sum` in `reward_action_smoothness` / `reward_action_jerk`
                # so the numbers invert straight back through those formulas.
                if prev is not None and prev.shape == action.shape:
                    self._action_delta_sum += float(np.sum((action - prev) ** 2))
                    self._action_delta_count += 1
                    if prev_prev is not None and prev_prev.shape == action.shape:
                        self._action_jerk_sum += float(np.sum((action - 2.0 * prev + prev_prev) ** 2))
                        self._action_jerk_count += 1
            self._prev_prev_action[env_index] = prev
            self._prev_action[env_index] = action
        except Exception:  # noqa: BLE001 - a diagnostic must not sink a run
            return

    # ------------------------------------------------------------------ pad telemetry
    def _warn_foot_telemetry(self, message: str, *, exc_info: bool = False) -> None:
        """Warn once per callback: the same cause fails identically on every evaluation of a run."""
        if not self.__dict__.get("_warned_foot_telemetry", False):
            self._warned_foot_telemetry = True
            logger.warning(
                "Pad telemetry: %s; this run's gate_progress.npz carries no pad, roll-rail or leg DC fields.",
                message,
                exc_info=exc_info,
            )

    def _resolve_foot_telemetry(self) -> None:
        """Describe the evaluation env's model, once: its pad and roll-rail layouts and its sagittal leg DC pairs.

        Nothing is resolved without a ``model_id``.  With one, an env that
        cannot be described -- a SubprocVecEnv, an env with no substep hook,
        a model the morphology refuses -- leaves both empty for the whole
        run and warns once, rather than recording a field on some
        evaluations and not others.
        """
        if self.__dict__.get("_foot_resolved", False):
            return
        self._foot_resolved = True
        self._foot_setup = []
        model_id = self.model_id
        if model_id is None:
            return
        envs = _in_process_envs(self.__dict__.get("eval_env"))
        if envs is None:
            self._warn_foot_telemetry("the evaluation env is not an in-process VecEnv, so it cannot be recorded")
            return
        try:
            from .gait.morphology import Morphology
            from .gait.pad_telemetry import PadLayout, RailLayout

            setup = []
            rails = []
            for env in envs:
                unwrapped = getattr(env, "unwrapped", env)
                morphology = Morphology.from_env(unwrapped, model_id)
                setup.append((unwrapped, unwrapped.model, morphology, PadLayout.from_morphology(morphology)))
                rails.append(RailLayout.from_morphology(morphology))
            pairs = sagittal_leg_dc_pairs(setup[0][0], setup[0][2])
        except Exception:  # noqa: BLE001 - a diagnostic must not sink a run
            self._warn_foot_telemetry(f"cannot describe the {model_id} evaluation env", exc_info=True)
            return
        self._foot_setup = setup
        self._rail_layouts = rails
        self.foot_pad_keys = setup[0][3].episode_keys()
        self.foot_rail_keys = rails[0].episode_keys()
        self.leg_dc_pairs = pairs
        # After the pad setup, outside its guard: a model the balance layout cannot describe keeps its pad,
        # roll-rail and leg DC fields.  Resolved here, at the first evaluation, so the key set is fixed
        # before any row is published.
        if self.report_extensions:
            self._resolve_balance(setup, pairs)
            self._resolve_posture(setup)
            self._resolve_body(setup)
            self._resolve_touch(setup)
            self._resolve_live(setup)
            self._resolve_leg_achieved(setup)

    def _warn_balance(self, message: str) -> None:
        """Warn once per callback that the balance and force fields read NaN, with the reason."""
        if not self.__dict__.get("_warned_balance", False):
            self._warned_balance = True
            logger.warning(
                "Balance telemetry: %s; the balance and force fields read NaN (the pad and roll-rail fields are "
                "unaffected).",
                message,
                exc_info=True,
            )

    def _resolve_balance(self, setup: "list[tuple[Any, Any, Any, Any]]", pairs: "tuple[SagittalLegPair, ...]") -> None:
        """Each sub-env's ``BalanceLayout`` and the run's :attr:`balance_keys` (empty when it cannot be described)."""
        try:
            from .gait.balance_telemetry import BalanceLayout

            layouts = [BalanceLayout.from_env(env, morphology, pairs) for env, _model, morphology, _pad in setup]
        except Exception:  # noqa: BLE001 - a diagnostic must not sink a run
            self._balance_layouts = []
            self.balance_keys = ()
            self._warn_balance("cannot describe the evaluation env's balance")
            return
        self._balance_layouts = list(layouts)
        self.balance_keys = layouts[0].episode_keys() if layouts and not layouts[0].is_empty() else ()

    def _refresh_balance_layout(self, index: int, env: Any, morphology: Any) -> None:
        """A fresh ``BalanceLayout`` for a sub-env that swapped its model; ``None`` (NaN fields) when it fails."""
        layouts = self.__dict__.get("_balance_layouts") or []
        if not self.report_extensions or index >= len(layouts):
            return
        try:
            from .gait.balance_telemetry import BalanceLayout

            layouts[index] = BalanceLayout.from_env(env, morphology, tuple(self.leg_dc_pairs or ()))
        except Exception:  # noqa: BLE001 - a diagnostic must not sink a run
            layouts[index] = None
            self._warn_balance("cannot describe a swapped evaluation model's balance")

    def _warn_posture(self, message: str) -> None:
        """Warn once per callback that the head posture or hip roll columns read NaN, with the reason."""
        if not self.__dict__.get("_warned_posture", False):
            self._warned_posture = True
            logger.warning(
                "Posture telemetry: %s; the head posture and hip roll columns read NaN, or are left out when the "
                "model cannot be described (every other field is unaffected).",
                message,
                exc_info=True,
            )

    def _resolve_posture(self, setup: "list[tuple[Any, Any, Any, Any]]") -> None:
        """Each sub-env's ``PostureLayout`` and the run's :attr:`posture_columns` (empty when it cannot be described).

        Also empty, with no layout, on a model whose evaluation runs no recorder (no box-soled foot, so no foot key:
        the Velociraptor and the Brachiosaurus): no trace is closed there to reduce (:meth:`_capture_pad`), so the
        callback names no column its ledger would never write (the maintainer's decision of 2026-10-25 17:42 UTC).
        """
        if not self._foot_keys():
            self._posture_layouts = []
            self.posture_columns = ()
            return
        try:
            from .gait.posture_telemetry import PostureLayout

            layouts = [PostureLayout.from_env(env, morphology) for env, _model, morphology, _pad in setup]
        except Exception:  # noqa: BLE001 - a diagnostic must not sink a run
            self._posture_layouts = []
            self.posture_columns = ()
            self._warn_posture("cannot describe the evaluation env's head and hip roll")
            return
        self._posture_layouts = list(layouts)
        self.posture_columns = layouts[0].columns() if layouts else ()

    def _refresh_posture_layout(self, index: int, env: Any, morphology: Any) -> None:
        """A fresh ``PostureLayout`` for a sub-env that swapped its model; ``None`` (NaN columns) when it fails."""
        layouts = self.__dict__.get("_posture_layouts") or []
        if not self.report_extensions or index >= len(layouts):
            return
        try:
            from .gait.posture_telemetry import PostureLayout

            layouts[index] = PostureLayout.from_env(env, morphology)
        except Exception:  # noqa: BLE001 - a diagnostic must not sink a run
            layouts[index] = None
            self._warn_posture("cannot describe a swapped evaluation model's head and hip roll")

    def _warn_body(self, message: str) -> None:
        """Warn once per callback that the body columns read NaN, with the reason."""
        if not self.__dict__.get("_warned_body", False):
            self._warned_body = True
            logger.warning(
                "Body telemetry: %s; the body columns read NaN, or are left out when the model cannot be described "
                "(every other field is unaffected).",
                message,
                exc_info=True,
            )

    def _resolve_body(self, setup: "list[tuple[Any, Any, Any, Any]]") -> None:
        """Each sub-env's ``BodyLayout`` and the run's :attr:`body_columns` (empty when it cannot be described).

        Empty, with no layout, where the posture columns are (a model whose evaluation runs no recorder: the
        Velociraptor and the Brachiosaurus).  ``root_pitch_mean_deg`` joins them only when the balance group lacks it.
        """
        if not self._foot_keys():
            self._body_layouts = []
            self.body_columns = ()
            return
        try:
            from .gait.body_telemetry import ROOT_PITCH_MEAN, BodyLayout

            pitch_mean = ROOT_PITCH_MEAN not in tuple(self.balance_keys or ())
            layouts = [
                BodyLayout.from_env(env, morphology, root_pitch_mean=pitch_mean)
                for env, _model, morphology, _pad in setup
            ]
        except Exception:  # noqa: BLE001 - a diagnostic must not sink a run
            self._body_layouts = []
            self.body_columns = ()
            self._warn_body("cannot describe the evaluation env's body")
            return
        self._body_layouts = list(layouts)
        self.body_columns = layouts[0].columns() if layouts else ()

    def _refresh_body_layout(self, index: int, env: Any, morphology: Any) -> None:
        """A fresh ``BodyLayout`` for a sub-env that swapped its model; ``None`` (NaN columns) when it fails."""
        layouts = self.__dict__.get("_body_layouts") or []
        if not self.report_extensions or index >= len(layouts):
            return
        try:
            from .gait.body_telemetry import ROOT_PITCH_MEAN, BodyLayout

            pitch_mean = ROOT_PITCH_MEAN not in tuple(self.balance_keys or ())
            layouts[index] = BodyLayout.from_env(env, morphology, root_pitch_mean=pitch_mean)
        except Exception:  # noqa: BLE001 - a diagnostic must not sink a run
            layouts[index] = None
            self._warn_body("cannot describe a swapped evaluation model's body")

    # ------------------------------------------------------------------ touch shares
    def _warn_touch(self, message: str) -> None:
        """Warn once per callback that the touch shares read NaN, with the reason."""
        if not self.__dict__.get("_warned_touch", False):
            self._warned_touch = True
            logger.warning(
                "Touch telemetry: %s; the touch-share columns and keys read NaN, or are left out when the model "
                "cannot be described (every other field is unaffected).",
                message,
                exc_info=True,
            )

    @staticmethod
    def _touch_entry(env: Any, morphology: Any) -> "tuple[Any, Any, Any, np.ndarray]":
        """``(env, its model, TouchLayout, sensordata index array)`` for one unwrapped sub-env (may raise)."""
        from .rollout_ledger import TouchLayout

        layout = TouchLayout.from_morphology(env, morphology)
        return env, env.model, layout, np.array(layout.addresses, dtype=np.int64)

    def _resolve_touch(self, setup: "list[tuple[Any, Any, Any, Any]]") -> None:
        """Each sub-env's touch layout and the run's :attr:`touch_share_columns` (empty when it cannot be described).

        Needs no recorder and no foot key: the touch sensors are read off
        ``data.sensordata``, so a model whose evaluation runs no recorder
        (the Velociraptor) has them too.
        """
        try:
            entries = [self._touch_entry(env, morphology) for env, _model, morphology, _pad in setup]
        except Exception:  # noqa: BLE001 - a diagnostic must not sink a run
            self._touch_layouts = []
            self.touch_share_columns = ()
            self.touch_share_feet = ()
            self._warn_touch("cannot describe the evaluation env's touch sensors")
            return
        first = entries[0][2] if entries else None
        columns = tuple(first.columns) if first is not None else ()
        # Every sub-env runs the same model; one that names other columns is not read (NaN), never published.
        self._touch_layouts = [entry if columns and entry[2].columns == columns else None for entry in entries]
        self.touch_share_columns = columns
        self.touch_share_feet = tuple(foot.label for foot in first.feet) if columns and first is not None else ()

    def _begin_touch_capture(self) -> None:
        """Start this evaluation's touch shares; a sub-env that swapped its model is described afresh (never raises).

        A swapped model whose layout names other columns, or that cannot be
        described, is not read for the rest of the run: its episodes read
        NaN, so the key set the first evaluation fixed does not change.
        """
        columns = tuple(self.touch_share_columns or ())
        self._current_eval_touch = {column: [] for column in columns}
        self._touch_sums = {}
        self._touch_failed = set()
        layouts = self.__dict__.get("_touch_layouts") or []
        if not columns or self.model_id is None:
            return
        for index, entry in enumerate(layouts):
            if entry is None or entry[0].model is entry[1]:
                continue
            try:
                from .gait.morphology import Morphology

                fresh = self._touch_entry(entry[0], Morphology.from_env(entry[0], self.model_id))
                layouts[index] = fresh if fresh[2].columns == columns else None
            except Exception:  # noqa: BLE001 - a diagnostic must not sink a run
                layouts[index] = None
                self._warn_touch("cannot describe a swapped evaluation model's touch sensors")

    def _capture_touch(self, env_index: int, step_index: int, done: bool) -> None:
        """Add this step's post-step touch readings to the episode's window sums; at its end, keep its shares.

        One copy of the layout's ``sensordata`` entries per step at or after
        ``settle_steps``; ``data`` is looked up on every call, never cached.
        The step that reports ``done`` is not read: the VecEnv has already
        reset, so its data is the next episode's.  Each episode appends one
        value per column, NaN when unmeasured (a read that raises costs that
        episode, logged once), so every list stays aligned with the episode
        lengths.  Never raises.
        """
        columns = tuple(self.touch_share_columns or ())
        if not columns:
            return
        layouts = self.__dict__.get("_touch_layouts") or []
        entry = layouts[env_index] if env_index < len(layouts) else None
        sums_by_env = self.__dict__.setdefault("_touch_sums", {})
        failed = self.__dict__.setdefault("_touch_failed", set())
        if done:
            sums = sums_by_env.pop(env_index, None)
            values: dict[str, float] = {}
            if entry is not None and sums is not None and env_index not in failed:
                try:
                    values = entry[2].shares(sums)
                except Exception:  # noqa: BLE001 - a diagnostic must not sink a run
                    self._warn_touch("an episode's touch shares could not be reduced")
            failed.discard(env_index)
            store = self.__dict__.setdefault("_current_eval_touch", {})
            for column in columns:
                store.setdefault(column, []).append(float(values.get(column, float("nan"))))
            return
        if entry is None or step_index < self.settle_steps or env_index in failed:
            return
        try:
            reading = entry[0].data.sensordata[entry[3]]
            sums = sums_by_env.get(env_index)
            if sums is None:
                sums_by_env[env_index] = np.asarray(reading, dtype=np.float64)  # a fancy index: already a copy
            else:
                sums += reading
        except Exception:  # noqa: BLE001 - a diagnostic must not sink a run
            failed.add(env_index)
            sums_by_env.pop(env_index, None)
            self._warn_touch(f"could not read evaluation env {env_index}'s touch sensors")

    def _publish_touch_share(self) -> None:
        """Append this evaluation's per-episode touch shares (``{}`` for a model with no touch layout)."""
        current = self.__dict__.get("_current_eval_touch") or {}
        self.__dict__.setdefault("evaluations_touch_share", []).append(
            {column: list(values) for column, values in current.items()}
        )
        self._current_eval_touch = {}

    # ------------------------------------------------------------------ fall side and spawn
    def _warn_live(self, message: str) -> None:
        """Warn once per callback that the fall-side and spawn columns read NaN, with the reason."""
        if not self.__dict__.get("_warned_live", False):
            self._warned_live = True
            logger.warning(
                "Fall-side telemetry: %s; the live_ fall-side and spawn columns read NaN, or are left out when the "
                "model cannot be described (every other field is unaffected).",
                message,
                exc_info=True,
            )

    @staticmethod
    def _live_entry(env: Any, morphology: Any) -> "tuple[Any, Any, int, np.ndarray, int]":
        """``(env, its model, root body, reference sites, root free dof)`` for one unwrapped sub-env (may raise)."""
        from .rollout_ledger import root_free_dof

        root = int(morphology.root_body)
        sites = np.array([foot.primary_site for foot in morphology.feet], dtype=np.int64)
        if not sites.size:
            raise ValueError("the morphology names no foot reference site")
        return env, env.model, root, sites, root_free_dof(env.model, root)

    def _resolve_live(self, setup: "list[tuple[Any, Any, Any, Any]]") -> None:
        """Each sub-env's root and feet and the run's :attr:`live_columns` (empty when they cannot be described).

        Needs no recorder and no foot key: the reads are ``data``'s own, so a
        model whose evaluation runs no recorder (the Velociraptor) has them.
        """
        try:
            entries = [self._live_entry(env, morphology) for env, _model, morphology, _pad in setup]
        except Exception:  # noqa: BLE001 - a diagnostic must not sink a run
            self._live_layouts = []
            self.live_columns = ()
            self._warn_live("cannot describe the evaluation env's root and feet")
            return
        self._live_layouts = list(entries)
        self.live_columns = LIVE_SIDE_COLUMNS if entries else ()

    def _begin_live_capture(self) -> None:
        """Start this evaluation's fall side and spawn; a sub-env that swapped its model is described afresh.

        The spawns read at the previous evaluation's last ``done`` are
        dropped: ``evaluate_policy`` resets every sub-env before its first
        step, so each sub-env's first episode reads NaN.  A swapped model that
        cannot be described is not read for the rest of the run (NaN).  Never
        raises.
        """
        columns = tuple(self.live_columns or ())
        self._current_eval_live = {column: [] for column in columns}
        self._live_buffers = {}
        self._live_spawns = {}
        self._live_failed = set()
        layouts = self.__dict__.get("_live_layouts") or []
        if not columns or self.model_id is None:
            return
        for index, entry in enumerate(layouts):
            if entry is None or entry[0].model is entry[1]:
                continue
            try:
                from .gait.morphology import Morphology

                layouts[index] = self._live_entry(entry[0], Morphology.from_env(entry[0], self.model_id))
            except Exception:  # noqa: BLE001 - a diagnostic must not sink a run
                layouts[index] = None
                self._warn_live("cannot describe a swapped evaluation model's root and feet")

    def _capture_live(self, env_index: int, done: bool) -> None:
        """Copy this step's post-step root and feet reads; at an episode's end, keep its fall side and spawn.

        One copy of ``subtree_com`` and ``xquat`` of the root and the feet's
        reference sites per step that is not ``done`` (``data`` is looked up
        on every call, never cached).  At ``done`` the VecEnv has already
        reset, so that step is not read for the side; the episode's columns
        are reduced (``rollout_ledger.side_columns``) with the spawn read at
        the sub-env's previous ``done`` (NaN for its first episode), and the
        state the reset left is read as the next episode's spawn
        (``rollout_ledger.read_spawn``).  Each episode appends one value per
        column, NaN when unmeasured (a read that raises costs that episode,
        logged once), so every list stays aligned with the episode lengths.
        Never raises.
        """
        columns = tuple(self.live_columns or ())
        if not columns:
            return
        layouts = self.__dict__.get("_live_layouts") or []
        entry = layouts[env_index] if env_index < len(layouts) else None
        buffers = self.__dict__.setdefault("_live_buffers", {})
        spawns = self.__dict__.setdefault("_live_spawns", {})
        failed = self.__dict__.setdefault("_live_failed", set())
        if done:
            buffer = buffers.pop(env_index, None)
            spawn = spawns.pop(env_index, None)
            values = dict.fromkeys(columns, float("nan"))
            if entry is not None and buffer and env_index not in failed:
                try:
                    from .rollout_ledger import side_columns

                    readings = np.stack(buffer)
                    side = side_columns(
                        readings[:, 0:3],
                        readings[:, 3:7],
                        readings[:, 7:].reshape(readings.shape[0], -1, 3),
                        settle_steps=self.settle_steps,
                    )
                    values.update({f"{LIVE_COLUMN_PREFIX}{key}": value for key, value in side.items()})
                except Exception:  # noqa: BLE001 - a diagnostic must not sink a run
                    self._warn_live("an episode's fall side could not be reduced")
            if spawn is not None:
                values.update({f"{LIVE_COLUMN_PREFIX}{key}": value for key, value in spawn.items()})
            failed.discard(env_index)
            store = self.__dict__.setdefault("_current_eval_live", {})
            for column in columns:
                store.setdefault(column, []).append(float(values.get(column, float("nan"))))
            if entry is not None:
                try:
                    from .rollout_ledger import read_spawn

                    spawns[env_index] = read_spawn(entry[0], entry[2], entry[4])
                except Exception:  # noqa: BLE001 - a diagnostic must not sink a run
                    self._warn_live(f"could not read evaluation env {env_index}'s spawn")
            return
        if entry is None or env_index in failed:
            return
        try:
            data = entry[0].data
            reading = np.concatenate(
                (data.subtree_com[entry[2]], data.xquat[entry[2]], data.site_xpos[entry[3]].ravel())
            )
            buffers.setdefault(env_index, []).append(reading)
        except Exception:  # noqa: BLE001 - a diagnostic must not sink a run
            failed.add(env_index)
            buffers.pop(env_index, None)
            self._warn_live(f"could not read evaluation env {env_index}'s root and feet")

    # ------------------------------------------------------------------ achieved leg angles
    def _warn_leg_achieved(self, message: str) -> None:
        """Warn once per callback that the achieved leg angles read NaN, with the reason."""
        if not self.__dict__.get("_warned_leg_achieved", False):
            self._warned_leg_achieved = True
            logger.warning(
                "Achieved leg angles: %s; the leg_achieved_ keys read NaN, or are left out when the model cannot be "
                "described (every other field is unaffected).",
                message,
                exc_info=True,
            )

    @staticmethod
    def _leg_achieved_entry(env: Any, morphology: Any) -> "tuple[Any, Any, tuple[AchievedLegJoint, ...], Any, Any]":
        """``(env, its model, joints, qpos addresses, home angles)`` for one unwrapped sub-env (may raise).

        The addresses and home angles are the readable joints', left then
        right per joint, in joint order: one ``qpos`` copy per step reads them.
        """
        joints = achieved_leg_joints(env, morphology)
        readable = [joint for joint in joints if joint.readable]
        addresses = np.array(
            [address for joint in readable for address in (joint.left_address, joint.right_address)], dtype=np.int64
        )
        homes = np.array([home for joint in readable for home in (joint.left_home, joint.right_home)], dtype=np.float64)
        return env, env.model, joints, addresses, homes

    def _resolve_leg_achieved(self, setup: "list[tuple[Any, Any, Any, Any]]") -> None:
        """Each sub-env's leg joints and the run's :attr:`leg_achieved_joints` (empty when they cannot be described).

        Needs no recorder and no foot key: the reads are ``data.qpos``, so a
        model whose evaluation runs no recorder (the Velociraptor) has them.
        """
        try:
            entries = [self._leg_achieved_entry(env, morphology) for env, _model, morphology, _pad in setup]
        except Exception:  # noqa: BLE001 - a diagnostic must not sink a run
            self._leg_achieved_layouts = []
            self.leg_achieved_joints = ()
            self._warn_leg_achieved("cannot describe the evaluation env's leg joints")
            return
        joints = tuple(entries[0][2]) if entries else ()
        keys = tuple(joint.difference_key for joint in joints)
        # Every sub-env runs the same model; one whose joints have other keys is not read (NaN), never published.
        self._leg_achieved_layouts = [
            entry if tuple(joint.difference_key for joint in entry[2]) == keys else None for entry in entries
        ]
        self.leg_achieved_joints = joints

    def _begin_leg_achieved_capture(self) -> None:
        """Start this evaluation's achieved leg angles; a sub-env that swapped its model is described afresh.

        A swapped model whose joints have other keys, or that cannot be
        described, is not read for the rest of the run: its steps count for
        nothing, so the key set the first evaluation fixed does not change.
        Never raises.
        """
        joints = tuple(self.leg_achieved_joints or ())
        self._leg_achieved_episodes = {}
        self._leg_achieved_pool = {}
        self._leg_achieved_failed = set()
        layouts = self.__dict__.get("_leg_achieved_layouts") or []
        if not joints or self.model_id is None:
            return
        keys = tuple(joint.difference_key for joint in joints)
        for index, entry in enumerate(layouts):
            if entry is None or entry[0].model is entry[1]:
                continue
            try:
                from .gait.morphology import Morphology

                fresh = self._leg_achieved_entry(entry[0], Morphology.from_env(entry[0], self.model_id))
                layouts[index] = fresh if tuple(joint.difference_key for joint in fresh[2]) == keys else None
            except Exception:  # noqa: BLE001 - a diagnostic must not sink a run
                layouts[index] = None
                self._warn_leg_achieved("cannot describe a swapped evaluation model's leg joints")

    def _capture_leg_achieved(self, env_index: int, step_index: int, done: bool) -> None:
        """Add this step's post-step hinge offsets from home to the episode's sums; at its end, pool them.

        One copy of the readable hinges' ``qpos`` entries per step at or
        after ``settle_steps`` (the action DC's window); ``data`` is looked
        up on every call, never cached.  The step that reports ``done`` is
        not read: the VecEnv has already reset, so its data is the next
        episode's.  At ``done`` the episode's sums, signed per joint, join
        the evaluation's pool (:meth:`_publish_leg_achieved`); an episode
        whose read raised is left out of it (logged once).  Never raises.
        """
        if not tuple(self.leg_achieved_joints or ()):
            return
        layouts = self.__dict__.get("_leg_achieved_layouts") or []
        entry = layouts[env_index] if env_index < len(layouts) else None
        episodes = self.__dict__.setdefault("_leg_achieved_episodes", {})
        failed = self.__dict__.setdefault("_leg_achieved_failed", set())
        if done:
            episode = episodes.pop(env_index, None)
            if entry is not None and episode is not None and env_index not in failed:
                try:
                    sums, count = episode
                    pool = self.__dict__.setdefault("_leg_achieved_pool", {})
                    readable = [joint for joint in entry[2] if joint.readable]
                    for position, joint in enumerate(readable):
                        total = pool.setdefault(joint.difference_key, [0.0, 0.0, 0])
                        total[0] += joint.left_sign * float(sums[2 * position])
                        total[1] += joint.right_sign * float(sums[2 * position + 1])
                        total[2] += int(count)
                except Exception:  # noqa: BLE001 - a diagnostic must not sink a run
                    self._warn_leg_achieved("an episode's leg angles could not be pooled")
            failed.discard(env_index)
            return
        if entry is None or step_index < self.settle_steps or env_index in failed or not entry[3].size:
            return
        try:
            offset = entry[0].data.qpos[entry[3]] - entry[4]  # a fancy index: already a copy
            episode = episodes.get(env_index)
            if episode is None:
                episodes[env_index] = [np.asarray(offset, dtype=np.float64), 1]
            else:
                episode[0] += offset
                episode[1] += 1
        except Exception:  # noqa: BLE001 - a diagnostic must not sink a run
            failed.add(env_index)
            episodes.pop(env_index, None)
            self._warn_leg_achieved(f"could not read evaluation env {env_index}'s leg joints")

    def _publish_leg_achieved(self) -> None:
        """Append this evaluation's achieved leg angles in degrees (``{}`` for a model with no foot pair).

        Per joint, the pool's signed sums over every post-settle reading of
        every episode, divided by their count: ``(left + right) / 2`` and
        ``left - right``.  NaN for a joint that is not read or has no reading.
        """
        nan = float("nan")
        joints = tuple(self.leg_achieved_joints or ())
        values: dict[str, float] = {}
        for joint in joints:
            values[joint.mean_key] = nan
            values[joint.difference_key] = nan
        pool = self.__dict__.get("_leg_achieved_pool") or {}
        try:
            for joint in joints:
                total = pool.get(joint.difference_key)
                if total is None or not total[2] > 0:
                    continue
                left, right, count = total
                values[joint.mean_key] = math.degrees((left + right) / 2.0 / count)
                values[joint.difference_key] = math.degrees((left - right) / count)
        except Exception:  # noqa: BLE001 - a diagnostic must not sink a run
            values = dict.fromkeys(values, nan)
            self._warn_leg_achieved("an evaluation's leg angles could not be reduced")
        self.__dict__.setdefault("evaluations_leg_achieved", []).append(values)
        self._leg_achieved_pool = {}

    # ------------------------------------------------------------------ evaluation timing
    def _on_training_start(self) -> None:
        """SB3's hook, then (report-only) this session's training start: ``wall_time_s`` counts from it.

        The first call is kept: a callback reused by a second ``learn()``
        keeps its session's start.
        """
        parent = getattr(super(), "_on_training_start", None)
        if callable(parent):
            parent()
        if self.report_extensions and self.__dict__.get("_training_started") is None:
            self._training_started = time.monotonic()

    def _publish_timing(self, started: float | None) -> None:
        """Append this evaluation's ``eval_seconds`` (since *started*, ``perf_counter``) and ``wall_time_s``.

        NaN for a value whose start is unknown; never raises.
        """
        nan = float("nan")
        record = dict.fromkeys(EVAL_TIMING_KEYS, nan)
        try:
            ended, now = time.perf_counter(), time.monotonic()
            begun = self.__dict__.get("_training_started")
            if started is not None:
                record["eval_seconds"] = float(ended - started)
            if begun is not None:
                record["wall_time_s"] = float(now - begun)
        except Exception:  # noqa: BLE001 - a diagnostic must not sink a run
            record = dict.fromkeys(EVAL_TIMING_KEYS, nan)
        self.__dict__.setdefault("evaluations_timing", []).append(record)

    def _record_report_sites(self, recorder: Any, index: int) -> None:
        """Ask *recorder*, before it attaches, for what the posture and body columns read; never raises.

        ``record_sites`` replaces any earlier choice, so it is called ONCE,
        with the union of the posture layout's head-tip site and the body
        layout's tail-tip site: a failure costs the head-tip and chord
        columns.  The body-dynamics captures follow in a guard of their own
        (a failure costs the body columns that read them).
        """
        if not self.report_extensions:
            return
        posture = self.__dict__.get("_posture_layouts") or []
        body = self.__dict__.get("_body_layouts") or []
        posture_layout = posture[index] if self.posture_columns and index < len(posture) else None
        body_layout = body[index] if self.body_columns and index < len(body) else None
        sites = list(posture_layout.sites()) if posture_layout is not None else []
        if body_layout is not None:
            sites += [site for site in body_layout.sites() if site not in sites]
        if sites:
            try:
                recorder.record_sites(sites)
            except Exception:  # noqa: BLE001 - a diagnostic must not sink a run
                self._warn_posture("the recorder cannot capture the head-tip and tail-tip sites")
        if body_layout is not None:
            try:
                body_layout.capture(recorder)
            except Exception:  # noqa: BLE001 - a diagnostic must not sink a run
                self._warn_body("the recorder cannot capture the body dynamics")

    def _balance_recorder(self, env: Any, morphology: Any) -> Any:
        """A recorder with the balance capture, or ``None``: the caller then builds the plain one, as without it.

        Tried in its own guard before the plain recorder, so a model the
        capture cannot set up costs the balance fields only: the failure is
        deterministic, so it disables the capture for the rest of the run
        (:attr:`balance_keys` stay, read NaN, so the key set the first
        evaluation fixed does not change).
        """
        if not (self.report_extensions and self.balance_keys) or self.__dict__.get("_balance_disabled", False):
            return None
        try:
            from .gait.recorder import SubstepContactRecorder

            return SubstepContactRecorder(env, morphology, balance=True)
        except Exception:  # noqa: BLE001 - a diagnostic must not sink a run
            self._balance_disabled = True
            self._warn_balance("the recorder cannot capture the balance fields")
            return None

    def _foot_keys(self) -> tuple[str, ...]:
        """Every per-episode foot key: the pad keys, then the roll-rail keys, then the balance and force keys."""
        balance = tuple(self.balance_keys or ()) if self.report_extensions else ()
        return tuple(self.foot_pad_keys or ()) + tuple(self.foot_rail_keys or ()) + balance

    def _begin_pad_capture(self) -> None:
        """Attach a recorder to each evaluation sub-env, for this evaluation only (a no-op without pad feet)."""
        self._resolve_foot_telemetry()
        keys = self._foot_keys()
        self._current_eval_foot_pad = {key: [] for key in keys}
        self._pad_recorders = {}
        self._pad_quota = {}
        self._pad_failed = False
        model_id = self.model_id
        if not keys or model_id is None:
            return
        try:
            from .gait.morphology import Morphology
            from .gait.pad_telemetry import PadLayout, RailLayout
            from .gait.recorder import SubstepContactRecorder

            setup = self._foot_setup
            rails = self.__dict__.setdefault("_rail_layouts", [])
            for index, (env, model, morphology, layout) in enumerate(setup):
                if env.model is not model:
                    # An env that swapped its model (a terrain rebuild) gets a fresh description.
                    morphology = Morphology.from_env(env, model_id)
                    setup[index] = (env, env.model, morphology, PadLayout.from_morphology(morphology))
                    if index < len(rails):
                        rails[index] = RailLayout.from_morphology(morphology)
                    self._refresh_balance_layout(index, env, morphology)  # never raises
                    self._refresh_posture_layout(index, env, morphology)  # never raises
                    self._refresh_body_layout(index, env, morphology)  # never raises
                # SB3's evaluate_policy splits the panel this way and stops calling back for a
                # sub-env that has finished its share, so its recorder is detached right then.
                self._pad_quota[index] = (int(self.n_eval_episodes) + index) // len(setup)
                if self._pad_quota[index] > 0:
                    # The balance capture first, in its own guard (it never raises); the plain recorder as
                    # before when it is off or cannot be built.
                    recorder = self._balance_recorder(env, setup[index][2])
                    if recorder is None:
                        recorder = SubstepContactRecorder(env, setup[index][2])
                    self._record_report_sites(recorder, index)  # never raises
                    self._pad_recorders[index] = recorder.attach()
        except Exception:  # noqa: BLE001 - a diagnostic must not sink a run
            self._fail_pad_capture()

    def _detach_pad_recorder(self, env_index: int) -> None:
        recorder = self._pad_recorders.pop(env_index, None)
        if recorder is not None:
            try:
                recorder.detach()
            except Exception:  # noqa: BLE001 - a diagnostic must not sink a run
                logger.warning(
                    "Pad telemetry: could not detach the recorder from eval env %d.", env_index, exc_info=True
                )

    def _fail_pad_capture(self) -> None:
        """Give up this evaluation's pad telemetry (it publishes NaN) and take every recorder off its env."""
        self._pad_failed = True
        for env_index in list(self._pad_recorders):
            self._detach_pad_recorder(env_index)
        if not self.__dict__.get("_warned_pad_capture", False):
            self._warned_pad_capture = True
            logger.warning("Pad telemetry: an evaluation could not be recorded; it reads NaN.", exc_info=True)

    def _end_pad_capture(self) -> None:
        for env_index in list(self.__dict__.get("_pad_recorders", {})):
            self._detach_pad_recorder(env_index)

    def _episode_end_flags(self, info: Any) -> dict[str, Any]:
        """``end_episode``'s flags for the episode whose last ``info`` this is; ``{}`` (its defaults) when unread."""
        if not self.report_extensions or not isinstance(info, Mapping):
            return {}
        try:
            truncated = bool(info.get("TimeLimit.truncated"))
            cause = self.termination_cause(info)
            reason = "" if cause in ("truncated", "terminated") else cause
            return {"terminated": not truncated, "truncated": truncated, "termination_reason": reason}
        except Exception:  # noqa: BLE001 - a diagnostic must not sink a run
            return {}

    def _capture_pad(self, locals_: dict[str, Any], env_index: int, done: bool) -> None:
        """Close this step on the sub-env's recorder; at an episode end, reduce it into one value per foot key."""
        keys = self._foot_keys()
        if not keys:
            return
        values: dict[str, float] = {}
        trace = None
        recorder = self._pad_recorders.get(env_index)
        flags = self._episode_end_flags(locals_.get("info")) if done else {}
        if recorder is not None and not self._pad_failed:
            try:
                from .gait.pad_telemetry import episode_pad_telemetry

                actions = locals_.get("actions")
                action = None
                if actions is not None:
                    batch = np.asarray(actions)
                    action = batch[env_index] if batch.ndim > 1 else batch
                reward = locals_.get("reward")
                recorder.end_step(action, float("nan") if reward is None else float(reward))
                if done:
                    trace = recorder.end_episode(**flags)
                    values = episode_pad_telemetry(
                        trace, self._foot_setup[env_index][3], settle_steps=self.settle_steps
                    )
                    values = {**values, **self._episode_rails(trace, env_index)}
            except Exception:  # noqa: BLE001 - a diagnostic must not sink a run
                self._fail_pad_capture()
                values = {}
                trace = None
        if done:
            if self.report_extensions:
                # After the pad guard, never inside it: each group has its own guard, so a failure here
                # costs that group's values (NaN), never the pad and roll-rail ones above.
                values = {**values, **self._episode_balance(trace, env_index)}
                self._capture_ledger_only(trace, env_index)
            # One value per key per episode, NaN when unmeasured, so every list stays aligned with
            # the episode lengths SB3 records -- the duties' contract.
            for key in keys:
                self._current_eval_foot_pad.setdefault(key, []).append(values.get(key, float("nan")))
            remaining = self._pad_quota.get(env_index, 0) - 1
            self._pad_quota[env_index] = remaining
            if remaining <= 0:
                self._detach_pad_recorder(env_index)

    def _episode_rails(self, trace: Any, env_index: int) -> dict[str, float]:
        """One recorded episode's roll rails (``foot_rail_keys``); ``{}``, so NaN, when they cannot be reduced.

        Guarded apart from the pad reduction: a failure here costs only this
        episode's roll-rail values, never the evaluation's pad and whole-foot
        fields (#620, #622), and is logged once.
        """
        rails = self.__dict__.get("_rail_layouts") or []
        if env_index >= len(rails):
            return {}
        try:
            from .gait.pad_telemetry import episode_rail_telemetry

            return episode_rail_telemetry(trace, rails[env_index], settle_steps=self.settle_steps)
        except Exception:  # noqa: BLE001 - a diagnostic must not sink a run
            if not self.__dict__.get("_warned_rail_capture", False):
                self._warned_rail_capture = True
                logger.warning(
                    "Roll-rail telemetry: an episode could not be reduced; its sole tilt and corner lift read NaN.",
                    exc_info=True,
                )
            return {}

    def _episode_balance(self, trace: Any, env_index: int) -> dict[str, float]:
        """One recorded episode's balance and force fields (:attr:`balance_keys`); ``{}``, so NaN, when unmeasured.

        Its own guard: a failure costs this episode's balance and force
        values, logged once.  A trace whose balance capture failed (its
        balance fields ``None``) reads NaN without raising.  The episode's
        per-actuator force fraction joins the evaluation's mean when its
        window is not empty.
        """
        if not self.balance_keys or trace is None or getattr(trace, "com_pos", None) is None:
            return {}
        layouts = self.__dict__.get("_balance_layouts") or []
        layout = layouts[env_index] if env_index < len(layouts) else None
        if layout is None:
            return {}
        try:
            from .gait.balance_telemetry import (
                episode_actuator_force_fraction,
                episode_balance_telemetry,
                episode_force_telemetry,
            )

            values = {
                **episode_balance_telemetry(trace, layout, settle_steps=self.settle_steps),
                **episode_force_telemetry(trace, layout, settle_steps=self.settle_steps),
            }
            fraction = episode_actuator_force_fraction(trace, layout, settle_steps=self.settle_steps)
        except Exception:  # noqa: BLE001 - a diagnostic must not sink a run
            self._warn_balance("an episode could not be reduced")
            return {}
        if int(trace.length) > int(self.settle_steps):
            self.__dict__.setdefault("_current_eval_actuator_frac", []).append(fraction)
        return values

    def _spawn_columns(self) -> tuple[str, ...]:
        """The ledger's spawn columns: ``spawn_stance_width_change_m``, then ``<label>_spawn_tilt_deg`` per box sole.

        Deliberately not ``<label>_spawn_sole_tilt_deg``: no per-episode
        name may end in a per-foot rail suffix (``_sole_tilt_deg``).
        """
        rails = self.__dict__.get("_rail_layouts") or []
        feet = getattr(rails[0], "feet", ()) if rails else ()
        labels = [str(getattr(foot, "label", "")) for foot in feet]
        return ("spawn_stance_width_change_m", *(f"{label}_spawn_tilt_deg" for label in labels if label))

    def _episode_spawn(self, trace: Any, env_index: int) -> dict[str, float]:
        """The episode's spawn: the largest change of a foot pair's horizontal distance from home, each sole's tilt."""
        out = dict.fromkeys(self._spawn_columns(), float("nan"))
        if trace is None:
            return out
        try:
            from .gait.balance_telemetry import pair_distances

            layouts = self.__dict__.get("_balance_layouts") or []
            layout = layouts[env_index] if env_index < len(layouts) else None
            if layout is not None and layout.home_pair_distances.size:
                spawn = pair_distances(np.asarray(trace.spawn_foot_pos, dtype=np.float64)[None])[0]
                out["spawn_stance_width_change_m"] = float(np.max(np.abs(spawn - layout.home_pair_distances)))
            tilts = dict(zip(trace.labels, np.asarray(trace.spawn_sole_tilt_deg, dtype=np.float64).tolist()))
            for key in out:
                if key.endswith("_spawn_tilt_deg"):
                    out[key] = float(tilts.get(key[: -len("_spawn_tilt_deg")], float("nan")))
        except Exception:  # noqa: BLE001 - a diagnostic must not sink a run
            self._warn_ledger("an episode's spawn could not be read")
        return out

    def _episode_screen(self, trace: Any) -> Any:
        """The episode's ``StanceEpisodeMetrics`` for the in-training screen, or ``None`` (no screen, unmeasured)."""
        if self.screen_thresholds is None or trace is None:
            return None
        try:
            from .gait.stance_metrics import episode_stance_metrics

            return episode_stance_metrics(trace, settle_steps=self.settle_steps)
        except Exception:  # noqa: BLE001 - a diagnostic must not sink a run
            self._warn_ledger("an episode's stance metrics could not be computed for the in-training screen")
            return None

    def _episode_saturation(self, trace: Any, env_index: int) -> dict[str, Any]:
        """The episode's saturating actuator (:data:`SATURATED_ACTUATOR_COLUMNS`), named from its sub-env's model.

        ``gait.stance_metrics.saturated_actuator`` on the recorded trace: the
        screen's window, threshold and NaN rule, so the fraction is the
        episode's ``max_actuator_saturation_fraction`` bit for bit.  The name
        is empty when no actuator saturates or the episode is unmeasured, and
        ``actuator[<index>]`` when the model gives none (or cannot be read).
        """
        out: dict[str, Any] = {"saturated_actuator": "", **dict.fromkeys(SATURATED_ACTUATOR_COLUMNS[1:], float("nan"))}
        if trace is None:
            return out
        try:
            from .gait.stance_metrics import saturated_actuator

            found = saturated_actuator(trace, settle_steps=self.settle_steps)
            counts = [int(value) if math.isfinite(value) else value for value in (found.ties, found.saturating)]
            out.update(
                saturated_actuator_fraction=found.fraction,
                saturated_actuator_positive_share=found.positive_share,
                saturated_actuator_ties=counts[0],
                actuators_saturated=counts[1],
            )
            if found.actuator is not None:
                setup = self.__dict__.get("_foot_setup") or []
                model = setup[env_index][1] if env_index < len(setup) else None
                out["saturated_actuator"] = _actuator_name(model, found.actuator)
        except Exception:  # noqa: BLE001 - a diagnostic must not sink a run
            self._warn_ledger("an episode's saturating actuator could not be read")
        return out

    def _episode_posture(self, trace: Any, env_index: int) -> dict[str, float]:
        """The episode's head posture and hip roll (:attr:`posture_columns`), NaN where unmeasured.

        ``gait.posture_telemetry.episode_posture_telemetry`` on the recorded
        trace, over the gate's window ``[settle_steps, T)``; its own guard, so
        a failure costs these columns only (logged once).
        """
        out = dict.fromkeys(tuple(self.posture_columns or ()), float("nan"))
        layouts = self.__dict__.get("_posture_layouts") or []
        layout = layouts[env_index] if env_index < len(layouts) else None
        if not out or trace is None or layout is None:
            return out
        try:
            from .gait.posture_telemetry import episode_posture_telemetry

            values = episode_posture_telemetry(trace, layout, settle_steps=self.settle_steps)
        except Exception:  # noqa: BLE001 - a diagnostic must not sink a run
            self._warn_posture("an episode's head posture and hip roll could not be reduced")
            return out
        out.update({key: value for key, value in values.items() if key in out})
        return out

    def _episode_body(self, trace: Any, env_index: int, screen: Any = None) -> dict[str, Any]:
        """The episode's body columns (:attr:`body_columns`), NaN (empty text) where unmeasured.

        ``gait.body_telemetry.episode_body_telemetry`` on the recorded trace,
        over the gate's window ``[settle_steps, T)``, copying the drift of
        *screen* (the episode's ``StanceEpisodeMetrics`` from the in-training
        screen, when it computed them); its own guard, so a failure costs
        these columns only (logged once).
        """
        from .gait.body_telemetry import TEXT_COLUMNS

        out: dict[str, Any] = {
            key: "" if key in TEXT_COLUMNS else float("nan") for key in tuple(self.body_columns or ())
        }
        layouts = self.__dict__.get("_body_layouts") or []
        layout = layouts[env_index] if env_index < len(layouts) else None
        if not out or trace is None or layout is None:
            return out
        try:
            from .gait.body_telemetry import episode_body_telemetry

            values = episode_body_telemetry(trace, layout, settle_steps=self.settle_steps, stance=screen)
        except Exception:  # noqa: BLE001 - a diagnostic must not sink a run
            self._warn_body("an episode's body columns could not be reduced")
            return out
        out.update({key: value for key, value in values.items() if key in out})
        return out

    def _capture_ledger_only(self, trace: Any, env_index: int) -> None:
        """Keep one episode's ledger-only values: its screen metrics, saturating actuator, spawn, posture and body.

        Ledger-only: nothing publishes them to the plateau callback, so the
        saturating-actuator, spawn, head posture, hip roll and body columns
        can never reach ``gate_progress.npz``.  An unmeasured value reads NaN
        (empty text).
        """
        screen = self._episode_screen(trace)
        self.__dict__.setdefault("_current_eval_screen", []).append(screen)
        try:
            store = self.__dict__.setdefault("_current_eval_ledger_only", {})
            values = {
                **self._episode_saturation(trace, env_index),
                **self._episode_spawn(trace, env_index),
                **self._episode_posture(trace, env_index),
                **self._episode_body(trace, env_index, screen),
            }
            for key, value in values.items():
                store.setdefault(key, []).append(value)
        except Exception:  # noqa: BLE001 - a diagnostic must not sink a run
            self._warn_ledger("an episode's ledger-only values could not be kept")

    def _warn_ledger(self, message: str) -> None:
        if not self.__dict__.get("_warned_ledger", False):
            self._warned_ledger = True
            logger.warning("Eval-episode ledger: %s; those values read NaN.", message, exc_info=True)

    def _publish_pad_telemetry(self) -> None:
        """Append this evaluation's per-episode pad values (all NaN when its capture failed)."""
        current = self.__dict__.get("_current_eval_foot_pad", {})
        failed = self.__dict__.get("_pad_failed", False)
        self.__dict__.setdefault("evaluations_foot_pad", []).append(
            {key: [float("nan")] * len(values) if failed else list(values) for key, values in current.items()}
        )

    def _publish_leg_dc(self) -> None:
        """Append this evaluation's sagittal leg DC in degrees, from the action DC just published.

        Mapped through the first evaluation sub-env's action map (every
        sub-env runs the same model); NaN for every key when the DC is
        unmeasured or the map cannot be read.
        """
        pairs = tuple(self.__dict__.get("leg_dc_pairs", ()) or ())
        values: dict[str, float] = {pair.key: float("nan") for pair in pairs}
        setup = self.__dict__.get("_foot_setup") or []
        series = self.__dict__.get("evaluations_action_dc") or []
        extended = bool(self.report_extensions)
        if extended:
            from .gait.balance_telemetry import mirror_even_key

            values.update({mirror_even_key(pair): float("nan") for pair in pairs})
        if pairs and setup and series and series[-1]:
            try:
                values = leg_dc_degrees(setup[0][0], pairs, series[-1])
                if extended:
                    values.update(leg_dc_mean_degrees(setup[0][0], pairs, series[-1]))
            except Exception:  # noqa: BLE001 - a diagnostic must not sink a run
                if not self.__dict__.get("_warned_leg_dc", False):
                    self._warned_leg_dc = True
                    logger.warning(
                        "Leg DC: the action DC could not be mapped to joint targets; it reads NaN.", exc_info=True
                    )
        self.__dict__.setdefault("evaluations_leg_dc", []).append(values)

    @staticmethod
    def termination_cause(info: Mapping[str, Any]) -> str:
        """The cause of the episode whose last ``info`` this is: its ``termination_reason``, or how it ended.

        A VecEnv marks a time-limit end ``TimeLimit.truncated``; a terminated
        episode carries the env's ``termination_reason`` (``"terminated"``
        when the env gave none), the stance report's reading.
        """
        if info.get("TimeLimit.truncated"):
            return "truncated"
        reason = info.get("termination_reason")
        return str(reason) if reason else "terminated"

    def _log_success_callback(self, locals_: dict[str, Any], globals_: dict[str, Any]) -> None:
        """Capture evaluation velocity and duty; never delegate SB3's success collection."""

        info = locals_["info"]
        env_index = int(locals_.get("i", 0))
        self._capture_pad(locals_, env_index, bool(locals_["done"]))
        terms: dict[str, float] = {}  # this step's finite reward terms, for the full-horizon/fall split
        for key, value in info.items():
            if not key.startswith("reward_"):
                continue
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if math.isfinite(number):
                self._reward_term_sums[key] = self._reward_term_sums.get(key, 0.0) + number
                terms[key] = number
        forward_vel = info.get("forward_vel")
        if forward_vel is not None:
            value = float(forward_vel)
            if math.isfinite(value):
                self._episode_forward_sums[env_index] = self._episode_forward_sums.get(env_index, 0.0) + value
                self._episode_forward_counts[env_index] = self._episode_forward_counts.get(env_index, 0) + 1

        # Duty is accumulated only after the settling window, because a policy
        # that corrects reset randomisation may legitimately move a foot doing
        # it -- and settling is the capability stage 1a exists to certify.
        step_index = self._episode_steps.get(env_index, 0)
        self._episode_steps[env_index] = step_index + 1
        if self.command_evaluation is not None and step_index == 0:
            # The first step's command is the reset's draw, which fixes a walk episode's family.
            self._episode_command_families[env_index] = info_command_family(info)
        self._capture_action(locals_, env_index, after_settle=step_index >= self.settle_steps)
        if step_index >= self.settle_steps:
            stance = derive_stance_info(info)
            if stance:
                self._episode_measured[env_index] = self._episode_measured.get(env_index, 0) + 1
                self._episode_unsupported[env_index] = self._episode_unsupported.get(env_index, 0) + int(
                    stance["unsupported_duty"]
                )
                self._episode_bilateral[env_index] = self._episode_bilateral.get(env_index, 0) + int(
                    stance["bilateral_support_duty"]
                )

        if locals_["done"]:
            count = self._episode_forward_counts.pop(env_index, 0)
            total = self._episode_forward_sums.pop(env_index, 0.0)
            self._current_eval_forward_velocities.append(total / count if count else float("nan"))

            measured = self._episode_measured.pop(env_index, 0)
            unsupported = self._episode_unsupported.pop(env_index, 0)
            bilateral = self._episode_bilateral.pop(env_index, 0)
            self._episode_steps.pop(env_index, None)
            # NaN for an episode with no measurable tail (shorter than the
            # settling window, or an env that reports no foot contacts). The
            # panel builder drops those rather than scoring them as zero.
            self._current_eval_unsupported_duties.append(unsupported / measured if measured else float("nan"))
            self._current_eval_bilateral_duties.append(bilateral / measured if measured else float("nan"))
            self.__dict__.setdefault("_current_eval_termination_causes", []).append(self.termination_cause(info))
            if self.command_evaluation is not None:
                self._current_eval_command_families.append(self._episode_command_families.pop(env_index))
            self._reward_term_episodes += 1
            self._prev_action.pop(env_index, None)
            self._prev_prev_action.pop(env_index, None)

        if self.report_extensions:
            self._capture_term_split(terms, env_index, bool(locals_["done"]))
            self._capture_touch(env_index, step_index, bool(locals_["done"]))
            self._capture_live(env_index, bool(locals_["done"]))
            self._capture_leg_achieved(env_index, step_index, bool(locals_["done"]))

    def _capture_term_split(self, terms: Mapping[str, float], env_index: int, done: bool) -> None:
        """Sum each episode's reward terms apart, and at its end add them to the full-horizon or the fallen sums.

        Beside ``_reward_term_sums``, which stays as it was: *terms* are the
        finite ``reward_*`` values the step added to it, so the two kinds'
        sums add up to the evaluation's.  An episode is full-horizon when its
        step count reaches :attr:`horizon`.
        """
        try:
            sums = self.__dict__.setdefault("_episode_term_sums", {}).setdefault(env_index, {})
            steps = self.__dict__.setdefault("_episode_term_steps", {})
            steps[env_index] = steps.get(env_index, 0) + 1
            for key, number in terms.items():
                sums[key] = sums.get(key, 0.0) + number
            if done:
                self.__dict__.setdefault("_current_eval_episode_envs", []).append(env_index)
                kind = "full_horizon" if steps.pop(env_index, 0) >= self.horizon else "fall"
                split = self.__dict__.setdefault("_split_term_sums", {"full_horizon": {}, "fall": {}})
                counts = self.__dict__.setdefault("_split_term_episodes", {"full_horizon": 0, "fall": 0})
                for key, value in self._episode_term_sums.pop(env_index, {}).items():
                    split[kind][key] = split[kind].get(key, 0.0) + value
                counts[kind] += 1
        except Exception:  # noqa: BLE001 - a diagnostic must not sink a run
            return

    def seed_prior_history(self, n_evals: int) -> None:
        """Pad the parallel per-eval capture series for *n_evals* seeded evals.

        On a same-stage resume, ``curriculum.seed_resume_eval_state`` restores
        SB3's ``evaluations_*`` lists from the stage's published
        ``evaluations.npz`` — but the prior session's per-eval captures
        (duties, velocities, action statistics, reward terms) are not in that
        file.  ``StageGatePlateauCallback`` resolves these series by the
        ABSOLUTE index into ``evaluations_results``; without padding, every
        post-resume evaluation's index points past the end of each series,
        the stance panel resolves to ``None``, and the gate telemetry
        (``gate_progress.npz`` appends, ``diagnostics/eval_*`` scalars)
        silently stops for the rest of the session.  The placeholders are the
        exact values ``_on_step``/``_publish_action_statistics`` append for an
        unmeasured evaluation, which every consumer already treats as
        "no data for this eval".  The seeded evaluations' rows of
        ``gate_progress.npz``, their per-actuator matrices among them, come
        from the prior session's file
        (``StageGatePlateauCallback.seed_prior_gate_progress``), not from
        these placeholders.
        """
        for _ in range(n_evals):
            self.evaluations_forward_velocities.append([])
            self.evaluations_unsupported_duties.append([])
            self.evaluations_bilateral_duties.append([])
            self.evaluations_action_dc.append([])
            self.evaluations_action_ac_rms.append([])
            self.evaluations_action_delta.append(float("nan"))
            self.evaluations_action_jerk.append(float("nan"))
            self.evaluations_reward_terms.append({})
            self.__dict__.setdefault("evaluations_foot_pad", []).append({})
            self.__dict__.setdefault("evaluations_leg_dc", []).append({})
            self.__dict__.setdefault("evaluations_termination_causes", []).append([])
            # The extensions' series (the seeded rows of gate_progress.npz, the force matrix's among them,
            # come from the prior file, never from these placeholders).
            self.__dict__.setdefault("evaluations_screen_v2", []).append(None)
            self.__dict__.setdefault("evaluations_actuator_force_frac", []).append([])
            self.__dict__.setdefault("evaluations_reward_terms_split", []).append({})
            self.__dict__.setdefault("evaluations_touch_share", []).append({})
            self.__dict__.setdefault("evaluations_leg_achieved", []).append({})
            self.__dict__.setdefault("evaluations_timing", []).append({})
            if self.command_evaluation is not None:
                # The plan's families, which a resume that keeps the run's seed rolled, so the series stays one
                # label per return (evaluations.npz carries it, _persist_command_families);
                # curriculum.seed_resume_eval_state then puts the record's own families in their place when the
                # record carries them.
                self.evaluations_command_families.append(list(self.command_evaluation.families))

    def _persist_command_families(self) -> None:
        """Add each evaluation's command families to the ``evaluations.npz`` SB3 has just written (a live stage).

        Under :data:`~environments.shared.curriculum.command_evaluation.EVALUATION_COMMAND_FAMILIES_KEY`,
        aligned with ``results``, beside every key SB3 wrote, so a reader of
        the record (the handoff sidecar, a same-stage resume) scores each
        evaluation as ``RobustBestModelCallback`` did.  Run in the same step
        as SB3's write, before ``PublishEvalArtifactsCallback`` copies the
        file to the stage directory.  A failure is logged and costs the key,
        never the run; under command_mode "none" this is never called.
        """
        log_path = getattr(self, "log_path", None)
        if log_path is None:
            return
        path = Path(f"{log_path}.npz")  # SB3's log_path is the "<dir>/evaluations" prefix np.savez extends
        try:
            with np.load(path) as record:
                arrays = {key: record[key] for key in record.files}
            families = np.asarray(self.evaluations_command_families, dtype=str)
            if families.shape != np.shape(arrays["results"]):
                raise ValueError(
                    f"the command families {families.shape} do not align with the results {np.shape(arrays['results'])}"
                )
            arrays[EVALUATION_COMMAND_FAMILIES_KEY] = families
            np.savez(path, **arrays)
        except Exception:  # noqa: BLE001 - a record's extra key must not sink a run
            logger.warning("Could not record the evaluations' command families in %s", path, exc_info=True)

    def seed_prior_record(self, directory: "str | Path", *, max_timesteps: int | None = None) -> int:
        """Keep the prior session's ``eval_episodes.csv`` rows at or before *max_timesteps* (a same-stage resume).

        Called by ``curriculum.seed_resume_eval_state`` with the directory of
        the ``evaluations.npz`` it seeds from; a no-op (0) without a ledger.
        """
        ledger = self.__dict__.get("_ledger")
        if ledger is None:
            return 0
        return int(ledger.seed_prior(Path(directory) / EVAL_LEDGER_FILENAME, max_timesteps=max_timesteps))

    def _publish_action_statistics(self) -> None:
        """Reduce one evaluation's accumulators into the published series.

        The DC/AC split is the whole point. ``mean(a)`` per actuator is the
        static target the policy commands -- the distance from the home
        control, which under ``home-keyframe-residual/v1`` is exactly
        ``action = 0`` (the home keyframe's control targets, not necessarily
        its joint pose: the trex ankles carry an authored preload).
        ``sqrt(mean(a^2) - mean(a)^2)`` is what it does *around* that pose. The
        two answer different questions and a pooled standard deviation over
        actuators and time (which is what ``diagnostics.action_std`` computes)
        cannot separate them.
        """
        count = self._action_count
        if count and self._action_sum is not None:
            mean = self._action_sum / count
            var = np.maximum(self._action_sq_sum / count - mean * mean, 0.0)
            self.evaluations_action_dc.append([float(v) for v in mean])
            self.evaluations_action_ac_rms.append([float(v) for v in np.sqrt(var)])
            # Per differencing opportunity, so they invert directly through
            # the reward formulas without an edge-effect bias.
            self.evaluations_action_delta.append(
                self._action_delta_sum / self._action_delta_count if self._action_delta_count else float("nan")
            )
            self.evaluations_action_jerk.append(
                self._action_jerk_sum / self._action_jerk_count if self._action_jerk_count else float("nan")
            )
        else:
            self.evaluations_action_dc.append([])
            self.evaluations_action_ac_rms.append([])
            self.evaluations_action_delta.append(float("nan"))
            self.evaluations_action_jerk.append(float("nan"))
        episodes = self._reward_term_episodes
        self.evaluations_reward_terms.append(
            {key: value / episodes for key, value in self._reward_term_sums.items()} if episodes else {}
        )

    def _on_step(self) -> bool:
        evaluation_due = self.eval_freq > 0 and self.n_calls % self.eval_freq == 0
        plan = self.command_evaluation
        # Report-only (eval_seconds): the evaluation's wall-clock duration counts from here, before any of it runs.
        started = time.perf_counter() if evaluation_due and self.report_extensions else None
        if evaluation_due:
            self._reset_forward_velocity_capture()
            if plan is not None:
                # The next reset (evaluate_policy's first) is seeded: the command stream restarts at episode 0, so
                # this evaluation rolls the plan's episodes, as every other evaluation of the run does.
                self.eval_env.seed(plan.seed)
                self._episode_command_families.clear()
                self._current_eval_command_families = []
            elif self.evaluation_seed is not None:
                # The same for a reseeded command-free stage (D-D80): this evaluation rolls the same spawns, push
                # schedules and opt-in plant draws as every other evaluation of the run (an opt-in observation
                # noise, drawn every step, only while episode lengths agree: train_base.in_training_evaluation_seed).
                self.eval_env.seed(self.evaluation_seed)
            self._begin_pad_capture()
            if self.report_extensions:
                self._begin_touch_capture()  # after the pad capture's, which resolves the touch layouts
                self._begin_live_capture()  # likewise
                self._begin_leg_achieved_capture()  # likewise

        try:
            continue_training = super()._on_step()
        finally:
            # Off the env before any other callback steps it (the curriculum's own panels), and
            # whether or not the evaluation raised.
            if evaluation_due:
                self._end_pad_capture()

        if evaluation_due:
            self.evaluations_forward_velocities.append(list(self._current_eval_forward_velocities))
            self.evaluations_unsupported_duties.append(list(self._current_eval_unsupported_duties))
            self.evaluations_bilateral_duties.append(list(self._current_eval_bilateral_duties))
            self.__dict__.setdefault("evaluations_termination_causes", []).append(
                list(self.__dict__.get("_current_eval_termination_causes", []))
            )
            if plan is not None:
                families = list(self._current_eval_command_families)
                self.evaluations_command_families.append(families)
                if families != list(plan.families):
                    logger.warning(
                        "Evaluation at step %d rolled command families %s, not the plan's %s (seed %d)",
                        self.num_timesteps,
                        dict(Counter(families)),
                        plan.family_counts(),
                        plan.seed,
                    )
                self._persist_command_families()
            self._publish_action_statistics()
            self._publish_pad_telemetry()
            self._publish_leg_dc()
            if self.report_extensions:
                # After every existing publish; each appends exactly one entry per evaluation, a placeholder
                # when it fails, so every series stays aligned with the evaluation index.
                self._publish_actuator_force_frac()
                self._publish_reward_terms_split()
                self._publish_screen()
                self._publish_touch_share()  # before the ledger, whose rows read it
                self._publish_ledger()
                self._publish_leg_achieved()  # gate_progress.npz only: no ledger row reads it
                self._publish_timing(started)  # last: the evaluation's duration ends with its publishes

        # After this call's evaluation, so a checkpoint saved on this call has its evaluation's rows on disk.
        flush_every = self.ledger_flush_every_calls
        if flush_every and self.n_calls % flush_every == 0:
            self.flush_records()

        return bool(continue_training)

    def flush_records(self) -> bool:
        """Rewrite ``eval_episodes.csv`` when it holds rows not yet written; ``True`` when it wrote.

        Called on the checkpoint cadence, at training end (an early or gate
        stop included: SB3 ends ``learn()`` through ``on_training_end``), and
        by the trainer after the final save of an interrupt it saves, which
        skips that hook (``train_base._flush_report_records``).
        """
        ledger = self.__dict__.get("_ledger")
        if not self.report_extensions or ledger is None:
            return False
        return bool(ledger.write())

    def _on_training_end(self) -> None:
        parent = getattr(super(), "_on_training_end", None)
        if callable(parent):
            parent()
        self.flush_records()

    def _force_frac_width(self) -> int | None:
        """The force matrix's row width (the model's ``nu``) where the recorder runs; ``None`` elsewhere."""
        setup = self.__dict__.get("_foot_setup") or []
        nu = getattr(setup[0][1], "nu", None) if self.foot_pad_keys and setup else None
        return None if nu is None else int(nu)

    def _publish_actuator_force_frac(self) -> None:
        """Append this evaluation's per-actuator force fraction: the mean over its episodes with a window.

        Always ``nu`` long where the recorder runs (NaN when unmeasured: a
        failed capture, a disabled balance capture, no episode with a
        window), because one ``[]`` row would drop the matrix from
        ``gate_progress.npz`` for the rest of the run; ``[]`` only where no
        recorder runs, which keeps the matrix out of the file there.
        """
        row: list[float] = []
        try:
            width = self._force_frac_width()
            if width is not None:
                row = [float("nan")] * width
                rows = [
                    np.asarray(value, dtype=np.float64)
                    for value in self.__dict__.get("_current_eval_actuator_frac", [])
                ]
                usable = (
                    rows
                    and self.balance_keys
                    and not self.__dict__.get("_pad_failed", False)
                    and not self.__dict__.get("_balance_disabled", False)
                    and all(value.shape == (width,) for value in rows)
                )
                if usable:
                    stack = np.stack(rows)
                    finite = np.isfinite(stack)
                    count = finite.sum(axis=0)
                    means = np.where(count > 0, np.where(finite, stack, 0.0).sum(axis=0) / np.maximum(count, 1), np.nan)
                    row = [float(value) for value in means]
        except Exception:  # noqa: BLE001 - a diagnostic must not sink a run
            self._warn_balance("an evaluation's actuator force fraction could not be reduced")
        self.__dict__.setdefault("evaluations_actuator_force_frac", []).append(row)

    def _publish_reward_terms_split(self) -> None:
        """Append this evaluation's reward terms split into its full-horizon and fallen episodes' means.

        The keys are the evaluation's reward terms (``evaluations_reward_terms``);
        a kind with no episode reads NaN, and
        ``n_fh * full_horizon + n_fall * fall = n * all`` per term.
        """
        entry: dict[str, dict[str, float]] = {}
        try:
            terms = (self.__dict__.get("evaluations_reward_terms") or [{}])[-1] or {}
            sums = self.__dict__.get("_split_term_sums") or {}
            counts = self.__dict__.get("_split_term_episodes") or {}
            for kind in ("full_horizon", "fall"):
                count = int(counts.get(kind, 0))
                kind_sums = sums.get(kind, {})
                entry[kind] = {key: (kind_sums.get(key, 0.0) / count if count else float("nan")) for key in terms}
        except Exception:  # noqa: BLE001 - a diagnostic must not sink a run
            entry = {}
        self.__dict__.setdefault("evaluations_reward_terms_split", []).append(entry)

    def _publish_screen(self) -> None:
        """Append this evaluation's in-training v2 screen (``None`` when unmeasured) and its ledger columns.

        The stage's own ``evaluate_stance_v2_gate(..., in_training=True)`` on
        this evaluation's episodes, when every one of them has metrics: the
        gate's bars at yaw 0 on the evaluation env's own resets, without
        the statue-relative criteria.  It is never a verdict: the
        certificate applies the full decision on its own panel.  The
        per-episode metrics are dropped after it (memory).
        """
        entry: dict[str, Any] | None = None
        thresholds = self.screen_thresholds
        metrics = list(self.__dict__.get("_current_eval_screen", []))
        self._current_eval_screen = []
        results = self.__dict__.get("evaluations_results") or []
        episodes = len(results[-1]) if results else len(metrics)
        if (
            thresholds is not None
            and metrics
            and len(metrics) == episodes
            and all(row is not None for row in metrics)
            and not self.__dict__.get("_pad_failed", False)
        ):
            try:
                from .curriculum.stance_gate_v2 import evaluate_stance_v2_gate

                result = evaluate_stance_v2_gate(
                    metrics, thresholds, horizon=self.horizon, control_dt=self.control_dt, in_training=True
                )
                entry = {**result.as_dict(), "episode_reasons": [list(reasons) for reasons in result.episode_reasons]}
            except Exception:  # noqa: BLE001 - a diagnostic must not sink a run
                self._warn_ledger("the in-training screen could not be judged")
                entry = None
        self.__dict__.setdefault("evaluations_screen_v2", []).append(entry)
        if thresholds is not None and self._foot_keys():
            from .curriculum.stance_gate_v2 import reason_key

            store = self.__dict__.setdefault("_current_eval_ledger_only", {})
            reasons = entry["episode_reasons"] if entry is not None else None
            store["screen_v2_clean"] = [int(not r) for r in reasons] if reasons else [float("nan")] * episodes
            store["screen_v2_reasons"] = (
                [";".join(dict.fromkeys(reason_key(reason) for reason in r)) for r in reasons]
                if reasons
                else [""] * episodes
            )

    def _ledger_rows(self) -> list[dict[str, Any]]:
        """This evaluation's ledger rows: outcomes, the screen, saturation, spawn, foot, balance, force, posture, body,
        touch, fall side and spawn velocity.

        Positionally aligned, as every per-episode series is: the outcome
        columns from ``evaluations_results[-1]``, ``evaluations_length[-1]``
        and the causes; the foot, balance and force columns from this
        evaluation's ``evaluations_foot_pad`` record; the screen,
        saturating-actuator, spawn, posture and body columns from the
        ledger-only store; the touch-share columns from this evaluation's
        ``evaluations_touch_share`` record; the ``live_`` fall-side and spawn
        columns from this evaluation's own store (:meth:`_capture_live`).
        The head posture and hip roll columns, then the body columns, then
        the touch-share columns, then the ``live_`` columns, come last, so a
        ledger written before them keeps every column where it was.  A
        column whose values are not one per episode reads ``""``.
        """
        results = self.__dict__.get("evaluations_results") or []
        lengths = self.__dict__.get("evaluations_length") or []
        timesteps = self.__dict__.get("evaluations_timesteps") or []
        if not results or len(lengths) != len(results) or len(timesteps) != len(results):
            return []
        rewards = [float(value) for value in results[-1]]
        episode_lengths = [float(value) for value in lengths[-1]]
        count = len(rewards)

        def aligned(values: Any, blank: Any = "") -> list[Any]:
            return list(values) if values is not None and len(values) == count else [blank] * count

        causes = aligned((self.__dict__.get("evaluations_termination_causes") or [[]])[-1])
        envs = aligned(self.__dict__.get("_current_eval_episode_envs"))
        pads = (self.__dict__.get("evaluations_foot_pad") or [{}])[-1] or {}
        store = self.__dict__.get("_current_eval_ledger_only") or {}
        columns: dict[str, list[Any]] = {
            "evaluation": [len(results) - 1] * count,
            "timesteps": [int(timesteps[-1])] * count,
            "episode": list(range(count)),
            "env": envs,
            "return": rewards,
            "length": [int(value) if float(value).is_integer() else value for value in episode_lengths],
            "full_horizon": [int(value >= self.horizon) for value in episode_lengths],
            "cause": causes,
        }
        for key in ("screen_v2_clean", "screen_v2_reasons", *SATURATED_ACTUATOR_COLUMNS):
            if key in store:
                columns[key] = aligned(store[key])
        for key in self._spawn_columns():
            if key in store:
                columns[key] = aligned(store[key])
        labels = [
            key[: -len("_sole_cop_fore_aft_gate")]
            for key in self.foot_pad_keys
            if key.endswith("_sole_cop_fore_aft_gate")
        ]
        for label in labels:
            for field in _LEDGER_FOOT_FIELDS:
                key = f"{label}_{field}"
                if key in pads:
                    columns[key] = aligned(pads[key])
        for column, field in _LEDGER_EPISODE_MAXIMA:
            keys = [f"{label}_{field}" for label in labels if f"{label}_{field}" in pads]
            if keys:
                columns[column] = aligned(_episode_max_over_feet([pads[key] for key in keys]))
        for key in tuple(self.balance_keys or ()):
            columns[key] = aligned(pads.get(key))
        for key in tuple(self.posture_columns or ()) + tuple(self.body_columns or ()):
            if key in store:
                columns[key] = aligned(store[key])
        # Last, after every column above, and never over one of them.
        touch = (self.__dict__.get("evaluations_touch_share") or [{}])[-1] or {}
        for key in tuple(self.touch_share_columns or ()):
            if key not in columns:
                columns[key] = aligned(touch.get(key))
        live = self.__dict__.get("_current_eval_live") or {}
        for key in tuple(self.live_columns or ()):
            if key not in columns:
                columns[key] = aligned(live.get(key))
        return [{name: values[row] for name, values in columns.items()} for row in range(count)]

    def _publish_ledger(self) -> None:
        """Append this evaluation's rows to the ledger; rewrite ``eval_episodes.csv`` only without a flush cadence.

        With :attr:`ledger_flush_every_calls` the file is rewritten on that
        cadence instead (:meth:`_on_step`, :meth:`flush_records`).
        """
        ledger = self.__dict__.get("_ledger")
        try:
            if ledger is not None:
                ledger.extend(self._ledger_rows())
        except Exception:  # noqa: BLE001 - a diagnostic must not sink a run
            self._warn_ledger("an evaluation's rows could not be assembled")
        finally:
            self._current_eval_ledger_only = {}
        if ledger is not None and not self.ledger_flush_every_calls:
            ledger.write()


def _actuator_name(model: Any, index: int) -> str:
    """Actuator *index*'s name in *model* (the action's order), or ``actuator[<index>]`` when it has none."""
    try:
        import mujoco

        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, int(index))
    except Exception:  # noqa: BLE001 - a name is a label only
        name = None
    return str(name) if name else f"actuator[{int(index)}]"


def _episode_max_over_feet(series: "list[Any]") -> list[float] | None:
    """Per episode, the maximum over the feet of their finite values (NaN where none is); ``None`` unless aligned.

    The gate's ``max_sole_cop_fore_aft`` is the maximum over the box feet it
    measured, so a foot with no value in an episode is skipped, not read as 0.
    """
    if not series or any(values is None for values in series) or len({len(values) for values in series}) != 1:
        return None
    out = []
    for episode in zip(*series):
        finite = [float(value) for value in episode if math.isfinite(float(value))]
        out.append(max(finite) if finite else float("nan"))
    return out


def _declared_bar(curriculum_kwargs: Any, key: str) -> float | None:
    """The stage's declared bar for *key* as a finite float, or ``None`` when it declares none."""
    value = curriculum_kwargs.get(key) if isinstance(curriculum_kwargs, Mapping) else None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        return None
    return float(value)


@dataclass(frozen=True)
class _GateMetric:
    key: str
    label: str
    threshold: float
    value: float | None
    sample_count: int
    percent: bool = False
    #: Samples this metric needs before it can be followed.  ``None`` means
    #: the stage's ``min_eval_episodes``.  The stance duty overrides it: the
    #: gate certifies on ``ceil(min_eval_episodes x min_full_horizon_fraction)``
    #: duty episodes, so requiring the full panel size here made a 39-of-40
    #: panel report ``eval_gate_met = 0`` while the curriculum advanced on it.
    min_samples: int | None = None
    #: True when the threshold is an upper bound the metric must stay under
    #: (``stance_quality/v1``'s duty ceilings) rather than a floor it must
    #: clear. Without the distinction a ceiling read as a floor inverts:
    #: a policy chattering at duty 0.3 against a 0.02 ceiling would be
    #: reported as comfortably passing.
    ceiling: bool = False

    def is_failing(self) -> bool:
        if self.value is None:
            return False
        return self.value > self.threshold if self.ceiling else self.value < self.threshold


class StageGatePlateauCallback(_BaseCallback):  # type: ignore[misc]
    """Warn once when the currently blocking evaluation gate stops moving.

    A plateau is a small range over the latest ``plateau_window`` deterministic
    evaluations, normalized by that metric's configured gate.  The callback
    follows the most behaviorally specific failing gate: forward velocity,
    the stance criteria, episode length, then reward.  It disarms after meaningful
    movement or a gate pass and can warn again only after a later plateau.

    This callback is diagnostic only.  It never stops training and is separate
    from both curriculum advancement and collapse early stopping.
    """

    # Ordered most behaviourally specific first. The stance metrics sit above
    # episode length and reward because on a stance-gated stage they ARE the
    # gate: without them the callback would follow mean_reward and hand out
    # reward-tuning guidance for a stage whose blocking criterion is foot
    # contact, which is worse than silence.
    _METRIC_PRIORITY = (
        "mean_forward_vel",
        "mean_unsupported_duty",
        "full_horizon_fraction",
        "mean_episode_length",
        "mean_reward",
    )

    _GUIDANCE = {
        "mean_forward_vel": (
            "Inspect gait stability, actuator saturation, and locomotion reward balance before tuning the optimizer."
        ),
        "mean_episode_length": (
            "Inspect termination reasons, posture, and balance stability before tuning the optimizer."
        ),
        "mean_unsupported_duty": (
            "Inspect foot contact forces, the action smoothness and jerk penalties, and exploration noise: "
            "the policy is spending too much time with neither foot loaded."
        ),
        "full_horizon_fraction": (
            "Inspect termination reasons and the reset distribution before tuning the optimizer: "
            "episodes are ending early rather than degrading in quality."
        ),
        "mean_reward": (
            "Inspect reward components and policy diagnostics to identify which behavior has stopped improving."
        ),
    }

    #: Declared at class scope so an instance built without ``__init__``
    #: still has them. The suite constructs this callback with
    #: ``object.__new__`` to exercise the plateau logic without
    #: stable-baselines3, and a new instance attribute only ``__init__`` set
    #: would turn every one of those tests into an AttributeError.
    _gate_progress_dir: "Path | None" = None
    _gate_progress_timesteps: list[int] = []
    _gate_progress: dict[str, list[float]] = {}
    _gate_progress_seeded = 0
    _warned_gate_progress_unwritable = False

    #: ``gate_progress.npz``'s per-actuator matrices, each with the capture
    #: callback's series its rows come from.
    _GATE_PROGRESS_MATRICES = (
        ("action_dc_per_actuator", "evaluations_action_dc"),
        ("action_ac_rms_per_actuator", "evaluations_action_ac_rms"),
        ("actuator_force_frac_per_actuator", "evaluations_actuator_force_frac"),
    )

    def __init__(
        self,
        eval_callback: StageAwareEvalCallback,
        *,
        stage: "int | str",
        curriculum_kwargs: dict[str, Any],
        plateau_window: int = 5,
        min_relative_variation: float = 0.05,
        horizon: int = 1000,
        gate_progress_dir: "str | Path | None" = None,
        control_dt: float = 0.01,
        verbose: int = 0,
    ) -> None:
        if not _SB3_AVAILABLE:
            raise ImportError(
                "stable-baselines3 is required for StageGatePlateauCallback. "
                "Install with: pip install stable-baselines3"
            )
        if plateau_window < 2:
            raise ValueError("plateau_window must be at least 2 evaluations")
        if min_relative_variation < 0.0:
            raise ValueError("min_relative_variation must be non-negative")
        super().__init__(verbose)
        self.eval_callback = eval_callback
        self.horizon = int(horizon)
        self.stage = stage
        self.curriculum_kwargs = dict(curriculum_kwargs)
        self.plateau_window = plateau_window
        self.min_relative_variation = min_relative_variation
        self._last_seen_n_evals = 0
        self._histories: dict[str, list[float]] = {key: [] for key in self._METRIC_PRIORITY}
        self._plateau_active = False
        self._plateau_metric: str | None = None
        # Seconds per control step: `timestep * frame_skip`, needed to turn the
        # jerk/delta ratio into a frequency rather than a bare ratio.
        self.control_dt = float(control_dt) if control_dt and control_dt > 0 else 0.01
        # Per-evaluation gate criteria, persisted to `gate_progress.npz`.
        self._gate_progress_dir = None if gate_progress_dir is None else Path(gate_progress_dir)
        self._gate_progress_timesteps: list[int] = []
        self._gate_progress: dict[str, list[float]] = {}
        # Per matrix, one per-actuator row per recorded evaluation (`[]`: unmeasured).
        self._gate_progress_rows: dict[str, list[list[float]]] = {}
        # Rows a same-stage resume carried over from the prior session's file.
        self._gate_progress_seeded = 0
        self._warned_gate_progress_unwritable = False

    @staticmethod
    def _finite_mean(values: Any) -> float | None:
        array = np.asarray(values, dtype=float).reshape(-1)
        finite = array[np.isfinite(array)]
        if finite.size == 0:
            return None
        return float(np.mean(finite))

    @staticmethod
    def _finite_count(values: Any) -> int:
        array = np.asarray(values, dtype=float).reshape(-1)
        return int(np.count_nonzero(np.isfinite(array)))

    def _series(self, attribute: str, index: int) -> Any | None:
        """One evaluation's per-episode series from the capture callback."""
        history = getattr(self.eval_callback, attribute, None) or []
        return history[index] if index < len(history) else None

    def _stance_panel(self, index: int) -> Any | None:
        """This evaluation's stance panel, or ``None`` if it cannot be built.

        Built with the same :mod:`~environments.shared.curriculum.stance_gate`
        reduction the curriculum runs, so what this callback plots is what the
        gate decides. Reducing the duties here independently is how the
        TensorBoard curve came to disagree with the gate by 8x: the scalar
        averaged every episode while the gate averages the full-horizon ones
        only, and on a panel with 5 early failures at duty 0.60 among 35 clean
        episodes at 0.01 that reads 0.084 against a 0.02 ceiling the policy
        was actually clearing.
        """
        from .curriculum.stance_gate import stance_panel_from_episode_duties

        duties = self._series("evaluations_unsupported_duties", index)
        lengths = self._series("evaluations_length", index)
        rewards = self._series("evaluations_results", index)
        if duties is None or lengths is None or rewards is None:
            return None
        if not len(duties) or len(duties) != len(lengths) or len(duties) != len(rewards):
            # Positional alignment is the whole contract; a mismatch pairs each
            # duty with the wrong episode's length.
            return None
        try:
            return stance_panel_from_episode_duties(
                episode_lengths=[float(v) for v in lengths],
                episode_duties=[float(v) for v in duties],
                episode_rewards=[float(v) for v in rewards],
                horizon=self.horizon,
            )
        except (TypeError, ValueError):
            return None

    def _full_horizon_mean(self, attribute: str, index: int) -> float | None:
        """Mean of a per-episode series over full-horizon episodes only.

        The set the gate's duty is measured over.  Averaging a stance share
        over a different set than the gated one is what makes the three
        shares stop summing to 1 and the pair stop being readable together.
        """
        return self._full_horizon_mean_of(self._series(attribute, index), self._series("evaluations_length", index))

    def _full_horizon_mean_of(self, series: Any, lengths: Any) -> float | None:
        """:meth:`_full_horizon_mean` of a per-episode *series* aligned with the episode *lengths*."""
        if series is None or lengths is None or len(series) != len(lengths):
            return None
        kept = [
            float(value)
            for value, length in zip(series, lengths)
            if float(length) >= self.horizon and math.isfinite(float(value))
        ]
        return float(np.mean(kept)) if kept else None

    def _foot_telemetry_scalars(self, index: int) -> dict[str, float]:
        """This evaluation's pad telemetry and sagittal leg DC, one float per key (NaN: unmeasured).

        The keys are fixed by the capture callback's first evaluation
        (``foot_pad_keys``, ``leg_dc_pairs``) and by the stage's declared
        ``max_sole_cop_fore_aft`` bar, so every evaluation supplies the same
        set and none is dropped from ``gate_progress.npz`` as a short series.

        * Each pad key is the mean of its per-episode values over the
          full-horizon episodes -- the set the duty and the bilateral share
          are averaged over -- so an early fall's transient does not read as
          a posture.
        * ``max_sole_cop_fore_aft_mean`` (a model with a box pad) is the mean
          over the same episodes of each episode's maximum over the feet of
          ``<label>_sole_cop_fore_aft_gate``: the episode's own
          ``max_sole_cop_fore_aft``, the number the gate's rail reads.  The
          maximum over the feet of the per-foot means is only a lower bound
          of it, an equality only when one foot is the worse one in every
          episode.  With the stage's bar declared,
          ``max_sole_cop_fore_aft_over_bar_fraction`` is the fraction of
          those episodes whose value exceeds the bar (``value > bar``, the
          gate's comparison): the rail's own criterion on this panel.  An
          episode measured on no foot is left out of both.
        * ``max_foot_cop_fore_aft_mean`` (a model whose feet declare a
          support span: the T. rex) is the same for the whole-foot centre of
          pressure, from ``<label>_foot_cop_fore_aft_gate``: the mean of each
          episode's own ``max_foot_cop_fore_aft``.  Its over-bar fraction,
          ``max_foot_cop_fore_aft_over_bar_fraction``, is written only where
          the stage declares that bar, and no stage does: the key is
          report-only.
        * Each roll-rail key (``foot_rail_keys``: ``<label>_sole_tilt_deg``
          and ``<label>_sole_corner_lift_m`` per box-soled foot) is likewise
          the full-horizon mean of its per-episode values, and
          ``max_sole_tilt_deg_mean`` and ``max_sole_corner_lift_m_mean`` are
          the means of each episode's own maximum over the feet, the numbers
          the gate's two roll rails read.  Their over-bar fractions,
          ``max_sole_tilt_deg_over_bar_fraction`` and
          ``max_sole_corner_lift_m_over_bar_fraction``, are written where the
          stage declares the bar (the T. rex and the anatomical
          Compsognathus).
        * Each ``leg_dc_<left>_minus_<right>_<joint>_deg`` is the capture
          callback's :attr:`~StageAwareEvalCallback.evaluations_leg_dc`
          (:func:`leg_dc_degrees`), and, with the capture callback's
          ``report_extensions``, so is each mirror-even
          ``leg_dc_<left>_<right>_mean_<joint>_deg``
          (:func:`leg_dc_mean_degrees`); the key set follows the pairs.
        * Each balance and force key (``balance_keys``) is the full-horizon
          mean of its per-episode values, as the pad keys are, except the
          fall-only ones (``FALL_ONLY_KEYS``: ``xcom_toe_lead_s``), which
          are defined on a fall only: for each, ``fall_<key>`` is the mean
          of its finite values over the episodes shorter than the horizon.
        """
        from .gait.balance_telemetry import FALL_ONLY_KEYS, mirror_even_key
        from .gait.pad_telemetry import FOOT_GATE_COP_FIELD, GATE_COP_FIELD, RAIL_EPISODE_FIELDS

        source = getattr(self, "eval_callback", None)
        nan = float("nan")
        out: dict[str, float] = {}
        pads = self._eval_series("evaluations_foot_pad", index) or {}
        lengths = self._series("evaluations_length", index)
        pad_keys = tuple(getattr(source, "foot_pad_keys", ()) or ()) + tuple(
            getattr(source, "foot_rail_keys", ()) or ()
        )
        for key in pad_keys:
            value = self._full_horizon_mean_of(pads.get(key), lengths)
            out[key] = nan if value is None else value
        # Each rail's own per-episode number: the pad CoP's, the whole foot's, and the two roll rails'.
        for field, metric in (
            (GATE_COP_FIELD, "max_sole_cop_fore_aft"),
            (FOOT_GATE_COP_FIELD, "max_foot_cop_fore_aft"),
            *RAIL_EPISODE_FIELDS,
        ):
            gate_keys = tuple(key for key in pad_keys if key.endswith(f"_{field}"))
            if not gate_keys:
                continue
            per_episode = _episode_max_over_feet([pads.get(key) for key in gate_keys])
            mean = self._full_horizon_mean_of(per_episode, lengths)
            out[f"{metric}_mean"] = nan if mean is None else mean
            bar = _declared_bar(getattr(self, "curriculum_kwargs", None), metric)
            if bar is not None:
                above = (
                    None if per_episode is None else [float(v > bar) if math.isfinite(v) else nan for v in per_episode]
                )
                fraction = self._full_horizon_mean_of(above, lengths)
                out[f"{metric}_over_bar_fraction"] = nan if fraction is None else fraction
        leg_dc = self._eval_series("evaluations_leg_dc", index) or {}
        extended = self._extensions()
        for pair in tuple(getattr(source, "leg_dc_pairs", ()) or ()):
            out[pair.key] = float(leg_dc.get(pair.key, nan))
            if extended:
                out[mirror_even_key(pair)] = float(leg_dc.get(mirror_even_key(pair), nan))
        if extended:
            for key in tuple(getattr(source, "balance_keys", ()) or ()):
                if key in FALL_ONLY_KEYS:
                    out[f"fall_{key}"] = self._fall_mean_of(pads.get(key), lengths)
                else:
                    value = self._full_horizon_mean_of(pads.get(key), lengths)
                    out[key] = nan if value is None else value
        return out

    def _extensions(self) -> bool:
        """Whether the capture callback's report-only extensions are on (its class switch for a stand-in)."""
        return bool(
            getattr(getattr(self, "eval_callback", None), "report_extensions", StageAwareEvalCallback.report_extensions)
        )

    def _fall_mean_of(self, series: Any, lengths: Any) -> float:
        """The mean of the finite values of *series* over the episodes shorter than the horizon; NaN when none."""
        if series is None or lengths is None or len(series) != len(lengths):
            return float("nan")
        kept = [
            float(value)
            for value, length in zip(series, lengths)
            if float(length) < self.horizon and math.isfinite(float(value))
        ]
        return float(np.mean(kept)) if kept else float("nan")

    def _extension_keys(self) -> frozenset[str]:
        """The keys :meth:`_foot_telemetry_scalars` adds with the extensions: logged without the console."""
        from .gait.balance_telemetry import FALL_ONLY_KEYS, mirror_even_key

        if not self._extensions():
            return frozenset()
        source = getattr(self, "eval_callback", None)
        balance = tuple(getattr(source, "balance_keys", ()) or ())
        return frozenset(
            (
                *(mirror_even_key(pair) for pair in tuple(getattr(source, "leg_dc_pairs", ()) or ())),
                *(key for key in balance if key not in FALL_ONLY_KEYS),
                *(f"fall_{key}" for key in balance if key in FALL_ONLY_KEYS),
            )
        )

    def _screen_scalars(self, index: int) -> dict[str, float]:
        """This evaluation's in-training v2 screen as ``gate_progress.npz`` scalars (:func:`screen_scalar_keys`).

        Only where the screen runs: the capture callback's extensions are on,
        the stage declares ``stance_quality/v2``'s keys and the recorder runs
        (a model with pad keys).  The key set is fixed by the declaration;
        every key is NaN on an evaluation the screen did not judge (a failed
        capture, an episode without metrics), and a criterion the screen
        skips (``skipped_criteria``: the statue-relative ones) has a NaN
        count on every evaluation.
        """
        source = getattr(self, "eval_callback", None)
        thresholds = getattr(source, "screen_thresholds", None)
        if thresholds is None or not self._extensions() or not tuple(getattr(source, "foot_pad_keys", ()) or ()):
            return {}
        out = dict.fromkeys(screen_scalar_keys(thresholds), float("nan"))
        entry = self._eval_series("evaluations_screen_v2", index)
        if not isinstance(entry, Mapping):
            return out
        prefix = SCREEN_KEY_PREFIX
        out[f"{prefix}episodes"] = float(entry.get("n_episodes", float("nan")))
        out[f"{prefix}clean_count"] = float(entry.get("n_clean", float("nan")))
        out[f"{prefix}clean_lcb"] = float(entry.get("clean_lcb", float("nan")))
        out[f"{prefix}yaw0_bars_met"] = 1.0 if entry.get("passed") else 0.0
        if f"{prefix}hop_or_fall_episodes" in out and entry.get("hop_or_fall_episodes") is not None:
            out[f"{prefix}hop_or_fall_episodes"] = float(entry["hop_or_fall_episodes"])
        # A criterion the screen skips (the statue-relative ones) was never judged: its count stays NaN,
        # not the gate's tally of 0, which would read as "no episode failed it".
        skipped = {str(criterion) for criterion in entry.get("skipped_criteria") or ()}
        for criterion, failed in dict(entry.get("criterion_failures") or {}).items():
            key = f"{prefix}fail_{criterion}_count"
            if key in out and criterion not in skipped:
                out[key] = float(failed)
        return out

    def _touch_share_scalars(self, index: int) -> dict[str, float]:
        """This evaluation's pad touch shares as ``gate_progress.npz`` scalars (:func:`touch_pad_share_keys`).

        Only with the capture callback's extensions on and a foot with a touch
        layout (its ``touch_share_feet``).  Over the episodes whose cause is
        ``truncated``: each foot's median over those whose
        ``<label>_touch_share_pad`` is finite on that foot, the cross-foot keys
        and the count over those whose share is finite on every such foot (the
        module docstring); every key, the count too, is NaN when the
        evaluation's shares or causes were not captured one per episode (a
        seeded evaluation, a failed capture).  Report-only: no gate, plateau
        statistic or watch reads them.
        """
        if not self._extensions():
            return {}
        source = getattr(self, "eval_callback", None)
        labels = tuple(getattr(source, "touch_share_feet", ()) or ())
        keys = touch_pad_share_keys(labels)
        if not keys:
            return {}
        from .rollout_ledger import PAD_STEM, TOUCH_SHARE_INFIX

        prefix = TOUCH_PAD_SHARE_PREFIX
        out = dict.fromkeys(keys, float("nan"))
        try:
            record = self._eval_series("evaluations_touch_share", index)
            causes = self._eval_series("evaluations_termination_causes", index)
            record = record if isinstance(record, Mapping) else {}
            pads = [record.get(f"{label}{TOUCH_SHARE_INFIX}{PAD_STEM}") for label in labels]
            if not causes or any(series is None or len(series) != len(causes) for series in pads):
                return out
            stood = [
                [float(series[episode]) for series in pads]
                for episode, cause in enumerate(causes)
                if str(cause) == "truncated"
            ]
            for column, label in enumerate(labels):
                measured = [shares[column] for shares in stood if math.isfinite(shares[column])]
                if measured:
                    out[f"{prefix}{label}_median"] = float(np.median(measured))
            used = [shares for shares in stood if all(math.isfinite(share) for share in shares)]
            out[f"{prefix}episodes"] = float(len(used))
            if not used:
                return out
            shares_by_foot = np.asarray(used, dtype=np.float64)  # (episodes, feet)
            lighter = shares_by_foot.min(axis=1)
            out[f"{prefix}lighter_median"] = float(np.median(lighter))
            out[f"{prefix}lighter_min"] = float(lighter.min())
            if f"{prefix}abs_r_minus_l_median" in out:
                right, left = shares_by_foot[:, labels.index("r")], shares_by_foot[:, labels.index("l")]
                out[f"{prefix}abs_r_minus_l_median"] = float(np.median(np.abs(right - left)))
        except Exception:  # noqa: BLE001 - a diagnostic must not sink a run
            if not self.__dict__.get("_warned_touch_scalars", False):
                self._warned_touch_scalars = True
                logger.warning("Touch telemetry: an evaluation's pad shares could not be reduced; NaN.", exc_info=True)
            return dict.fromkeys(keys, float("nan"))
        return out

    def _leg_achieved_scalars(self, index: int) -> dict[str, float]:
        """This evaluation's achieved leg angles as ``gate_progress.npz`` scalars (the module docstring).

        Only with the capture callback's extensions on and a left/right foot
        pair (its ``leg_achieved_joints``): per joint, the mirror-even mean
        then the left-minus-right, in the joints' order.  Every key is NaN
        when the evaluation's record lacks it (a seeded evaluation's
        placeholder, a joint the model lacks).  Report-only: no gate, plateau
        statistic or watch reads them.
        """
        if not self._extensions():
            return {}
        source = getattr(self, "eval_callback", None)
        joints = tuple(getattr(source, "leg_achieved_joints", ()) or ())
        if not joints:
            return {}
        record = self._eval_series("evaluations_leg_achieved", index)
        record = record if isinstance(record, Mapping) else {}
        out: dict[str, float] = {}
        for joint in joints:
            for key in (joint.mean_key, joint.difference_key):
                try:
                    out[key] = float(record.get(key, float("nan")))
                except (TypeError, ValueError):
                    out[key] = float("nan")
        return out

    def _timing_scalars(self, index: int) -> dict[str, float]:
        """This evaluation's :data:`EVAL_TIMING_KEYS` (the module docstring); NaN when it was not timed.

        Supplied on every row while the capture callback's extensions are on,
        so the key set is fixed; wall-clock and report-only.
        """
        if not self._extensions():
            return {}
        record = self._eval_series("evaluations_timing", index)
        record = record if isinstance(record, Mapping) else {}
        out: dict[str, float] = {}
        for key in EVAL_TIMING_KEYS:
            try:
                out[key] = float(record.get(key, float("nan")))
            except (TypeError, ValueError):
                out[key] = float("nan")
        return out

    def _reward_term_split_scalars(self, index: int) -> dict[str, float]:
        """``full_horizon_term_<x>`` and ``fall_term_<x>`` per reward term of the evaluation (NaN: no such episode)."""
        if not self._extensions():
            return {}
        terms = self._eval_series("evaluations_reward_terms", index) or {}
        split = self._eval_series("evaluations_reward_terms_split", index) or {}
        out: dict[str, float] = {}
        for kind in ("full_horizon", "fall"):
            values = split.get(kind) or {}
            for key in terms:
                out[f"{kind}_term_{key[len('reward_') :]}"] = float(values.get(key, float("nan")))
        return out

    def _metrics_for_evaluation(self, index: int, panel: Any | None = None) -> list[_GateMetric]:
        rewards = self.eval_callback.evaluations_results
        lengths = self.eval_callback.evaluations_length
        velocities = self.eval_callback.evaluations_forward_velocities

        samples: dict[str, Any | None] = {
            "mean_reward": rewards[index] if index < len(rewards) else None,
            "mean_episode_length": lengths[index] if index < len(lengths) else None,
            "mean_forward_vel": velocities[index] if index < len(velocities) else None,
        }
        values = {key: self._finite_mean(sample) if sample is not None else None for key, sample in samples.items()}
        counts = {key: self._finite_count(sample) if sample is not None else 0 for key, sample in samples.items()}

        # Duty comes from the panel, not from a second reduction, so the
        # metric the plateau follows is the number the gate compares.
        if panel is not None and panel.n_duty_episodes:
            values["mean_unsupported_duty"] = panel.mean_unsupported_duty
            counts["mean_unsupported_duty"] = panel.n_duty_episodes
        else:
            values["mean_unsupported_duty"] = None
            counts["mean_unsupported_duty"] = 0

        # Derived, not sampled: the fraction of episodes reaching the horizon.
        # It comes from the same per-episode lengths the length gate uses, so
        # no extra capture is needed.
        episode_lengths = samples["mean_episode_length"]
        if episode_lengths is not None and len(episode_lengths):
            finite = [float(v) for v in episode_lengths if math.isfinite(float(v))]
            horizon_fraction = sum(1.0 for v in finite if v >= self.horizon) / len(finite) if finite else None
            horizon_count = len(finite)
        else:
            horizon_fraction, horizon_count = None, 0

        configured = (
            _GateMetric(
                "mean_forward_vel",
                "forward velocity",
                float(self.curriculum_kwargs.get("min_avg_forward_vel", 0.0)),
                values["mean_forward_vel"],
                counts["mean_forward_vel"],
            ),
            _GateMetric(
                "mean_unsupported_duty",
                "unsupported duty",
                # inf when absent, so the isfinite filter drops it for stages
                # that do not gate on stance. A ceiling cannot use 0.0 as its
                # "absent" default the way a floor does -- 0.0 would be the
                # strictest possible bound, not the loosest.
                float(self.curriculum_kwargs.get("max_unsupported_duty", math.inf)),
                values["mean_unsupported_duty"],
                counts["mean_unsupported_duty"],
                # The gate's own rule, not the panel size -- see _GateMetric.
                min_samples=required_duty_episodes(
                    int(self.curriculum_kwargs.get("min_eval_episodes", DEFAULT_MIN_EVAL_EPISODES)),
                    float(self.curriculum_kwargs.get("min_full_horizon_fraction", 0.0)),
                ),
                ceiling=True,
            ),
            _GateMetric(
                "full_horizon_fraction",
                "full-horizon episodes",
                float(self.curriculum_kwargs.get("min_full_horizon_fraction", 0.0)),
                horizon_fraction,
                horizon_count,
                percent=True,
            ),
            _GateMetric(
                "mean_episode_length",
                "episode length",
                float(self.curriculum_kwargs.get("min_avg_episode_length", 0.0)),
                values["mean_episode_length"],
                counts["mean_episode_length"],
            ),
            _GateMetric(
                "mean_reward",
                "mean reward",
                float(self.curriculum_kwargs.get("min_avg_reward", -math.inf)),
                values["mean_reward"],
                counts["mean_reward"],
            ),
        )
        return [
            metric
            for metric in configured
            if math.isfinite(metric.threshold) and (metric.key == "mean_reward" or metric.threshold > 0.0)
        ]

    def _clear_plateau(self, reason: str) -> None:
        if self._plateau_active:
            # %s, not %d: semantic stages ("recovery") reach here, and a %d
            # would turn the diagnostic into a '--- Logging error ---'.
            logger.info(
                "Stage %s evaluation plateau cleared at step %d: %s.",
                self.stage,
                self.num_timesteps,
                reason,
            )
        self._plateau_active = False
        self._plateau_metric = None

    @staticmethod
    def _format_value(metric: _GateMetric, value: float) -> str:
        if metric.percent:
            return f"{value:.1%}"
        if metric.key == "mean_forward_vel":
            return f"{value:.3f} m/s"
        if metric.key == "mean_episode_length":
            return f"{value:.1f} steps"
        if metric.key == "mean_unsupported_duty":
            return f"{value:.4f}"
        return f"{value:.3f}"

    @staticmethod
    def _gate_scale(threshold: float) -> float:
        """Return the gate magnitude, with a stable scale for a zero gate."""

        return abs(threshold) if threshold != 0.0 else 1.0

    def _record_stance_scalars(self, index: int, panel: Any | None) -> None:
        """Emit the quantities the stance gate actually decides on.

        All three gating numbers used to be absent from TensorBoard
        entirely — only a raw all-episode duty mean was published — so a
        stance-gated stage gave no way to tell whether it was blocked on the
        mean or on panel variance driving the bound, which is the single most
        useful thing to know.

        ``eval_duty_episodes`` is recorded even when it is zero: that is the
        early-training signal that no episode survived the settling window,
        and it reads identically to "not evaluated" if it is simply omitted.
        """
        if panel is None:
            return
        self.logger.record("diagnostics/eval_full_horizon_fraction", panel.full_horizon_fraction)
        self.logger.record("diagnostics/eval_duty_episodes", panel.n_duty_episodes)
        bilateral = self._full_horizon_mean("evaluations_bilateral_duties", index)
        # Recorded to TensorBoard AND accumulated for `gate_progress.npz`.
        # These are the deterministic, panel-estimator gate criteria -- the
        # same numbers the stance gate tests -- and until now they existed
        # only in TensorBoard. Post-hoc analysis of run 20260804_143747 had to
        # substitute the TRAINING-rollout duty from `diagnostics.npz`, which is
        # contaminated by exploration noise; it happened to agree to three
        # decimals there, but that was luck, not a property worth relying on.
        # Also to the SB3 logger, so TensorBoard carries them live
        # rather than only the npz. A diagnostic that exists solely in a file
        # nobody opens mid-run is how the stance gate criteria stayed invisible
        # for the whole of run 20260804_143747.
        action_stats = self._action_statistics(index)
        for key, value in action_stats.items():
            if math.isfinite(value):
                self.logger.record(f"diagnostics/eval_{key}", value)
        for key, value in self._reward_term_scalars(index).items():
            self.logger.record(f"reward_terms/eval_{key[len('term_') :]}", value)
        # Report-only, like the action statistics: which pad is on which edge, how much load its
        # digits carry, and the left/right leg offset that puts it there -- per evaluation, so a
        # posture the gate will refuse at the end shows up when it forms rather than 11M steps later.
        foot_telemetry = self._foot_telemetry_scalars(index)
        added = self._extension_keys()
        for key, value in foot_telemetry.items():
            if math.isfinite(value):
                if key in added:
                    # The extensions' keys go to TensorBoard only: the console keeps its length.
                    self.logger.record(f"diagnostics/eval_{key}", value, exclude=("stdout", "log"))
                else:
                    self.logger.record(f"diagnostics/eval_{key}", value)
        # Report-only, and never a verdict: the stage's own v2 bars at yaw 0 on this evaluation's episodes,
        # in its own TensorBoard section, apart from diagnostics/eval_gate_met.
        screen = self._screen_scalars(index)
        for key, value in screen.items():
            if math.isfinite(value):
                self.logger.record(f"screen_v2/{key[len(SCREEN_KEY_PREFIX) :]}", value, exclude=("stdout", "log"))
        split = self._reward_term_split_scalars(index)
        for kind in ("full_horizon", "fall"):
            total = split.get(f"{kind}_term_total", float("nan"))
            if math.isfinite(total):
                self.logger.record(f"reward_terms/eval_{kind}_total", total, exclude=("stdout", "log"))
        # Report-only: how the panel's episodes ended (the env's termination reasons, and the time limit).
        terminations = self._termination_scalars(index)
        for key, value in terminations.items():
            if math.isfinite(value):
                self.logger.record(f"terminations/eval_{key[len(TERMINATION_KEY_PREFIX) :]}", value)
        # Report-only, gate_progress.npz only: each pad's share of its foot's touch load on the episodes that stood.
        touch = self._touch_share_scalars(index)
        # Report-only, gate_progress.npz only: the achieved leg angles beside the commanded leg DC, then the
        # evaluation's wall-clock timing; last, after every key above.
        achieved = self._leg_achieved_scalars(index)
        timing = self._timing_scalars(index)
        self._record_gate_progress(
            index,
            full_horizon_fraction=panel.full_horizon_fraction,
            duty_episodes=panel.n_duty_episodes,
            unsupported_duty=panel.mean_unsupported_duty if panel.n_duty_episodes else float("nan"),
            unsupported_duty_ucb=(
                panel.unsupported_duty_ucb
                if panel.n_duty_episodes and math.isfinite(panel.unsupported_duty_ucb)
                else float("nan")
            ),
            bilateral_support_duty=float("nan") if bilateral is None else bilateral,
            mean_reward=panel.mean_reward,
            **action_stats,
            **self._reward_term_scalars(index),
            **foot_telemetry,
            **terminations,
            **screen,
            **split,
            **touch,
            **achieved,
            **timing,
        )
        if not panel.n_duty_episodes:
            return
        self.logger.record("diagnostics/eval_unsupported_duty", panel.mean_unsupported_duty)
        if math.isfinite(panel.unsupported_duty_ucb):
            self.logger.record("diagnostics/eval_unsupported_duty_ucb", panel.unsupported_duty_ucb)
        # Not gated. Measured over the SAME full-horizon episodes as the duty
        # above so the two are comparable; averaging it over every episode is
        # what made the three stance shares stop summing to 1.
        if bilateral is not None:
            self.logger.record("diagnostics/eval_bilateral_support_duty", bilateral)

    def _eval_series(self, name: str, index: int) -> Any:
        series = getattr(self.eval_callback, name, None)
        if not series or index >= len(series):
            return None
        return series[index]

    def _action_statistics(self, index: int) -> dict[str, float]:
        """Scalar summaries of the deterministic policy's action.

        ``action_dc_rms`` is the distance from the home control (``action = 0``) and
        ``action_ac_rms`` is the tremor about it; keeping them apart is the
        point, because they have different causes and different fixes
        (issue #489). The per-actuator vectors go to `gate_progress.npz`
        separately -- these scalars exist so the series is readable without
        reducing a matrix.
        """
        out: dict[str, float] = {}
        dc = self._eval_series("evaluations_action_dc", index)
        ac = self._eval_series("evaluations_action_ac_rms", index)
        out["action_dc_rms"] = float(np.sqrt(np.mean(np.square(dc)))) if dc else float("nan")
        out["action_ac_rms"] = float(np.sqrt(np.mean(np.square(ac)))) if ac else float("nan")
        for key, name in (("action_delta", "evaluations_action_delta"), ("action_jerk", "evaluations_action_jerk")):
            series = getattr(self.eval_callback, name, None)
            value = series[index] if series and index < len(series) else float("nan")
            out[key] = float(value)
        # The frequency the two differences imply, for a narrowband action
        # signal: jerk/delta = (2 sin(pi f dt))^2, blind to any DC offset. A
        # value at the white-noise limit means the ratio is saturated and the
        # signal is broadband, not that it sits at that frequency.
        delta, jerk = out["action_delta"], out["action_jerk"]
        if math.isfinite(delta) and math.isfinite(jerk) and delta > 0.0:
            gain = math.sqrt(jerk / delta)
            out["action_freq_hz"] = math.asin(min(1.0, gain / 2.0)) / (math.pi * self.control_dt)
        else:
            out["action_freq_hz"] = float("nan")
        return out

    def _reward_term_scalars(self, index: int) -> dict[str, float]:
        """Per-episode mean of each reward term, flattened into the npz."""
        terms = self._eval_series("evaluations_reward_terms", index)
        if not terms:
            return {}
        return {f"term_{key[len('reward_') :]}": float(value) for key, value in terms.items()}

    def _bind_gate_progress(self) -> None:
        """Bind instance-local ``gate_progress.npz`` containers, so nothing appends to the class-scope defaults."""
        if "_gate_progress_timesteps" not in self.__dict__:
            self._gate_progress_timesteps = []
            self._gate_progress = {}

    def _termination_scalars(self, index: int) -> dict[str, float]:
        """This evaluation's episode count per termination cause, as ``termination_<cause>`` keys.

        Every cause seen so far in the file is supplied (0 when no episode
        ended that way), so each series stays aligned with ``timesteps``.  A
        cause first seen now reads 0 on the earlier rows that counted causes
        and NaN on rows that did not (a resumed run's rows from before this
        telemetry).  An evaluation whose causes were not captured reads NaN
        for every known cause, and no key at all before the first cause.
        """
        self._bind_gate_progress()
        recorded = self._gate_progress
        known = [key for key in recorded if key.startswith(TERMINATION_KEY_PREFIX)]
        causes = self._eval_series("evaluations_termination_causes", index)
        if not causes:
            return dict.fromkeys(known, float("nan"))
        counts = Counter(str(cause) for cause in causes)
        rows = len(self._gate_progress_timesteps)
        counted = [
            any(row < len(recorded[key]) and math.isfinite(recorded[key][row]) for key in known) for row in range(rows)
        ]
        for cause in sorted(counts):
            key = f"{TERMINATION_KEY_PREFIX}{cause}"
            if key not in recorded:
                recorded[key] = [0.0 if counted[row] else float("nan") for row in range(rows)]
                known.append(key)
        return {key: float(counts.get(key[len(TERMINATION_KEY_PREFIX) :], 0)) for key in known}

    def gate_progress_row(self, row: int = -1) -> dict[str, float]:
        """One recorded row of ``gate_progress.npz``'s scalar series, by key (the latest by default).

        Only the series aligned with ``timesteps`` (the ones the file holds)
        are returned, with ``"timesteps"`` itself; ``{}`` before the first
        row.  Read by the training progress report (``curriculum/progress_report.py``).
        """
        timesteps = list(self.__dict__.get("_gate_progress_timesteps", []))
        if not timesteps or not -len(timesteps) <= row < len(timesteps):
            return {}
        out = {"timesteps": float(timesteps[row])}
        for key, series in self.__dict__.get("_gate_progress", {}).items():
            if len(series) == len(timesteps):
                out[key] = float(series[row])
        return out

    def gate_progress_series(self, key: str) -> tuple[list[int], list[float]]:
        """``(timesteps, values)`` of one ``gate_progress.npz`` series recorded so far.

        Copies, aligned by evaluation; a key this run never recorded (or one
        recorded on only some evaluations) returns NaN where it is missing
        rather than a shorter list, so a reader can never pair a value with
        the wrong evaluation.  Read by the hop watch (curriculum/hop_watch.py).
        """
        timesteps = list(self.__dict__.get("_gate_progress_timesteps", []))
        series = list(self.__dict__.get("_gate_progress", {}).get(key, []))
        if len(series) != len(timesteps):
            series = [float("nan")] * len(timesteps)
        return timesteps, series

    def _record_gate_progress(self, index: int | None = None, /, **values: float) -> None:
        """Append one evaluation's gate criteria and rewrite ``gate_progress.npz``.

        A separate file rather than columns in ``diagnostics.npz`` because the
        two are on different clocks: diagnostics is per training rollout, this
        is per evaluation. Merging them would force one series to be padded
        with NaN against the other's timeline, which is exactly the alignment
        trap ``_history_algo`` already has to work around.

        *index* is the evaluation's absolute index into the capture callback's
        series, where its per-actuator rows are read.  ``None`` reads the
        evaluation at this row's position, which is the same one only while
        nothing was seeded and every evaluation was recorded: a same-stage
        resume (:meth:`seed_prior_gate_progress`) pads those series for the
        seeded evaluations, so reading them by row count took the padding.
        """
        # Bind instance-local containers before appending: the class-scope
        # defaults above exist only so `object.__new__` instances have the
        # attribute, and appending to them would share state across every
        # instance in the process.
        self._bind_gate_progress()
        if index is None:
            index = len(self._gate_progress_timesteps)
        # A key first supplied after a resume reads NaN on the seeded rows: nothing measured it there.
        seeded = self._gate_progress_seeded
        self._gate_progress_timesteps.append(int(self.num_timesteps))
        for key, value in values.items():
            self._gate_progress.setdefault(key, [float("nan")] * seeded).append(float(value))
        # Per-actuator DC and AC, for (n_evals, n_actuators) matrices. Which
        # actuators carry the offset decides whether a leg-pose weight can
        # reach it at all -- `leg_home_pose` covers only the leg joints, so
        # a displacement living in the tail or neck is invisible to it and
        # unfixable by it (issue #489). Scalar summaries alone cannot answer
        # that, and the grouping is left to analysis rather than guessed at
        # here.
        # `getattr` with defaults, not `self.eval_callback` directly: these
        # matrices are an enhancement, and an AttributeError here would sink
        # the run -- or, in the writer, take the ENTIRE file down with it,
        # losing the gate criteria to a failure in a side channel.
        source = getattr(self, "eval_callback", None)
        matrices = self.__dict__.setdefault("_gate_progress_rows", {})
        for key, name in self._GATE_PROGRESS_MATRICES:
            series = getattr(source, name, None) or []
            row = series[index] if 0 <= index < len(series) else None
            matrices.setdefault(key, [[] for _ in range(seeded)]).append(list(row) if row else [])
        if self._gate_progress_dir is None:
            return
        try:
            from .file_io import atomic_savez

            n = len(self._gate_progress_timesteps)
            payload = {"timesteps": np.array(self._gate_progress_timesteps)}
            for key, rows in matrices.items():
                # Ragged rows would need padding, which invents values. A run
                # whose actuator count changed mid-flight is not a thing that
                # happens; a run with some empty evaluations is.
                if len(rows) == n and all(rows) and len({len(row) for row in rows}) == 1:
                    payload[key] = np.array(rows, dtype=float)
            # Length-guarded against `timesteps`, like every optional series in
            # `diagnostics.npz`. Today one call site supplies every key on every
            # evaluation, so nothing can diverge -- but a future caller that
            # supplies a key conditionally would otherwise write a short array
            # that silently reads as the FIRST n evaluations rather than the
            # ones it came from. Dropping it is recoverable; misaligning it is
            # the kind of error this file exists to stop.
            for key, series in self._gate_progress.items():
                if len(series) == n:
                    payload[key] = np.array(series)
            atomic_savez(Path(self._gate_progress_dir) / "gate_progress.npz", **payload)
        except Exception:  # noqa: BLE001 - a diagnostic must not sink a run
            # Once. An unwritable directory fails identically on all ~200
            # evaluations of a 10M run, and 200 stack traces would bury the
            # warnings this run is actually meant to surface.
            if not self._warned_gate_progress_unwritable:
                self._warned_gate_progress_unwritable = True
                logger.warning("Could not write gate_progress.npz", exc_info=True)

    def seed_prior_gate_progress(self, path: "str | Path", *, max_timesteps: int | None = None) -> int:
        """Start from a prior session's ``gate_progress.npz`` at *path*, so a same-stage resume appends to it.

        Without it a resumed session rewrote the file with its own
        evaluations only.  Called by ``curriculum.seed_resume_eval_state``
        with the file beside the ``evaluations.npz`` it seeds from.  Every
        row is kept as it was, except those recorded after *max_timesteps*
        (the resumed checkpoint), which are dropped as the evaluation history
        drops them, so the timesteps stay monotonic.  A key this session
        records that the prior file lacks reads NaN on the seeded rows; a
        matrix it lacks stays out of the file, as one unmeasured evaluation
        keeps it out; and a prior key this session stops supplying is left
        out, like any key recorded on only some evaluations.

        Returns the number of rows seeded: 0 when there is no readable file,
        and the file then starts over with this session's evaluations.
        """
        path = Path(path)
        if not path.exists():
            logger.info("Resume: no prior %s; gate_progress.npz starts with this session's evaluations.", path)
            return 0
        try:
            with np.load(path) as data:
                timesteps = [int(value) for value in data["timesteps"]]
                columns = {key: np.asarray(data[key], dtype=float) for key in data.files if key != "timesteps"}
        except Exception:  # noqa: BLE001 - a diagnostic must not sink a run
            logger.warning(
                "Resume: could not read %s; gate_progress.npz starts with this session's evaluations.",
                path,
                exc_info=True,
            )
            return 0
        rows = len(timesteps)
        keep = rows if max_timesteps is None else sum(1 for value in timesteps if value <= max_timesteps)
        matrices = dict(self._GATE_PROGRESS_MATRICES)
        self._gate_progress_timesteps = timesteps[:keep]
        self._gate_progress = {
            key: [float(value) for value in column[:keep]]
            for key, column in columns.items()
            if key not in matrices and column.shape == (rows,)
        }
        self._gate_progress_rows = {}
        for key in matrices:
            column = columns.get(key)
            if column is not None and column.ndim == 2 and len(column) == rows:
                self._gate_progress_rows[key] = [[float(value) for value in row] for row in column[:keep]]
            else:
                self._gate_progress_rows[key] = [[] for _ in range(keep)]
        self._gate_progress_seeded = keep
        return keep

    def _process_evaluation(self, index: int) -> None:
        panel = self._stance_panel(index)
        # Record BEFORE the no-metrics early-out below: a stage whose gate
        # declares none of the legacy scalar thresholds (the recovery stage's
        # recovery_quality/v1 — judged post-stage from its frozen resolution)
        # has no plateau metrics to follow, but its gate_progress.npz appends
        # and diagnostics/eval_* scalars are exactly the mid-run visibility
        # the stage needs.  Gating the recording on the plateau metrics made
        # every recovery run train dark (gap review EE1).
        self._record_stance_scalars(index, panel)

        metrics = self._metrics_for_evaluation(index, panel)
        if not metrics:
            # Nothing to follow for plateau/gate-met tracking; the recording
            # above already happened.
            return

        min_eval_episodes = int(self.curriculum_kwargs.get("min_eval_episodes", DEFAULT_MIN_EVAL_EPISODES))
        reward_metric = next((metric for metric in metrics if metric.key == "mean_reward"), None)
        if reward_metric is not None:
            self.logger.record("diagnostics/eval_episode_count", reward_metric.sample_count)

        # Follow the metrics this evaluation can actually support, rather than
        # abandoning the whole diagnostic when one of them is unmeasurable.
        #
        # This used to `return` if ANY configured metric was short of samples.
        # Adding unsupported duty to the priority list then switched the entire
        # callback off for exactly the case it is most needed: early stage-1
        # training, where episodes end before settle_steps and every duty is
        # NaN. Measured — a flat, dying run produced one "episode length
        # plateaued" warning under reward_and_length/v1 and ZERO under the
        # stance gate, with eval_gate_met and eval_plateau_active never
        # recorded at all.
        usable = [
            metric
            for metric in metrics
            if metric.value is not None
            and metric.sample_count >= (min_eval_episodes if metric.min_samples is None else metric.min_samples)
        ]
        complete = len(usable) == len(metrics)
        self.logger.record("diagnostics/eval_gate_data_complete", 1.0 if complete else 0.0)
        if not usable:
            return

        for metric in usable:
            assert metric.value is not None
            self._histories[metric.key].append(metric.value)

        failing = [metric for metric in usable if metric.is_failing()]
        if not failing:
            # "Met" only when every configured criterion was checkable. A
            # partial panel that happens to clear the criteria it could
            # measure has not met the gate, and publishing 1.0 here would say
            # it had.
            self.logger.record("diagnostics/eval_gate_met", 1.0 if complete else 0.0)
            self.logger.record("diagnostics/eval_plateau_active", 0.0)
            if complete:
                self._clear_plateau("all active stage gates are currently met")
            return

        self.logger.record("diagnostics/eval_gate_met", 0.0)
        blocking = next(metric for key in self._METRIC_PRIORITY for metric in failing if metric.key == key)
        assert blocking.value is not None

        # `blocking` is the most behaviourally specific failing metric AMONG
        # THOSE MEASURABLE. When the panel is partial, a more specific
        # criterion may be the real blocker and simply have no data, so the
        # warning has to say which ones went unmeasured rather than implying
        # the named metric is the whole story.
        unmeasured = [metric.label for metric in metrics if metric not in usable]
        caveat = (
            ""
            if complete
            else (
                f" NOTE: {', '.join(unmeasured)} could not be measured this evaluation, "
                "so a more specific criterion may be the real blocker."
            )
        )

        if self._plateau_metric is not None and self._plateau_metric != blocking.key:
            self._clear_plateau(f"the blocking gate changed to {blocking.label}")
        self._plateau_metric = blocking.key

        history = self._histories[blocking.key]
        if len(history) < self.plateau_window:
            self.logger.record("diagnostics/eval_plateau_active", 0.0)
            return

        recent = history[-self.plateau_window :]
        absolute_range = max(recent) - min(recent)
        gate_scale = self._gate_scale(blocking.threshold)
        relative_range = absolute_range / gate_scale
        self.logger.record("diagnostics/eval_plateau_relative_range", relative_range)
        relative_margin = (blocking.value - blocking.threshold) / gate_scale
        self.logger.record("diagnostics/eval_gate_relative_margin", relative_margin)

        if relative_range >= self.min_relative_variation:
            self._clear_plateau(
                f"{blocking.label} moved by {relative_range:.1%} of its gate over the evaluation window"
            )
        elif not self._plateau_active:
            message = (
                f"STAGE {self.stage} EVALUATION PLATEAU: {blocking.label} stayed within a "
                f"{self._format_value(blocking, absolute_range)} range ({relative_range:.1%} of its gate) "
                f"across the last {self.plateau_window} evaluations; latest "
                f"{self._format_value(blocking, blocking.value)}, required "
                f"{self._format_value(blocking, blocking.threshold)}, step {self.num_timesteps}. "
                f"{self._GUIDANCE[blocking.key]}{caveat} "
                "Training continues; this diagnostic is not the curriculum gate or collapse early-stop."
            )
            logger.warning("%s", message)
            # The training progress report (progress.json) lists the advisories a run has raised.
            self.__dict__.setdefault("progress_warnings", []).append(
                {"timesteps": int(self.num_timesteps), "source": "evaluation_plateau", "message": message}
            )
            self._plateau_active = True

        self.logger.record("diagnostics/eval_plateau_active", float(self._plateau_active))

    def _on_step(self) -> bool:
        results = getattr(self.eval_callback, "evaluations_results", None)
        if results is None:
            return True

        n_evals = len(results)
        if n_evals < self._last_seen_n_evals:
            self._last_seen_n_evals = 0
            self._histories = {key: [] for key in self._METRIC_PRIORITY}
            self._clear_plateau("evaluation history was reset")

        for index in range(self._last_seen_n_evals, n_evals):
            self._process_evaluation(index)
        self._last_seen_n_evals = n_evals
        return True


def build_stage_evaluation_callbacks(
    eval_env: Any,
    *,
    stage: "int | str",
    stage_config: dict[str, Any],
    diagnostics_verbose: int = 0,
    gate_progress_dir: "str | Path | None" = None,
    model_id: "ModelId | None" = None,
    **eval_callback_kwargs: Any,
) -> tuple[StageAwareEvalCallback, StageGatePlateauCallback]:
    """Build the paired evaluation and stage-gate diagnostic callbacks.

    *model_id* names the model *eval_env* runs; without it the evaluations
    record no pad telemetry and no sagittal leg DC
    (:class:`StageAwareEvalCallback`).
    """

    curriculum_kwargs = stage_config.get("curriculum_kwargs", {})
    env_kwargs = stage_config.get("env_kwargs", {})
    horizon = int(env_kwargs.get("max_episode_steps", 1000))
    control_dt = float(env_kwargs.get("timestep", 0.002)) * int(env_kwargs.get("frame_skip", 5))
    eval_callback = StageAwareEvalCallback(
        eval_env,
        stage=stage,
        # Taken from the stage's own gate declaration so the duty this
        # callback measures uses the same settling window the gate compares
        # it against. Absent (any non-stance gate) it is 0, which measures the
        # whole episode and costs nothing.
        settle_steps=int(curriculum_kwargs.get("settle_steps", 0)),
        model_id=model_id,
        # The report-only extensions: the screen judges on the stage's own horizon, control step and v2
        # thresholds (None for any other gate kind), and the eval-episode ledger lands beside gate_progress.npz.
        horizon=horizon,
        control_dt=control_dt,
        screen_thresholds=_screen_thresholds(curriculum_kwargs),
        ledger_dir=gate_progress_dir,
        **eval_callback_kwargs,
    )
    plateau_callback = StageGatePlateauCallback(
        eval_callback,
        stage=stage,
        curriculum_kwargs=curriculum_kwargs,
        plateau_window=int(curriculum_kwargs.get("diagnostics_plateau_window", 5)),
        min_relative_variation=float(curriculum_kwargs.get("diagnostics_plateau_min_relative_variation", 0.05)),
        # From [env], not [curriculum]: the horizon defines what "full" means
        # for the full-horizon fraction, and it is an environment property.
        horizon=int(stage_config.get("env_kwargs", {}).get("max_episode_steps", 1000)),
        gate_progress_dir=gate_progress_dir,
        # Also from [env]: one control step is `timestep * frame_skip`, and
        # without it the jerk/delta ratio is a bare number rather than a
        # frequency. Defaults match the MuJoCo/repo defaults so a config that
        # declares neither still reports a sane 100 Hz rather than nothing.
        control_dt=(
            float(stage_config.get("env_kwargs", {}).get("timestep", 0.002))
            * int(stage_config.get("env_kwargs", {}).get("frame_skip", 5))
        ),
        verbose=diagnostics_verbose,
    )
    return eval_callback, plateau_callback

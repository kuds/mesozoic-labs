"""Trace single episodes of a checkpoint (or the statue) step by step, per actuator and in balance: report-only.

The stance gate flags actuator saturation (``max_actuator_saturation_fraction``,
``|a| >= SATURATION_ABS`` over the post-settle window), and the stance report
reduces each actuator's action to a window mean and spread.  Neither says,
per step, what the policy asks for, what reaches the plant and what the joint
and motor do with it.  The T. rex stance habit of stance3 Run 2 and stance4
s42 (``tail_3_pitch_act`` commanded at +1, tail up;
``docs/investigations/stance_2026_10/stance4/satdiag/report.md``) took
scratch tools to measure: the raw Gaussian mean sat at +1.01 to +1.12 before
the clip, the joint 0.216 rad below its stop on 0.26 of its force limit, and
the command first reached 0.99 at a median of step 216.  This module measures
those quantities for any checkpoint.

Per episode, per step and per actuator (:data:`TRACE_FIELDS`):

* ``raw_mean`` -- the policy's Gaussian mean before the action clip:
  ``policy.get_distribution(obs).mode()`` under ``torch.no_grad()``, the
  forward pass the policy probe uses
  (:func:`~environments.shared.stance_diagnostics.policy_raw_mean`);
* ``sample`` -- with *stochastic_seed* only, the mean plus the policy's own
  noise, before the clip;
* ``command`` -- the action sent to ``env.step``;
* ``ctrl`` -- ``data.ctrl``, the servo target the env applied;
* ``joint_pos`` and ``joint_vel`` -- the driven joint's position and velocity
  (NaN for a transmission that is not a hinge or slide joint);
* ``force`` and ``force_frac`` -- ``data.actuator_force`` and its fraction of
  the force limit on that side
  (:func:`~environments.shared.gait.balance_telemetry.actuator_force_fraction`,
  NaN where the actuator has none).

Everything after the step is read after ``env.step``, so it is the state the
command produced (the force is the last substep's).

Then, after every per-actuator column, the step's balance
(:func:`balance_columns`, in this order), the per-step form of what traced
the Velociraptor's slow falls to the left (the root's roll, the lateral
CoM and its drift, each foot's load and pad share, each leg joint's
departure from home) in the training ledger's conventions
(:mod:`~environments.shared.rollout_ledger`, the same frame code):

* ``root_pitch_deg`` -- the root's forward axis above horizontal,
  ``asin(R[2, 0])`` of the root's rotation (``xquat``), degrees, + nose up
  (``balance_telemetry.heading_frames``);
* ``root_roll_deg`` -- the root's leftward axis above horizontal,
  ``asin(R[2, 1])``, degrees, + left side up (``gait.body_telemetry``'s
  ``root_roll_mean_deg`` rule);
* ``com_fore_aft_m`` and ``com_lateral_m`` -- the whole animal's centre of
  mass (``subtree_com`` of the root) less the mean of the feet's reference
  sites (``Morphology``'s ``primary_site``), along the heading frame's
  forward axis and its leftward axis ``(-forward_y, forward_x)``, m, +
  forward and + toward the animal's left (per step what the ledger's
  ``com_fore_aft_*`` and ``com_lateral_*`` reduce);
* ``com_lateral_vel_mps`` -- the whole animal's centre-of-mass velocity
  along the same leftward axis, m/s, + toward the animal's left: the
  backward difference of the CoM's horizontal position between this
  step's reading and the previous step's over the env's control step
  (``timestep * frame_skip``), projected onto this step's leftward axis.
  Not ``subtree_linvel``, which MuJoCo computes only when a sensor asks for
  it (no model in this repository has one, so it reads 0).  Each post-step
  reading is the step's last substep's forward pass, so consecutive
  readings lie exactly one control step apart; the reset state's lies a
  substep less than that before step 0's, so step 0 reads NaN;
* ``<label>_load_bw`` for every foot of the ``Morphology`` (in its order)
  -- the sum of the foot's touch sensors (the scalar touch sensors on a
  site among its sensor group) over the body weight
  (``Morphology.body_weight_n``, the root's subtree mass times ``|g_z|``),
  dimensionless, never negative (the feet's sum is about 1 standing still);
  NaN for a foot without a touch sensor;
* ``<label>_touch_share_pad`` for every foot -- the foot's pad sensor over
  its pad and digit sensors summed, on this step's readings: the training
  ledger's classification and reduction
  (:meth:`~environments.shared.rollout_ledger.TouchLayout.shares`, the
  ledger's column of the same name over one step), dimensionless, in [0,
  1]; NaN when the foot is unloaded (that sum is not positive) or the
  layout gives the foot no pad share (it needs exactly one pad sensor and
  at least one digit sensor: the T. rex's sole and the Velociraptor's
  metatarsal pad);
* ``<joint>_error_deg`` for every leg hinge -- ``q - q_home`` in degrees,
  in the hinge's own MuJoCo sign (not mirrored between the sides), where
  ``q_home`` is its angle in the model's ``home`` keyframe (``qpos0``
  without one).  The hinges are those the evaluation's achieved leg keys
  name (``eval_diagnostics.achieved_leg_joints``): ``<prefix>_<joint>`` for
  every foot, the prefix of its reference site (``r_foot`` -> ``r``), and
  every joint of ``LEG_ACHIEVED_JOINTS`` (hip pitch, hip roll, knee,
  ankle), in foot then joint order; here every such hinge the model has,
  unpaired and without the axis check.

The CoM, root pose, sites and touch sensors are the last physics
substep's forward-pass reads and ``qpos`` the state after it, as the
ledgers read them.  Every step is read, the terminal one included; no
window applies.  A model the morphology cannot describe gets the five
whole-body columns as NaN and no per-foot or per-hinge column; a read that
fails costs that episode's balance columns (NaN).  Either logs one warning
and leaves the rollout alone: the balance reads copy ``mjData`` and write
nothing.

The default rollout is the stance judge's: the stage's own env built from its
config and checked against the model's current plant, the checkpoint and its
VecNormalize statistics loaded frozen through
:func:`~environments.shared.policy_loading.load_sb3_checkpoint` with no
sidecar guessing (as :mod:`~environments.shared.reporting.stance_report`
loads them), the observation normalized by the same formula and cast to
float32, ``model.predict(..., deterministic=True)`` (which clips to the
action bound) as the command, as float64, and ``env.reset(seed=seed)`` per
episode.  So the trace of seed ``3042 + i`` is episode ``i`` of the stance
panel, the v1 and v2 panels and the heading certificate's 0 degree cell
alike (``test_episode_trace.py`` checks it against ``run_panel``).  The
other headings of the certificate are not traced.

Two report-only modifications, recorded in the report and never the judge's:

* *stochastic_seed*: the command is ``clip(raw_mean + sigma z)`` with
  ``sigma = exp(log_std)``, the policy's own exploration noise, and ``z``
  from ``numpy.random.default_rng(stochastic_seed + i)`` in episode ``i`` --
  with the first reset seed as *stochastic_seed* that is the stance screens'
  ``noise_matched_own`` draw (``default_rng(episode seed)``);
* *holds*: one or more actuators' commands replaced by a constant
  (:class:`ActuatorHold`), for counterfactual probes such as holding
  ``tail_3_pitch_act`` at 0.  The raw mean is still the policy's.

And a reference with no checkpoint: *zero_action*, the statue, commands
action 0 (the named home control) on every step, the stance report's
``_zero_action_predict`` (``stance_gate_report.py --zero-action``), so its
trace of seed ``3042 + i`` is episode ``i`` of the statue's panel.  Its raw
mean reads NaN, its report's ``checkpoint``, ``vecnorm`` and
``checkpoint_plant_validated`` null and its normalization ``none``; *holds*
may still replace a command (a static hold on the statue).

The summary reduces each episode over the stance gate's post-settle window,
steps ``settle_steps`` to the episode's end (0-based, the step index of the
action, :mod:`~environments.shared.gait.stance_metrics`), at the gate's
:data:`~environments.shared.gait.constants.SATURATION_ABS`.  After those
fields each episode gets (:data:`EPISODE_BALANCE_FIELDS`):

* ``spawn_root_vel_fore_aft_mps`` and ``spawn_root_vel_lateral_mps`` -- the
  root free joint's horizontal linear velocity (``qvel[0:2]`` of its dofs,
  world axes) in the state ``env.reset(seed=seed)`` left, projected onto
  that state's heading frame, m/s, + forward and + toward the animal's left
  (``rollout_ledger.read_spawn``: the training ledger's spawn columns);
  null when it cannot be read;
* ``leg_error_onset_step`` -- the first step (0-based, the CSV's ``step``;
  its post-step state crosses) at which any traced leg hinge's
  ``|<joint>_error_deg|`` exceeds :data:`LEG_ERROR_ONSET_DEG` (6 degrees,
  the onset marker of the investigation's fall traces), over the whole
  episode, the reset transient included; null when none does or no hinge
  is traced;
* ``leg_error_onset_joint`` -- the hinge with the largest ``|error|`` at
  that step (null with it).

and the report, after ``episodes``: ``zero_action``, ``body_weight_n`` (N;
null without a morphology), ``foot_labels`` and ``leg_error_joints`` (the
feet and hinges of the per-foot and per-hinge columns, in column order)
and ``leg_error_onset_deg``.  The summary keeps every field it had before
these, in the same order and with the same values.  It changes no
gate, reward, observation, action, task, checkpoint selection or plant, and
it writes outside the run (:func:`refuse_run_directory_output`).

Deliberately not re-exported from :mod:`environments.shared.reporting`, like
:mod:`~environments.shared.reporting.stance_report`: the species registry it
imports pulls ``train_base`` at module level.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..constants import PUBLICATION_SEED_START
from ..curriculum.stance_heading_gate import FROZEN_VECNORMALIZE_MODE
from ..file_io import atomic_write_csv, atomic_write_json
from ..gait.balance_telemetry import actuator_force_fraction, actuator_force_limits
from ..gait.constants import SATURATION_ABS
from ..model_id import ModelId
from ..policy_loading import PolicyLoadError, load_sb3_checkpoint
from ..species_names import model_display_name
from ..species_registry import env_class as model_env_class
from ..stage_manifest import stage_display_name
from ..stance_diagnostics import ActuatorLayout, policy_raw_mean

#: Bumped when the summary's field meanings change.
TRACE_SCHEMA = "mesozoic.episode-trace/v1"
#: The summary the writer puts beside the per-episode CSVs.
TRACE_SUMMARY_JSON = "episode_trace.json"
#: The second, looser threshold the summary counts at: the satdiag's ">= 0.9" (a command on its way to the rail).
NEAR_SATURATION_ABS = 0.9
#: The per-actuator quantities of a step, in column order (``<actuator>_<field>`` in the CSV).
TRACE_FIELDS: tuple[str, ...] = (
    "raw_mean",
    "sample",
    "command",
    "ctrl",
    "joint_pos",
    "joint_vel",
    "force",
    "force_frac",
)
#: The whole-body balance columns of a step, in column order (the module docstring); the per-foot and per-hinge
#: ones follow (:func:`balance_columns`).
BALANCE_COLUMNS: tuple[str, ...] = (
    "root_pitch_deg",
    "root_roll_deg",
    "com_fore_aft_m",
    "com_lateral_m",
    "com_lateral_vel_mps",
)
#: The per-foot balance fields (``<label>_<field>``), in column order: every foot's load, then every foot's pad share.
FOOT_BALANCE_FIELDS: tuple[str, ...] = ("load_bw", "touch_share_pad")
#: The per-hinge field: ``<joint>_error_deg``.
LEG_ERROR_FIELD = "error_deg"
#: A leg hinge further than this from home, in degrees, marks a fall's onset (``leg_error_onset_step``).
LEG_ERROR_ONSET_DEG = 6.0
#: The per-episode summary fields that follow ``actuators`` (the module docstring), in order.
EPISODE_BALANCE_FIELDS: tuple[str, ...] = (
    "spawn_root_vel_fore_aft_mps",
    "spawn_root_vel_lateral_mps",
    "leg_error_onset_step",
    "leg_error_onset_joint",
)

NAN = float("nan")

logger = logging.getLogger(__name__)


class EpisodeTraceError(RuntimeError):
    """The trace could not be produced for a reason the caller should see (the CLI turns it into an exit)."""


@dataclass(frozen=True)
class ActuatorHold:
    """One actuator's command replaced by *value* on every step: a counterfactual probe, never the judge's rollout."""

    name: str
    value: float

    @classmethod
    def parse(cls, text: str) -> "ActuatorHold":
        """``NAME=VALUE``, as ``--hold`` takes it."""
        name, separator, value = text.partition("=")
        if not separator or not name.strip():
            raise ValueError(f"a hold is NAME=VALUE, got {text!r}")
        try:
            number = float(value)
        except ValueError:
            raise ValueError(f"a hold's value must be a number, got {text!r}") from None
        if not math.isfinite(number):
            raise ValueError(f"a hold's value must be finite, got {text!r}")
        return cls(name.strip(), number)

    def as_dict(self) -> dict[str, Any]:
        return {"actuator": self.name, "value": self.value}


@dataclass
class EpisodeTrace:
    """One traced episode: ``(T, nu)`` arrays per :data:`TRACE_FIELDS` entry, every actuator, and its outcome."""

    seed: int
    reward: np.ndarray  # (T,)
    values: dict[str, np.ndarray] = field(default_factory=dict)  # field -> (T, nu)
    terminated: bool = False
    truncated: bool = False
    termination_reason: str | None = None
    #: The balance columns (:func:`balance_columns`, in that order) -> (T,); empty for a trace rolled without them.
    balance: dict[str, np.ndarray] = field(default_factory=dict)
    #: The spawn's root velocity (``rollout_ledger.SPAWN_COLUMNS``, NaN where unread); empty likewise.
    spawn: dict[str, float] = field(default_factory=dict)

    @property
    def length(self) -> int:
        return int(self.reward.shape[0])

    @property
    def episode_return(self) -> float:
        """The rewards summed in step order, as the stance report sums an episode's (so the two agree to the bit)."""
        total = 0.0
        for reward in self.reward.tolist():
            total += reward
        return total


@dataclass
class TracePolicy:
    """A loaded checkpoint and the observation it is given: the stance report's frozen normalization."""

    model: Any
    normalization: dict[str, Any]
    mean: np.ndarray | None = None
    var: np.ndarray | None = None
    epsilon: float = 0.0
    clip: float = 0.0
    #: The statue (:func:`zero_action_policy`): no model, action 0 on every step.
    zero_action: bool = False

    def observation(self, obs: np.ndarray) -> np.ndarray:
        """What ``predict`` is given: ``stance_report._load_policy``'s formula, cast to float32, or *obs* unchanged."""
        if self.mean is None or self.var is None:
            return obs
        normalized: np.ndarray = np.clip((obs - self.mean) / np.sqrt(self.var + self.epsilon), -self.clip, self.clip)
        return normalized.astype(np.float32)


def load_trace_policy(
    model_path: str,
    vecnorm_path: str | None,
    env_factory: Any,
    *,
    plant_identity: Any = None,
    allow_unnormalized: bool = False,
    allow_legacy_plant: bool = False,
) -> TracePolicy:
    """Load the checkpoint and its statistics as the stance report does: frozen, named, checked against the plant.

    No sidecar is guessed.  A missing *vecnorm_path* is refused unless
    *allow_unnormalized*: a policy given raw observations is a different
    policy, and a trace of it would describe that one.
    """
    if vecnorm_path is None and not allow_unnormalized:
        raise EpisodeTraceError(
            f"no VecNormalize statistics named for {model_path}: pass the checkpoint's matched .pkl, or allow an "
            "unnormalized trace explicitly (it then traces a different policy)"
        )
    try:
        model, normalizer, resolved = load_sb3_checkpoint(
            model_path,
            vecnorm_path,
            env_factory,
            guess_sidecar=False,
            allow_unnormalized=True,
            plant_identity=plant_identity,
            allow_legacy_plant=allow_legacy_plant,
        )
    except PolicyLoadError as exc:
        raise EpisodeTraceError(str(exc)) from exc
    policy = getattr(model, "policy", None)
    if policy is not None and hasattr(policy, "set_training_mode"):
        policy.set_training_mode(False)
    if normalizer is None:
        return TracePolicy(model, {"mode": "none"})
    obs_rms = normalizer.obs_rms
    if isinstance(obs_rms, dict):
        raise EpisodeTraceError(
            f"{resolved} holds per-key statistics for a Dict observation space (keys: {sorted(obs_rms)}), but this "
            "stage builds a flat Box observation."
        )
    epsilon = float(normalizer.epsilon)
    clip = float(normalizer.clip_obs)
    return TracePolicy(
        model,
        {"mode": FROZEN_VECNORMALIZE_MODE, "clip_obs": clip, "epsilon": epsilon},
        mean=np.asarray(obs_rms.mean, dtype=np.float64),
        var=np.asarray(obs_rms.var, dtype=np.float64),
        epsilon=epsilon,
        clip=clip,
    )


def zero_action_policy() -> TracePolicy:
    """The statue: no checkpoint and no normalization; :func:`trace_episode` commands action 0 on every step."""
    return TracePolicy(None, {"mode": "none"}, zero_action=True)


def balance_columns(labels: Sequence[str], joints: Sequence[str]) -> tuple[str, ...]:
    """The balance columns for the feet *labels* and the leg hinges *joints*, in order (the module docstring)."""
    return (
        *BALANCE_COLUMNS,
        *(f"{label}_{name}" for name in FOOT_BALANCE_FIELDS for label in labels),
        *(f"{joint}_{LEG_ERROR_FIELD}" for joint in joints),
    )


@dataclass(frozen=True)
class BalanceLayout:
    """What one env's balance columns read (:meth:`from_env`), and how one episode's reads become them."""

    root_body: int
    #: The root free joint's first ``qvel`` address (``rollout_ledger.root_free_dof``); -1: no spawn is read.
    root_dof: int
    #: The feet's labels and reference sites, in ``Morphology`` order.
    labels: tuple[str, ...]
    sites: tuple[int, ...]
    #: Per foot, its touch sensors' ``sensordata`` addresses (its ``_load_bw``).
    load_addresses: tuple[tuple[int, ...], ...]
    #: The training ledger's pad and digit sensors (its ``_touch_share_pad``).
    touch: Any  # rollout_ledger.TouchLayout
    body_weight_n: float
    #: The env's control step, s (``Morphology.dt``: ``timestep * frame_skip`` of the instance).
    control_dt: float
    #: The leg hinges' names, ``qpos`` addresses and ``home`` angles (rad), in column order.
    joints: tuple[str, ...]
    joint_qpos: tuple[int, ...]
    joint_home: tuple[float, ...]

    @classmethod
    def from_env(cls, env: Any, model_id: ModelId) -> BalanceLayout:
        """Read the layout off *env*'s model and its ``Morphology``: model reads only, the env's data untouched."""
        import mujoco

        from ..eval_diagnostics import LEG_ACHIEVED_JOINTS
        from ..gait.morphology import Morphology
        from ..rollout_ledger import TouchLayout, root_free_dof

        unwrapped = getattr(env, "unwrapped", env)
        model = unwrapped.model
        morphology = Morphology.from_env(unwrapped, model_id)
        touch = int(mujoco.mjtSensor.mjSENS_TOUCH)
        site = int(mujoco.mjtObj.mjOBJ_SITE)
        loads = []
        for foot in morphology.feet:
            addresses = []
            for name in foot.sensor_names:
                sensor = int(model.sensor(name).id)
                if (
                    int(model.sensor_type[sensor]) == touch
                    and int(model.sensor_objtype[sensor]) == site
                    and int(model.sensor_dim[sensor]) == 1
                ):
                    addresses.append(int(model.sensor_adr[sensor]))
            loads.append(tuple(addresses))
        key = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home"))
        home = np.asarray(model.key_qpos[key] if key >= 0 else model.qpos0, dtype=np.float64)
        hinge = int(mujoco.mjtJoint.mjJNT_HINGE)
        joints: list[str] = []
        qpos: list[int] = []
        for foot in morphology.feet:
            prefix = str(model.site(foot.primary_site).name).split("_", 1)[0]
            for joint in LEG_ACHIEVED_JOINTS:
                name = f"{prefix}_{joint}"
                index = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name))
                if index < 0 or int(model.jnt_type[index]) != hinge or name in joints:
                    continue
                joints.append(name)
                qpos.append(int(model.jnt_qposadr[index]))
        return cls(
            root_body=int(morphology.root_body),
            root_dof=root_free_dof(model, int(morphology.root_body)),
            labels=tuple(foot.label for foot in morphology.feet),
            sites=tuple(int(foot.primary_site) for foot in morphology.feet),
            load_addresses=tuple(loads),
            touch=TouchLayout.from_morphology(unwrapped, morphology),
            body_weight_n=float(morphology.body_weight_n),
            control_dt=float(morphology.dt),
            joints=tuple(joints),
            joint_qpos=tuple(qpos),
            joint_home=tuple(float(home[address]) for address in qpos),
        )

    @property
    def columns(self) -> tuple[str, ...]:
        return balance_columns(self.labels, self.joints)

    @property
    def width(self) -> int:
        """The length of one step's :meth:`read`."""
        loads = sum(len(addresses) for addresses in self.load_addresses)
        return 7 + 3 * len(self.sites) + loads + len(self.touch.addresses) + len(self.joint_qpos)

    def read(self, data: Any) -> np.ndarray:
        """One step's copies, flat: the root's ``subtree_com`` and ``xquat``, the sites, the sensors, the hinges."""
        sensors = [address for addresses in self.load_addresses for address in addresses] + list(self.touch.addresses)
        return np.concatenate(
            [
                np.asarray(data.subtree_com[self.root_body], dtype=np.float64),
                np.asarray(data.xquat[self.root_body], dtype=np.float64),
                np.asarray(data.site_xpos[list(self.sites)], dtype=np.float64).reshape(-1),
                np.asarray(data.sensordata[sensors], dtype=np.float64),
                np.asarray(data.qpos[list(self.joint_qpos)], dtype=np.float64),
            ]
        )

    def series(self, reads: np.ndarray) -> dict[str, np.ndarray]:
        """:attr:`columns` of one episode from its (T, :attr:`width`) post-step reads (the module docstring)."""
        from ..gait.balance_telemetry import heading_frames
        from ..gait.body_telemetry import root_rotations

        reads = np.asarray(reads, dtype=np.float64).reshape(-1, self.width)
        steps = reads.shape[0]
        n_feet = len(self.sites)
        com = reads[:, 0:3]
        quat = reads[:, 3:7]
        feet = reads[:, 7 : 7 + 3 * n_feet].reshape(steps, n_feet, 3)
        start = 7 + 3 * n_feet
        n_load = sum(len(addresses) for addresses in self.load_addresses)
        loads = reads[:, start : start + n_load]
        start += n_load
        touch = reads[:, start : start + len(self.touch.addresses)]
        qpos = reads[:, start + len(self.touch.addresses) :]
        out: dict[str, np.ndarray] = {}
        if steps:
            forward, pitch = heading_frames(quat)
        else:
            forward, pitch = np.zeros((0, 2)), np.zeros(0)
        offset = (com - feet.mean(axis=1))[:, :2] if n_feet else np.full((steps, 2), NAN)
        out["root_pitch_deg"] = pitch
        out["root_roll_deg"] = np.degrees(np.arcsin(np.clip(root_rotations(quat)[:, 2, 1], -1.0, 1.0)))
        out["com_fore_aft_m"] = np.einsum("tj,tj->t", forward, offset)
        out["com_lateral_m"] = offset[:, 1] * forward[:, 0] - offset[:, 0] * forward[:, 1]
        velocity = np.full(steps, NAN)
        if steps > 1:
            delta = (com[1:, :2] - com[:-1, :2]) / self.control_dt
            velocity[1:] = delta[:, 1] * forward[1:, 0] - delta[:, 0] * forward[1:, 1]
        out["com_lateral_vel_mps"] = velocity
        column = 0
        for label, addresses in zip(self.labels, self.load_addresses):
            load = loads[:, column : column + len(addresses)].sum(axis=1) / self.body_weight_n
            out[f"{label}_load_bw"] = load if addresses else np.full(steps, NAN)
            column += len(addresses)
        shares = [self.touch.shares(row) for row in touch]
        pads = {foot.label: foot.columns[0] for foot in self.touch.feet}  # <label>_touch_share_pad
        for label in self.labels:
            pad = pads.get(label)
            out[f"{label}_touch_share_pad"] = (
                np.array([share[pad] for share in shares], dtype=np.float64) if pad is not None else np.full(steps, NAN)
            )
        for index, joint in enumerate(self.joints):
            out[f"{joint}_{LEG_ERROR_FIELD}"] = np.degrees(qpos[:, index] - self.joint_home[index])
        return {name: np.asarray(out[name], dtype=np.float64).reshape(steps) for name in self.columns}


class BalanceRecorder:
    """The balance reads of one rollout env (report-only): per-step copies, reduced when an episode ends.

    :meth:`for_env` builds the layout; one that cannot be built leaves
    :attr:`layout` ``None`` and every episode then gets
    :data:`BALANCE_COLUMNS` as NaN and no per-foot or per-hinge column.  A
    failure logs one warning per kind and costs the balance values, never
    the trace.
    """

    def __init__(self, layout: BalanceLayout | None) -> None:
        self.layout = layout
        self._warned: set[str] = set()

    @classmethod
    def for_env(cls, env: Any, model_id: ModelId) -> BalanceRecorder:
        try:
            return cls(BalanceLayout.from_env(env, model_id))
        except Exception:  # noqa: BLE001 - a report column must not sink the trace
            logger.warning(
                "Episode trace: %s has no balance layout; its balance columns read NaN and it gets no per-foot or "
                "per-hinge column.",
                model_id,
                exc_info=True,
            )
            return cls(None)

    def _warn_once(self, key: str, message: str) -> None:
        if key not in self._warned:
            self._warned.add(key)
            logger.warning(message, exc_info=True)

    @property
    def columns(self) -> tuple[str, ...]:
        return BALANCE_COLUMNS if self.layout is None else self.layout.columns

    def spawn(self, env: Any) -> dict[str, float]:
        """The spawn of the episode *env* has just reset into (``rollout_ledger.read_spawn``); NaN where unread."""
        from ..rollout_ledger import SPAWN_COLUMNS, read_spawn

        if self.layout is None:
            return dict.fromkeys(SPAWN_COLUMNS, NAN)
        try:
            return read_spawn(getattr(env, "unwrapped", env), self.layout.root_body, self.layout.root_dof)
        except Exception:  # noqa: BLE001 - a report column must not sink the trace
            self._warn_once("spawn", "Episode trace: could not read an episode's spawn; its spawn fields read null.")
            return dict.fromkeys(SPAWN_COLUMNS, NAN)

    def read(self, data: Any, reads: list[np.ndarray]) -> bool:
        """Append one step's copies to *reads*; ``False`` (one warning) when they cannot be read."""
        if self.layout is None:
            return False
        try:
            reads.append(self.layout.read(data))
        except Exception:  # noqa: BLE001 - a report column must not sink the trace
            self._warn_once("read", "Episode trace: could not read a step's balance; that episode's balance reads NaN.")
            return False
        return True

    def series(self, reads: Sequence[np.ndarray], *, steps: int, failed: bool) -> dict[str, np.ndarray]:
        """The episode's balance columns: the layout's series of *reads*, or NaN over *steps* when any read failed."""
        unmeasured = {name: np.full(steps, NAN) for name in self.columns}
        if self.layout is None or failed or len(reads) != steps:
            return unmeasured
        try:
            return self.layout.series(np.stack(reads) if reads else np.zeros((0, self.layout.width)))
        except Exception:  # noqa: BLE001 - a report column must not sink the trace
            self._warn_once("series", "Episode trace: could not reduce an episode's balance; it reads NaN.")
            return unmeasured


def _policy_std(model: Any) -> np.ndarray | None:
    """``exp(log_std)`` of a diagonal Gaussian policy, as float64, or ``None``."""
    log_std = getattr(getattr(model, "policy", None), "log_std", None)
    if log_std is None:
        return None
    try:
        values = log_std.detach().cpu().numpy()
    except AttributeError:
        return None
    return np.exp(np.asarray(values, dtype=np.float64).reshape(-1))


def trace_episode(
    env: Any,
    policy: TracePolicy,
    *,
    seed: int,
    layout: ActuatorLayout,
    holds: "dict[int, float] | None" = None,
    noise_rng: "np.random.Generator | None" = None,
    balance: "BalanceRecorder | None" = None,
) -> EpisodeTrace:
    """Roll one episode from ``env.reset(seed=seed)`` to its end, recording :data:`TRACE_FIELDS` at every step.

    Deterministic without *noise_rng*: the command is the stance judge's
    (``model.predict(..., deterministic=True)``, clipped by SB3, as float64).
    With it, the command is ``clip(raw_mean + exp(log_std) z, low, high)``,
    ``z = noise_rng.standard_normal(nu)`` per step.  The statue's policy
    (:func:`zero_action_policy`) commands 0 instead, with a NaN raw mean.
    *holds* then replaces the listed actuators' commands.  With *balance*,
    the trace also carries the spawn and the balance columns, from copies
    of ``mjData`` taken after the reset and after each step (they change
    nothing the rollout reads).
    """
    base = env.unwrapped
    model, data = base.model, base.data
    nu = int(model.nu)
    low = np.asarray(env.action_space.low, dtype=np.float64)
    high = np.asarray(env.action_space.high, dtype=np.float64)
    limits = actuator_force_limits(model)
    qpos_index = np.asarray(layout.qpos_index)
    dof_index = np.asarray(layout.dof_index)
    has_joint = qpos_index >= 0
    sigma = _policy_std(policy.model) if noise_rng is not None else None
    if noise_rng is not None and (sigma is None or sigma.shape != (nu,)):
        raise EpisodeTraceError("--stochastic needs a diagonal Gaussian policy with one log_std per actuator")
    rows: dict[str, list[np.ndarray]] = {name: [] for name in TRACE_FIELDS}
    rewards: list[float] = []
    balance_reads: list[np.ndarray] = []
    obs, _ = env.reset(seed=seed)
    spawn = balance.spawn(env) if balance is not None else {}
    balance_failed = False
    terminated = truncated = False
    info: dict[str, Any] = {}
    while True:
        if policy.zero_action:
            raw = np.full(nu, NAN)
            sample = np.full(nu, NAN)
            action = np.zeros(nu, dtype=np.float64)
        else:
            obs_input = policy.observation(obs)
            raw = policy_raw_mean(policy.model, obs_input)
            raw = raw if raw is not None and raw.shape == (nu,) else np.full(nu, NAN)
            if noise_rng is None or sigma is None:
                sample = np.full(nu, NAN)
                action = np.asarray(policy.model.predict(obs_input, deterministic=True)[0], dtype=np.float64).ravel()
            else:
                if not np.all(np.isfinite(raw)):
                    raise EpisodeTraceError(
                        "--stochastic needs the policy's Gaussian mean, and its forward pass failed"
                    )
                sample = raw + sigma * noise_rng.standard_normal(nu)
                action = np.clip(sample, low, high)
        for index, value in (holds or {}).items():
            action[index] = value
        obs, reward, terminated, truncated, info = env.step(action)
        force = np.asarray(data.actuator_force, dtype=np.float64).copy()
        qpos = np.asarray(data.qpos, dtype=np.float64)
        qvel = np.asarray(data.qvel, dtype=np.float64)
        rows["raw_mean"].append(raw)
        rows["sample"].append(sample)
        rows["command"].append(action.copy())
        rows["ctrl"].append(np.asarray(data.ctrl, dtype=np.float64).copy())
        rows["joint_pos"].append(np.where(has_joint, qpos[np.where(has_joint, qpos_index, 0)], NAN))
        rows["joint_vel"].append(np.where(has_joint, qvel[np.where(has_joint, dof_index, 0)], NAN))
        rows["force"].append(force)
        rows["force_frac"].append(actuator_force_fraction(force[None], limits)[0])
        rewards.append(float(reward))
        if balance is not None and not balance_failed:
            balance_failed = not balance.read(data, balance_reads)
        if terminated or truncated:
            break
    reason = info.get("termination_reason", "terminated" if terminated else "truncated")
    return EpisodeTrace(
        seed=int(seed),
        reward=np.asarray(rewards, dtype=np.float64),
        values={name: np.asarray(values, dtype=np.float64).reshape(-1, nu) for name, values in rows.items()},
        terminated=bool(terminated),
        truncated=bool(truncated),
        termination_reason=str(reason),
        balance=(
            balance.series(balance_reads, steps=len(rewards), failed=balance_failed) if balance is not None else {}
        ),
        spawn=spawn,
    )


def _finite(value: Any) -> float | None:
    """A finite float, or ``None`` (JSON's null) for NaN and infinities."""
    number = float(value)
    return number if math.isfinite(number) else None


def _window_mean(values: np.ndarray) -> float | None:
    finite = values[np.isfinite(values)]
    return _finite(np.mean(finite)) if finite.size else None


def _first_step(mask: np.ndarray, start: int = 0) -> int | None:
    hits = np.flatnonzero(mask[start:])
    return int(hits[0]) + start if hits.size else None


def leg_error_onset(trace: EpisodeTrace) -> tuple[int | None, str | None]:
    """``(step, hinge)``: the first step at which a traced hinge's ``|error|`` exceeds :data:`LEG_ERROR_ONSET_DEG`.

    The hinge is the one with the largest ``|error|`` at that step; ``(None,
    None)`` when no hinge does (a NaN reading never does) or the trace has
    no ``<joint>_error_deg`` column.  The whole episode is read.
    """
    suffix = f"_{LEG_ERROR_FIELD}"
    columns = [name for name in trace.balance if name.endswith(suffix)]
    if not columns:
        return None, None
    errors = np.abs(np.stack([np.asarray(trace.balance[name], dtype=np.float64) for name in columns], axis=1))
    errors = np.where(np.isfinite(errors), errors, -np.inf)
    passed = np.flatnonzero((errors > LEG_ERROR_ONSET_DEG).any(axis=1))
    if not passed.size:
        return None, None
    step = int(passed[0])
    return step, columns[int(np.argmax(errors[step]))][: -len(suffix)]


def summarize_episode(
    trace: EpisodeTrace, *, names: Sequence[str], settle_steps: int, horizon: int, selected: Sequence[int]
) -> dict[str, Any]:
    """One episode's summary: its outcome, the gate's saturation over every actuator, and the *selected* actuators.

    The window is the stance gate's, steps ``settle_steps`` to the end
    (empty when the episode ends first: every window statistic is then
    ``None``).  ``max_actuator_saturation_fraction`` and
    ``mean_actuator_saturation_fraction`` are the gate's two
    (``stance_metrics._saturation_metrics``), over every actuator.  Only
    ``first_saturated_step`` and ``raw_mean_episode_max``/``_min`` read the
    whole episode, the reset transient included.  :data:`EPISODE_BALANCE_FIELDS`
    follow (the spawn and :func:`leg_error_onset`, the whole episode too):
    ``None`` for a trace rolled without them.
    """
    settle = int(settle_steps)
    window = slice(settle, trace.length)
    command = trace.values["command"]
    raw = trace.values["raw_mean"]
    window_command = np.abs(command[window])
    saturated = (window_command >= SATURATION_ABS).mean(axis=0) if window_command.shape[0] else None
    actuators: dict[str, Any] = {}
    for index in selected:
        column_command = command[:, index]
        column_raw = raw[:, index]
        window_raw = column_raw[window]
        finite_window_raw = window_raw[np.isfinite(window_raw)]
        finite_raw = column_raw[np.isfinite(column_raw)]
        steps = window_command.shape[0]
        actuators[names[index]] = {
            "index": int(index),
            "command_window_mean": _window_mean(column_command[window]),
            "raw_mean_window_mean": _window_mean(window_raw),
            "saturated_fraction": _finite(saturated[index]) if saturated is not None else None,
            "near_saturated_fraction": (
                _finite(np.mean(window_command[:, index] >= NEAR_SATURATION_ABS)) if steps else None
            ),
            "raw_mean_beyond_bound_fraction": (
                _finite(np.mean(np.abs(window_raw) > 1.0)) if steps and np.isfinite(window_raw).all() else None
            ),
            "raw_mean_max": _finite(finite_window_raw.max()) if finite_window_raw.size else None,
            "raw_mean_min": _finite(finite_window_raw.min()) if finite_window_raw.size else None,
            "raw_mean_episode_max": _finite(finite_raw.max()) if finite_raw.size else None,
            "raw_mean_episode_min": _finite(finite_raw.min()) if finite_raw.size else None,
            "first_saturated_step": _first_step(np.abs(column_command) >= SATURATION_ABS),
            "first_saturated_window_step": _first_step(np.abs(column_command) >= SATURATION_ABS, settle),
            "ctrl_window_mean": _window_mean(trace.values["ctrl"][window, index]),
            "joint_pos_window_mean": _window_mean(trace.values["joint_pos"][window, index]),
            "force_frac_window_mean": _window_mean(trace.values["force_frac"][window, index]),
            "force_frac_window_max": (
                _finite(np.nanmax(trace.values["force_frac"][window, index]))
                if steps and np.isfinite(trace.values["force_frac"][window, index]).any()
                else None
            ),
        }
    onset_step, onset_joint = leg_error_onset(trace)
    return {
        "seed": trace.seed,
        "length": trace.length,
        "return": trace.episode_return,
        "reached_horizon": trace.length >= horizon,
        "terminated": trace.terminated,
        "truncated": trace.truncated,
        "termination_reason": trace.termination_reason,
        "window_steps": max(trace.length - settle, 0),
        "max_actuator_saturation_fraction": _finite(saturated.max()) if saturated is not None else None,
        "mean_actuator_saturation_fraction": _finite(saturated.mean()) if saturated is not None else None,
        "actuators": actuators,
        "spawn_root_vel_fore_aft_mps": _finite(trace.spawn.get("spawn_root_vel_fore_aft_mps", NAN)),
        "spawn_root_vel_lateral_mps": _finite(trace.spawn.get("spawn_root_vel_lateral_mps", NAN)),
        "leg_error_onset_step": onset_step,
        "leg_error_onset_joint": onset_joint,
    }


def select_actuators(names: Sequence[str], patterns: Sequence[str]) -> tuple[int, ...]:
    """Indices whose name contains any of *patterns* (every actuator for none); a pattern matching none is refused."""
    if not patterns:
        return tuple(range(len(names)))
    unmatched = [pattern for pattern in patterns if not any(pattern in name for name in names)]
    if unmatched:
        raise EpisodeTraceError(f"no actuator name contains {unmatched}; the actuators are {list(names)}")
    return tuple(index for index, name in enumerate(names) if any(pattern in name for pattern in patterns))


def _hold_indices(
    names: Sequence[str], holds: Sequence[ActuatorHold], low: np.ndarray, high: np.ndarray
) -> dict[int, float]:
    """Each hold's actuator index; an unknown name, a value outside the action bound or a repeat is refused."""
    indices: dict[int, float] = {}
    for hold in holds:
        if hold.name not in names:
            raise EpisodeTraceError(f"--hold names no actuator: {hold.name!r}; the actuators are {list(names)}")
        index = list(names).index(hold.name)
        if index in indices:
            raise EpisodeTraceError(f"--hold names {hold.name!r} twice")
        if not low[index] <= hold.value <= high[index]:
            raise EpisodeTraceError(
                f"--hold {hold.name}={hold.value:g} lies outside the action bound [{low[index]:g}, {high[index]:g}]"
            )
        indices[index] = float(hold.value)
    return indices


def build_episode_trace(
    model_id: ModelId,
    stage: "int | str",
    *,
    stage_config: dict[str, Any],
    model_path: str | None = None,
    vecnorm_path: str | None = None,
    seeds: Sequence[int] = (PUBLICATION_SEED_START,),
    actuators: Sequence[str] = (),
    holds: Sequence[ActuatorHold] = (),
    stochastic_seed: int | None = None,
    allow_unnormalized: bool = False,
    allow_legacy_plant: bool = False,
    zero_action: bool = False,
) -> tuple[dict[str, Any], list[EpisodeTrace]]:
    """Trace one episode per seed and return ``(report, traces)``; the module docstring says what each holds.

    Checked before anything is rolled: the checkpoint and its statistics
    against the model's current plant (as they load), the rollout env against
    it, the actuator filter and the holds against the env's actuators.
    *zero_action* rolls the statue instead of a checkpoint, and takes none
    of the checkpoint's arguments.
    """
    from ..curriculum.stance_gate import StanceGateThresholds
    from ..plant_contract import current_plant_identity, validate_environment_plant

    if not seeds:
        raise ValueError("seeds must name at least one episode")
    if zero_action:
        named = {
            "model_path": model_path is not None,
            "vecnorm_path": vecnorm_path is not None,
            "stochastic_seed": stochastic_seed is not None,
            "allow_unnormalized": allow_unnormalized,
            "allow_legacy_plant": allow_legacy_plant,
        }
        dropped = sorted(name for name, given in named.items() if given)
        if dropped:
            raise ValueError(f"zero_action rolls the statue, which has no checkpoint: drop {dropped}")
    elif model_path is None:
        raise ValueError("model_path names the checkpoint to trace (or pass zero_action=True for the statue)")
    curriculum = stage_config["curriculum_kwargs"]
    env_kwargs = dict(stage_config["env_kwargs"])
    horizon = int(env_kwargs.get("max_episode_steps", 1000))
    control_dt = float(env_kwargs.get("timestep", 0.002)) * int(env_kwargs.get("frame_skip", 5))
    # The lenient reader the stance report uses: the settle window of every stance gate kind, 0 where none is declared.
    settle_steps = StanceGateThresholds.from_curriculum(curriculum, require_criteria=False).settle_steps
    plant_identity = current_plant_identity(model_id)
    env_class = model_env_class(model_id)
    if zero_action:
        policy = zero_action_policy()
    else:
        policy = load_trace_policy(
            str(model_path),
            vecnorm_path,
            lambda: env_class(**env_kwargs),
            plant_identity=plant_identity,
            allow_unnormalized=allow_unnormalized,
            allow_legacy_plant=allow_legacy_plant,
        )
    env = env_class(**env_kwargs)
    traces: list[EpisodeTrace] = []
    try:
        validate_environment_plant(env, plant_identity, artifact=f"{model_id} episode trace environment")
        layout = ActuatorLayout.from_model(env.unwrapped.model)
        selected = select_actuators(layout.names, actuators)
        hold_indices = _hold_indices(
            layout.names,
            holds,
            np.asarray(env.action_space.low, dtype=np.float64),
            np.asarray(env.action_space.high, dtype=np.float64),
        )
        balance = BalanceRecorder.for_env(env, model_id)
        for index, seed in enumerate(seeds):
            rng = None if stochastic_seed is None else np.random.default_rng(int(stochastic_seed) + index)
            traces.append(
                trace_episode(
                    env, policy, seed=int(seed), layout=layout, holds=hold_indices, noise_rng=rng, balance=balance
                )
            )
    finally:
        env.close()

    balance_layout = balance.layout
    report = {
        "schema": TRACE_SCHEMA,
        **model_id.record(),
        "stage": stage,
        "gate_kind": curriculum.get("gate_kind"),
        "checkpoint": None if zero_action else str(model_path),
        "vecnorm": None if vecnorm_path is None else str(vecnorm_path),
        "normalization": policy.normalization,
        "checkpoint_plant_validated": None if zero_action else not allow_legacy_plant,
        # The judge's rollout only when both are absent: either one makes this a probe of a modified policy.
        "deterministic": stochastic_seed is None,
        "stochastic_seed": stochastic_seed,
        "holds": [hold.as_dict() for hold in holds],
        "seeds": [int(seed) for seed in seeds],
        "settle_steps": int(settle_steps),
        "horizon": horizon,
        "control_dt": control_dt,
        "saturation_abs": SATURATION_ABS,
        "near_saturation_abs": NEAR_SATURATION_ABS,
        "actuator_names": list(layout.names),
        "traced_actuators": [layout.names[index] for index in selected],
        "episodes": [
            summarize_episode(trace, names=layout.names, settle_steps=settle_steps, horizon=horizon, selected=selected)
            for trace in traces
        ],
        "zero_action": bool(zero_action),
        "body_weight_n": None if balance_layout is None else _finite(balance_layout.body_weight_n),
        "foot_labels": [] if balance_layout is None else list(balance_layout.labels),
        "leg_error_joints": [] if balance_layout is None else list(balance_layout.joints),
        "leg_error_onset_deg": LEG_ERROR_ONSET_DEG,
    }
    return report, traces


def trace_filename(seed: int) -> str:
    """The per-episode CSV's name."""
    return f"episode_trace_seed{int(seed)}.csv"


def trace_rows(
    trace: EpisodeTrace, *, names: Sequence[str], selected: Sequence[int], settle_steps: int, control_dt: float
) -> tuple[list[str], list[dict[str, Any]]]:
    """``(fieldnames, rows)`` of one episode's CSV: one row per step, ``<actuator>_<field>`` per selected actuator.

    ``step`` is 0-based, the step index of the action (the replay CSV's
    ``step`` counts from 1: its row k is this row k - 1); ``time_s`` is the time after the step and
    ``in_window`` whether the gate's window counts it.  A value that is not
    finite is an empty cell; the ``sample`` columns appear only in a
    stochastic trace.  The trace's balance columns (:func:`balance_columns`)
    come last, after every actuator's; none can take an existing column's
    name (none ends in a :data:`TRACE_FIELDS` name), and one that did would
    be left out rather than overwrite it.
    """
    fields = [name for name in TRACE_FIELDS if name != "sample" or np.isfinite(trace.values["sample"]).any()]
    fieldnames = ["step", "time_s", "in_window", "reward"]
    fieldnames += [f"{names[index]}_{name}" for index in selected for name in fields]
    balance = [name for name in trace.balance if name not in fieldnames]
    fieldnames += balance
    rows: list[dict[str, Any]] = []
    for step in range(trace.length):
        row: dict[str, Any] = {
            "step": step,
            "time_s": (step + 1) * control_dt,
            "in_window": int(step >= settle_steps),
            "reward": float(trace.reward[step]),
        }
        for index in selected:
            for name in fields:
                value = float(trace.values[name][step, index])
                row[f"{names[index]}_{name}"] = value if math.isfinite(value) else ""
        for name in balance:
            value = float(trace.balance[name][step])
            row[name] = value if math.isfinite(value) else ""
        rows.append(row)
    return fieldnames, rows


def refuse_run_directory_output(out_dir: "str | Path", inputs: Sequence["str | Path | None"]) -> None:
    """Refuse an *out_dir* inside a run directory, or inside the stage directory of any of *inputs*.

    :func:`~environments.shared.result_bundle.refuse_output_inside_run`, the
    guard ``stance_gate_report.py`` shares, raising :class:`EpisodeTraceError`:
    a result bundle's manifest hashes every file under the run directory
    (``result_bundle/manifest.py``) and verification rejects a file it did
    not list, so a trace written into a published run would make it fail.
    """
    from ..result_bundle import ResultBundleError, refuse_output_inside_run

    try:
        refuse_output_inside_run(out_dir, inputs)
    except ResultBundleError as exc:
        raise EpisodeTraceError(str(exc)) from exc


def write_episode_trace(
    out_dir: "str | Path", report: dict[str, Any], traces: Sequence[EpisodeTrace]
) -> dict[str, Path]:
    """Write one CSV per episode (:func:`trace_filename`) and :data:`TRACE_SUMMARY_JSON`; returns them by name."""
    destination = Path(out_dir)
    destination.mkdir(parents=True, exist_ok=True)
    names = report["actuator_names"]
    selected = [names.index(name) for name in report["traced_actuators"]]
    written: dict[str, Path] = {}
    for trace in traces:
        fieldnames, rows = trace_rows(
            trace,
            names=names,
            selected=selected,
            settle_steps=report["settle_steps"],
            control_dt=report["control_dt"],
        )
        name = trace_filename(trace.seed)
        written[name] = atomic_write_csv(destination / name, fieldnames, rows)
    written[TRACE_SUMMARY_JSON] = atomic_write_json(destination / TRACE_SUMMARY_JSON, report, allow_nan=False)
    return written


def _cell(value: Any, spec: str, width: int) -> str:
    """*value* formatted by *spec*, or ``-`` for ``None``, right-aligned in *width*."""
    return ("-" if value is None else format(value, spec)).rjust(width)


def render_episode_trace(report: dict[str, Any]) -> str:
    """The summary as text: a header, then per episode its outcome and one line per traced actuator."""
    model_id = ModelId.from_record(report)
    zero_action = bool(report.get("zero_action"))
    if zero_action:
        mode = "the statue: action 0 (the home control) on every step"
    elif report["deterministic"]:
        mode = "deterministic"
    else:
        mode = f"stochastic (policy noise, numpy default_rng({report['stochastic_seed']} + episode))"
    lines = [
        f"Episode trace — {model_display_name(model_id)} / {stage_display_name(report['stage'])} (report only)",
        f"  checkpoint     {'none (zero action)' if zero_action else report['checkpoint']}",
        f"  normalization  {report['normalization']['mode']}",
        f"  rollout        {mode}",
    ]
    if report["holds"]:
        held = ", ".join(f"{hold['actuator']}={hold['value']:g}" for hold in report["holds"])
        lines.append(f"  held           {held} (a counterfactual probe, not the judge's rollout)")
    lines.append(
        f"  window         steps {report['settle_steps']}-end (0-based), saturated at |command| >= "
        f"{report['saturation_abs']}, near at >= {report['near_saturation_abs']}"
    )
    width = max([len(name) for name in report["traced_actuators"]] + [8])
    for episode in report["episodes"]:
        lines.append("")
        lines.append(
            f"seed {episode['seed']}: length {episode['length']}, return {episode['return']:.2f}, "
            f"{episode['termination_reason']}; gate saturation max {_cell(episode['max_actuator_saturation_fraction'], '.3f', 0)}"
        )
        if "leg_error_onset_step" in episode:
            onset = episode["leg_error_onset_step"]
            joint = "" if onset is None else f" ({episode['leg_error_onset_joint']})"
            lines.append(
                f"  spawn root velocity {_cell(episode['spawn_root_vel_fore_aft_mps'], '+.3f', 0)} fore-aft, "
                f"{_cell(episode['spawn_root_vel_lateral_mps'], '+.3f', 0)} lateral m/s (+ left); first leg |error| > "
                f"{report.get('leg_error_onset_deg', LEG_ERROR_ONSET_DEG):g} deg at step {_cell(onset, 'd', 0)}{joint}"
            )
        lines.append(
            f"  {'actuator':<{width}}  {'cmd':>7}  {'raw':>7}  {'sat':>6}  {'>=0.9':>6}  {'raw>1':>6}  "
            f"{'rawmax':>7}  {'first':>6}  {'win1st':>6}  {'force':>6}"
        )
        for name, entry in episode["actuators"].items():
            cells = (
                _cell(entry["command_window_mean"], "+.3f", 7),
                _cell(entry["raw_mean_window_mean"], "+.3f", 7),
                _cell(entry["saturated_fraction"], ".3f", 6),
                _cell(entry["near_saturated_fraction"], ".3f", 6),
                _cell(entry["raw_mean_beyond_bound_fraction"], ".3f", 6),
                _cell(entry["raw_mean_max"], "+.3f", 7),
                _cell(entry["first_saturated_step"], "d", 6),
                _cell(entry["first_saturated_window_step"], "d", 6),
                _cell(entry["force_frac_window_mean"], ".3f", 6),
            )
            lines.append(f"  {name:<{width}}  " + "  ".join(cells))
    lines.append("")
    lines.append(
        "cmd/raw: window means of the command and of the raw Gaussian mean; sat/>=0.9/raw>1: shares of window steps; "
        "rawmax: the window maximum of the raw Gaussian mean; first/win1st: the first step at |command| >= "
        "saturation, anywhere and in the window; force: the window mean of |force| / its limit.  The per-step "
        "balance (root pitch and roll, the CoM's offsets and lateral velocity, each foot's load and pad share, each "
        "leg hinge's error from home) is in the CSVs."
    )
    return "\n".join(lines) + "\n"

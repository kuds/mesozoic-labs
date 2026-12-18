"""Pushed-panel evaluation for the recover stage (stage 1b, W4 part 2).

Rolls a policy (or a null controller) over the standard seeded panel on a
push-enabled environment, judges every scheduled push with the recover
gate's event logic, and produces the evidence the split plan makes part of
the estimand: one row per episode AND one row per shove, each carrying the
controller ID, seed, push vector/timing, and recovery outcome, so a gate
verdict can be audited shove by shove.

Pairing is structural, not procedural: the environment derives its push
schedule from the reset seed, so rolling the policy and every null over
the same seeds guarantees identical pushes without any coordination here.
A determinism test pins that property end to end.

The safe set is measured from PHYSICAL state (pelvis height vs the plant's
settled height, tilt, planar speed, bilateral foot load), not from reward
terms — the same measurement-over-proxy principle as the hold gate.  Two
sets live here: :data:`DEFAULT_SAFE_SET`, the provisional guesses the first
panels used, and :data:`CALIBRATED_POSTURE_ONLY` with
:data:`CALIBRATED_HEIGHT_REFERENCE_M`, the P3 calibration measured from
quiet certified hold (first-runs record §4.1/§4.3) and frozen by P5 as
the judge every §9 panel and the gate resolution use.  This module is the
CANONICAL definition of both — the harnesses and the freeze producer
import it rather than restating the numbers — and whichever set a panel
was judged under is recorded in its evidence, so no row can outlive the
definition that produced it.  The null controllers live here for the same
reason: the statue (:func:`zero_action_controller`), a held command
(:func:`constant_action_controller`, which also holds the calibrated
species' quiet-stance brace the freeze producer derives) and the historical
T-Rex brace (:func:`brace_controller`), which the freeze producer and the
hand-run off-distribution panel both import.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .curriculum.recovery_gate import episode_recovery_success, per_push_recovery
from .episode_outcome import survived_horizon
from .file_io import atomic_write_csv
from .run_layout import StageLayout, recovery_filename

#: Provisional safe-set thresholds (plan §6 / P3).  Recorded per evidence
#: file; a calibration run replaces them WITH the re-derivation, never
#: silently.
DEFAULT_SAFE_SET = {
    "height_error_max_m": 0.10,
    "tilt_max_rad": 0.35,
    "planar_speed_max_mps": 0.30,
    "min_foot_force_n": 0.1,
}

#: The P3-calibrated **posture-only** safe set — the judge P5 freezes.
#:
#: Derivation record, first-runs record §4.1: each threshold is quiet
#: certified hold's p99.9 × 1.5, measured over 16,000 post-settle steps
#: of the CERTIFIED HOLD policy and never from the recover policy (the
#: exam is not fitted to the student).  §4.3 records the panels this set
#: produces and §9 the off-distribution panels rolled under it; the gate
#: resolution written by ``harnesses/freeze_recovery_gate.py`` carries it
#: verbatim.  Certified hold is far tighter than the provisional guesses
#: above: its measured p99.9 height error (0.0112 m) is 9× inside the
#: provisional 0.10 m bound and its tilt (0.055 rad) 6× inside 0.35 rad,
#: while speed was essentially right already.
#:
#: The per-step support term is deliberately ABSENT (§4.2): quiet certified
#: hold itself transiently reads 0.0 N on a foot during weight shifts
#: (its p0.1 of min foot force is exactly 0.0), so a per-step support
#: criterion fails the very thing it certifies — it denied 22 of the
#: recover policy's shoves where height and tilt denied none.
#: ``min_foot_force_n = 0.0`` is how "posture-only" is expressed WITHOUT
#: changing the predicate's shape: :func:`_safe_step` still evaluates its
#: support clause, but the clause is vacuous, because foot forces are
#: non-negative and a biped's ``_foot_contact_forces`` always returns both
#: feet.  Any future support term must be windowed (e.g. dwell-averaged)
#: and re-derived from certified hold before it may gate.
CALIBRATED_POSTURE_ONLY = {
    "height_error_max_m": 0.0168,
    "tilt_max_rad": 0.0825,
    "planar_speed_max_mps": 0.3203,
    "min_foot_force_n": 0.0,
}

#: §4.1: the measured settled MEDIAN pelvis height of quiet certified
#: hold.  The calibrated judge scores height against this fixed
#: reference — passed to :func:`roll_recovery_panel` as ``height_reference``
#: — rather than against the per-episode reset stamp the provisional set
#: uses, because the reset height differs from settled stance by the settle
#: transient plus reset noise, which is comparable to the calibrated
#: 0.0168 m tolerance itself.
#:
#: Both T. rex constants are stale since physics r8 (decision D-D24,
#: 2026-10-06; the plant is r9 since D-D29 and r10 since D-D44): they were
#: measured on the r7 certified hold, which r8 retires.  They stay as
#: written until the first r10 hold certifies under ``hold_quality/v2``;
#: re-measure them on it with the §4 protocol, then re-freeze the gate resolution
#: (``harnesses/freeze_recovery_gate.py``).
CALIBRATED_HEIGHT_REFERENCE_M = 0.9267


@dataclass(frozen=True)
class ScheduledPush:
    """A judgeable disturbance, frozen even if the null falls before delivery."""

    start_step: int
    end_step: int
    direction_x: float
    direction_y: float
    force_n: float


@dataclass(frozen=True)
class RecoveryBinding:
    """Identity of the exact policy pair, task and frozen judge used for a certification panel."""

    checkpoint_sha256: str
    normalization_sha256: str
    task_sha256: str
    resolution_sha256: str

    @classmethod
    def from_resolution(
        cls, resolution: Mapping[str, Any], *, checkpoint_sha256: str, normalization_sha256: str
    ) -> RecoveryBinding:
        return cls(checkpoint_sha256, normalization_sha256, resolution["task_sha256"], resolution["resolution_sha256"])


@dataclass(frozen=True)
class ShoveRecord:
    """One scheduled push and its outcome."""

    controller_id: str
    episode: int
    panel_seed: int
    push_index: int
    start_step: int
    end_step: int
    direction_x: float
    direction_y: float
    force_n: float
    recovered: bool
    recovery_step: int


@dataclass(frozen=True)
class EpisodeRecord:
    """One panel episode's outcome under the pushed task."""

    controller_id: str
    episode: int
    panel_seed: int
    length: int
    full_horizon: bool
    n_pushes: int
    n_recovered: int
    success: bool
    reward: float
    terminated: bool = False
    truncated: bool = False
    termination_reason: str = ""
    safe_mask: str = ""


@dataclass(frozen=True)
class RecoveryPanelEvidence:
    controller_id: str
    episodes: tuple[EpisodeRecord, ...]
    shoves: tuple[ShoveRecord, ...]
    safe_set: dict[str, float]
    schedules: dict[int, tuple[ScheduledPush, ...]] = field(default_factory=dict)
    binding: RecoveryBinding | None = None

    def successes_by_seed(self) -> dict[int, bool]:
        return {record.panel_seed: record.success for record in self.episodes}

    def episode_successes(self) -> tuple[bool, ...]:
        return tuple(record.success for record in self.episodes)


def zero_action_controller(action_dim: int) -> Callable[[Any], np.ndarray]:
    """The statue: commands the home keyframe and cannot respond to a push."""
    zero = np.zeros(action_dim, dtype=np.float64)

    def predict(_obs: Any) -> np.ndarray:
        return zero

    return predict


def constant_action_controller(action: Sequence[float] | np.ndarray) -> Callable[[Any], np.ndarray]:
    """A brace: holds one fixed command (e.g. the policy's post-settle mean)."""
    held = np.asarray(action, dtype=np.float64).ravel()

    def predict(_obs: Any) -> np.ndarray:
        return held

    return predict


#: The historical T-Rex brace null's settle panel (first-runs record §3.1):
#: five off-panel seeds (the frozen panel starts at 3042), each rolled for
#: up to twice the settle length, sampling from step BRACE_SETTLE_STEPS on.
BRACE_SETTLE_SEEDS = (5042, 5043, 5044, 5045, 5046)
BRACE_SETTLE_STEPS = 200


def brace_controller(env: Any, predict: Callable[[Any], np.ndarray]) -> Callable[[Any], np.ndarray]:
    """The policy's post-settle mean action, held (first-runs record §3.1).

    Rolls ``predict`` from each of :data:`BRACE_SETTLE_SEEDS` for up to
    ``2 * BRACE_SETTLE_STEPS`` steps and averages the actions it commands
    from step ``BRACE_SETTLE_STEPS`` on.  An episode that ends earlier
    contributes only the steps it reached, one that ends inside the settle
    contributes none, and with no sample at all there is no mean and it
    raises ``ValueError``.  The mean is held with
    :func:`constant_action_controller`.

    The freeze producer uses it for the historical T-Rex gate, which has no
    species calibration; calibrated species use the producer's quiet-stance
    brace instead.  Cleanup CU-9 moved it here from the hand-run
    ``harnesses/recovery_offdist_panel.py``, which imports the producer, so
    the producer no longer imports it back lazily.
    """
    actions: list[np.ndarray] = []
    for seed in BRACE_SETTLE_SEEDS:
        obs, _ = env.reset(seed=seed)
        for step in range(BRACE_SETTLE_STEPS * 2):
            action = predict(obs)
            if step >= BRACE_SETTLE_STEPS:
                actions.append(np.asarray(action, dtype=np.float64))
            obs, _reward, terminated, truncated, _info = env.step(action)
            if terminated or truncated:
                break
    return constant_action_controller(np.mean(np.stack(actions), axis=0).tolist())


def _safe_step(env: Any, safe_set: dict[str, float], height_target: float) -> bool:
    """The per-step safe predicate, from physical state.

    Height is judged against the reference ``roll_recovery_panel`` resolved
    after reset and passes in as ``height_target``: the panel-start root
    height under the provisional set, or — since the P3 calibration,
    first-runs record §4.1 — the plant's measured settled pelvis height
    (:data:`CALIBRATED_HEIGHT_REFERENCE_M`, passed as ``height_reference``),
    which is the reference every §9 panel and the frozen gate resolution
    use.  The support clause is evaluated unconditionally but is vacuous
    under the calibrated set by construction (``min_foot_force_n = 0.0``,
    §4.2).  The thresholds travel with the evidence, so no row outlives its
    definition.
    """
    data = env.data
    height_ok = abs(float(data.qpos[2]) - height_target) <= safe_set["height_error_max_m"]
    tilt_ok = float(env._quat_to_tilt(data.qpos[3:7])) <= safe_set["tilt_max_rad"]
    speed_ok = float(np.linalg.norm(data.qvel[0:2])) <= safe_set["planar_speed_max_mps"]
    forces = env._foot_contact_forces()
    support_ok = len(forces) >= 2 and all(f >= safe_set["min_foot_force_n"] for f in forces)
    return height_ok and tilt_ok and speed_ok and support_ok


def judgeable_pushes(env: Any, *, dwell_steps: int) -> tuple[ScheduledPush, ...]:
    """Capture every scheduled push with room for a dwell, independently of survival."""
    starts = np.asarray(env._push_schedule_starts, dtype=int)
    directions = np.asarray(env._push_schedule_directions, dtype=float)
    duration = int(env._push_duration_steps)
    force_n = float(env._push_force_n)
    return tuple(
        ScheduledPush(int(start), int(start) + duration, float(direction[0]), float(direction[1]), force_n)
        for start, direction in zip(starts, directions, strict=True)
        if int(start) + duration + dwell_steps <= env.max_episode_steps
    )


def judge_recovery_episode(
    *,
    controller_id: str,
    episode: int,
    panel_seed: int,
    schedule: Sequence[ScheduledPush],
    safe_mask: Sequence[bool],
    reward: float,
    terminated: bool,
    truncated: bool,
    termination_reason: str,
    horizon: int,
    t_recover_steps: int,
    dwell_steps: int,
) -> tuple[EpisodeRecord, list[ShoveRecord]]:
    """Score both live and saved observations against the same timed pushes and dwell rule."""
    length = len(safe_mask)
    if not 0 < length <= horizon or not (terminated or truncated) or not math.isfinite(reward):
        raise ValueError(f"invalid recovery episode length, terminal flags or reward for seed {panel_seed}")
    full_horizon = survived_horizon(length, horizon, terminated=terminated)
    shoves: list[ShoveRecord] = []
    last_end = 0
    for index, push in enumerate(schedule):
        if not (
            type(push.start_step) is int
            and type(push.end_step) is int
            and last_end <= push.start_step < push.end_step <= horizon - dwell_steps
            and math.isfinite(push.force_n)
            and push.force_n > 0
            and math.isclose(math.hypot(push.direction_x, push.direction_y), 1.0, abs_tol=1e-6)
        ):
            raise ValueError(f"invalid recovery push schedule for seed {panel_seed}, push {index}")
        last_end = push.end_step
        # A push is delivered if its window opened before the episode ended.
        if push.start_step >= length:
            continue
        recovered, recovery_step = per_push_recovery(
            safe_mask, push_end_step=push.end_step, t_recover_steps=t_recover_steps, dwell_steps=dwell_steps
        )
        shoves.append(
            ShoveRecord(
                controller_id,
                episode,
                panel_seed,
                index,
                push.start_step,
                push.end_step,
                push.direction_x,
                push.direction_y,
                push.force_n,
                recovered,
                recovery_step,
            )
        )
    recovered_flags = [shove.recovered for shove in shoves]
    return EpisodeRecord(
        controller_id=controller_id,
        episode=episode,
        panel_seed=panel_seed,
        length=length,
        full_horizon=full_horizon,
        n_pushes=len(shoves),
        n_recovered=sum(recovered_flags),
        success=episode_recovery_success(full_horizon, recovered_flags),
        reward=reward,
        terminated=terminated,
        truncated=truncated,
        termination_reason=termination_reason,
        safe_mask="".join("1" if step else "0" for step in safe_mask),
    ), shoves


def roll_recovery_panel(
    env: Any,
    predict: Callable[[Any], np.ndarray],
    *,
    controller_id: str,
    episodes: int,
    seed: int,
    t_recover_steps: int,
    dwell_steps: int,
    safe_set: "dict[str, float] | None" = None,
    height_reference: "float | None" = None,
) -> RecoveryPanelEvidence:
    """Roll one controller over the seeded pushed panel and judge every shove.

    The environment must have perturbation enabled — a push-free env would
    produce a panel that vacuously recovers nothing, so it is refused.

    ``height_reference`` selects which reference the height criterion of
    :func:`_safe_step` scores against, and it is the whole difference
    between the provisional and the calibrated judge:

    * ``None`` (default) scores against the per-episode reset height — the
      provisional behaviour, unchanged, so every pre-P5 caller and panel
      reproduces exactly.
    * a float scores against that fixed reference for every episode.  The P3
      calibration measured it (:data:`CALIBRATED_HEIGHT_REFERENCE_M`,
      first-runs record §4.1) and P5 froze it: pass it together with
      :data:`CALIBRATED_POSTURE_ONLY`, never one without the other, since
      a 0.0168 m tolerance is meaningless against a drifting reference.
    """
    if getattr(env, "_push_schedule_starts", None) is None and env.perturbation_capture_velocity_multiple <= 0.0:
        raise ValueError("roll_recovery_panel requires a perturbation-enabled environment")
    active_safe_set = dict(DEFAULT_SAFE_SET if safe_set is None else safe_set)
    episode_records: list[EpisodeRecord] = []
    shove_records: list[ShoveRecord] = []
    schedules: dict[int, tuple[ScheduledPush, ...]] = {}
    horizon = int(env.max_episode_steps)

    for index in range(episodes):
        panel_seed = seed + index
        obs, _ = env.reset(seed=panel_seed)
        height_target = float(env.data.qpos[2] if height_reference is None else height_reference)
        schedules[panel_seed] = judgeable_pushes(env, dwell_steps=dwell_steps)

        safe_mask: list[bool] = []
        total_reward = 0.0
        while True:
            action = np.asarray(predict(obs), dtype=np.float64).ravel()
            obs, reward, terminated, truncated, _info = env.step(action)
            total_reward += float(reward)
            safe_mask.append(_safe_step(env, active_safe_set, height_target))
            if terminated or truncated:
                break
        episode, shoves = judge_recovery_episode(
            controller_id=controller_id,
            episode=index + 1,
            panel_seed=panel_seed,
            schedule=schedules[panel_seed],
            safe_mask=safe_mask,
            reward=total_reward,
            terminated=bool(terminated),
            truncated=bool(truncated),
            termination_reason=str(_info.get("termination_reason") or ""),
            horizon=horizon,
            t_recover_steps=t_recover_steps,
            dwell_steps=dwell_steps,
        )
        episode_records.append(episode)
        shove_records.extend(shoves)
    return RecoveryPanelEvidence(
        controller_id=controller_id,
        episodes=tuple(episode_records),
        shoves=tuple(shove_records),
        safe_set=active_safe_set,
        schedules=schedules,
    )


def write_recovery_evidence(stage_dir: "str | Path", evidence: RecoveryPanelEvidence) -> dict[str, Path]:
    """Write the per-episode and per-shove CSVs for one controller."""
    evaluation = StageLayout(Path(stage_dir)).evaluation
    evaluation.mkdir(parents=True, exist_ok=True)
    binding = asdict(evidence.binding) if evidence.binding else {}
    paths: dict[str, Path] = {}
    for name, rows, fields in (
        ("episodes", evidence.episodes, EpisodeRecord),
        ("shoves", evidence.shoves, ShoveRecord),
    ):
        path = evaluation / recovery_filename(name, evidence.controller_id)
        paths[name] = atomic_write_csv(
            path, [*fields.__dataclass_fields__, *binding], [{**asdict(row), **binding} for row in rows]
        )
    return paths

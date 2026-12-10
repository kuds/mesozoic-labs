"""
Shared training infrastructure for all dinosaur species.

Provides the common training, curriculum, and evaluation logic used by every
model (species, embodiment; decision D-D33).  The one entry point,
``python -m environments.shared.train --species <species> --embodiment
<embodiment>``, builds the model's :class:`SpeciesConfig` through
``species_registry.get_species_config`` and delegates to :func:`main`; there
is no per-species wrapper script.

The original monolithic module has been split into focused submodules for
maintainability:

- :mod:`~environments.shared.diagnostics` -- the TensorBoard diagnostics callback
- :mod:`~environments.shared.eval_diagnostics` -- stage-aware SB3 evaluation
  and plateau diagnostics
- :mod:`~environments.shared.evaluation` -- ``eval_policy`` and the other
  policy-evaluation and replay-recording helpers
- :mod:`~environments.shared.cli` -- ``main``, ``_apply_overrides``,
  ``_cast_value``
- :mod:`~environments.shared.tb_sync` -- ``_is_gcs_path``,
  ``_make_local_tb_dir``, ``_sync_tb_to_gcs``

Only a few names are still re-exported here for backward compatibility --
``main``, ``_apply_overrides``, ``_cast_value``, ``eval_policy``,
``_select_handoff_checkpoint`` (now
:func:`~environments.shared.curriculum.checkpoints.select_handoff_checkpoint`),
``_ensure_sb3``, ``_resolve_vecnorm_sidecar`` and ``_PERIODIC_CHECKPOINT_RE``
(now in :mod:`~environments.shared.policy_loading`, cleanup CU-8b), and the
``tb_sync`` helpers -- so existing ``from environments.shared.train_base
import ...`` statements naming them keep working.  Import everything else
from its home module.  The three ``policy_loading`` names are bound here for
old importers only: this module's own code imports them from
``policy_loading`` at call time, so a patch there reaches it and a patch of
the name here reaches none of it.
"""

from __future__ import annotations

import dataclasses
import logging
import math
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Mapping

from .constants import (
    DEFAULT_CLIP_OBS,
    DEFAULT_CLIP_REWARD,
    DEFAULT_EVAL_FREQ,
    DEFAULT_NORM_OBS,
    DEFAULT_NORM_REWARD,
)
from .critic_phase import CHECKPOINT_ATTRIBUTE as CRITIC_PHASE_ATTRIBUTE
from .critic_phase import CriticPhaseError, CriticPhaseSpec, pop_critic_phase, read_critic_phase
from .curriculum.checkpoints import select_handoff_checkpoint as _select_handoff_checkpoint  # re-exported (docstring)
from .curriculum.command_tracking_gate import COMMAND_TRACKING_GATE_KIND
from .curriculum.gate_schema import (
    FLOOR_TRUTH_STANCE_GATE_KINDS,
    WARM_START_LOG_STD_KEY,
    GateSchemaError,
    declared_warm_start_log_std,
    retired_gate_declarations,
)
from .curriculum.schedules import CosineSchedule, LinearSchedule
from .curriculum.stance_gate_v2 import STANCE_GATE_V2_KIND
from .curriculum.stance_heading_gate import STANCE_HEADING_GATE_KIND
from .episode_start import mark_training_rollouts
from .gain_penalty import CHECKPOINT_ATTRIBUTE as GAIN_PENALTY_ATTRIBUTE
from .gain_penalty import (
    GAIN_PENALTY_KEYS,
    GainPenaltyConfig,
    GainPenaltyError,
    declared_gain_penalty,
    gain_penalty_mismatch,
    pop_gain_penalty_config,
)
from .model_id import ModelId
from .paths import REPOSITORY_ROOT
from .plant_contract import (
    MODEL_IDENTITY_ATTRIBUTE,
    PlantIdentity,
    attach_plant_identity,
    current_plant_identity,
    validate_environment_plant,
    validate_model_plant,
    validate_recorded_identity,
)
from .policy_loading import load_sb3_model
from .species_names import model_display_name
from .stage_manifest import StageEntry, StageManifest, refuse_retired_stage_id, stage_display_name, stage_label
from .symmetry import SYMMETRY_KEYS, SymmetryConfig, pop_symmetry_config
from .tb_sync import (  # noqa: F401  (used internally; test_train_base also imports them from here)
    _is_gcs_path,
    _make_local_tb_dir,
    _mirror_remote_run_dirs,
    _sync_tb_to_gcs,
)

logger = logging.getLogger(__name__)

# Suppress noisy tensorboardX NaN/Inf warnings (handled by _sanitize in diagnostics.py)
logging.getLogger("tensorboardX").setLevel(logging.ERROR)


@dataclasses.dataclass
class SpeciesConfig:
    """The per-model parameters the trainers read.

    Built for each manifest model by
    :func:`environments.shared.species_registry.get_species_config`
    (decision D-D33).
    """

    model_id: ModelId
    """The model, used for config lookup and directory names
    (``configs/<species>/<embodiment>/``, ``logs/<species>/<embodiment>/``)."""

    env_class: type
    """The Gymnasium environment class (e.g. ``VelociraptorMongoliensisAnatomicalEnv``)."""

    stage_descriptions: str
    """Short stage legend for ``--stage`` argparse help
    (e.g. ``"1=hold, 2=locomote"``)."""

    height_label: str
    """Label used in evaluation log output (``"Pelvis height"`` or ``"Torso height"``)."""

    success_keys: list
    """Info-dict keys that signal a successful episode (``["course_complete"]``
    on the Allosaurus); empty for a model with no success event, whose
    evaluations then record no success rate rather than a zero."""


# ── Utility helpers ──────────────────────────────────────────────────────


def linear_schedule(initial_lr: float, final_lr: float) -> LinearSchedule:
    """Return a callable that linearly decays learning rate.

    A :class:`~environments.shared.curriculum.schedules.LinearSchedule`
    instance, never a closure: SB3 cloudpickles the model's schedules into
    the archive, and a closure is pickled by value with its bytecode, which
    only the saving interpreter can run (KNOWN_ISSUES, "SB3 archives are
    bound to the interpreter that saved them").
    """
    return LinearSchedule(initial_lr, final_lr)


def cosine_schedule(initial_lr: float, final_lr: float) -> CosineSchedule:
    """Return a callable that decays learning rate on a cosine curve.

    Decays faster in mid-training than linear, then flattens near the end.
    This better protects converged policies from late-training destabilisation.
    A :class:`~environments.shared.curriculum.schedules.CosineSchedule`
    instance for the reason :func:`linear_schedule` gives.
    """
    return CosineSchedule(initial_lr, final_lr)


# TensorBoard local-buffer helpers live in ``tb_sync.py`` (re-exported above).


# ── Environment creation ─────────────────────────────────────────────────


#: Evaluation panel size when a stage's gate does not demand a specific one.
_DEFAULT_EVAL_EPISODES = 30


def _validate_post_eval_episodes(post_eval_episodes: int | None) -> None:
    """Reject a negative post-training panel size before anything runs on it.

    ``-1`` used to run both panels over empty ranges and write a
    ``metrics.json`` with ``quality_eval_checkpoint`` set but no panel
    numbers and no ``post_eval_skipped`` — indistinguishable from a panel
    that crashed mid-way.  ``0`` is the explicit skip; below it is an error.
    """
    if post_eval_episodes is not None and post_eval_episodes < 0:
        raise ValueError(
            "--post-eval-episodes (post_eval_episodes) must be a non-negative integer — 0 skips "
            f"the panels; got {post_eval_episodes}"
        )


def _command_evaluation_plan(stage_config: dict[str, Any], seed: "int | None") -> Any:
    """A live-command stage's in-training evaluation plan; ``None`` under command_mode "none".

    The evaluation env (seeded :func:`eval_env_seed`) is reseeded with that
    seed before every evaluation, so every evaluation rolls the same
    episodes and stand count, and ``robust_best_model`` is scored by family
    (:mod:`~environments.shared.curriculum.command_evaluation`, decision
    D-D62).  A live stage needs the run's *seed*.
    """
    from .command_frame import COMMAND_MODE_NONE
    from .curriculum.command_evaluation import command_evaluation_plan

    env_kwargs = stage_config.get("env_kwargs", {})
    if str(env_kwargs.get("command_mode", COMMAND_MODE_NONE)) == COMMAND_MODE_NONE:
        return None
    if seed is None:
        raise ValueError(
            "a live-command stage's in-training evaluation is reseeded with the run's evaluation seed at every "
            "evaluation; pass the run's seed"
        )
    return command_evaluation_plan(
        env_kwargs["command_config"], eval_env_seed(seed), _eval_episodes_for_stage(stage_config)
    )


def _reseeds_command_free_evaluation(stage_config: dict[str, Any]) -> bool:
    """Whether a ``command_mode = "none"`` stage's in-training evaluation is reseeded before every evaluation (D-D80).

    The hold stages whose gate is judged after training on a floor-truth panel
    of its own (``hold_quality/v2``, ``hold_quality_heading/v1``) and the
    frozen-null recover stage (``recover_quality/v1``): their in-training
    evaluation judges no gate, it ranks the checkpoints the handoff is chosen
    from, so every evaluation rolls the same episodes (common random
    numbers; :func:`in_training_evaluation_seed` says how far an opt-in
    observation noise repeats).  ``hold_quality/v1`` and ``reward_and_length/v1`` are not:
    the command line's curriculum advances them on the in-training
    evaluation, ``required_consecutive`` passes on fresh draws.
    """
    from .command_frame import COMMAND_MODE_NONE
    from .curriculum.gate_schema import FLOOR_TRUTH_STANCE_GATE_KINDS, FROZEN_NULL_GATE_KINDS

    if str(stage_config.get("env_kwargs", {}).get("command_mode", COMMAND_MODE_NONE)) != COMMAND_MODE_NONE:
        return False
    kind = stage_config.get("curriculum_kwargs", {}).get("gate_kind")
    return kind in FLOOR_TRUTH_STANCE_GATE_KINDS | FROZEN_NULL_GATE_KINDS


def in_training_evaluation_seed(stage_config: dict[str, Any], seed: "int | None") -> "int | None":
    """The seed every in-training evaluation of the stage restarts from, or ``None`` when none is reseeded.

    :func:`eval_env_seed` of the run's *seed* for a live-command stage
    (decision D-D62 (20)) and for the hold stages and the recover stage of
    :func:`_reseeds_command_free_evaluation` (D-D80): the evaluation env is
    reseeded with it before every evaluation, so every evaluation rolls the
    same episodes.  Exactly what the env draws at reset or per episode
    repeats: the spawn jitter, any push schedule, a live command's stream,
    the opt-in physics draw and actuation delay.  The opt-in observation
    noise (``observation_noise_eval``, the Triceratops robot's) is drawn every
    step from one stream per seeded reset, so it repeats only while each
    earlier episode of the evaluation lasts as many steps as before: after an
    episode that a checkpoint ends at another step, the episodes that follow
    see other noise.  ``None`` for every other stage, whose evaluations draw
    on from where the last one stopped.  ``stage_config.json`` records it
    as ``run.evaluation_seed``.  A reseeded stage needs the run's *seed*.
    """
    from .command_frame import COMMAND_MODE_NONE

    live = str(stage_config.get("env_kwargs", {}).get("command_mode", COMMAND_MODE_NONE)) != COMMAND_MODE_NONE
    if not live and not _reseeds_command_free_evaluation(stage_config):
        return None
    if seed is None:
        raise ValueError(
            "this stage's in-training evaluation is reseeded with the run's evaluation seed at every evaluation; "
            "pass the run's seed"
        )
    return eval_env_seed(seed)


def _refuse_resume_seed_change(
    stage_config: dict[str, Any],
    *,
    seed: int,
    log_path: Path,
    load_path: str | None,
    task_load_mode: str,
    continuation: bool = False,
) -> None:
    """Refuse a same-stage resume of a reseeded stage under a seed other than the run's (decisions D-D62 (20), D-D80).

    A live-command stage's in-training evaluation rolls one panel drawn from
    the run's evaluation seed (:func:`_command_evaluation_plan`), and so,
    since D-D80, does a floor-truth hold's or a frozen-null recover stage's
    (:func:`in_training_evaluation_seed`); a resume seeds its best trackers
    and evaluation history from the prior session's record, so a resume
    under another seed would rank the prior evaluations' mean against
    another panel's and rewrite the record's ``run.seed``.  The run's seed is
    read from this directory's ``stage_config.json``, else from the one beside
    the checkpoint (``<stage_dir>/models/<checkpoint>``, the directory the
    CLI's default resume, which mints a fresh one, seeds its history from).
    A stage whose evaluations are not reseeded is untouched; a record that
    names no ``run.seed`` is not refused for a seed change.  A
    *continuation* (``_is_resume_continuation``: the stage's own periodic
    PPO checkpoint, whose best trackers and evaluation history the resume
    seeds) of a floor-truth hold or frozen-null recover stage whose record names
    no ``run.evaluation_seed`` (a session before D-D80, whose evaluations
    drew new episodes each time) is refused first, whatever the seed: its
    trackers would carry over from those draws.  A curated or SAC load seeds
    nothing and is not refused for it.
    """
    from .config import read_recorded_stage_config

    if not load_path or task_load_mode != "resume_same_stage":
        return
    if in_training_evaluation_seed(stage_config, seed) is None:
        return
    for stage_dir in (Path(log_path), Path(load_path).resolve().parent.parent):
        record = read_recorded_stage_config(stage_dir)
        if record is None:
            continue
        run_block = record.get("run")
        recorded = run_block.get("seed") if isinstance(run_block, dict) else None
        if (
            continuation
            and isinstance(run_block, dict)
            and "evaluation_seed" not in run_block
            and _reseeds_command_free_evaluation(stage_config)
        ):
            raise ValueError(
                f"{stage_dir / 'stage_config.json'} records no run.evaluation_seed: the stage was trained before "
                "decision D-D80, when its in-training evaluations drew new episodes each time, and continuing it "
                "would carry best_model and robust_best_model over from those draws while every evaluation after "
                "it rolls one panel. Train the stage again: in the notebook in a fresh run (a new RUN_ID), on the "
                "command line from its parent's handoff (--load-mode initialize_next_stage) or from scratch."
            )
        if isinstance(recorded, int) and not isinstance(recorded, bool) and recorded != seed:
            raise ValueError(
                f"{stage_dir / 'stage_config.json'} records run.seed {recorded}, and this same-stage resume of a "
                f"stage whose in-training evaluation is reseeded was given seed {seed}: its in-training evaluation "
                f"panel is drawn from the run's seed, so a resume under another one would rank the prior "
                f"evaluations against another panel (decisions D-D62 (20), D-D80). Resume with --seed {recorded} "
                f"(the notebook's SEED = {recorded})."
            )
        return


def _eval_episodes_for_stage(stage_config: dict[str, Any]) -> int:
    """Episodes per evaluation, never fewer than the stage's gate requires.

    A gate that demands ``min_eval_episodes = 40`` against a 30-episode panel
    can never pass — the panel-size criterion fails at every evaluation and
    the stage runs to its timestep budget looking like a training failure.
    Taking the maximum couples the two deliberately: the evaluation is sized
    to the claim the gate intends to certify.

    It matters for ``hold_quality/v1``, whose bound and whose 28%-rejection
    analysis are both specified at n=40; at n=30 neither describes the gate
    being run.
    """
    curriculum = stage_config.get("curriculum_kwargs", {})
    return max(_DEFAULT_EVAL_EPISODES, int(curriculum.get("min_eval_episodes", 0)))


#: The ``run`` key of a warm start's critic re-phase (:func:`~environments.shared.critic_phase_ppo.rephase_critic`'s
#: report), recorded once the parent has loaded (:func:`_rephase_recorder`).
CRITIC_PHASE_REPHASED_KEY = "critic_phase_rephased"
#: The ``run``-block keys a warm start across a node's edge records (``stage_config.json``), and a same-stage resume of
#: that stage keeps: ``critic_phase_dropped``, the critic-phase record :func:`_critic_phase_drop_record` read off the
#: parent, ``critic_phase_rephased``, the re-phase into a stage that declares the phase, and ``warm_start_log_std``,
#: the value :func:`_warm_start_log_std` wrote into the policy's ``log_std``.
WARM_START_RUN_KEYS = ("critic_phase_dropped", CRITIC_PHASE_REPHASED_KEY, WARM_START_LOG_STD_KEY)


def _rephase_recorder(log_path: Path) -> "Callable[[dict[str, Any]], None] | None":
    """What records a warm start's critic re-phase in *log_path*'s ``stage_config.json`` (``None`` without one)."""
    from .config import STAGE_CONFIG_FILENAME, record_run_entry

    if not (Path(log_path) / STAGE_CONFIG_FILENAME).is_file():
        return None

    def record(report: dict[str, Any]) -> None:
        record_run_entry(log_path, CRITIC_PHASE_REPHASED_KEY, report)

    return record


def _load_crosses_edge(task_load_mode: str, parent_id: str | None, load_path: str | None) -> bool:
    """Whether a load crosses the node's declared edge: the rule of stage-entry shaping
    (:func:`_stage_entry_shaping_callbacks`), of the critic-phase drop and of every other warm-start-only step.

    The node has an edge (``parent_id``, the manifest's ``warm_start_from``) and a checkpoint is loaded across it
    under ``initialize_next_stage``.  Never a root (no edge), a same-stage resume or a fresh start.
    """
    return task_load_mode == "initialize_next_stage" and parent_id is not None and bool(load_path)


def _critic_phase_drop_record(
    stage_config: dict[str, Any],
    *,
    stage: "int | str",
    algorithm: str,
    task_load_mode: str,
    parent_id: str | None,
    load_path: str | None,
) -> dict[str, Any] | None:
    """The critic-phase record this load's warm-start drop removes (``run.critic_phase_dropped``), else ``None``.

    Read off the archive's JSON (``mesozoic_critic_phase``; never unpickled, ``None`` for a stock archive, a missing
    file or a non-SB3 file), before the stage directory exists, so a load the drop cannot serve is refused with
    nothing behind it.  The drop applies when the checkpoint's critic reads the episode phase, the stage declares no
    ``[ppo] critic_phase`` and the load crosses the node's edge (:func:`_load_crosses_edge`).  A checkpoint whose
    record is malformed, a non-PPO load of one, and a load of one that crosses no edge into a stage without the
    option (a same-stage resume, a root re-initialised from itself) raise
    :class:`~environments.shared.critic_phase.CriticPhaseError`.  A stage that declares the option returns ``None``:
    the load is checked against its phase when the model loads, and a warm start across the edge from a critic that
    reads another phase, or none, is re-phased then (``run.critic_phase_rephased``, recorded once the model has
    loaded).
    """
    if not load_path:
        return None
    from .task_fingerprint import read_checkpoint_attribute

    record = read_checkpoint_attribute(load_path, CRITIC_PHASE_ATTRIBUTE)
    if record is None:
        return None
    try:
        CriticPhaseSpec.from_record(record)
    except CriticPhaseError as exc:
        raise CriticPhaseError(f"refusing to load {load_path}: {exc}") from exc
    if algorithm != "ppo":
        raise CriticPhaseError(
            f"refusing to load {load_path}: its critic reads the episode phase ({record!r}), a PPO option; "
            f"{algorithm.upper()} cannot load it"
        )
    if read_critic_phase(stage_config.get("ppo_kwargs", {})):
        return None
    if not _load_crosses_edge(task_load_mode, parent_id, load_path):
        raise CriticPhaseError(
            f"refusing to load {load_path}: the checkpoint's critic reads the episode phase ({record!r}) and stage "
            f"{stage} declares no [ppo] critic_phase; the phase inputs are dropped only at a warm start across the "
            f"node's edge (initialize_next_stage from its declared parent), and this load ({task_load_mode}) "
            "crosses none"
        )
    return dict(record)


def _refuse_invalid_gain_penalty(stage_config: dict[str, Any], *, stage: "int | str", algorithm: str) -> None:
    """Refuse a stage's ``[ppo]`` gain-penalty keys (:mod:`~environments.shared.gain_penalty`) that cannot train.

    Called before the stage directory, ``stage_config.json`` or any environment exists, so a refusal leaves nothing
    behind.  Under PPO: a value that is not a finite number >= 0, and a table that declares a key together with any
    symmetry key or a true ``critic_phase`` (the option is built on stock PPO alone).  Any symmetry key is refused,
    ``symmetry = "none"`` included, although that one turns symmetry off: stricter than the sandbox, which refused
    only a symmetry that was on.  Under SAC the ``[ppo]`` table does not train and nothing is checked.  Validates
    without removing anything: the keys stay in the table, so ``stage_config.json`` and the recipe digest record them.
    """
    if algorithm != "ppo":
        return
    ppo_kwargs = stage_config.get("ppo_kwargs", {})
    try:
        declared = declared_gain_penalty(ppo_kwargs)
    except GainPenaltyError as exc:
        raise GainPenaltyError(f"stage {stage}: {exc}") from exc
    if declared is None:
        return
    keys = sorted(set(GAIN_PENALTY_KEYS) & set(ppo_kwargs))
    symmetry = sorted(set(SYMMETRY_KEYS) & set(ppo_kwargs))
    if symmetry:
        raise GainPenaltyError(
            f"stage {stage}: [ppo] declares {keys} and the symmetry keys {symmetry}; the gain penalty and home pull "
            "are built on stock PPO only (no symmetry, no critic phase)"
        )
    if read_critic_phase(ppo_kwargs):
        raise GainPenaltyError(
            f"stage {stage}: [ppo] declares {keys} and critic_phase = true; the gain penalty and home pull are built "
            "on stock PPO only (no symmetry, no critic phase)"
        )


def _refuse_gain_penalty_before_writing(
    config: dict[str, Any], *, stage: "int | str", algorithm: str, load_path: str | None, task_load_mode: str
) -> None:
    """train()'s gain-penalty refusals that need SB3 or the checkpoint, before the stage directory exists.

    Under PPO, when the stage declares a key (:mod:`~environments.shared.gain_penalty`): the installed SB3's pinned
    sources (:func:`~environments.shared.gain_penalty_ppo.check_gain_penalty_sb3_pin`), so a changed SB3 is refused
    naming ``GainPenaltyPPO`` before ``stage_config.json`` is written rather than when the model is enabled.  And on
    a same-stage resume, declared or not: the checkpoint's recorded ``mesozoic_gain_penalty`` against the declared
    keys, both ways (:func:`~environments.shared.gain_penalty.gain_penalty_mismatch`).  The recipe digest refuses a
    changed table first when the stage directory records one; this covers a resume into a fresh directory, which
    has no record to compare.  :func:`_create_or_load_model` checks the loaded model again.
    """
    if algorithm != "ppo":
        return
    from .task_fingerprint import read_checkpoint_attribute

    declared = declared_gain_penalty(config.get("ppo_kwargs", {}))
    if declared is not None:
        from .gain_penalty_ppo import check_gain_penalty_sb3_pin

        try:
            check_gain_penalty_sb3_pin()
        except GainPenaltyError as exc:
            raise GainPenaltyError(f"stage {stage}: {exc}. Nothing was written.") from exc
    if not load_path or task_load_mode != "resume_same_stage":
        return
    checkpoint = Path(load_path)
    if not checkpoint.is_file() and not checkpoint.with_name(checkpoint.name + ".zip").is_file():
        return  # nothing to read here; the load itself fails in _create_or_load_model
    mismatch = gain_penalty_mismatch(read_checkpoint_attribute(load_path, GAIN_PENALTY_ATTRIBUTE), declared)
    if mismatch:
        raise GainPenaltyError(f"stage {stage}: refusing to resume {load_path}: {mismatch}. Nothing was written.")


def _critic_phase_differs(model: Any, spec: CriticPhaseSpec) -> bool:
    """Whether a loaded *model*'s critic reads another phase than *spec*, or none: the re-phase's condition.

    ``False`` only for a phase critic that reads exactly *spec* and records it (that phase continues); a stock
    critic, another settle step or discount, and a record that disagrees with its policy all read ``True`` (the last
    is refused by :func:`~environments.shared.critic_phase_ppo.drop_critic_phase` inside the re-phase).
    """
    from .critic_phase_ppo import model_critic_phase

    recorded = getattr(model, "__dict__", {}).get(CRITIC_PHASE_ATTRIBUTE)
    return model_critic_phase(model) != spec or not isinstance(recorded, Mapping) or dict(recorded) != spec.record()


def _warm_start_log_std(
    stage_config: dict[str, Any],
    *,
    stage: "int | str",
    algorithm: str,
    task_load_mode: str,
    parent_id: str | None,
    load_path: str | None,
) -> float | None:
    """The ``log_std`` this load writes into the policy, or ``None`` when it writes none.

    ``[curriculum] warm_start_log_std`` (untested in training: no committed
    stage declares it) applies exactly when stage-entry shaping does
    (:func:`_load_crosses_edge`): the node has an edge and a checkpoint is
    loaded across it under ``initialize_next_stage``.  A same-stage resume
    continues the noise its checkpoint learned, a fresh start keeps the
    policy's ``log_std_init``, and a root has no edge: ``None`` for each, as
    for a stage that declares no key.  The value is validated on every call
    (:func:`~environments.shared.curriculum.gate_schema.declared_warm_start_log_std`),
    so a malformed key fails a fresh start too.  Where it applies it needs a
    PPO policy: SAC's noise is state-dependent, with no ``log_std`` parameter
    to set.
    """
    value = declared_warm_start_log_std(stage_config.get("curriculum_kwargs", {}), stage=stage)
    if value is None or not _load_crosses_edge(task_load_mode, parent_id, load_path):
        return None
    if algorithm != "ppo":
        raise ValueError(
            f"stage {stage}: [curriculum] {WARM_START_LOG_STD_KEY} sets a PPO policy's log_std at a warm start; "
            f"{algorithm.upper()} has no state-independent log_std to set"
        )
    return value


def _apply_warm_start_log_std(model: Any, value: float) -> None:
    """Write *value* into every entry of the policy's ``log_std``, after the parent's parameters are loaded.

    In place (``fill_`` under ``no_grad``), so the ``Parameter`` the
    optimizer holds is the one changed, and its Adam moments are KEPT, as
    every other parameter's are across the warm start.  They are running
    estimates of the gradient's mean and square, and the PPO loss's gradient
    with respect to ``log_std`` does not scale with the std (normalised
    advantages times ``(a - mu)^2 / sigma^2 - 1`` with ``a`` drawn at sigma,
    plus the constant entropy coefficient), so the parent's second moment
    stays a valid step normaliser and its first moment decays by beta1 = 0.9
    per minibatch.  Clearing them would change the optimizer as well as the
    value: zeroed moments under the parent's step count lose Adam's bias
    correction, and a dropped state restarts this one tensor's bias
    correction alone.  Untested in training (walking pilot 2, which planned
    it at -1.5, was never launched).

    Refused for a policy without a state-independent, per-actuator
    ``log_std`` (gSDE, or no Gaussian head).  The "Warm start:" line is
    PRINTED to stdout, not logged, so it shows wherever the trainer runs
    whatever logging is configured (the notebook configures none);
    ``stage_config.json``'s ``run.warm_start_log_std`` is the durable record.
    """
    import torch as th

    policy = model.policy
    log_std = getattr(policy, "log_std", None)
    if not isinstance(log_std, th.nn.Parameter) or log_std.dim() != 1 or getattr(policy, "use_sde", False):
        raise ValueError(
            f"[curriculum] {WARM_START_LOG_STD_KEY} needs a Gaussian policy with one state-independent log_std "
            f"per actuator; {type(policy).__name__} has none"
            + (" (gSDE)" if getattr(policy, "use_sde", False) is True else "")
        )
    parent_std = log_std.detach().double().exp().cpu()
    with th.no_grad():
        log_std.fill_(value)
    print(
        f"Warm start: policy log_std set to {value:g} (std {math.exp(value):.3f}) on all {log_std.numel()} "
        f"actuators (the parent's std: mean {float(parent_std.mean()):.3f}, min {float(parent_std.min()):.3f}, "
        f"max {float(parent_std.max()):.3f}; Adam moments kept)",
        flush=True,
    )


def _warm_start_record(
    stage_dir: Path,
    *,
    critic_phase_dropped: dict[str, Any] | None = None,
    log_std: float | None = None,
    task_load_mode: str,
    load_path: str | None,
) -> dict[str, Any]:
    """The :data:`WARM_START_RUN_KEYS` this load records in ``stage_config.json``'s ``run`` block.

    What this load does (*critic_phase_dropped*, from :func:`_critic_phase_drop_record`; *log_std*, from
    :func:`_warm_start_log_std`).  A same-stage resume does none of it, but the stage it continues entered across
    its edge with what its ``stage_config.json`` records, and the re-save keeps it, as
    :func:`~environments.shared.config.save_stage_config` keeps that stage's edge.  Otherwise empty: a load that
    does none of it records nothing new.  The ``warm_start_log_std`` the config declares is recorded in
    ``curriculum`` either way, and ``run.hyperparameters_sha256`` covers it (``config.SHAPING_KEY_PREFIXES``).
    """
    record: dict[str, Any] = {}
    if critic_phase_dropped is not None:
        record["critic_phase_dropped"] = critic_phase_dropped
    if log_std is not None:
        record[WARM_START_LOG_STD_KEY] = log_std
    if load_path and task_load_mode == "resume_same_stage":
        from .config import read_recorded_stage_config

        recorded = read_recorded_stage_config(stage_dir)
        run_block = recorded.get("run") if recorded is not None else None
        if isinstance(run_block, dict) and run_block.get("load_mode") == "initialize_next_stage":
            record.update(
                {key: run_block[key] for key in WARM_START_RUN_KEYS if key in run_block and key not in record}
            )
    return record


def make_env(
    species_cfg: SpeciesConfig,
    stage_configs: "dict[int | str, dict[str, Any]]",
    stage: "int | str",
    rank: int,
    seed: int = 0,
    plant_identity: PlantIdentity | None = None,
    *,
    training: bool = False,
):
    """Create a single environment instance.

    *training* marks the env as a trainer's rollout env
    (:func:`~environments.shared.episode_start.mark_training_rollouts`) before
    its first reset, since the opt-in per-episode features begin their
    episodes at reset; every other env is an evaluation env.
    """
    from .policy_loading import _ensure_sb3

    sb3 = _ensure_sb3()

    def _init():
        sb3["set_random_seed"](seed + rank)
        env_kwargs = stage_configs[stage]["env_kwargs"].copy()
        env = species_cfg.env_class(**env_kwargs)
        if plant_identity is not None:
            validate_environment_plant(
                env,
                plant_identity,
                artifact=f"{species_cfg.model_id} stage {stage} environment",
            )
        if training:
            mark_training_rollouts(env, True)
        env = sb3["Monitor"](env)
        env.reset(seed=seed + rank)
        return env

    return _init


def create_vec_env(
    species_cfg: SpeciesConfig,
    stage_configs: "dict[int | str, dict[str, Any]]",
    stage: "int | str",
    n_envs: int,
    seed: int = 0,
    use_subproc: bool = False,
    *,
    algorithm: str | None = None,
    gamma: float | None = None,
    plant_identity: PlantIdentity | None = None,
    critic_phase_gamma: float | None = None,
    training: bool = False,
):
    """Create vectorized environment with observation/reward normalization.

    ``norm_reward`` is forced off for off-policy SAC: its replay buffer stores
    rewards at write-time, but VecNormalize's running return statistics keep
    drifting during training, so old buffer samples end up with an
    inconsistent reward scale relative to new samples — which also destabilises
    SAC's auto entropy coefficient. PPO (on-policy) is unaffected and keeps
    reward normalization on.

    ``gamma`` is forwarded to ``VecNormalize`` so its discounted-return
    statistics match the algorithm's discount factor; otherwise it silently
    drifts from SB3's hard-coded default of 0.99.

    ``critic_phase_gamma`` (``None``: off, the stock ``VecNormalize``) makes
    the wrapper a :class:`~environments.shared.critic_phase_ppo.CriticPhaseVecNormalize`,
    which appends the critic's episode phase (``[ppo] critic_phase``, that
    discount) to the observations it returns: the TRAINING env of such a
    stage only, never an evaluation env.

    ``training`` (``False``: evaluation envs) marks every env a trainer's
    rollout env (:func:`make_env`): only the stage body's training env passes
    it, so an opt-in per-episode feature draws its training distribution there
    and holds its evaluation value everywhere else.
    """
    from .policy_loading import _ensure_sb3

    sb3 = _ensure_sb3()

    env_fns = [
        make_env(species_cfg, stage_configs, stage, i, seed, plant_identity, training=training) for i in range(n_envs)
    ]

    if use_subproc and n_envs > 1:
        env = sb3["SubprocVecEnv"](env_fns)
    else:
        env = sb3["DummyVecEnv"](env_fns)

    norm_reward = DEFAULT_NORM_REWARD
    if algorithm is not None and algorithm.lower() == "sac":
        norm_reward = False

    vecnorm_kwargs: dict[str, Any] = dict(
        norm_obs=DEFAULT_NORM_OBS,
        norm_reward=norm_reward,
        clip_obs=DEFAULT_CLIP_OBS,
        clip_reward=DEFAULT_CLIP_REWARD,
    )
    if gamma is not None:
        vecnorm_kwargs["gamma"] = gamma

    if critic_phase_gamma is None:
        env = sb3["VecNormalize"](env, **vecnorm_kwargs)
    else:
        from .critic_phase_ppo import CriticPhaseVecNormalize

        env = CriticPhaseVecNormalize(env, critic_phase_gamma=critic_phase_gamma, **vecnorm_kwargs)
    if plant_identity is not None:
        # VecNormalize is pickled separately from the SB3 model.  Embedding the
        # same contract in both artifacts prevents a policy from being paired
        # with normalization statistics from a different physics plant.
        attach_plant_identity(env, plant_identity)
    return env


# ── Shared setup helpers (used by both train() and train_curriculum()) ──


def _prepare_alg_kwargs(
    config: dict[str, Any],
    algorithm: str,
    verbose: int,
    log_path: Path,
    use_tensorboard: bool,
) -> tuple[dict[str, Any], Path | None, Path]:
    """Build algorithm kwargs with LR schedule, clip annealing, and TB setup.

    Returns ``(alg_kwargs, local_tb_dir, gcs_tb_path)`` where *local_tb_dir*
    is ``None`` when the output is not on a remote FUSE mount (GCS or Drive;
    see :func:`_is_remote_mount_path`).  On a mount, TensorBoard events are
    buffered locally and synced to *gcs_tb_path* on the checkpoint cadence
    (``PeriodicTbSyncCallback``) and at stage end — a Drive path used to
    stream its event files straight to the mount, held open all stage, so a
    hard runtime reclaim lost the un-uploaded tail (review CO5).
    """
    alg_table = "sac" if algorithm == "sac" else "ppo"
    alg_kwargs = config[f"{alg_table}_kwargs"].copy()
    if not alg_kwargs:
        # The loader cannot know which algorithm ([ppo] or [sac]) a config
        # will train; this is the first point that does (review CF4).
        logger.warning(
            "Stage config declares no [%s] table (or an empty one): %s will train on "
            "stable-baselines3's default hyperparameters.",
            alg_table,
            algorithm.upper(),
        )
    alg_kwargs["verbose"] = verbose

    # TensorBoard buffering
    local_tb_dir = None
    gcs_tb_path = log_path / "tensorboard"
    if use_tensorboard:
        if _is_remote_mount_path(log_path):
            local_tb_dir = _make_local_tb_dir(gcs_tb_path)
            # SB3 numbers run dirs from the directory it logs to — now the
            # buffer, not the mount — so a resume on a fresh runtime would
            # otherwise restart at PPO_0 instead of continuing the mount's
            # latest run (see _mirror_remote_run_dirs).
            mirrored = _mirror_remote_run_dirs(local_tb_dir, gcs_tb_path)
            if mirrored:
                logger.info(
                    "Mirrored existing TensorBoard run dir(s) %s from %s into the buffer so run numbering continues",
                    mirrored,
                    gcs_tb_path,
                )
            alg_kwargs["tensorboard_log"] = str(local_tb_dir)
            logger.info(
                "TensorBoard buffering locally at %s (synced to %s periodically and after training)",
                local_tb_dir,
                gcs_tb_path,
            )
        else:
            alg_kwargs["tensorboard_log"] = str(gcs_tb_path)
    else:
        logger.info("TensorBoard logging disabled")

    # PPO-specific schedule setup
    if algorithm == "ppo":
        # Callback-driven schedule keys — not PPO constructor kwargs.
        # Callers read them from config["ppo_kwargs"] to build
        # EntCoefDecayCallback (see _maybe_ent_coef_decay_callback).
        alg_kwargs.pop("ent_coef_end", None)
        alg_kwargs.pop("ent_coef_decay_timesteps", None)
        lr_end = alg_kwargs.pop("learning_rate_end", None)
        lr_schedule_type = alg_kwargs.pop("lr_schedule", "linear")
        if lr_end is not None:
            lr_start = alg_kwargs["learning_rate"]
            if lr_schedule_type == "cosine":
                alg_kwargs["learning_rate"] = cosine_schedule(lr_start, lr_end)
            else:
                alg_kwargs["learning_rate"] = linear_schedule(lr_start, lr_end)
            logger.info("Using %s LR schedule: %s -> %s", lr_schedule_type, lr_start, lr_end)

        clip_range_end = alg_kwargs.pop("clip_range_end", None)
        if clip_range_end is not None:
            clip_start = alg_kwargs["clip_range"]
            alg_kwargs["clip_range"] = linear_schedule(clip_start, clip_range_end)
            logger.info("Using clip_range schedule: %s -> %s", clip_start, clip_range_end)

    return alg_kwargs, local_tb_dir, gcs_tb_path


def _is_resume_continuation(
    load_path: "str | None",
    *,
    task_load_mode: str,
    stage_lbl: str,
    algorithm: str,
) -> bool:
    """Whether this load CONTINUES an interrupted run of the same stage.

    Continuation semantics (``reset_num_timesteps=False``, cumulative
    checkpoint numbering, seeded best trackers/eval history, the cumulative
    entropy-decay anchor) apply only when all of these hold:

    * the load mode is ``resume_same_stage`` — a boundary crossing is a new
      stage, never a continuation;
    * the checkpoint is one of SB3's periodic ``<prefix>_<steps>_steps.zip``
      files whose prefix is THIS stage's label.  A curated checkpoint
      (``best_model.zip``, ``stage<N>_final.zip``) carries no cumulative step
      count and is how warm-starts and exploratory loads arrive —
      treating every bare ``--load`` under the default mode as a continuation
      would silently change those launches (review follow-up);
    * the algorithm is on-policy.  A SAC checkpoint restores its step counter
      but nothing persists the replay buffer, so continuing the counter would
      skip SB3's warmup and run gradient updates against a near-empty buffer;
      SAC keeps the old fresh-counter semantics (with a warning at the call
      site) until periodic checkpoints save and restore the buffer.

    :func:`_refuse_non_continuation_resume` keeps every same-stage load that
    is not a continuation (a SAC load, a curated checkpoint) out of a stage
    directory that already holds the stage's training records.
    """
    if not load_path or task_load_mode != "resume_same_stage" or algorithm != "ppo":
        return False
    from .policy_loading import _PERIODIC_CHECKPOINT_RE

    stem = Path(load_path).name
    if stem.endswith(".zip"):
        stem = stem[: -len(".zip")]
    match = _PERIODIC_CHECKPOINT_RE.match(stem)
    return match is not None and match.group(1) == stage_lbl


def _stage_training_records(stage_dir: Path, stage_lbl: str) -> list[str]:
    """The training records of stage *stage_lbl* that *stage_dir* holds, as paths relative to it, else ``[]``.

    The files a session rewrites from its own history alone when nothing seeds it: ``evaluations.npz``, the
    evaluation- and training-episode ledgers, and in ``models/`` the stage's periodic checkpoints
    (``<stage_lbl>_<steps>_steps.zip``), its final checkpoint and the two best-model pairs.
    """
    from .eval_diagnostics import EVAL_LEDGER_FILENAME
    from .policy_loading import _PERIODIC_CHECKPOINT_RE
    from .rollout_ledger import TRAIN_LEDGER_FILENAME

    found = [
        name
        for name in ("evaluations.npz", EVAL_LEDGER_FILENAME, TRAIN_LEDGER_FILENAME)
        if (stage_dir / name).is_file()
    ]
    models = stage_dir / "models"
    if models.is_dir():
        for path in sorted(models.glob("*.zip")):
            stem = path.name[: -len(".zip")]
            match = _PERIODIC_CHECKPOINT_RE.match(stem)
            periodic = match is not None and match.group(1) == stage_lbl
            if periodic or stem in ("best_model", "robust_best_model", f"{stage_lbl}_final"):
                found.append(f"models/{path.name}")
    return found


def _refuse_non_continuation_resume(
    stage_dir: Path,
    *,
    load_path: "str | None",
    task_load_mode: str,
    stage_lbl: str,
    algorithm: str,
) -> None:
    """Refuse a same-stage load that cannot continue a run into a directory holding the stage's records.

    Only a PPO load of one of the stage's periodic checkpoints continues a run (:func:`_is_resume_continuation`).
    Any other ``resume_same_stage`` load restarts the step counter and seeds nothing: SAC, because nothing
    persists its replay buffer; a curated PPO checkpoint (``best_model.zip``, ``<label>_final.zip``), because
    its name carries no cumulative step count.  Into the interrupted stage directory its first evaluation
    would rewrite ``evaluations.npz``, ``gate_progress.npz`` and the episode ledgers with this session's rows
    alone, replace both best-model pairs whatever they scored (the trackers start at ``-inf``) and number its
    periodic checkpoints from the start again, over or under the earlier ones; the node would then be judged
    on that tail.  Raises :class:`~environments.shared.config.ResumeRefusedError` before anything is written
    when *stage_dir* holds any of :func:`_stage_training_records`.  A load into a fresh or empty directory
    (the CLI's default, which mints one) trains a new record of the stage and is allowed.
    """
    if not load_path or task_load_mode != "resume_same_stage":
        return
    if _is_resume_continuation(load_path, task_load_mode=task_load_mode, stage_lbl=stage_lbl, algorithm=algorithm):
        return
    found = _stage_training_records(stage_dir, stage_lbl)
    if not found:
        return
    from .config import ResumeRefusedError

    if algorithm != "ppo":
        why = (
            f"a {algorithm.upper()} --load under resume_same_stage cannot continue them: nothing persists the "
            "replay buffer, so the step counter restarts"
        )
    else:
        why = (
            f"this --load of {Path(load_path).name} under resume_same_stage cannot continue them: it is not one of "
            f"the stage's periodic checkpoints ({stage_lbl}_<steps>_steps.zip), so it carries no cumulative step "
            "count and the step counter restarts"
        )
    raise ResumeRefusedError(
        f"{stage_dir} already holds stage {stage_lbl}'s training records ({', '.join(found)}), and {why}. "
        "Nothing is seeded, so the first evaluation would rewrite the stage's evaluation history, ledgers and "
        "best models from this session alone. Resume an interrupted PPO node from its newest periodic "
        "checkpoint; otherwise train the node again in a fresh run directory (--output-dir, or a fresh RUN_ID "
        "with TRUNK_FROM naming this run for its certified ancestors), or load the checkpoint into a new "
        "directory. Nothing was written."
    )


#: Filesystem roots of the FUSE-mounted remote stores a run may write to:
#: Colab mounts Google Drive at ``/content/drive`` (older tooling used
#: ``/gdrive``).  GCS FUSE (``/gcs/``) is :func:`_is_gcs_path`.
_REMOTE_MOUNT_ROOTS: tuple[str, ...] = ("/content/drive", "/gdrive")


def _is_remote_mount_path(path: "Path | str") -> bool:
    """Whether *path* sits on a FUSE-mounted remote filesystem (GCS or Drive).

    Direct streaming writes to these mounts can be observed — or permanently
    left — truncated when the runtime dies mid-write (see ``file_io``); paths
    that match get the local-stage + atomic-publish treatment.

    Filesystem paths are resolved first (``Path.resolve``): a relative
    ``drive/MyDrive/...`` given from ``/content``, or a symlink into the
    mount, lands on the mount all the same, and a prefix test on the
    unresolved text let both stream straight to it.  URIs (``gs://``) have
    nothing to resolve against and are tested as given.
    """
    text = str(path)
    if "://" in text:
        return _is_gcs_path(text)
    resolved = str(Path(text).resolve())
    return _is_gcs_path(resolved) or resolved.startswith(_REMOTE_MOUNT_ROOTS)


def _load_vecnorm_into_envs(
    load_path: str | None,
    train_env,
    eval_env,
    *,
    plant_identity: PlantIdentity | None = None,
    allow_legacy_plant: bool = False,
    task_load_mode: str,
    allow_fresh_vecnorm: bool = False,
    command_mode: str,
    vecnorm_path: str | None = None,
) -> None:
    """Carry forward VecNormalize stats from a prior stage or reset eval env.

    The statistics come from ``vecnorm_path`` when the caller names the
    loaded checkpoint's sidecar, else from the sidecar
    :func:`~environments.shared.policy_loading._resolve_vecnorm_sidecar`
    works out from ``load_path`` (imported at call time, so a patch of
    ``policy_loading._resolve_vecnorm_sidecar`` reaches this load too).

    A ``load_path`` whose VecNormalize sidecar is missing **fails closed**:
    training the loaded policy under fresh mean-0/var-1 statistics feeds it
    wildly mis-scaled observations and collapses it within the first updates
    (review TC5 — the notebook resume cell already refused this; the CLI
    warned and continued).  ``allow_fresh_vecnorm=True`` is the explicit
    escape hatch, and its warning names both affected envs.

    On a same-stage resume (``task_load_mode == "resume_same_stage"``) the
    return-normalization statistics are carried forward too — the reward
    distribution is unchanged, so resetting ``ret_rms`` only distorts the
    first post-resume updates (review TC6).

    ``command_mode`` is the target stage's command mode (its ``[commands]``
    table's ``mode``; ``"none"`` without one; required, as for
    ``load_vecnorm_stats``, so no caller loads a live stage's statistics
    under the "none" branch), which ``load_vecnorm_stats`` applies the
    identity rule with (decision D-D60), on every load mode:
    training holds the command slice of ``obs_rms`` at mean 0 / var 1, so a
    sidecar saved under the rule loads unchanged, for a resume, a warm start
    from a command-free parent and a warm start from a live one alike.  A
    slice off identity is refused for a live stage and re-imposed, with a
    warning, for a ``"none"`` one.  A live parent's statistics and command
    columns are then carried unchanged into a live child (locomote into follow
    is an exact continuation), while :func:`_create_or_load_model` zeroes the
    command columns of a parent that never saw a command.
    """
    from .curriculum import load_vecnorm_stats
    from .policy_loading import _resolve_vecnorm_sidecar

    if load_path:
        _vecnorm_path = vecnorm_path or _resolve_vecnorm_sidecar(load_path)
        load_kwargs: dict[str, Any]
        if plant_identity is not None:
            load_kwargs = {
                "current_plant": plant_identity,
                "allow_legacy_plant": allow_legacy_plant,
            }
        else:
            load_kwargs = {"unsafe_skip_plant_validation": True}
        if task_load_mode == "resume_same_stage":
            load_kwargs["carry_ret_rms"] = True
        if not load_vecnorm_stats(_vecnorm_path, train_env, eval_env, command_mode=command_mode, **load_kwargs):
            if not allow_fresh_vecnorm:
                raise FileNotFoundError(
                    f"VecNormalize sidecar not found for {load_path!r} (probed {_vecnorm_path!r}). "
                    "Refusing to train the loaded policy under fresh normalization statistics — "
                    "pass --allow-fresh-vecnorm (allow_fresh_vecnorm=True) to proceed deliberately."
                )
            logger.warning(
                "VecNormalize file not found: %s — BOTH the train and eval envs will use fresh "
                "normalization statistics for the loaded policy (allow_fresh_vecnorm)",
                _vecnorm_path,
            )
            eval_env.training = False
            eval_env.norm_reward = False
    else:
        eval_env.training = False
        eval_env.norm_reward = False


def _create_or_load_model(
    sb3: dict,
    algorithm: str,
    alg_kwargs: dict[str, Any],
    train_env,
    load_path: str | None = None,
    *,
    plant_identity: PlantIdentity | None = None,
    allow_legacy_plant: bool = False,
    task_fingerprint: "dict[str, Any] | None" = None,
    task_load_mode: str = "resume_same_stage",
    symmetry: "SymmetryConfig | None" = None,
    critic_phase: "CriticPhaseSpec | None" = None,
    crosses_edge: bool = False,
    on_rephase: "Callable[[dict[str, Any]], None] | None" = None,
    gain_penalty: "GainPenaltyConfig | None" = None,
) -> Any:
    """Create a new model or load from checkpoint.

    Pops ``policy_kwargs`` from *alg_kwargs* (mutating it) so that network
    architecture is only applied to new models, not loaded ones.

    ``task_fingerprint``/``task_load_mode`` validate the TASK the checkpoint
    was trained on (STAGE1_SPLIT_PLAN §3.2) — a layer above the plant
    contract, which cannot see a ``step()``-level task change like the
    scheduled pushes.  ``resume_same_stage`` requires an exact match;
    ``initialize_next_stage`` records the boundary as lineage on the new
    checkpoint instead of forbidding it.  When that child is live (its
    fingerprint has a ``command`` section) and the parent's recorded
    fingerprint has none, or there is none, the parent's command columns and
    their optimizer moments are zeroed and the policy proven unchanged on
    zero commands and blind to live ones before the first update
    (:func:`~environments.shared.policy_loading.neutralize_command_columns`,
    :func:`~environments.shared.policy_loading.assert_command_blind`); the
    lineage records the zeroed names as ``zeroed_command_parameters``.

    ``symmetry`` (the stage's ``[ppo]`` symmetry keys, :func:`~environments.shared.symmetry.pop_symmetry_config`)
    makes the constructed or loaded PPO a ``MirrorKLPPO``, with the model's committed mirror map bound to
    ``plant_identity``; ``None`` keeps stock PPO.  A same-stage resume must continue the training its checkpoint
    records (``mesozoic_symmetry``), both ways; a warm start under ``initialize_next_stage`` takes the child's, and
    a child that enables it needs a parent trained with it (:func:`~environments.shared.mirror_kl_ppo.enable_mirror_kl`
    refuses a stock parent's asymmetric observation statistics and ``log_std``).

    ``critic_phase`` (the stage's ``[ppo] critic_phase``: the
    :class:`~environments.shared.critic_phase.CriticPhaseSpec` the training
    env appends; ``None``: off) builds the model with
    :mod:`~environments.shared.critic_phase_ppo`'s policy and rollout buffer,
    whose critic alone reads the phase, and records the spec in the
    checkpoint attribute ``mesozoic_critic_phase``.  Any load -- a resume or
    a warm start -- whose critic reads another phase, or none, than the stage
    declares is refused before training, both ways
    (:func:`~environments.shared.critic_phase_ppo.critic_phase_mismatch`),
    with two exceptions, both for a PPO warm start under
    ``initialize_next_stage`` that ``crosses_edge`` (the load crosses the
    node's declared edge, :func:`_load_crosses_edge`; ``False`` for every
    direct caller), right after the load and before the plant and task
    validation and the command-column neutralisation.  From a phase
    checkpoint into a stage that declares no phase it DROPS the critic's
    phase inputs (:func:`~environments.shared.critic_phase_ppo.drop_critic_phase`:
    the actor is untouched and the model becomes stock PPO); the task lineage
    records it as ``dropped_critic_phase``.  From a checkpoint whose critic
    reads another phase, or none, into a stage that declares one it
    RE-PHASES the critic (:func:`~environments.shared.critic_phase_ppo.rephase_critic`:
    the parent's phase columns, if any, are dropped and the stage's added as
    exact zeros; the actor is untouched); the task lineage records it as
    ``rephased_critic_phase`` and *on_rephase*, when given, receives the
    report (``train`` records it as ``run.critic_phase_rephased``).  A
    checkpoint whose critic already reads the stage's phase loads as it is.
    ``train_env`` must then be the stage's
    :class:`~environments.shared.critic_phase_ppo.CriticPhaseVecNormalize`
    with the same spec.

    ``gain_penalty`` (the stage's ``[ppo]`` gain-penalty keys,
    :func:`~environments.shared.gain_penalty.pop_gain_penalty_config`;
    ``None``: off) is checked here and enabled by the caller
    (:func:`_enable_gain_penalty`), as the symmetry option is checked: a
    same-stage resume must continue the coefficients its checkpoint records
    (``mesozoic_gain_penalty``), both ways
    (:func:`~environments.shared.gain_penalty.gain_penalty_mismatch`), and a
    warm start into a stage that declares no key drops the parent's record,
    so the child does not carry it.
    """
    from .symmetry import CHECKPOINT_ATTRIBUTE, MirrorMap, SymmetryError, symmetry_mismatch
    from .task_fingerprint import (
        attach_task_fingerprint,
        attach_task_lineage,
        read_checkpoint_attribute,
        validate_model_task,
    )

    alg_cls = sb3["SAC"] if algorithm == "sac" else sb3["PPO"]
    policy_kwargs = alg_kwargs.pop("policy_kwargs", None)

    if critic_phase is not None:
        if algorithm != "ppo":
            raise CriticPhaseError(f"the critic phase is a PPO option, not {algorithm!r}")
        if getattr(train_env, "critic_phase", None) != critic_phase:
            raise CriticPhaseError(
                f"the training env appends {getattr(train_env, 'critic_phase', None)!r}, the stage declares "
                f"{critic_phase!r}: the critic would not see the phase it is built for"
            )

    mirror_map = None
    if symmetry is not None:
        if algorithm != "ppo":
            raise SymmetryError(f"mirror-symmetric training is a PPO option, not {algorithm!r}")
        if plant_identity is None:
            raise SymmetryError("mirror-symmetric training binds its mirror map to the plant identity; none was given")
        mirror_map = MirrorMap.load(plant_identity.model_id, plant_identity)

    task_lineage = None
    critic_phase_drop: dict[str, Any] | None = None
    critic_phase_rephase: dict[str, Any] | None = None
    if load_path:
        logger.info("Loading model from: %s", load_path)
        if task_load_mode == "resume_same_stage":
            # Refused before SB3 rebuilds the model: a same-stage resume continues the training it records.
            wanted = symmetry.checkpoint_record(mirror_map) if symmetry is not None and mirror_map is not None else None
            mismatch = symmetry_mismatch(read_checkpoint_attribute(load_path, CHECKPOINT_ATTRIBUTE), wanted)
            if mismatch:
                raise SymmetryError(f"refusing to resume {load_path}: {mismatch}")
            # The same for the gain penalty and home pull: a resume continues the coefficients it records.
            mismatch = gain_penalty_mismatch(read_checkpoint_attribute(load_path, GAIN_PENALTY_ATTRIBUTE), gain_penalty)
            if mismatch:
                raise GainPenaltyError(f"refusing to resume {load_path}: {mismatch}")
        if plant_identity is not None:
            # The identity the archive recorded, checked before SB3 rebuilds the
            # model around train_env: SB3 refuses another observation width with
            # "Observation spaces do not match", which names no plant.  An
            # archive whose identity cannot be read here (none recorded, or not
            # an SB3 ZIP) is judged after the load, as before.
            recorded_plant = read_checkpoint_attribute(load_path, MODEL_IDENTITY_ATTRIBUTE)
            if isinstance(recorded_plant, Mapping):
                validate_recorded_identity(
                    recorded_plant,
                    plant_identity,
                    artifact=str(load_path),
                    allow_legacy=allow_legacy_plant,
                )
        model = load_sb3_model(load_path, algorithm=alg_cls, env=train_env, **alg_kwargs)
        # Both ways, any load mode: a critic built for the phase cannot train without it, nor one built without
        # it on the phase-carrying observations.  A phase checkpoint always carries its JSON record (read from
        # the instance's own attributes, as SB3's load restores them); a stock checkpoint on a stage without the
        # option never enters this branch, and nothing else of the loaded model is read for it.  The two
        # exceptions are both warm starts across the node's edge: into a stage without the option the critic's
        # phase inputs are dropped, and into a stage with it a critic that reads another phase, or none, is
        # re-phased (decision D-D79 (3)), before anything below reads the critic.
        recorded_phase = getattr(model, "__dict__", {}).get(CRITIC_PHASE_ATTRIBUTE)
        if (
            recorded_phase is not None
            and critic_phase is None
            and crosses_edge
            and task_load_mode == "initialize_next_stage"
            and algorithm == "ppo"
        ):
            from .critic_phase_ppo import drop_critic_phase

            critic_phase_drop = drop_critic_phase(model)
            source = critic_phase_drop["source"]
            line = (
                f"Warm start: dropped the critic's {len(critic_phase_drop['columns'])} episode-phase inputs "
                f"(settle step {source['settle_steps']}, gamma {source['gamma']}; column L2 "
                + ", ".join(f"{value:.3f}" for value in critic_phase_drop["column_l2"])
                + "); the actor is unchanged"
            )
            print(line, flush=True)
            logger.info("%s", line)
        elif (
            critic_phase is not None
            and crosses_edge
            and task_load_mode == "initialize_next_stage"
            and algorithm == "ppo"
            and _critic_phase_differs(model, critic_phase)
        ):
            from .critic_phase_ppo import rephase_critic

            critic_phase_rephase = rephase_critic(model, critic_phase)
            source = critic_phase_rephase["source"]
            line = (
                "Warm start: the critic now reads the episode phase "
                f"(settle step {critic_phase.settle_steps}, gamma {critic_phase.gamma}) on "
                f"{len(critic_phase_rephase['columns'])} new zero inputs; "
                + (
                    f"the parent's phase inputs (settle step {source['settle_steps']}, gamma {source['gamma']}) "
                    "were dropped"
                    if source is not None
                    else "the parent's critic read no phase"
                )
                + "; the actor is unchanged"
            )
            print(line, flush=True)
            logger.info("%s", line)
            if on_rephase is not None:
                on_rephase(critic_phase_rephase)
        elif critic_phase is not None or recorded_phase is not None:
            from .critic_phase_ppo import critic_phase_mismatch

            mismatch = critic_phase_mismatch(model, critic_phase)
            if mismatch:
                raise CriticPhaseError(f"refusing to load {load_path}: {mismatch}")
        if plant_identity is not None:
            validate_model_plant(
                model,
                plant_identity,
                artifact=str(load_path),
                allow_legacy=allow_legacy_plant,
            )
        if task_fingerprint is not None:
            # allow_unfingerprinted: transition valve — no checkpoint minted
            # before 2026-08-15 carries a task fingerprint, so a missing one
            # warns instead of failing.  Tighten to fail-closed once no live
            # lineage resumes a pre-2026-08-15 checkpoint (today the certified
            # hold parent 20260810_145546 still does).
            task_lineage = validate_model_task(
                model,
                task_fingerprint,
                mode=task_load_mode,
                artifact=str(load_path),
                allow_unfingerprinted=True,
            )
            if task_load_mode == "initialize_next_stage" and task_lineage is not None and "command" in task_fingerprint:
                # A live child.  A parent whose recorded fingerprint has no
                # ``command`` section (read before attach_task_fingerprint
                # below overwrites it) never saw a live command: the weights
                # that read its command inputs never received a gradient.
                # Zero them and their optimizer moments, proving the policy
                # unchanged on zero commands and blind to live ones before the
                # first update (BEHAVIOR_RECIPES_PLAN §4.6, "Exact transfer").
                # A live parent keeps what it learned: its statistics hold the
                # command slice at identity, as the child's do (decision
                # D-D60), so the child acts exactly as the parent on every
                # command (locomote into follow is an exact continuation).
                from .policy_loading import assert_command_blind, neutralize_command_columns
                from .task_fingerprint import MODEL_TASK_ATTRIBUTE

                parent_task = getattr(model, MODEL_TASK_ATTRIBUTE, None)
                if not isinstance(parent_task, Mapping) or "command" not in parent_task:
                    observation_dim = int(model.observation_space.shape[0])
                    probe = assert_command_blind(
                        model,
                        train_env,
                        prepare=lambda: neutralize_command_columns(model, observation_dim=observation_dim),
                    )
                    task_lineage["zeroed_command_parameters"] = probe["prepared"]
        if task_load_mode == "resume_same_stage":
            # A checkpoint saved inside a stage-entry warm-up window pickles
            # ENT_COEF_WARMUP_MARKER=True.  The resume path deliberately
            # attaches no warm-up callback, so nothing would ever clear the
            # restored marker and EntCoefDecayCallback would defer forever —
            # the configured entropy decay silently never runs, and the stale
            # marker re-pickles into every descendant checkpoint (review EE3).
            from .curriculum.schedules import ENT_COEF_WARMUP_MARKER

            if getattr(model, ENT_COEF_WARMUP_MARKER, False):
                setattr(model, ENT_COEF_WARMUP_MARKER, False)
                logger.warning(
                    "Loaded checkpoint was saved inside a stage-entry warm-up window; "
                    "cleared the warm-up marker so entropy decay resumes. The remainder "
                    "of that warm-up is NOT re-applied on a same-stage resume."
                )
    elif critic_phase is not None:
        from .critic_phase_ppo import new_model_kwargs

        logger.info(
            "Creating new %s model (the critic also reads the episode phase: %s)...", algorithm.upper(), critic_phase
        )
        model = alg_cls(env=train_env, **new_model_kwargs(critic_phase, policy_kwargs), **alg_kwargs)
    else:
        logger.info("Creating new %s model...", algorithm.upper())
        model = alg_cls("MlpPolicy", train_env, policy_kwargs=policy_kwargs, **alg_kwargs)

    if plant_identity is not None:
        # Attach after validation so an explicit legacy migration is tagged on
        # its next save, while an incompatible checkpoint is never relabelled.
        attach_plant_identity(model, plant_identity)
    if task_fingerprint is not None:
        # Same ordering contract as the plant identity above.
        attach_task_fingerprint(model, task_fingerprint)
        if task_lineage is not None:
            if critic_phase_drop is not None:
                # In every checkpoint the child saves: the source record, the dropped columns' norms, the moments.
                task_lineage["dropped_critic_phase"] = critic_phase_drop
            if critic_phase_rephase is not None:
                # The same for a re-phase: the parent's record (or none), what was dropped, the phase added.
                task_lineage["rephased_critic_phase"] = critic_phase_rephase
            attach_task_lineage(model, task_lineage)
    if critic_phase is not None:
        setattr(model, CRITIC_PHASE_ATTRIBUTE, critic_phase.record())
    if symmetry is not None and mirror_map is not None:
        from .mirror_kl_ppo import enable_mirror_kl

        model = enable_mirror_kl(model, symmetry, mirror_map)
        logger.info("Mirror-symmetric PPO: %s", getattr(model, CHECKPOINT_ATTRIBUTE))
    elif CHECKPOINT_ATTRIBUTE in getattr(model, "__dict__", {}):
        # A symmetric parent warm-starting a stage trained without symmetry: the child does not record it.
        delattr(model, CHECKPOINT_ATTRIBUTE)
    if gain_penalty is None and GAIN_PENALTY_ATTRIBUTE in getattr(model, "__dict__", {}):
        # A gain-penalty parent warm-starting a stage trained without it: the child does not record it.
        delattr(model, GAIN_PENALTY_ATTRIBUTE)

    return model


def _enable_gain_penalty(model: Any, gain_penalty: "GainPenaltyConfig | None", *, seed: int, log_path: Path) -> Any:
    """The stage's model with its ``[ppo]`` gain penalty and home pull enabled (*gain_penalty* ``None``: *model*).

    :mod:`~environments.shared.gain_penalty_ppo` is imported only when the stage declares a key, so the off path never
    loads it.  Enabling draws from no random stream and changes no parameter; it writes ``gain_penalty.json`` into
    *log_path* and records the setting on the model (:func:`~environments.shared.gain_penalty_ppo.enable_gain_penalty`).
    """
    if gain_penalty is None:
        return model
    from .gain_penalty_ppo import enable_gain_penalty

    return enable_gain_penalty(model, gain_penalty, seed=seed, output_dir=log_path)


def _build_core_callbacks(
    sb3: dict,
    eval_env,
    model_dir: Path,
    log_path: Path,
    stage: "int | str",
    n_envs: int,
    eval_freq: int,
    save_freq: int,
    verbose: int,
    stage_config: dict[str, Any],
    local_tb_dir: Path | None = None,
    gcs_tb_path: Path | None = None,
    model_id: ModelId | None = None,
    total_timesteps: int | None = None,
    seed: int | None = None,
    policy_probe_env_factory: Callable[[int], Any] | None = None,
) -> tuple[list, Any, Any]:
    """Build the standard callback set shared by train() and train_curriculum().

    Returns ``(callbacks, eval_callback, save_vecnorm_cb)`` so callers can
    append additional stage-specific callbacks.  The first callback is the
    :class:`~environments.shared.curriculum.CommandIdentityCallback`, which
    holds the command observation slice at identity normalization before
    any later callback copies or saves the statistics (decision D-D60).

    ``total_timesteps`` is the cumulative step count this session actually
    trains to (the stage body's resume-aware ``target_timesteps``).  The
    budget-anchored advisories — the never-beaten-baseline warning and the
    collapse warm-up sanity log — read it instead of re-reading the TOML
    budget, which a ``--timesteps`` override or a shortened resume budget
    silently mis-timed (review TC9).  ``None`` keeps the TOML fallback for
    callers that predate the parameter.  ``seed`` is the run's seed, which
    ``progress.json`` records (``None``: not recorded); on a live-command
    stage the evaluation env is reseeded with its :func:`eval_env_seed`
    before every evaluation and the robust pair is scored by command family
    (:func:`_command_evaluation_plan`, decision D-D62), and a floor-truth
    hold's or frozen-null recover stage's is reseeded with it too
    (:func:`in_training_evaluation_seed`, D-D80), so those stages need it.
    ``policy_probe_env_factory(horizon)`` builds a bare env of the stage
    with that ``max_episode_steps``, any scheduled pushes off and the opt-in
    observation noise held off (``policy_probe.bank_env_kwargs``), the policy
    probe's state-bank env (``None``: no probe).
    """
    from .curriculum import (
        DEFAULT_MAX_CHECKPOINTS,
        CheckpointRetentionCallback,
        CommandIdentityCallback,
        PublishEvalArtifactsCallback,
        RobustBestModelCallback,
        SaveVecNormalizeCallback,
        build_baseline_progress_callback,
        build_eval_collapse_early_stop_callback,
        build_hop_watch_callback,
        build_posture_drift_watch_callback,
        build_posture_trend_watch_callback,
        build_training_progress_callback,
        checkpoint_archive_every,
    )
    from .diagnostics import DiagnosticsCallback as _DiagCB
    from .eval_diagnostics import build_stage_evaluation_callbacks
    from .policy_probe import build_policy_probe_callback
    from .rollout_ledger import build_training_ledger_callback
    from .tb_sync import PeriodicTbSyncCallback

    # FIRST: the command observation slice held at identity normalization
    # (decision D-D60).  It re-imposes the slice after the reset update and
    # after every step's update, before any callback below reads or saves the
    # statistics in the same step: the EvalCallback's copy into the eval env
    # and its best-model pair, the robust pair and the periodic checkpoints.
    callbacks: list[Any] = [CommandIdentityCallback(eval_env=eval_env)]

    # EvalCallback rewrites evaluations.npz in place on every eval; on a
    # Drive/GCS FUSE mount that streaming rewrite can be observed — or
    # permanently left — truncated. Write to local scratch instead and
    # publish atomically to the stage dir after each eval.
    import tempfile as _tempfile

    # The handoff pairs (best_model, robust_best_model) get the same
    # treatment on a mount: SB3's EvalCallback and RobustBestModelCallback
    # save them into local scratch, and publish_staged_pair publishes each
    # pair so that a reclaim cannot leave it truncated, nor a new file beside
    # the previous pair's other half (CU-3). Off a mount they are written in
    # place, as before.
    handoff_staging_dir: Path | None = None
    if _is_remote_mount_path(model_dir):
        handoff_staging_dir = Path(_tempfile.mkdtemp(prefix=f"handoff_{stage_label(stage)}_"))
        logger.info("Handoff pairs staged locally at %s and published to %s", handoff_staging_dir, model_dir)
    save_vecnorm_cb = SaveVecNormalizeCallback(
        save_path=str((handoff_staging_dir or model_dir) / "best_model_vecnorm.pkl"),
        publish_dir=model_dir if handoff_staging_dir is not None else None,
    )

    # The periodic checkpoint's stride in callback calls; the report-only
    # records written on that cadence (eval_episodes.csv, train_episodes.csv,
    # policy_probe.npz) are rewritten on the same calls.
    checkpoint_stride = max(1, save_freq // n_envs)
    # A live-command stage's evaluations all roll one command panel, and its robust pair is scored by family
    # (decision D-D62); None under command_mode "none".
    command_evaluation = _command_evaluation_plan(stage_config, seed)
    # A floor-truth hold or frozen-null recover stage (decision D-D80): no command families, but the evaluation env is
    # reseeded with the run's evaluation seed before every evaluation all the same, so best_model and
    # robust_best_model rank checkpoints scored on the same episodes (an opt-in observation noise repeats only while
    # episode lengths agree: in_training_evaluation_seed).
    evaluation_seed = None if command_evaluation is not None else in_training_evaluation_seed(stage_config, seed)
    if evaluation_seed is not None:
        logger.info(
            "In-training evaluation: the same %d episodes at every evaluation (evaluation env reseeded with %d)",
            _eval_episodes_for_stage(stage_config),
            evaluation_seed,
        )
    if command_evaluation is not None:
        counts = command_evaluation.family_counts()
        logger.info(
            "In-training evaluation: the same %d episodes at every evaluation (evaluation env reseeded with %d): "
            "%d cruise, %d stand; robust_best_model scores each family's mean - std, weighted %.2f / %.2f",
            len(command_evaluation.families),
            command_evaluation.seed,
            counts["cruise"],
            counts["stand"],
            *command_evaluation.family_weights().values(),
        )
        if not counts["stand"] or not counts["cruise"]:
            logger.warning(
                "In-training evaluation: seed %d draws no %s episode in its %d; best_model and robust_best_model "
                "rank the other family alone (the selection and certification panels still roll both)",
                command_evaluation.seed,
                "stand" if not counts["stand"] else "cruise",
                len(command_evaluation.families),
            )
    local_eval_dir = _tempfile.mkdtemp(prefix=f"eval_{stage_label(stage)}_")
    eval_callback, plateau_callback = build_stage_evaluation_callbacks(
        eval_env,
        stage=stage,
        stage_config=stage_config,
        diagnostics_verbose=verbose,
        # The stage dir, not the local scratch eval dir: gate_progress.npz is
        # the artifact a human (or a Drive reader) checks mid-run, so it has
        # to land beside diagnostics.npz rather than in a temp directory.
        gate_progress_dir=log_path,
        # The model the eval env runs: the pad telemetry and the sagittal leg DC
        # in gate_progress.npz read its feet and leg joints (None records neither).
        model_id=model_id,
        best_model_save_path=str(handoff_staging_dir or model_dir),
        log_path=local_eval_dir,
        # At least 1: an eval_freq below n_envs would floor to 0, which EvalCallback never reaches.
        eval_freq=max(1, eval_freq // n_envs),
        n_eval_episodes=_eval_episodes_for_stage(stage_config),
        deterministic=True,
        render=False,
        verbose=max(verbose, 1),
        callback_on_new_best=save_vecnorm_cb,
        command_evaluation=command_evaluation,
        evaluation_seed=evaluation_seed,
        # eval_episodes.csv on the checkpoint cadence and at training end, not
        # rewritten whole after every evaluation (about 28 MB by the end of an
        # 11M T. rex hold); this callback runs before the CheckpointCallback,
        # so a checkpoint's evaluation rows are on disk before it is saved.
        ledger_flush_every_calls=checkpoint_stride,
    )
    callbacks.append(eval_callback)
    callbacks.append(plateau_callback)
    callbacks.append(PublishEvalArtifactsCallback(eval_callback, publish_dir=log_path))
    # Risk-adjusted (mean - std) checkpoint alongside SB3's mean-reward
    # best_model; next-stage loading prefers it when present.  On a live
    # stage it reads the evaluation callback's plan and scores by family.
    robust_callback = RobustBestModelCallback(
        eval_callback, model_dir=model_dir, verbose=verbose, staging_dir=handoff_staging_dir
    )
    callbacks.append(robust_callback)

    # On a Drive/GCS FUSE mount, stream the periodic checkpoint pair to fast
    # local scratch and publish it atomically (copy-to-temp + rename) — the
    # same treatment evaluations.npz gets above, and for the same reason: an
    # ungraceful runtime reclaim inside the direct-to-mount write (or the
    # DriveFS sync window) can leave the newest pair — the sole artifact the
    # resume path depends on — truncated or orphaned.
    checkpoint_save_dir = model_dir
    if _is_remote_mount_path(model_dir):
        checkpoint_save_dir = Path(_tempfile.mkdtemp(prefix=f"ckpt_{stage_label(stage)}_"))
        logger.info(
            "Periodic checkpoints staged locally at %s and published atomically to %s",
            checkpoint_save_dir,
            model_dir,
        )
    checkpoint_callback = sb3["CheckpointCallback"](
        save_freq=checkpoint_stride,
        save_path=str(checkpoint_save_dir),
        name_prefix=stage_label(stage),
        save_vecnormalize=True,
    )
    callbacks.append(checkpoint_callback)
    if checkpoint_save_dir != model_dir:
        from .curriculum import PublishCheckpointPairCallback

        # Immediately after the CheckpointCallback so the pair is published
        # on the same step it was written.
        callbacks.append(
            PublishCheckpointPairCallback(
                local_dir=checkpoint_save_dir,
                publish_dir=model_dir,
                name_prefix=stage_label(stage),
                save_freq=checkpoint_stride,
                verbose=verbose,
            )
        )
    # Immediately after, so a new checkpoint and the prune of the one it
    # displaced land on the same step. SB3's CheckpointCallback never deletes
    # anything: at the former save_freq = 500k a 6M-step stage kept twelve
    # 4.02 MB policy zips plus their VecNormalize sidecars (48 MB of the 60 MB
    # `models/` measured on run 20260801_021545), on a Drive mount, for files
    # nothing in this repository reads. Retention (keep 5) is what makes the
    # denser 100k cadence — chosen so a Colab session cap discards at most
    # ~30 min of training instead of ~2.2 h (review CO4) — storage-neutral.
    # Set `max_checkpoints = 0` in [curriculum] to keep every one, or
    # `checkpoint_archive_every_timesteps = A` to also keep the newest of
    # every A steps (the onset record, at a fraction of keeping all).
    callbacks.append(
        CheckpointRetentionCallback(
            model_dir=model_dir,
            name_prefix=stage_label(stage),
            save_freq=checkpoint_stride,
            max_checkpoints=int(
                stage_config.get("curriculum_kwargs", {}).get("max_checkpoints", DEFAULT_MAX_CHECKPOINTS)
            ),
            verbose=verbose,
            archive_every_timesteps=checkpoint_archive_every(stage_config.get("curriculum_kwargs", {})),
        )
    )

    callbacks.append(_DiagCB(log_dir=str(log_path), verbose=verbose))

    # Report-only: one row per training episode in train_episodes.csv (its
    # outcome, the post-settle centre of mass and root pitch, the
    # limited-force fraction, and the T. rex's per-sensor touch shares),
    # from raw mjData copies after each step; rewritten on the checkpoint
    # cadence, so it sits after CheckpointCallback and writes on the call
    # that saved the checkpoint.  None without a model or a stage dir.  See
    # `rollout_ledger`.
    training_ledger_cb = build_training_ledger_callback(
        model_id=model_id,
        stage_config=stage_config,
        log_dir=log_path,
        flush_every_calls=checkpoint_stride,
        verbose=verbose,
    )
    if training_ledger_cb is not None:
        callbacks.append(training_ledger_cb)

    # Report-only: at every PPO update, the policy's per-actuator std, the
    # normalizer, and its values and mean actions on a fixed bank of states
    # (statue and ankle leans, built once per session on its own env under a
    # guard of the global generators), in policy_probe.npz on the checkpoint
    # cadence.  Forward passes under no_grad only; none for SAC.  None
    # without a bank env factory.  See `policy_probe`.
    policy_probe_cb = build_policy_probe_callback(
        model_id=model_id,
        env_factory=policy_probe_env_factory,
        stage_horizon=int(stage_config.get("env_kwargs", {}).get("max_episode_steps", 1000)),
        log_dir=log_path,
        flush_every_calls=checkpoint_stride,
        verbose=verbose,
    )
    if policy_probe_cb is not None:
        callbacks.append(policy_probe_cb)

    # Collapse early-stop is a backstop against a genuinely diverging stage.
    # Its thresholds are configurable via the stage's [curriculum] section;
    # defaults are lenient (looser than the former hardcoded 8 / 5 / 0.3) so a
    # normal early-training dip does not abort a stage before entropy decay /
    # LR annealing have had a chance to engage. The peak uses a rolling median
    # of per-eval mean rewards (collapse_smoothing_window), while each raw
    # per-eval mean contributes one patience observation. Detection only arms
    # once that robust peak clears the stage's own reward gate (overridable via
    # collapse_peak_floor), so neither a variance-inflated early eval nor a
    # healthy bimodal transition can trip the backstop.
    collapse_cfg = stage_config.get("curriculum_kwargs", {})
    callbacks.append(
        build_eval_collapse_early_stop_callback(
            eval_callback,
            collapse_cfg,
            verbose=verbose,
            total_timesteps=total_timesteps,
        )
    )

    # Advisory only: reports each evaluation against the run's captured
    # zero-action baseline. Run 20260804_143747 spent its whole 10M budget
    # (8h 13m) below the statue on every major reward term and nothing said
    # so -- reward was climbing, full-horizon was 100%, the backstop correctly
    # never fired. The comparison costs one float already on disk. See
    # `curriculum.baseline_watch` for why this warns rather than stops.
    # `model_id` is optional so the existing positional callers keep working,
    # but a caller that omits it silently loses the watch -- so every caller
    # in this module passes it and a test pins that they do.
    baseline_cb = (
        build_baseline_progress_callback(
            eval_callback,
            run_dir=Path(log_path).parent if log_path is not None else None,
            model_id=model_id,
            stage_config=stage_config,
            total_timesteps=total_timesteps,
            verbose=verbose,
        )
        if model_id is not None
        else None
    )
    if baseline_cb is not None:
        callbacks.append(baseline_cb)

    # Opt-in early stop for a hold run still hopping late in training (the
    # T. rex physics-r8 seed that locked into a 12.5 Hz hop at 6.5M and
    # trained to 11M on it).  Reads the plateau callback's gate_progress
    # duty, so it adds no rollout; None unless the stage declares
    # hop_watch_max_unsupported_duty.  See `curriculum.hop_watch`.
    hop_watch_cb = build_hop_watch_callback(
        plateau_callback,
        stage_config,
        stage_dir=log_path,
        verbose=verbose,
    )
    if hop_watch_cb is not None:
        callbacks.append(hop_watch_cb)

    # Advisory only: one warning line in the training output while the
    # evaluation panel keeps standing over the stage's fore-aft centre-of-
    # pressure bar (2 evaluations in a row at an over-bar fraction of 0.5 or
    # more, at most once per 10).  Reads the plateau callback's
    # gate_progress rows; None unless the stage declares that bar.  See
    # `curriculum.posture_watch`.
    posture_cb = build_posture_drift_watch_callback(plateau_callback, stage_config, verbose=verbose)
    if posture_cb is not None:
        callbacks.append(posture_cb)
    # Advisory only, and earlier: one line when the panel stands over a
    # fore-aft bar (0.1 of its full-horizon episodes, 2 in a row) and its
    # signed centre of pressure moves toward that edge.  Reads the same
    # gate_progress rows; None unless the stage declares that bar.
    posture_trend_cb = build_posture_trend_watch_callback(plateau_callback, stage_config, verbose=verbose)
    if posture_trend_cb is not None:
        callbacks.append(posture_trend_cb)

    # Report-only: progress.json in the stage directory, rewritten atomically
    # at the start, after every evaluation and at the end, from what the
    # callbacks above recorded (after all of them, so it reads this step's
    # evaluation, checkpoint and warnings).  See `curriculum.progress_report`.
    progress_cb = build_training_progress_callback(
        eval_callback,
        plateau_callback,
        stage_dir=log_path,
        model_dir=model_dir,
        stage=stage,
        model_id=model_id,
        seed=seed,
        total_timesteps=total_timesteps,
        stage_config=stage_config,
        warning_sources=[plateau_callback, baseline_cb, hop_watch_cb, posture_cb, posture_trend_cb],
        robust_callback=robust_callback,
        # The training side: the probe's latest update and the ledger's recent episodes (None: no block).
        policy_probe=policy_probe_cb,
        rollout_ledger=training_ledger_cb,
        verbose=verbose,
    )
    if progress_cb is not None:
        callbacks.append(progress_cb)

    # Flush buffered TensorBoard events to the remote mount (GCS or Drive)
    # on the checkpoint cadence so a reclaimed Colab runtime (or any crashed
    # worker) doesn't lose the whole stage's logs.
    if local_tb_dir is not None and gcs_tb_path is not None:
        callbacks.append(PeriodicTbSyncCallback(local_tb_dir, gcs_tb_path, sync_freq=save_freq, verbose=verbose))

    return callbacks, eval_callback, save_vecnorm_cb


def _maybe_ent_coef_decay_callback(config: dict, algorithm: str, total_timesteps: int):
    """Build an EntCoefDecayCallback when the PPO config asks for one.

    Reads ``ent_coef_end`` (and optional ``ent_coef_decay_timesteps``,
    defaulting to the stage budget) from ``config["ppo_kwargs"]``.
    Returns ``None`` for SAC or when no decay is configured.
    """
    if algorithm != "ppo":
        return None
    ppo_kwargs = config.get("ppo_kwargs", {})
    end_value = ppo_kwargs.get("ent_coef_end")
    if end_value is None:
        return None
    from .curriculum import EntCoefDecayCallback

    return EntCoefDecayCallback(
        end_value=float(end_value),
        decay_timesteps=int(ppo_kwargs.get("ent_coef_decay_timesteps", total_timesteps)),
    )


def _stage_entry_shaping_callbacks(
    stage_config: dict[str, Any],
    *,
    task_load_mode: str,
    parent_id: str | None,
    load_path: str | None,
) -> list:
    """Stage-entry shaping (warm-up + reward ramp) for a load that crosses the node's edge.

    Fires iff the node HAS an edge (``parent_id`` — the manifest's
    ``warm_start_from``, passed verbatim by every caller) and the load
    crosses it: ``task_load_mode == "initialize_next_stage"``, the mode
    ``_create_or_load_model`` records as lineage, with a checkpoint loaded.
    Never on a root (a node with no edge, whatever its manifest position),
    and never on a same-stage resume: a ``resume_same_stage`` load just
    passed an exact task-fingerprint identity check and must resume the
    exact task — warm-up clamps and a forward-velocity ramp would train it
    for ~500k steps on a task the fingerprint claims is unchanged (review
    F4).  On every v1 manifest the derived edge is non-None exactly when the
    position is > 1, so this is behaviourally identical to the position rule
    it replaces (BEHAVIOR_RECIPES_PLAN §4.2 retarget 1).

    Both launch paths (:func:`train` and :func:`train_curriculum`) MUST build
    their shaping here rather than inline — the notebook's inline copy is how
    the ramp guard below was lost once already (the 20260821 recover pilot).
    """
    if task_load_mode != "initialize_next_stage" or parent_id is None or not load_path:
        return []

    from .curriculum import RewardRampCallback, StageWarmupCallback

    cur_kwargs = stage_config.get("curriculum_kwargs", {})
    shaping: list = [
        StageWarmupCallback(
            warmup_timesteps=cur_kwargs.get("warmup_timesteps", 100_000),
            warmup_clip_range=cur_kwargs.get("warmup_clip_range", 0.02),
            warmup_ent_coef=cur_kwargs.get("warmup_ent_coef", 0.02),
            warmup_lr_scale=cur_kwargs.get("warmup_lr_scale", 0.1),
        )
    ]
    target_fwd_weight = stage_config["env_kwargs"].get("forward_vel_weight", 1.0)
    # Ramping forward_vel_weight only makes sense when the stage USES it:
    # recover mirrors hold and sets it to 0.0, and ramping 0.1 -> 0.0
    # would inject a walk incentive the task fingerprint says is absent.  A
    # stage with a live command gets none: its entry ramp is the cruise ramp
    # (_cruise_ramp_callback, decision D-D62), and load_stage_config refuses
    # the forward ramp's [curriculum] keys there.
    live = stage_config["env_kwargs"].get("command_config") is not None
    if target_fwd_weight > 0.0 and not live:
        shaping.append(
            RewardRampCallback(
                attr_name="forward_vel_weight",
                start_value=cur_kwargs.get("ramp_start_value", 0.1),
                end_value=target_fwd_weight,
                ramp_timesteps=cur_kwargs.get("ramp_timesteps", 500_000),
            )
        )
    return shaping


def _cruise_ramp_callback(
    stage_config: dict[str, Any],
    *,
    task_load_mode: str,
    load_path: str | None,
) -> Any:
    """The stage's cruise ramp (decision D-D62), or ``None`` for a stage whose command config declares none.

    Unlike the stage-entry shaping, the ramp is part of the task (its spec is
    in the command config the fingerprint records), so it runs on every load
    mode: from ramp step 0 on a fresh stage or a load across the node's edge,
    and on a ``resume_same_stage`` load from the position the checkpoint
    records (``curriculum.cruise_ramp.resume_ramp_steps``, which refuses a
    checkpoint without one).  A ramp on a stage warm-started from a parent
    whose task fingerprint has a ``command`` section is refused: that parent
    was trained at the full cruise, and the warm start keeps its command
    columns so the child continues it exactly (decision D-D60 (5)); such a
    stage states ``cruise_ramp_start_fraction = 1.0`` and
    ``cruise_ramp_timesteps = 0`` in its ``[commands]``, overriding the pair
    it inherits from the locomote stage (the loader refuses a ramp of zero steps whose
    start fraction is below 1).
    """
    config = stage_config.get("env_kwargs", {}).get("command_config")
    if config is None or not config.has_cruise_ramp:
        return None
    from .curriculum import CruiseRampCallback, CruiseRampError
    from .curriculum.cruise_ramp import resume_ramp_steps
    from .task_fingerprint import read_checkpoint_task_fingerprint

    start = 0
    if load_path and task_load_mode == "initialize_next_stage":
        parent = read_checkpoint_task_fingerprint(load_path)
        if parent is not None and parent.get("command") is not None:
            raise CruiseRampError(
                f"the stage declares a cruise ramp, but its parent {load_path} already tracked a command: the warm "
                "start continues it exactly at the full cruise, so state cruise_ramp_start_fraction = 1.0 and "
                "cruise_ramp_timesteps = 0 in the stage's [commands]"
            )
    elif load_path:
        start = resume_ramp_steps(load_path, config)
    return CruiseRampCallback(config, start_ramp_steps=start)


def _save_final_and_sync_tb(
    model,
    train_env,
    model_dir: Path,
    stage: "int | str",
    local_tb_dir: Path | None,
    gcs_tb_path: Path,
) -> Path:
    """Save the final model checkpoint and sync TensorBoard events to the remote mount.

    On a Drive/GCS mount the pair is saved to local scratch and published
    zip first, sidecar last (``publish_staged_pair``). An empty placeholder
    zip replaces the destination zip, and then the destination sidecar is
    removed, before anything is saved. From the moment the final save begins
    a reclaim therefore leaves a final zip that ``checkpoint_pair_problem``
    rejects: the placeholder or the published zip without its sidecar, or,
    in the instant before a previous final sidecar is removed, the empty
    placeholder beside it. That is what a save straight to the mount left, so
    the notebook's D-D16 RESUME and chain-loop rules, including the
    early-stop refusal, see the state they saw before CU-3: never a truncated
    zip they accept and never no final zip at all. (Removing the sidecar
    first would briefly leave no final zip when there was none before.)

    The command slice of the training statistics is held at identity
    (decision D-D60) before the sidecar is written: a ``KeyboardInterrupt``
    can end ``learn()`` between a step's statistics update and the
    ``CommandIdentityCallback`` that re-imposes it.

    Returns the final model path (without ``.zip`` extension).
    """
    from .curriculum import hold_vec_normalize_command_identity

    hold_vec_normalize_command_identity(train_env)
    final_path = model_dir / f"{stage_label(stage)}_final"
    if _is_remote_mount_path(model_dir):
        import shutil as _shutil
        import tempfile as _tempfile

        from .curriculum.checkpoints import publish_staged_pair
        from .file_io import atomic_write_text

        # Mark "the final save began" on the mount first: without it, a reclaim
        # before the zip lands would leave no final zip, which the RESUME cell
        # reads as an interruption and so skips its early-stop refusal (D-D16).
        atomic_write_text(Path(f"{final_path}.zip"), "")
        Path(f"{final_path}_vecnorm.pkl").unlink(missing_ok=True)
        staging_dir = Path(_tempfile.mkdtemp(prefix=f"final_{stage_label(stage)}_"))
        try:
            staged = staging_dir / final_path.name
            model.save(str(staged))
            train_env.save(str(staged) + "_vecnorm.pkl")
            publish_staged_pair(staged, final_path, zip_last=False)
        finally:
            _shutil.rmtree(staging_dir, ignore_errors=True)
    else:
        model.save(str(final_path))
        train_env.save(str(final_path) + "_vecnorm.pkl")

    if local_tb_dir is not None:
        try:
            _sync_tb_to_gcs(local_tb_dir, gcs_tb_path)
        except Exception:
            logger.warning("TensorBoard sync to the remote mount failed.", exc_info=True)

    return final_path


# ── Single-stage training ────────────────────────────────────────────────


def eval_env_seed(seed: int) -> int:
    """The seed of a stage's evaluation environment: the run's ``seed`` plus 1000.

    The evaluation environment (the one ``EvalCallback`` selects checkpoints
    on and the CLI curriculum's gate judges on) is built with this seed, and
    the training environments with ``seed`` itself (``make_env`` adds each
    env's rank).  Both entry points, :func:`train` and :func:`train_curriculum`,
    build it in :func:`_train_stage_body`.  The SB3 notebook records the same
    value as its checkpoint-selection seed (``CHECKPOINT_SELECTION_SEED =
    SEED + 1000``), and a pin keeps the two equal.
    """
    return seed + 1000


@dataclasses.dataclass
class _TrainedStage:
    """What :func:`_train_stage_body` hands back, with both environments still open."""

    model: Any
    train_env: Any
    eval_env: Any
    eval_callback: Any
    #: What the caller's ``stage_callback`` built (``None`` without one).
    stage_callback: Any
    #: The final checkpoint's path, without ``.zip``.
    final_path: Path
    #: Cumulative steps trained; on a resume it includes the loaded checkpoint's.
    actual_timesteps: int
    #: The wall time of ``model.learn()`` alone.
    learn_seconds: float
    #: Whether a ``KeyboardInterrupt`` ended ``learn()`` (only with ``save_on_interrupt``).
    interrupted: bool


def _train_stage_body(
    sb3: dict,
    species_cfg: SpeciesConfig,
    stage_configs: "dict[int | str, dict[str, Any]]",
    stage: "int | str",
    *,
    log_path: Path,
    model_dir: Path,
    total_timesteps: int,
    n_envs: int,
    seed: int,
    eval_freq: int,
    save_freq: int,
    use_subproc: bool,
    verbose: int,
    algorithm: str,
    use_tensorboard: bool,
    plant_identity: PlantIdentity,
    task_fingerprint: dict[str, Any],
    parent_id: str | None,
    load_path: str | None,
    task_load_mode: str,
    vecnorm_load_path: str | None,
    vecnorm_path: str | None = None,
    allow_fresh_vecnorm: bool,
    allow_legacy_plant: bool = False,
    stage_callback: Callable[..., Any] | None = None,
    save_on_interrupt: bool,
    announce: bool,
    before_learn: Callable[[], Any] | None = None,
) -> _TrainedStage:
    """Train one stage: the body :func:`train` and :func:`train_curriculum` share (cleanup CU-10b).

    It builds the training and evaluation environments (the latter seeded
    :func:`eval_env_seed`), loads the VecNormalize statistics, builds the
    algorithm kwargs, creates or loads the model, sets up a
    same-stage resume as a continuation, builds the callbacks, trains, and
    saves the final pair.  The stage directory (``log_path``), its
    ``stage_config.json`` and the declared-parent check are the caller's,
    done before this is called; so are the duration record and everything
    after the final save.  Both environments are returned open: ``train()``
    reports on the evaluation environment, and the curriculum selects its
    handoff and writes its verdict before closing them.

    The statistics load from ``vecnorm_load_path`` (``train()`` passes its
    ``load_path``, the curriculum its parent's sidecar) unless
    ``vecnorm_path`` names the sidecar.  Model construction, or a warm
    start's re-seeding, takes ``seed`` unless the algorithm block names a
    seed (decision D-D11), for both callers.  A continuation is only ever a
    ``resume_same_stage`` load, so the curriculum, which loads under
    ``initialize_next_stage``, never resumes.

    The callbacks are the core set, then entropy decay, then what
    ``stage_callback`` builds (called as ``stage_callback(eval_env=...,
    eval_callback=...)``; the curriculum's ``CurriculumCallback``), then the
    stage-entry shaping.  A ``KeyboardInterrupt`` in ``learn()`` propagates
    before the final save unless ``save_on_interrupt``, under which it is
    logged, the stage is saved, the checkpoint-cadence records ``learn()``
    did not write at its end are rewritten (:func:`_flush_report_records`),
    and ``interrupted`` is set.  ``announce``
    logs ``train()``'s own lines (the environments being created, the model
    architecture, the start of training, "Training ended early"); without
    it the early end is logged as the curriculum logs it, naming the stage.
    ``before_learn`` is called once the model has loaded and the
    callbacks are built, just before ``learn()``: ``train()`` records a
    same-stage resume's session there
    (:func:`~environments.shared.config.record_resume_session`), so a load
    refused or failed before training records none.
    """
    config = stage_configs[stage]

    # Create environments
    # SAC benefits from SubprocVecEnv: MuJoCo is CPU-bound and SAC's off-policy
    # nature means env collection and gradient updates can overlap better when
    # envs run in separate processes.
    effective_subproc = use_subproc or (algorithm == "sac" and n_envs > 1)
    if announce and effective_subproc and not use_subproc:
        logger.info("Auto-enabling SubprocVecEnv for SAC (use --subproc to make explicit)")
    alg_kwargs_key = f"{algorithm}_kwargs"
    alg_gamma = config.get(alg_kwargs_key, {}).get("gamma")
    # [ppo] critic_phase (environments/shared/critic_phase.py): the TRAINING env appends the critic's episode
    # phase, discounted at the stage's PPO gamma (SB3's 0.99 when the table sets none); the evaluation env stays
    # the env's own observation, as every other consumer of the policy sees it.
    critic_phase_on = algorithm == "ppo" and read_critic_phase(config.get(alg_kwargs_key, {}))
    if announce:
        logger.info("Creating %d training environments...", n_envs)
    train_env = create_vec_env(
        species_cfg,
        stage_configs,
        stage,
        n_envs,
        seed,
        effective_subproc,
        algorithm=algorithm,
        gamma=alg_gamma,
        plant_identity=plant_identity,
        critic_phase_gamma=(0.99 if alg_gamma is None else alg_gamma) if critic_phase_on else None,
        training=True,
    )
    # The task fingerprint's command section was derived from the stage's
    # [commands] before any environment existed (stage_task_fingerprint); the
    # environments must report that same controller manifest (decision D-D60).
    from .task_fingerprint import check_env_command_manifest

    for manifest in train_env.env_method("command_manifest"):
        check_env_command_manifest(
            manifest, task_fingerprint, artifact=f"{species_cfg.model_id} stage {stage} training environment"
        )

    if announce:
        logger.info("Creating evaluation environment...")
    eval_env = create_vec_env(
        species_cfg,
        stage_configs,
        stage,
        1,
        eval_env_seed(seed),
        use_subproc=False,
        algorithm=algorithm,
        gamma=alg_gamma,
        plant_identity=plant_identity,
    )

    _load_vecnorm_into_envs(
        vecnorm_load_path,
        train_env,
        eval_env,
        plant_identity=plant_identity,
        allow_legacy_plant=allow_legacy_plant,
        task_load_mode=task_load_mode,
        allow_fresh_vecnorm=allow_fresh_vecnorm,
        command_mode=str(config.get("env_kwargs", {}).get("command_mode", "none")),
        vecnorm_path=vecnorm_path,
    )

    alg_kwargs, local_tb_dir, gcs_tb_path = _prepare_alg_kwargs(
        config,
        algorithm,
        verbose,
        log_path,
        use_tensorboard,
    )
    # D-D11: the policy is built (or a warm start re-seeded) under the seed the
    # stage records, unless its algorithm block names one (`--override ppo.seed=N`).
    alg_kwargs.setdefault("seed", seed)
    # The [ppo] symmetry keys select MirrorKLPPO and are not PPO constructor
    # kwargs: popped from this copy only, so stage_config.json and the
    # hyperparameters digest record them with the rest of the table.  Absent,
    # this is None and training is stock PPO.
    symmetry = pop_symmetry_config(alg_kwargs) if algorithm == "ppo" else None
    # The same for the [ppo] gain-penalty keys (environments/shared/gain_penalty.py): either coefficient selects
    # GainPenaltyPPO, enabled once the model exists.  train() refused an invalid value, or the keys beside symmetry
    # or the critic phase, before anything was written; refused again here for any other caller.
    gain_penalty: GainPenaltyConfig | None = None
    if algorithm == "ppo":
        _refuse_invalid_gain_penalty(config, stage=stage, algorithm=algorithm)
        gain_penalty = pop_gain_penalty_config(alg_kwargs)
    # The same for [ppo] critic_phase: recorded with the table, not a PPO constructor kwarg.
    critic_phase: CriticPhaseSpec | None = None
    if algorithm == "ppo" and pop_critic_phase(alg_kwargs):
        critic_phase = train_env.critic_phase
        logger.info("Critic phase: the critic also reads %s (the actor does not)", critic_phase.record())

    model = _create_or_load_model(
        sb3,
        algorithm,
        alg_kwargs,
        train_env,
        load_path,
        plant_identity=plant_identity,
        allow_legacy_plant=allow_legacy_plant,
        task_fingerprint=task_fingerprint,
        # train()'s default resume_same_stage: a user --load continues the same
        # task; its --load-mode initialize_next_stage, and every load the
        # curriculum makes, crosses a stage boundary deliberately (e.g. recover
        # warm-started from hold) and is recorded as lineage.
        task_load_mode=task_load_mode,
        symmetry=symmetry,
        critic_phase=critic_phase,
        # The warm-start drop (a phase checkpoint into a stage without the option) and re-phase (into a stage with
        # it, from a critic that reads another phase or none) need the load to cross the node's edge, the
        # stage-entry shaping's own rule.
        crosses_edge=_load_crosses_edge(task_load_mode, parent_id, load_path),
        # Recorded beside the run block's other warm-start keys, before anything learns; a same-stage resume of
        # the child keeps it (WARM_START_RUN_KEYS).
        on_rephase=_rephase_recorder(log_path),
        gain_penalty=gain_penalty,
    )
    # The gain penalty and home pull, on a fresh model and a loaded one alike (a resume re-enables what its
    # checkpoint records), before anything learns.
    model = _enable_gain_penalty(model, gain_penalty, seed=seed, log_path=log_path)
    # [curriculum] warm_start_log_std, written over the parent's loaded log_std before anything learns; only on a
    # load across the node's edge, as the stage-entry shaping below.
    warm_start_log_std = _warm_start_log_std(
        config,
        stage=stage,
        algorithm=algorithm,
        task_load_mode=task_load_mode,
        parent_id=parent_id,
        load_path=load_path,
    )
    if warm_start_log_std is not None:
        _apply_warm_start_log_std(model, warm_start_log_std)

    if announce:
        logger.info("Model architecture:")
        logger.info("  Policy: %s", model.policy)
        logger.info("  Learning rate: %s", model.learning_rate)
        logger.info("  Batch size: %s", alg_kwargs.get("batch_size", "N/A"))

    # A same-stage resume of a periodic checkpoint continues the interrupted
    # run: the loaded step counter is preserved (reset_num_timesteps=False
    # below), so total_timesteps means "this many MORE steps" and every
    # step-anchored mechanism (checkpoint numbering, retention, schedule
    # progress, entropy decay, eval history timesteps) stays on the run's
    # cumulative axis.  See _is_resume_continuation for what deliberately
    # does NOT count as a continuation.
    resuming = _is_resume_continuation(
        load_path,
        task_load_mode=task_load_mode,
        stage_lbl=stage_label(stage),
        algorithm=algorithm,
    )
    loaded_steps = int(getattr(model, "num_timesteps", 0)) if resuming else 0
    target_timesteps = loaded_steps + total_timesteps
    if resuming and loaded_steps > 0:
        logger.info(
            "Resuming at %s cumulative steps; training %s more (target %s).",
            f"{loaded_steps:,}",
            f"{total_timesteps:,}",
            f"{target_timesteps:,}",
        )
    elif load_path and task_load_mode == "resume_same_stage":
        if algorithm != "ppo":
            # train() refused this load over the stage's training records (_refuse_non_continuation_resume), so the
            # directory holds none for this session to overwrite; the curated PPO load below likewise.
            logger.warning(
                "SAC --load is NOT a continuation: the replay buffer is not persisted, so the "
                "step counter restarts and SB3's warmup re-collects experience before updates. "
                "This session starts a new record of the stage."
            )
        else:
            # Refused over the stage's training records too (_refuse_non_continuation_resume).
            logger.info(
                "Loaded checkpoint has no cumulative step count in its name (curated checkpoint); "
                "training runs with a fresh step counter rather than continuation semantics, and this session "
                "starts a new record of the stage."
            )

    from .policy_probe import bank_env_kwargs

    callbacks, eval_callback, _ = _build_core_callbacks(
        sb3,
        eval_env,
        model_dir,
        log_path,
        stage,
        n_envs,
        eval_freq,
        save_freq,
        verbose,
        config,
        local_tb_dir=local_tb_dir,
        gcs_tb_path=gcs_tb_path,
        model_id=species_cfg.model_id,
        # The cumulative target this session trains to, not the TOML budget:
        # the budget-anchored advisories must follow --timesteps and resumes.
        total_timesteps=target_timesteps,
        seed=seed,
        # The policy probe's state bank runs on its own bare env of this
        # stage, at a horizon it chooses, with any scheduled pushes off and
        # the opt-in observation noise held off: never make_env (which seeds
        # the global generators) and never a training or evaluation env.
        policy_probe_env_factory=lambda horizon: species_cfg.env_class(
            **bank_env_kwargs(config["env_kwargs"], horizon)
        ),
    )

    if resuming:
        from .curriculum import seed_resume_eval_state

        # Seed best-model trackers and the in-memory eval history from the
        # published record, so the first post-resume eval cannot overwrite a
        # better pre-interruption best_model / robust_best_model, and
        # evaluations.npz (with the records beside it, diagnostics.npz
        # included) keeps the whole run.  The default CLI resume mints
        # a FRESH stage directory, so when the current one has no record yet,
        # fall back to the interrupted stage directory the checkpoint came
        # from (<stage_dir>/models/<ckpt> — two levels up).
        # `resuming` implies load_path is set; the assert narrows the type.
        assert load_path is not None
        seed_candidates = [
            Path(log_path) / "evaluations.npz",
            Path(load_path).resolve().parent.parent / "evaluations.npz",
        ]
        seed_path = next((p for p in seed_candidates if p.exists()), seed_candidates[0])
        if seed_path == seed_candidates[1]:
            logger.info(
                "Seeding eval history from the interrupted stage directory: %s "
                "(this run's directory %s had no record yet)",
                seed_path,
                log_path,
            )
        seed_resume_eval_state(eval_callback, callbacks, seed_path, max_timesteps=loaded_steps)

    # The decay anchor is an ABSOLUTE step count.  On a resume the default
    # (when the TOML sets no ent_coef_decay_timesteps) must be the cumulative
    # target, not this call's remaining budget — otherwise a late resume
    # decays over a compressed horizon.
    ent_decay_cb = _maybe_ent_coef_decay_callback(config, algorithm, target_timesteps)
    if ent_decay_cb is not None:
        callbacks.append(ent_decay_cb)

    # The caller's own callback (the curriculum's CurriculumCallback) goes
    # after entropy decay and before the stage-entry shaping.
    built_stage_callback = None
    if stage_callback is not None:
        built_stage_callback = stage_callback(eval_env=eval_env, eval_callback=eval_callback)
        callbacks.append(built_stage_callback)

    # Stage-entry shaping is keyed on the load MODE and the node's declared
    # EDGE, never on its position: a resume_same_stage --load of a non-root
    # stage passes the exact task-fingerprint check above and must resume
    # un-warmed and un-ramped, and a root never warms up.  The shared helper
    # also applies the forward_vel_weight > 0 ramp guard: a stage that sets
    # the weight to 0.0 (recover mirrors hold) must not have a walk
    # incentive ramped through it.
    callbacks.extend(
        _stage_entry_shaping_callbacks(
            config,
            task_load_mode=task_load_mode,
            parent_id=parent_id,
            load_path=load_path,
        )
    )
    # The cruise ramp (decision D-D62) is the task's, on every load mode; its
    # first fraction is set on the training workers now, before learn()'s
    # first reset draws the first commands.  The evaluation env keeps the
    # stage's declared (end-state) command config.
    cruise_ramp = _cruise_ramp_callback(config, task_load_mode=task_load_mode, load_path=load_path)
    if cruise_ramp is not None:
        callbacks.append(cruise_ramp)
        cruise_ramp.prime(train_env)

    callback_list = sb3["CallbackList"](callbacks)
    if before_learn is not None:
        before_learn()

    # Train
    if announce:
        logger.info("Starting training for %s timesteps...", f"{total_timesteps:,}")
        logger.info("-" * 60)

    interrupted = False
    learn_start = time.monotonic()
    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=callback_list,
            progress_bar=verbose >= 1,
            # On resume, keep the checkpoint's cumulative counter: SB3 then
            # trains total_timesteps MORE steps, checkpoint filenames stay
            # cumulative (so retention keeps the newest, not the stale
            # pre-crash set), and progress-based schedules continue from
            # where the interrupted run left off.
            reset_num_timesteps=not resuming,
        )
    except KeyboardInterrupt:
        if not save_on_interrupt:
            raise
        logger.warning("Training interrupted by user.")
        interrupted = True
    learn_seconds = time.monotonic() - learn_start

    # Actual CUMULATIVE steps trained — differs from the target when a
    # callback (e.g. EvalCollapseEarlyStopCallback) or Ctrl-C ended training
    # early.  On a resume this includes the loaded checkpoint's steps.
    actual_timesteps = int(model.num_timesteps)
    if actual_timesteps < target_timesteps:
        if announce:
            logger.warning(
                "Training ended early at %s of %s timesteps.",
                f"{actual_timesteps:,}",
                f"{target_timesteps:,}",
            )
        else:
            logger.warning(
                "Stage %s ended early at %s of %s timesteps.",
                stage,
                f"{actual_timesteps:,}",
                f"{target_timesteps:,}",
            )

    # Save the final checkpoint *before* anything evaluates it, so a failure
    # (or a second Ctrl-C) during train()'s ~80 serial post-training eval
    # episodes can't lose the model.
    final_path = _save_final_and_sync_tb(
        model,
        train_env,
        model_dir,
        stage,
        local_tb_dir,
        gcs_tb_path,
    )

    # Report only: learn() skipped on_training_end after the interrupt, so the
    # checkpoint-cadence records (eval_episodes.csv, train_episodes.csv,
    # policy_probe.npz) lack their rows since the newest periodic checkpoint.
    # Written here, after the final pair is saved (an 11M T. rex hold's
    # eval_episodes.csv takes seconds, a window in which a second Ctrl-C would
    # otherwise cost the final pair), and before anything re-judges the stage.
    if interrupted:
        _flush_report_records(callbacks)

    # A command_tracking/v1 (decision D-D61), hold_quality_heading/v1 or
    # recover_quality/v1 stage (D-D80) hands on the checkpoint its gated
    # statistic chooses, not the reward-chosen one: each complete candidate
    # (robust_best_model, best_model, the final pair) is rolled on the
    # selection panel and models/handoff_choice.json records the winner,
    # which select_handoff_checkpoint honors from here on.  Never after an
    # interruption: an interrupted node is unjudged, and is chosen when judged.
    from .reporting.handoff_choice import HANDOFF_CHOICE_GATE_KINDS

    if not interrupted and stage_configs[stage].get("curriculum_kwargs", {}).get("gate_kind") in (
        HANDOFF_CHOICE_GATE_KINDS
    ):
        from .reporting.stage_artifacts import ensure_handoff_choice

        try:
            ensure_handoff_choice(
                model_id=species_cfg.model_id,
                stage=stage,
                stage_config=stage_configs[stage],
                model_dir=model_dir,
                final_stem=final_path,
                algorithm=algorithm,
            )
        except KeyboardInterrupt:
            if not save_on_interrupt:
                raise
            logger.warning("The handoff choice was interrupted by the user; the final checkpoint pair is saved.")
            interrupted = True

    return _TrainedStage(
        model=model,
        train_env=train_env,
        eval_env=eval_env,
        eval_callback=eval_callback,
        stage_callback=built_stage_callback,
        final_path=final_path,
        actual_timesteps=actual_timesteps,
        learn_seconds=learn_seconds,
        interrupted=interrupted,
    )


def _flush_report_records(callbacks: "list[Any]") -> None:
    """Rewrite each callback's checkpoint-cadence record (``flush_records``) after an interrupt the trainer saved.

    ``learn()`` calls no ``on_training_end`` when a ``KeyboardInterrupt``
    leaves it, which is where ``eval_episodes.csv``, ``train_episodes.csv``
    and ``policy_probe.npz`` are written last.  Called after the final save.
    A second Ctrl-C here is logged and leaves the records not yet rewritten
    as their last periodic write left them, each whole (the writes are
    atomic).  A failure is logged (report only).
    """
    for callback in callbacks:
        flush = getattr(callback, "flush_records", None)
        if not callable(flush):
            continue
        try:
            flush()
        except KeyboardInterrupt:
            logger.warning(
                "Rewriting the report records after the interrupt was interrupted by the user; "
                "the final checkpoint pair is saved."
            )
            return
        except Exception:  # noqa: BLE001 - a report must not sink a run
            logger.warning("A report record could not be rewritten after the interrupt.", exc_info=True)


def _warn_on_heading_probe_handoff(parent_stage_dir: "str | Path", *, stage: "int | str") -> None:
    """Log, never refuse, the heading-probe warnings of the stage a node enters on.

    The maintainer's decision of 2026-10-11 (docs/HEADING_INVARIANCE_DESIGN_2026_10.md):
    the probe stays report only (D-D27) on a stage without the six-heading certificate,
    so such a parent with a whole-scene row under v2's 0.95 full-horizon rail is handed
    on as before, with the warning in the log.  A parent that declares the certificate
    (D-D32) warns unless its certificate re-derives to a pass: the curriculum never
    resolves a failing one as a parent, but the manual load in :func:`train` reads no
    verdict, so there the warning is the only notice.
    """
    try:
        from .reporting.stance_report import stage_heading_probe_warnings

        messages = stage_heading_probe_warnings(parent_stage_dir)
    except Exception:  # noqa: BLE001 - a warning must never stop a handoff
        logger.warning("Stage %s: the heading probe of %s could not be checked", stage, parent_stage_dir, exc_info=True)
        return
    for message in messages:
        logger.warning(
            "Stage %s enters on the handoff of %s, whose heading probe warns: %s", stage, parent_stage_dir, message
        )


def train(
    species_cfg: SpeciesConfig,
    stage_configs: "dict[int | str, dict[str, Any]]",
    stage: "int | str",
    total_timesteps: int,
    n_envs: int = 4,
    seed: int = 42,
    load_path: str | None = None,
    eval_freq: int = DEFAULT_EVAL_FREQ,
    save_freq: int = 100000,
    log_dir: str | None = None,
    use_subproc: bool = False,
    verbose: int = 1,
    algorithm: str = "ppo",
    output_dir: str | None = None,
    use_tensorboard: bool = True,
    allow_legacy_plant: bool = False,
    task_load_mode: str = "resume_same_stage",
    allow_fresh_vecnorm: bool = False,
    post_eval_episodes: int | None = None,
    label: str | None = None,
    parent_run_id: str | None = None,
    vecnorm_path: str | None = None,
    report_metrics: bool = True,
    save_on_interrupt: bool = True,
):
    """Train a single stage of the curriculum.

    ``post_eval_episodes`` sizes the post-training evaluation panels
    written to ``metrics.json`` (see :func:`_report_hpt_metrics`): ``None``
    keeps the 50-episode quality / 30-episode velocity panels, ``0`` skips
    both — the knob smoke, debug and CI runs need, where the panels
    otherwise cost about half the wall time (review EE4).  A negative value
    is rejected here, before any training runs on it.

    ``task_load_mode`` governs how a ``load_path`` checkpoint's recorded
    task fingerprint is validated: ``resume_same_stage`` (default)
    requires an exact task match; ``initialize_next_stage`` records the
    crossing as lineage — the mode for warm-starting a NEW stage from a
    previous stage's checkpoint, e.g. recover from a hold checkpoint.
    The load must come from the node's declared parent: under
    ``initialize_next_stage`` the checkpoint's recorded stage must be this
    stage's manifest ``warm_start_from`` (a root accepts only an earlier
    checkpoint of itself), refused before any directory exists; a
    checkpoint with no fingerprint warns through the dated valve
    (:func:`~environments.shared.task_fingerprint.validate_declared_parent`).

    A ``resume_same_stage`` load is treated as a **continuation** of the
    interrupted run: the SB3 step counter keeps counting from the
    checkpoint (``reset_num_timesteps=False``), so ``total_timesteps``
    means "train this many MORE steps", periodic checkpoints keep their
    cumulative numbering (retention would otherwise delete each fresh
    checkpoint while keeping stale pre-crash ones — review TC1),
    progress-anchored LR/clip schedules continue instead of snapping back
    to their starts (review TC3), and the best-model trackers and
    evaluation history are seeded from the stage directory's existing
    ``evaluations.npz`` so a post-resume evaluation can only overwrite
    ``best_model``/``robust_best_model`` by genuinely beating the
    pre-interruption best (review TC2).  The rollout diagnostics continue
    the ``diagnostics.npz`` beside that record the same way, and the file a
    resume rewrites is first copied aside as
    ``diagnostics.prior_<UTC>.npz``
    (:meth:`~environments.shared.diagnostics.DiagnosticsCallback.seed_prior_diagnostics`).

    ``allow_fresh_vecnorm`` is the explicit escape hatch for resuming a
    checkpoint whose VecNormalize sidecar is lost; by default that load
    fails closed (review TC5).

    A stage directory that already records a stage (``stage_config.json``
    or ``gate_verdict.json`` present) is refused with
    :class:`~environments.shared.config.StageDirectoryOccupiedError` before
    anything is written into it, unless the load is an explicit same-stage
    resume (``load_path`` under ``resume_same_stage``) of a stage that holds
    no ``gate_verdict.json`` (a judged node is never trained further in
    place; D-A20 as amended 2026-11-24): a new variant is a new run
    directory (decision D-A20).  Such a resume is refused too, with
    :class:`~environments.shared.config.ResumeRefusedError` and before
    anything is written, when it cannot continue the recorded stage: a load
    that is not a continuation (a SAC load, or a curated PPO checkpoint)
    into a directory holding the stage's training records
    (:func:`_refuse_non_continuation_resume`), and any resume whose
    ``hyperparameters_sha256`` or non-empty ``label`` differs from the one
    the directory's ``stage_config.json`` records
    (:func:`~environments.shared.config.refuse_resume_recipe_change`).  A
    checkpoint whose recorded task fingerprint differs is refused before
    anything is written as well, and so, with ``ValueError``, is a
    same-stage resume of a stage whose in-training evaluation is reseeded
    (a live-command stage, a floor-truth hold, a frozen-null recover stage)
    under a seed other than the one the run recorded
    (:func:`_refuse_resume_seed_change`, decisions D-D62 (20), D-D80).  The re-saved record keeps the first
    session's commit, library version, budget, label and load lineage, and
    this session is listed under ``run.resume_sessions`` once its model has
    loaded, just before ``learn()``
    (:func:`~environments.shared.config.record_resume_session`).

    ``label`` is free text naming the run (``--label``); it is recorded in
    the stage config's ``run`` block beside the ``hyperparameters_sha256``
    digest every stage records.

    ``parent_run_id`` (a reused certified ancestor's run) is recorded with
    the load lineage; ``vecnorm_path`` names the loaded checkpoint's
    VecNormalize sidecar instead of deriving it from ``load_path``.  Model
    construction is seeded with ``seed`` unless the algorithm block names its
    own (decision D-D11), and the time from this call to the final save is
    recorded as ``run.duration_seconds`` (decision D-A15), added to the value
    already recorded in ``log_path`` on a same-stage resume.  The notebook
    passes ``report_metrics=False`` (no post-training panels or
    ``metrics.json``: it evaluates the node itself) and
    ``save_on_interrupt=False`` (a ``KeyboardInterrupt`` in training
    propagates before the final save, recording nothing, so its RESUME cell
    finishes the stage from the periodic checkpoints).  Everything from the
    environments to the final save is :func:`_train_stage_body`, which the
    command-line curriculum runs for each node it trains (cleanup CU-10b).

    A retired stage id (``stage_manifest.RETIRED_STAGE_IDS``) and a stage
    config declaring a retired or renamed gate kind or ``[curriculum]`` key
    (``curriculum.gate_schema.retired_gate_declarations``) are refused before
    anything is built, naming the replacement of a renamed name and the
    decision that removed a removed one (decision D-D82 (5)).
    """
    stage_start = time.monotonic()
    _validate_post_eval_episodes(post_eval_episodes)

    from .config import (
        read_recorded_stage_config,
        read_stage_duration,
        record_resume_session,
        record_stage_duration,
        refuse_occupied_stage_dir,
        refuse_resume_recipe_change,
        save_stage_config,
    )
    from .policy_loading import _ensure_sb3
    from .stage_manifest import load_stage_manifest
    from .task_fingerprint import (
        read_checkpoint_task_fingerprint,
        stage_task_fingerprint,
        validate_declared_parent,
        validate_recorded_task,
    )

    model_id = species_cfg.model_id
    # A retired stage id names its replacement (decision D-D82 (5)) rather than failing as a bare KeyError below.
    refuse_retired_stage_id(model_id, stage)
    config = stage_configs[stage]
    # A retired or renamed gate name, before anything is built: the post-stage judge would refuse the stage only
    # after its whole budget, and a renamed kind would skip the handoff choice and the evaluation reseeding below.
    # The command-line curriculum refuses one through thresholds_from_configs before any node trains.
    retired = retired_gate_declarations(config.get("curriculum_kwargs", {}))
    if retired:
        raise GateSchemaError(f"stage {stage}: " + "; ".join(retired) + ".")
    # The [ppo] gain-penalty keys, validated before the stage directory or stage_config.json exists: an invalid
    # value, or the keys beside symmetry or a true critic_phase (the notebook's CRITIC_PHASE included, which it
    # writes into the stage config before calling here), are refused with nothing behind them.
    _refuse_invalid_gain_penalty(config, stage=stage, algorithm=algorithm)
    plant_identity = current_plant_identity(model_id)
    # A live stage's command section is its [commands] controller manifest, derived from the config the env
    # is built from (and checked against the built env in _train_stage_body); a "none" stage has none.
    task_fingerprint = stage_task_fingerprint(model_id, stage, stage_config=config, plant_identity=plant_identity)
    # The node and its declared edge, resolved once: the edge keys the
    # declared-parent refusal below and the stage-entry shaping further down.
    manifest = load_stage_manifest(model_id)
    entry = manifest.resolve(stage)
    parent = manifest.parent_of(stage)

    if load_path and task_load_mode == "initialize_next_stage":
        # BEHAVIOR_RECIPES_PLAN §4.2 retarget 3: a boundary-crossing load
        # must come from THIS node's declared parent.  Checked here, before
        # the stage directory, stage_config.json or any environment exists,
        # so a refused load leaves nothing behind.  The recorded fingerprint
        # is read off the archive; the model itself is loaded (and validated
        # again) only in _create_or_load_model.
        validate_declared_parent(
            read_checkpoint_task_fingerprint(load_path),
            declared_parent=parent.reference if parent is not None else None,
            model_id=model_id,
            child_stage=entry.reference,
            artifact=str(load_path),
        )
        # The probe rolled the stage's handoff, the pair select_handoff_checkpoint picks in
        # <stage_dir>/models/; it describes no other checkpoint there.
        loaded = Path(load_path)
        handoff = _select_handoff_checkpoint(loaded.parent) if loaded.parent.name == "models" else None
        if handoff is not None and loaded.name.removesuffix(".zip") == handoff[0]:
            _warn_on_heading_probe_handoff(loaded.parent.parent, stage=entry.id)
    if load_path and task_load_mode == "resume_same_stage":
        # A judged directory is refused for what it is (D-A20 as amended 2026-11-24) before the checkpoint's task
        # is compared, so the message names the remedy, a fresh run directory, rather than another load mode. The
        # default directory is a fresh timestamped one, so only an explicit one can be judged.
        explicit_dir = output_dir if output_dir is not None else log_dir
        if explicit_dir is not None:
            refuse_occupied_stage_dir(Path(explicit_dir), task_load_mode=task_load_mode)
        # A same-stage resume continues the task its checkpoint records: a checkpoint trained on another task is
        # refused here, read off the archive, before the stage directory or stage_config.json is written (the load
        # in _create_or_load_model checks the loaded model again; one recording no fingerprint goes through the
        # dated valve there).
        recorded_task = read_checkpoint_task_fingerprint(load_path)
        if recorded_task is not None and isinstance(task_fingerprint.get("task_sha256"), str):
            validate_recorded_task(recorded_task, task_fingerprint, mode="resume_same_stage", artifact=str(load_path))
    # A phase checkpoint into a stage without [ppo] critic_phase: the warm-start drop's record, or its refusal,
    # before the stage directory exists.
    critic_phase_dropped = _critic_phase_drop_record(
        config,
        stage=stage,
        algorithm=algorithm,
        task_load_mode=task_load_mode,
        parent_id=entry.warm_start_from,
        load_path=load_path,
    )
    # A malformed warm_start_log_std, or one a SAC warm start cannot apply, is refused before the stage directory
    # exists.
    warm_start_log_std = _warm_start_log_std(
        config,
        stage=stage,
        algorithm=algorithm,
        task_load_mode=task_load_mode,
        parent_id=entry.warm_start_from,
        load_path=load_path,
    )

    sb3 = _ensure_sb3()

    logger.info("=" * 60)
    logger.info("Model: %s", model_display_name(model_id))
    logger.info("Training stage %s: %s", stage, stage_display_name(stage, config["name"]))
    logger.info("Description: %s", config["description"])
    logger.info("=" * 60)

    # Setup directories
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path: Path
    if output_dir is not None:
        log_path = Path(output_dir)
    elif log_dir is None:
        from .stage_manifest import stage_dirname

        log_path = model_id.path(REPOSITORY_ROOT / "logs") / f"{stage_dirname(model_id, stage)}_{timestamp}"
    else:
        log_path = Path(log_dir)

    # D-A20: a directory that already records a stage is written into only
    # by a same-stage resume of it, and never once it holds gate_verdict.json
    # (D-A20 as amended 2026-11-24).  The effective load mode is what
    # save_stage_config records below (None when nothing is loaded), so a
    # from-scratch run under the default resume_same_stage is refused too.
    refuse_occupied_stage_dir(log_path, task_load_mode=task_load_mode if load_path else None)
    # A same-stage resume continues the stage the directory records, so it must be able to: an algorithm that
    # cannot continue a run is refused over that stage's records, and every resume over a recorded recipe or
    # label other than this session's.  Both before anything is written.
    _refuse_non_continuation_resume(
        log_path,
        load_path=load_path,
        task_load_mode=task_load_mode,
        stage_lbl=stage_label(stage),
        algorithm=algorithm,
    )
    refuse_resume_recipe_change(
        log_path,
        config,
        algorithm.upper(),
        task_load_mode=task_load_mode if load_path else None,
        label=label,
    )
    # A reseeded stage's resume (a live locomote stage, a floor-truth hold, a frozen-null recover stage) keeps the
    # run's seed, which fixes its evaluation panel (decisions D-D62 (20), D-D80); read before the re-save below
    # rewrites the record's run.seed.
    _refuse_resume_seed_change(
        config,
        seed=seed,
        log_path=log_path,
        load_path=load_path,
        task_load_mode=task_load_mode,
        continuation=_is_resume_continuation(
            load_path, task_load_mode=task_load_mode, stage_lbl=stage_label(stage), algorithm=algorithm
        ),
    )
    # The gain penalty's SB3 pin, and a same-stage resume whose checkpoint records other coefficients than the
    # stage declares (into a fresh directory the recipe digest has nothing to compare), before anything is written.
    _refuse_gain_penalty_before_writing(
        config, stage=stage, algorithm=algorithm, load_path=load_path, task_load_mode=task_load_mode
    )

    log_path.mkdir(parents=True, exist_ok=True)
    model_dir = log_path / "models"
    model_dir.mkdir(exist_ok=True)

    logger.info("Log directory: %s", log_path)
    logger.info("Model directory: %s", model_dir)
    # D-A15: a same-stage resume continues a recorded stage, so its duration
    # accumulates on the record's, read before the re-save below rewrites it.
    prior_duration = read_stage_duration(log_path) if (load_path and task_load_mode == "resume_same_stage") else None
    # Whether this resume continues a record (the re-save keeps its identity): its session is appended once the
    # model has loaded, so a load refused or failed before training lists none.
    continues_record = (
        bool(load_path) and task_load_mode == "resume_same_stage" and read_recorded_stage_config(log_path) is not None
    )
    # Read before the re-save below rewrites the record a resume keeps it from.
    warm_start_record = _warm_start_record(
        log_path,
        critic_phase_dropped=critic_phase_dropped,
        log_std=warm_start_log_std,
        task_load_mode=task_load_mode,
        load_path=load_path,
    )

    save_stage_config(
        log_path,
        stage,
        config,
        algorithm.upper(),
        extra={
            "seed": seed,
            "n_envs": n_envs,
            "timesteps": total_timesteps,
            "eval_freq": eval_freq,
            "evaluation_seed": in_training_evaluation_seed(config, seed),
            **warm_start_record,
        },
        env_class=species_cfg.env_class,
        model_id=model_id,
        plant_identity=plant_identity,
        task_fingerprint=task_fingerprint,
        # Load lineage into the run block (review RP4): the checkpoint is
        # validated against the task at load time below, and this is where
        # that provenance becomes readable (no keys at all from scratch).
        load_path=load_path,
        load_mode=task_load_mode if load_path else None,
        parent_run_id=parent_run_id,
        label=label,
    )
    if prior_duration is not None:
        # Keep the earlier sessions' sum on disk: this session may stop before its final save.
        record_stage_duration(log_path, prior_duration)

    trained = _train_stage_body(
        sb3,
        species_cfg,
        stage_configs,
        stage,
        log_path=log_path,
        model_dir=model_dir,
        total_timesteps=total_timesteps,
        n_envs=n_envs,
        seed=seed,
        eval_freq=eval_freq,
        save_freq=save_freq,
        use_subproc=use_subproc,
        verbose=verbose,
        algorithm=algorithm,
        use_tensorboard=use_tensorboard,
        plant_identity=plant_identity,
        task_fingerprint=task_fingerprint,
        # Stage-entry shaping fires on the node's declared edge, never its position.
        parent_id=entry.warm_start_from,
        load_path=load_path,
        task_load_mode=task_load_mode,
        vecnorm_load_path=load_path,
        vecnorm_path=vecnorm_path,
        allow_fresh_vecnorm=allow_fresh_vecnorm,
        allow_legacy_plant=allow_legacy_plant,
        save_on_interrupt=save_on_interrupt,
        announce=True,
        before_learn=(
            (lambda: record_resume_session(log_path, load_path=str(load_path), timesteps=total_timesteps))
            if continues_record
            else None
        ),
    )
    model, train_env, eval_env, final_path = trained.model, trained.train_env, trained.eval_env, trained.final_path
    record_stage_duration(log_path, (prior_duration or 0.0) + (time.monotonic() - stage_start))

    if report_metrics:
        # Write metrics.json (the CLI train subcommand's panel record)
        _report_hpt_metrics(
            species_cfg,
            model,
            eval_env,
            trained.eval_callback,
            log_path,
            model_dir,
            stage,
            trained.actual_timesteps,
            algorithm,
            training_duration_seconds=trained.learn_seconds,
            stage_config=config,
            seed=seed,
            plant_identity=plant_identity,
            post_eval_episodes=post_eval_episodes,
        )

    train_env.close()
    eval_env.close()

    logger.info("=" * 60)
    logger.info("Training complete!")
    logger.info("Final model: %s.zip", final_path)
    logger.info("VecNormalize stats: %s_vecnorm.pkl", final_path)
    logger.info("=" * 60)

    return model


# ── Post-training metrics (metrics.json) ─────────────────────────────────


def _report_hpt_metrics(
    species_cfg: SpeciesConfig,
    model,
    eval_env,
    eval_callback,
    log_path: Path,
    model_dir: Path,
    stage: "int | str",
    total_timesteps: int,
    algorithm: str,
    training_duration_seconds: float = 0.0,
    stage_config: dict[str, Any] | None = None,
    seed: int | None = None,
    plant_identity: PlantIdentity | None = None,
    post_eval_episodes: int | None = None,
):
    """Write the stage's metrics to ``<log_path>/metrics.json``.

    ``train()`` calls it only with ``report_metrics=True``, i.e. for the CLI
    ``train`` subcommand; the notebook's ``train_stage`` passes ``False``, and the notebook
    evaluates the node itself (``train_stage``, or the JUDGE branch for a resumed node).
    ``reporting.stage_artifacts.build_stage_results_from_eval_data`` reads the
    file back (the training duration, the velocity/success panel and the
    plant identity) for ``backfill_gate_verdict`` and for
    ``generate_stage_artifacts`` called without ``stage_results``.  The name
    is historical: the Vertex AI hyperparameter-tuning report it also sent
    was retired with the sweeps (D-D17).

    For forward velocity and success rate (stages 2+), the **best model**
    checkpoint is loaded with its matched VecNormalize stats so the
    reported metrics reflect the checkpoint that will be handed off to
    the next stage — not the final model which may have regressed.

    ``post_eval_episodes`` sizes both post-training panels: ``None`` keeps
    the historical 50-episode quality / 30-episode velocity panels, a
    positive value is used for both, and ``0`` skips them entirely —
    ``metrics.json`` is still written, with ``post_eval_skipped: true`` and
    a null ``quality_eval_checkpoint`` in place of fabricated numbers
    (review EE4: the panels were unskippable and cost smoke/CI runs about
    half their wall time).  A negative value is a ``ValueError``
    (:func:`_validate_post_eval_episodes`).
    """
    _validate_post_eval_episodes(post_eval_episodes)

    import numpy as _np

    from .config import get_library_version

    # Accumulate all metrics for the JSON sidecar.  Run identity + effective
    # seed make each run reproducible from metrics.json alone.
    aux_metrics: dict[str, Any] = {
        **species_cfg.model_id.record(),
        "algorithm": algorithm,
        "library_version": get_library_version(),
        "best_mean_reward": float(eval_callback.best_mean_reward),
        "training_duration_seconds": round(training_duration_seconds, 1),
        # Actual steps trained (callers pass model.num_timesteps), so
        # metrics.json records what an early-stopped run actually trained.
        "timesteps": int(total_timesteps),
    }
    if plant_identity is not None:
        aux_metrics["plant_identity"] = plant_identity.to_dict()
    if seed is not None:
        aux_metrics["seed"] = seed

    eval_npz_path = Path(log_path) / "evaluations.npz"
    if eval_npz_path.exists():
        eval_data = _np.load(str(eval_npz_path))
        eval_rewards = eval_data["results"]
        eval_lengths = eval_data["ep_lengths"]
        mean_rewards_per_eval = eval_rewards.mean(axis=1)

        best_eval_idx = int(mean_rewards_per_eval.argmax())
        best_mean_ep_length = float(eval_lengths[best_eval_idx].mean())
        aux_metrics["best_mean_episode_length"] = best_mean_ep_length
        logger.info(
            "Recorded metric: best_mean_episode_length=%.1f",
            best_mean_ep_length,
        )

        last_mean_reward = float(mean_rewards_per_eval[-1])
        last_mean_ep_length = float(eval_lengths[-1].mean())
        aux_metrics["last_mean_reward"] = last_mean_reward
        aux_metrics["last_mean_episode_length"] = last_mean_ep_length
        logger.info(
            "Recorded metric: last_mean_reward=%.4f, last_mean_episode_length=%.1f",
            last_mean_reward,
            last_mean_ep_length,
        )

    # ── Post-training evaluation panels (all stages) ───────────────────
    # Run evaluation rollouts with LocomotionMetrics to collect spinning
    # detection signals, heading stability, and reward component breakdown.
    # These metrics enable model selection beyond raw reward.
    if post_eval_episodes == 0:
        # Recorded as skipped, not as zeros: a downstream reader must be able
        # to tell "not measured" from "measured badly".
        aux_metrics["post_eval_skipped"] = True
        aux_metrics["quality_eval_checkpoint"] = None
        logger.info("Post-training evaluation panels skipped (post_eval_episodes=0).")
    else:
        quality_episodes = 50 if post_eval_episodes is None else post_eval_episodes
        velocity_episodes = 30 if post_eval_episodes is None else post_eval_episodes
        aux_metrics.update(
            _post_training_eval_panels(
                species_cfg,
                model,
                eval_env,
                model_dir,
                algorithm,
                plant_identity,
                quality_episodes=quality_episodes,
                velocity_episodes=velocity_episodes,
                command_mode=str((stage_config or {}).get("env_kwargs", {}).get("command_mode", "none")),
            )
        )

    # Include key hyperparameters so metrics.json names them on its own,
    # even without stage_config.json (the sweep collector that read them
    # was retired, D-D17).
    if stage_config is not None:
        algo_key = "sac_kwargs" if algorithm == "sac" else "ppo_kwargs"
        algo_kwargs = stage_config.get(algo_key, {})
        _metric_keys = (
            ("learning_rate", "batch_size", "gamma", "n_steps", "ent_coef")
            if algorithm == "ppo"
            else ("learning_rate", "batch_size", "gamma", "tau", "buffer_size", "ent_coef")
        )
        for k in _metric_keys:
            if k in algo_kwargs:
                val = algo_kwargs[k]
                # Skip callable schedules — store the initial value description
                if not callable(val):
                    aux_metrics[f"{algorithm}_{k}"] = val
        net_arch = algo_kwargs.get("policy_kwargs", {}).get("net_arch")
        if net_arch is not None:
            aux_metrics[f"{algorithm}_net_arch"] = str(net_arch)

    # Write all metrics to a JSON sidecar; build_stage_results_from_eval_data
    # reads it back (see the docstring).
    from .file_io import atomic_write_json

    # Written atomically, and as before with no trailing newline (CU-3).
    metrics_path = atomic_write_json(Path(log_path) / "metrics.json", aux_metrics, trailing_newline=False)
    logger.info("Metrics sidecar written to: %s", metrics_path)


#: What :func:`run_success_panel` returns beside the ``metrics.json`` entries:
#: the per-episode rewards, lengths, forward velocities, success flags (none
#: for a model without success keys) and distances of the panel, in
#: :func:`~environments.shared.evaluation.eval_policy` order.
PanelEpisodes = tuple[list[Any], list[Any], list[Any], list[Any], list[Any]]


def run_success_panel(
    eval_model: Any,
    eval_env: Any,
    species_cfg: SpeciesConfig,
    *,
    n_episodes: int,
) -> tuple[PanelEpisodes, dict[str, Any]]:
    """Run the post-training velocity/success panel.

    Its one caller is :func:`_post_training_eval_panels`, the panel
    ``train()`` rolls with ``report_metrics=True`` (decision D-B12 and its
    amendment).  Returns the panel's per-episode sequences and the
    ``metrics.json`` entries they add: ``success_count`` /
    ``n_success_episodes``, the exact ``k`` / ``n`` a rounded
    ``mean_success_rate`` cannot recover.  The panel measures the success
    event of the model's ``SUCCESS_KEYS``; a model that declares none records
    no success flag, so neither entry is written.
    """
    episodes: PanelEpisodes = eval_policy(eval_model, eval_env, species_cfg.success_keys, n_episodes=n_episodes)
    successes = episodes[3]
    if not successes:
        return episodes, {}
    return episodes, {"success_count": sum(1 for flag in successes if flag), "n_success_episodes": len(successes)}


def _post_training_eval_panels(
    species_cfg: SpeciesConfig,
    model,
    eval_env,
    model_dir: Path,
    algorithm: str,
    plant_identity: PlantIdentity | None,
    *,
    quality_episodes: int,
    velocity_episodes: int,
    command_mode: str,
) -> dict[str, Any]:
    """Run the post-training quality and velocity/success panels.

    ``command_mode`` is the stage's (required, as for
    ``load_vecnorm_stats``): the handoff's sidecar loads under the identity
    rule of decision D-D60.

    Returns the ``metrics.json`` entries they produce, including
    ``quality_eval_checkpoint`` — the checkpoint the panels describe.  Each
    panel is guarded so a mid-eval failure still yields whatever the other
    collected.

    The velocity/success panel is :func:`run_success_panel`: it records
    ``success_count`` / ``n_success_episodes`` beside ``mean_success_rate``
    — the exact ``k`` / ``n`` a rounded rate cannot recover (decision
    D-B12) — for a model that declares success keys, and none of the three
    for one that does not.
    """
    import numpy as _np

    from .curriculum import load_vecnorm_stats
    from .policy_loading import _ensure_sb3

    sb3 = _ensure_sb3()
    panel: dict[str, Any] = {}

    best_model_zip = model_dir / "best_model.zip"
    alg_cls = sb3["SAC"] if algorithm == "sac" else sb3["PPO"]

    # Evaluate the same checkpoint the curriculum hands to the next stage
    # (robust_best_model before mean-reward best_model, via
    # _select_handoff_checkpoint), so metrics.json describes the promoted
    # policy rather than a possibly-degenerate lucky-peak mean-best one
    # (run 20260720_203454's best_model was the 50k checkpoint whose eval
    # was 261.79 ± 261.72). The chosen name is recorded in the sidecar as
    # quality_eval_checkpoint.
    handoff = _select_handoff_checkpoint(model_dir)
    if handoff is not None:
        ckpt_name, ckpt_path, ckpt_vecnorm = handoff
        # seed=None: an archive that recorded its training seed (every stage
        # train() or the CLI curriculum trains, D-D11) would otherwise re-seed
        # eval_env with it on load.
        eval_model = load_sb3_model(ckpt_path, algorithm=alg_cls, env=eval_env, seed=None)
        if plant_identity is not None:
            validate_model_plant(eval_model, plant_identity, artifact=ckpt_path + ".zip")
        load_kwargs: dict[str, Any]
        if plant_identity is not None:
            load_kwargs = {"current_plant": plant_identity}
        else:
            load_kwargs = {"unsafe_skip_plant_validation": True}
        load_vecnorm_stats(ckpt_vecnorm, eval_env, command_mode=command_mode, **load_kwargs)
        eval_env.training = False
        eval_env.norm_reward = False
        panel["quality_eval_checkpoint"] = ckpt_name
        logger.info("Post-training eval: using %s + matched VecNormalize", ckpt_name)
    elif best_model_zip.exists():
        # Legacy fallback: a best_model saved without matched VecNormalize
        # stats. Evaluate it rather than nothing, but flag the mismatch.
        eval_model = load_sb3_model(str(model_dir / "best_model"), algorithm=alg_cls, env=eval_env, seed=None)
        if plant_identity is not None:
            validate_model_plant(eval_model, plant_identity, artifact=str(best_model_zip))
        eval_env.training = False
        eval_env.norm_reward = False
        panel["quality_eval_checkpoint"] = "best_model"
        logger.warning(
            "Post-training eval: best_model has no matched VecNormalize stats — quality eval "
            "normalization may not match the policy weights"
        )
    else:
        eval_model = model
        eval_env.training = False
        eval_env.norm_reward = False
        panel["quality_eval_checkpoint"] = "final_model"
        logger.warning("Post-training eval: no saved checkpoint found, falling back to final model")

    # Quality evaluation with full LocomotionMetrics (spinning detection,
    # heading alignment, reward breakdown, etc.)
    from .evaluation import eval_policy_quality

    try:
        quality_metrics = eval_policy_quality(eval_model, eval_env, n_episodes=quality_episodes)
        panel.update(quality_metrics)
        logger.info(
            "Quality eval complete: %d metrics collected (angular_vel=%.3f, heading_align=%.3f)",
            len(quality_metrics),
            quality_metrics.get("eval_mean_pelvis_angular_velocity", float("nan")),
            quality_metrics.get("eval_mean_heading_alignment", float("nan")),
        )
    except Exception:
        logger.warning("Quality evaluation failed — skipping quality metrics.", exc_info=True)

    # Forward velocity, distance, and success rate evaluation.
    # Run for all stages so mean_distance_traveled is always captured.
    # Guarded so a mid-eval failure still writes the metrics.json sidecar
    # with whatever was collected above.
    success_panel_metrics: dict[str, Any] = {}
    try:
        (_, _, fwd_vels, success_flags, distances), success_panel_metrics = run_success_panel(
            eval_model,
            eval_env,
            species_cfg,
            n_episodes=velocity_episodes,
        )
    except Exception:
        logger.warning("Post-training eval_policy failed — skipping velocity/success metrics.", exc_info=True)
        fwd_vels, success_flags, distances = [], [], []
    if fwd_vels:
        mean_fwd = float(_np.mean(fwd_vels))
        std_fwd = float(_np.std(fwd_vels))
        panel["mean_forward_vel"] = mean_fwd
        panel["std_forward_vel"] = std_fwd
        # Backward-compat alias the retired sweep analysis read; kept (docs/CLEANUP_PLAN_2026_09.md §4.9).
        panel["best_mean_forward_vel"] = mean_fwd
        logger.info("Recorded metric: mean_forward_vel=%.4f (std=%.4f)", mean_fwd, std_fwd)
    if distances:
        mean_dist = float(_np.mean(distances))
        panel["mean_distance_traveled"] = mean_dist
        logger.info("Recorded metric: mean_distance_traveled=%.4f", mean_dist)
    if success_flags:
        mean_success = float(_np.mean(success_flags))
        panel["mean_success_rate"] = mean_success
        # Backward-compat alias the retired sweep analysis read; kept (docs/CLEANUP_PLAN_2026_09.md §4.9).
        panel["best_mean_success_rate"] = mean_success
        logger.info(
            "Recorded metric: mean_success_rate=%.4f (%d/%d)",
            mean_success,
            sum(1 for flag in success_flags if flag),
            len(success_flags),
        )
    # The count and the panel size (D-B12).
    panel.update(success_panel_metrics)
    return panel


# ── Curriculum training ──────────────────────────────────────────────────

#: What ``train_curriculum``'s in-training verdict records as ``judged_by``
#: (decision D-A5): the CurriculumManager's advancement decision, not the
#: evidence-backed post-stage judgement ``generate_stage_artifacts`` makes.
CURRICULUM_MANAGER_JUDGED_BY = "train_base.train_curriculum/CurriculumManager"


#: What ``train_curriculum``'s verdict records as ``judged_by`` for a
#: ``hold_quality/v2`` node (decision D-D23): not the manager's in-training
#: decision (the manager refuses the kind) but the post-training judgement of
#: the floor-truth hold report rolled on the node's handoff pair at the
#: certification panel seeds -- the same report and judge
#: ``generate_stage_artifacts`` uses, reached from the CLI.
STANCE_V2_POST_TRAINING_JUDGED_BY = "train_base.train_curriculum/stance_gate_report"

#: The same for a ``hold_quality_heading/v1`` node (decision D-D32): the
#: post-training judgement of the six-heading certificate rolled on the
#: node's handoff pair, through the same report writer and judge.
STANCE_HEADING_POST_TRAINING_JUDGED_BY = "train_base.train_curriculum/stance_heading_report"


def _post_training_stance_verdict(
    model_id: ModelId,
    stage: "int | str",
    config: dict[str, Any],
    *,
    stage_dir: Path,
    model_dir: Path,
) -> "tuple[bool, list[str], dict[str, Any]]":
    """Judge a floor-truth hold node after its training: ``(passed, failures, stage_result)``.

    For ``hold_quality/v2`` and the six-heading certificate
    (``hold_quality_heading/v1``, D-D32), which the in-training manager
    refuses (their certificate is a panel, or six, the EvalCallback cannot
    roll), so without this a CLI curriculum could never advance such a node
    and would record the fixed "budget exhausted" FAIL whatever the policy
    did.  Instead the report is rolled on the handoff pair
    ``select_handoff_checkpoint`` picks -- the pair the verdict is
    hash-bound to and the next node loads -- by the same
    ``stage_artifacts._write_stance_gate_report`` the post-stage pipeline
    calls (written beside the stage's other artifacts; the certificate for
    the heading kind), and judged through ``reporting.gates.evaluate_stage_gate``,
    which refuses a report that is not scored for this gate, measurement and
    handoff and re-derives the verdict from its rows.  Never raises: a
    report that could not be rolled or judged is a FAIL naming why, which is
    the fail-closed reading.
    """
    from .reporting.gates import evaluate_stage_gate
    from .reporting.stage_artifacts import (
        _write_stance_gate_report,
        admitted_stance_heading_stage_result,
        admitted_stance_v2_stage_result,
    )

    curriculum = config.get("curriculum_kwargs", {})
    kind = curriculum.get("gate_kind")
    report = _write_stance_gate_report(
        model_id=model_id, stage=stage, stage_config=config, stage_dir=stage_dir, model_dir=model_dir
    )
    try:
        passed, failures = evaluate_stage_gate(curriculum, {}, stage=stage, stance_report=report, stage_dir=stage_dir)
    except Exception as exc:  # noqa: BLE001 - a verdict that cannot be formed is a FAIL, never a crash mid-curriculum
        logger.warning("Stage %s %s verdict could not be formed", stage, kind, exc_info=True)
        passed, failures = False, [f"stage {stage} gate evaluation raised {type(exc).__name__}: {exc}"]
    admitted = (
        admitted_stance_heading_stage_result if kind == STANCE_HEADING_GATE_KIND else admitted_stance_v2_stage_result
    )
    stage_result: dict[str, Any] = {
        "stage": stage,
        "gate_kind": kind,
        "gate_schema_version": curriculum.get("gate_schema_version"),
        "gate_passed": passed,
        "gate_failures": failures,
        **admitted(curriculum, report, stage=stage, stage_dir=stage_dir),
    }
    return passed, failures, stage_result


#: The same for a ``command_tracking/v1`` node (decision D-D61): the
#: post-training judgement of the command panel rolled on the handoff its
#: gated statistic chose, through the same report writer and judge
#: ``generate_stage_artifacts`` uses.
COMMAND_TRACKING_POST_TRAINING_JUDGED_BY = "train_base.train_curriculum/command_tracking_report"

#: The gate kinds the in-training manager refuses and ``train_curriculum`` judges after the node's budget.
POST_TRAINING_JUDGED_GATE_KINDS: frozenset[str] = frozenset(
    {*FLOOR_TRUTH_STANCE_GATE_KINDS, COMMAND_TRACKING_GATE_KIND}
)


def _post_training_command_verdict(
    model_id: ModelId,
    stage: "int | str",
    config: dict[str, Any],
    *,
    stage_dir: Path,
    model_dir: Path,
) -> "tuple[bool, list[str], dict[str, Any]]":
    """Judge a ``command_tracking/v1`` node after its training: ``(passed, failures, stage_result)``.

    The in-training manager refuses the kind (D-D61), so without this a CLI
    curriculum could never advance such a node.  The command panel is rolled
    on the handoff pair ``select_handoff_checkpoint`` picks -- the pair the
    handoff choice made at the end of training chose by the gated statistic,
    which the verdict is hash-bound to and the next node loads -- by the
    same ``stage_artifacts._write_command_tracking_report`` the post-stage
    pipeline calls, and judged through ``reporting.gates.evaluate_stage_gate``,
    which refuses a report that is not bound to this gate, handoff choice,
    task and command, and re-derives the verdict from its records.  Never
    raises: a panel that could not be rolled or judged is a FAIL naming why.
    After the verdict, ``stage_artifacts.write_command_tracking_figures``
    draws the command-tracking trace and figures, the figures into a
    ``stage_layout.staged_artifacts`` directory published into the stage's
    ``figures/`` with ``atomic_copy``, as ``generate_stage_artifacts`` does
    for the notebook.
    """
    from .reporting.gates import evaluate_stage_gate
    from .reporting.stage_artifacts import _write_command_tracking_report, admitted_command_tracking_stage_result

    curriculum = config.get("curriculum_kwargs", {})
    report = _write_command_tracking_report(
        model_id=model_id, stage=stage, stage_config=config, stage_dir=stage_dir, model_dir=model_dir
    )
    try:
        passed, failures = evaluate_stage_gate(
            curriculum, {}, stage=stage, stage_dir=stage_dir, command_tracking_report=report
        )
    except Exception as exc:  # noqa: BLE001 - a verdict that cannot be formed is a FAIL, never a crash mid-curriculum
        logger.warning("Stage %s %s verdict could not be formed", stage, COMMAND_TRACKING_GATE_KIND, exc_info=True)
        passed, failures = False, [f"stage {stage} gate evaluation raised {type(exc).__name__}: {exc}"]
    stage_result: dict[str, Any] = {
        "stage": stage,
        "gate_kind": curriculum.get("gate_kind"),
        "gate_schema_version": curriculum.get("gate_schema_version"),
        "gate_passed": passed,
        "gate_failures": failures,
        **admitted_command_tracking_stage_result(curriculum, report, stage=stage, stage_dir=stage_dir),
    }
    # After the verdict, as generate_stage_artifacts draws them: the trace and the two command figures (never
    # raises; nothing here is read by the verdict above).  The figures are drawn into a local staging directory
    # and published into the stage's figures/ with atomic_copy on exit, as the notebook path publishes its own, so
    # a runtime killed mid-savefig leaves no half-written png on the mount.  The publish runs in a finally, on an
    # error or an interrupt too, so the writer removes a failed figure's partial file from staging before the error
    # goes on.  The stale-figure sweep inside still removes an earlier judgement's published copies from the
    # stage's figures/ before anything is drawn.
    from .reporting import stage_layout
    from .reporting.stage_artifacts import write_command_tracking_figures

    try:
        with stage_layout.staged_artifacts(stage_dir) as staging:
            write_command_tracking_figures(
                model_id=model_id,
                stage=stage,
                stage_config=config,
                stage_dir=stage_dir,
                figures_out=stage_layout.figures_dir(staging, create=True),
                report=report,
                verdict=passed,
            )
    except Exception:  # noqa: BLE001 - staging that cannot be set up costs the figures, never the verdict
        logger.warning("Stage %s's command figures could not be staged", stage, exc_info=True)
    return passed, failures, stage_result


@dataclasses.dataclass(frozen=True)
class _ResolvedNode:
    """A node with a certified handoff another node may warm-start from.

    ``run_id`` is None for a node trained in this run and the ancestor's
    run id for one reused through ``--trunk-from`` (recorded as the child's
    ``parent_run_id`` lineage).  ``model_sha256`` is the reused handoff's
    digest — what a child's chain check (reuse rule 4) compares the
    candidate's recorded ``parent_checkpoint_sha256`` against — and None for
    a node trained here, whose children are never reused: no earlier run's
    checkpoint can descend from a checkpoint this run just produced.
    """

    model_stem: str
    vecnorm_path: str
    stage_dir: Path
    run_id: str | None
    model_sha256: str | None = None


def _resolve_curriculum_target(
    manifest: "StageManifest",
    target: "int | str | None",
    *,
    flag: str = "target",
) -> "tuple[StageEntry, tuple[StageEntry, ...]]":
    """Resolve ``target`` (decision D-A24) to the node the run certifies and the chain it walks.

    ``None`` is the last advancing stage and the walk is the WHOLE advancing
    ladder — the walk before D-A24, bit for bit, and on every committed
    manifest exactly that stage's chain.  It is not validated as a chain: a
    ladder node whose declared parent is off the ladder stops the run with
    the warning naming the ancestor, as it always has.  An explicit target
    is a string — a recipe label or a deliverable's stage id
    (``StageManifest.resolve_behavior``, the notebook's ``BEHAVIOR``
    vocabulary) — or an int, a legacy number (``StageManifest.resolve``, the
    ``--stage`` vocabulary); its walk is ``chain_for(target)``, root first,
    and every node on it must be advancing AND the chain must be a prefix
    of the advancing ladder (``advancing[:len(chain)]``): the command-line
    curriculum judges with the integer-keyed ``CurriculumManager`` (decision
    D-A7), advanced once per node walked, so a chain through a non-advancing
    node (``"recover"`` on T-Rex and Compsognathus runs through recover) or
    one that skips a ladder node (a manifest whose ``behavior`` edge points
    at ``hold``, leaving ``locomote`` out — the loader pins legacy
    numbers to ids, not the edges between them) would have the manager
    judge a node against another stage's thresholds; both are refused
    naming the offending node(s) and the notebook's ``BEHAVIOR`` knob, which
    walks any chain.  Raises ``ValueError`` before any directory is
    written; *flag* is how the message names the knob (the CLI passes
    ``"--target"``).
    """
    from .stage_manifest import StageManifestError

    advancing = manifest.advancing_stages
    advancing_ids = [entry.id for entry in advancing]
    if target is None:
        return advancing[-1], advancing
    try:
        entry = manifest.resolve(target) if isinstance(target, int) else manifest.resolve_behavior(target)
    except StageManifestError as exc:
        raise ValueError(f"{flag} {target!r} does not name a behavior of {manifest.model_id}: {exc}") from exc
    chain = manifest.chain_for(entry.id)
    non_advancing = [node.id for node in chain if node not in advancing]
    if non_advancing:
        behavior = target if isinstance(target, str) else entry.id
        raise ValueError(
            f"{flag} {target!r} resolves to {entry.id!r}, whose chain {[node.id for node in chain]} runs through "
            f"the non-advancing stage(s) {non_advancing}; the command-line curriculum walks only the advancing "
            f"stages {advancing_ids} (the CurriculumManager is integer-keyed, decision D-A7). Train that chain "
            f"through the notebook's BEHAVIOR knob (BEHAVIOR = {behavior!r})"
        )
    # The manager is advanced once per node walked and judges by ladder
    # position, so the chain must BE the ladder up to the target: a chain
    # that skips a ladder node would have the node after the gap judged
    # against the skipped stage's thresholds.  ``chain`` is in manifest
    # (ladder) order and all-advancing, so a prefix mismatch is a gap.
    ladder_to_target = advancing[: advancing.index(entry) + 1]
    skipped = [node.id for node in ladder_to_target if node not in chain]
    if skipped:
        behavior = target if isinstance(target, str) else entry.id
        raise ValueError(
            f"{flag} {target!r} resolves to {entry.id!r}, whose chain {[node.id for node in chain]} skips the "
            f"advancing stage(s) {skipped} below it on the ladder {advancing_ids}; the command-line curriculum "
            "walks the ladder in order (the CurriculumManager is integer-keyed and advanced once per node, "
            f"decision D-A7), so it would judge the node after the gap against the skipped stage's thresholds. "
            f"Train that chain through the notebook's BEHAVIOR knob (BEHAVIOR = {behavior!r})"
        )
    return entry, chain


def _resolve_retrain_from(
    manifest: "StageManifest",
    retrain_from: "int | str",
    chain: "tuple[StageEntry, ...]",
    *,
    flag: str = "retrain_from",
) -> "StageEntry":
    """Resolve ``retrain_from`` (decision D-A19) to a node of the walked *chain*.

    A stage id or legacy number, like ``--stage``.  Raises ``ValueError``
    naming the advancing ids for an unknown or non-advancing node and
    naming the chain for an advancing node off it (one after a locomote-only
    target; decision D-A24) — before any directory is written.  *flag* is
    how the message names the knob (the CLI passes ``"--retrain-from"``).
    """
    from .stage_manifest import StageManifestError

    advancing = manifest.advancing_stages
    advancing_ids = [entry.id for entry in advancing]
    try:
        entry = manifest.resolve(retrain_from)
    except StageManifestError as exc:
        raise ValueError(
            f"{flag} {retrain_from!r} is not a stage of {manifest.model_id}: {exc}. "
            f"It must name one of the advancing stages: {advancing_ids}"
        ) from exc
    if entry not in advancing:
        raise ValueError(
            f"{flag} {retrain_from!r} names the non-advancing stage {entry.id!r}; "
            f"the curriculum trains only the advancing stages, so it must be one of {advancing_ids}"
        )
    if entry not in chain:
        raise ValueError(
            f"{flag} {retrain_from!r} names {entry.id!r}, which is not on the chain this run walks to its target "
            f"{chain[-1].id!r}: {[node.id for node in chain]}; it must name one of those"
        )
    return entry


def train_curriculum(
    species_cfg: SpeciesConfig,
    stage_configs: "dict[int | str, dict[str, Any]]",
    n_envs: int = 4,
    seed: int = 42,
    eval_freq: int = DEFAULT_EVAL_FREQ,
    save_freq: int = 100000,
    log_dir: str | None = None,
    use_subproc: bool = False,
    verbose: int = 1,
    algorithm: str = "ppo",
    output_dir: str | None = None,
    use_tensorboard: bool = True,
    allow_fresh_vecnorm: bool = False,
    trunk_from: "str | Path | None" = None,
    retrain_from: "int | str | None" = None,
    label: str | None = None,
    target: "int | str | None" = None,
):
    """Run the curriculum to its target: the target's chain, in manifest order, with automatic advancement.

    Walks ``load_stage_manifest(model_id).stages`` rather than a hardcoded
    ``range(1, 4)``: indexed into ``load_all_stages``' ``[1, "recovery", 2,
    3]``, the range trained stance -> locomotion -> behavior and skipped the
    T-Rex recovery stage without a log line (review TC7/OP6).  Each node
    warm-starts from its manifest EDGE (``warm_start_from``,
    BEHAVIOR_RECIPES_PLAN §4.2): the parent's promoted handoff checkpoint
    and its VecNormalize sidecar, resolved per node from what this run (or
    ``trunk_from``) certified, under ``initialize_next_stage`` with lineage
    recorded.  A node whose declared parent has no certified checkpoint —
    the parent failed its gate, or is a non-advancing node the in-training
    manager cannot judge — stops the curriculum with a warning naming the
    ancestor; nothing is ever trained from scratch silently.  Stages the
    manifest marks non-advancing (no legacy number — recover) are still
    skipped with an explicit log line in Phase A (the manager is
    integer-keyed; decision D-A7); run one on its own with
    ``train --stage <id>``.

    ``target`` (``--target``; decision D-A24) names the behavior the run
    exists to certify: a recipe label (``"locomote"``), a deliverable's stage id
    (``"locomote"``) or a legacy number (``2``), resolved once through
    :func:`_resolve_curriculum_target` before any directory is written.  The
    walk is the target's chain — ``manifest.chain_for(target)``, root first
    — and every node on it must be advancing and the chain a prefix of the
    advancing ladder, so a chain through a non-advancing node (``"recover"``
    on T-Rex runs through recover) or one that skips a ladder node is a
    ``ValueError`` naming the notebook's ``BEHAVIOR`` knob.  ``None`` is the
    last advancing stage and walks the WHOLE advancing ladder — the walk
    before D-A24, bit for bit, and on every committed manifest exactly that
    stage's chain — without chain validation, so a ladder node whose
    declared parent is off the ladder still stops the run with the warning
    naming the ancestor.  Advancing nodes off an explicit target's chain
    (those after a locomote-only target) are skipped with a log line, as
    non-advancing ones are.  The ``CurriculumManager`` stays
    integer-keyed over the FULL advancing ladder (``total_stages`` is its
    length) and is advanced once per node that passed or was reused, so it
    sits at each node's legacy number while the node is judged; it is never
    advanced past the target, whose pass leaves it mid-ladder for a
    locomote-only run (``is_final_stage`` False, one more ``advance()`` legal,
    a second one a ``RuntimeError`` — pinned).

    ``trunk_from`` names an earlier run directory — or is the literal
    ``"auto"`` (:data:`~environments.shared.ancestors.AUTO_TRUNK`, decision
    D-A25), under which :func:`~environments.shared.ancestors.select_trunk`
    picks the sibling run beside ``base_dir`` whose certified ancestors cover
    the most of the chain root-first, the greatest directory name on a tie
    (the newest timestamp id), and logs every run it
    refused with the rule that refused it — whose certified ancestors
    satisfy nodes instead of training them, under the reuse rule
    :func:`~environments.shared.ancestors.find_certified_ancestor` applies
    (passed ``gate_verdict.json`` hash-bound to the handoff pair, plant
    identity validating, recorded task equal to the current config's, the
    verdict's ``gate_sha256`` equal to the digest of this run's
    ``[curriculum]`` block for the node — rule 7, decision D-A22, which is
    why ``current_gate_config=cur_kwargs`` is passed — and the candidate's
    recorded parent checkpoint equal to the one resolved for its declared
    parent here); the rule is asked to follow the trunk's
    own ``ancestors/<stage_id>/ancestor.json`` (``follow_records=True``,
    decision D-A23), so a trunk that itself reused a node resolves it to
    the run that certified it.  Reuse is root-first and stops at the
    first node trained in this run: a child of a node trained here is never
    looked up, because nothing in an earlier run descends from a checkpoint
    this run just produced.  The run's TARGET — the last node of the chain
    — is never reused either: it is what the run exists to certify, and an
    earlier run's certified target is that run's deliverable.  A reused
    node is recorded under ``ancestors/<stage_id>/`` (never its
    checkpoint), writes no ``curriculum_results.csv`` row, and its children
    record ``parent_run_id``; a candidate that fails the rule is trained
    here with the refusal logged.

    ``retrain_from`` (decision D-A19) names a node of the target's chain — a
    stage id or legacy number, resolved once through the manifest before the
    walk — that is trained in this run together with every chain node after
    it (its descendants: the chain is linear), even when ``trunk_from``
    holds a certified copy; only the certified ancestors strictly above it
    are reused, as before.  It generalises the target rule: ``--retrain-from``
    naming the target changes nothing.  A value that does not resolve to an
    advancing node raises ``ValueError`` naming the advancing ids, and one
    that names an advancing node off the chain (after a locomote-only target)
    raises naming the chain, both before any directory is written.  Without
    ``trunk_from`` every node is trained here already, so the knob has
    nothing to cover.

    A stage directory under ``base_dir`` that already records a stage
    (``stage_config.json`` or ``gate_verdict.json``) is refused with
    :class:`~environments.shared.config.StageDirectoryOccupiedError` before
    it is written to: the curriculum has no resume mode, so an old run
    directory is never a valid ``output_dir`` for a variant (decision D-A20).

    Every trained node writes ``gate_verdict.json`` from the manager's
    in-training verdict (``judged_by`` names it), which is what lets a CLI
    run serve as a later run's trunk.

    A trained node runs :func:`train`'s stage body, :func:`_train_stage_body`
    (cleanup CU-10b), with ``CurriculumCallback`` between the entropy decay
    and the stage-entry shaping.  As in :func:`train`, model construction is
    seeded with ``seed`` unless the stage's algorithm block names one
    (decision D-D11), and the node's time from its stage directory to its
    final save is recorded as ``run.duration_seconds`` in its
    ``stage_config.json`` (D-A15); ``curriculum_results.csv`` records the
    time ``learn()`` took.  A Ctrl-C saves the node and records its
    duration, records no verdict for it and stops the curriculum.

    ``label`` (``--label``) is recorded in every trained node's ``run``
    block beside its ``hyperparameters_sha256``.  Reuse carries the ancestor's recorded recipe, not
    this run's: when a reused node's current algorithm block or shaping
    keys differ from the ancestor's ``stage_config.json`` a warning names
    the differing keys and points at ``--retrain-from`` — the edit is
    ignored, never silently applied, and never a refusal.
    """
    from .ancestors import AUTO_TRUNK, AncestorReuseError, find_certified_ancestor, record_ancestor, select_trunk
    from .config import (
        ignored_hyperparameter_edits,
        record_stage_duration,
        refuse_occupied_stage_dir,
        save_stage_config,
    )
    from .curriculum import (
        CurriculumCallback,
        CurriculumManager,
        thresholds_from_configs,
    )
    from .curriculum.gate_schema import gate_config_view
    from .policy_loading import _ensure_sb3
    from .result_bundle import write_gate_verdict
    from .stage_manifest import load_stage_manifest, stage_dirname
    from .task_fingerprint import stage_task_fingerprint

    sb3 = _ensure_sb3()
    model_id = species_cfg.model_id
    plant_identity = current_plant_identity(model_id)

    manifest = load_stage_manifest(model_id)
    advancing = manifest.advancing_stages

    # D-A24 / D-A19: the target and the retrain-from node resolve once,
    # before any directory exists, so a typo is refused before the run has
    # a footprint.  ``chain`` is the walk: the target's ancestors root-first
    # then the target, every one of them advancing.
    target_entry, chain = _resolve_curriculum_target(manifest, target)
    retrain_entry = None
    if retrain_from is not None:
        retrain_entry = _resolve_retrain_from(manifest, retrain_from, chain)
        if trunk_from is None:
            logger.info(
                "retrain_from %r has nothing to cover without trunk_from: every node is trained in this run.",
                retrain_entry.id,
            )

    # Every chain node's warm_start_log_std is checked here, before the run
    # has a footprint and before any node trains, as train() checks its one
    # node before its stage directory exists: a malformed value, or a SAC run
    # whose chain declares the key on a node with an edge, is refused now
    # rather than after the earlier nodes have trained.  A node with an edge
    # that this run trains enters on its parent's handoff under
    # initialize_next_stage, which the check assumes (the stand-in path
    # below; the real one is not known until the parent resolves).  A node
    # reused from trunk_from would not apply the key, but under SAC the key
    # has no meaning on any node, so it is refused there too.
    for chain_entry in chain:
        _warm_start_log_std(
            stage_configs[chain_entry.reference],
            stage=chain_entry.reference,
            algorithm=algorithm,
            task_load_mode="initialize_next_stage",
            parent_id=chain_entry.warm_start_from,
            load_path="<the parent's handoff checkpoint>",
        )
        # The same for each node's [ppo] gain-penalty keys, and, on a node that
        # declares one, the installed SB3's pinned sources, as train() checks
        # them before its stage directory exists.  Like the check above, this
        # runs before the trunk resolves, so a declaring node that trunk_from
        # will cover is checked too: deliberately conservative, since a
        # changed SB3 is a broken install for the option and constraints.txt
        # pins SB3.  No node here resumes in place, so there is no checkpoint
        # record to compare.
        _refuse_invalid_gain_penalty(
            stage_configs[chain_entry.reference], stage=chain_entry.reference, algorithm=algorithm
        )
        _refuse_gain_penalty_before_writing(
            stage_configs[chain_entry.reference],
            stage=chain_entry.reference,
            algorithm=algorithm,
            load_path=None,
            task_load_mode="initialize_next_stage",
        )

    thresholds = thresholds_from_configs(stage_configs)
    manager = CurriculumManager(model_id=model_id, stage_thresholds=thresholds, total_stages=len(advancing))

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if output_dir is not None:
        base_dir = Path(output_dir)
    elif log_dir is None:
        base_dir = model_id.path(REPOSITORY_ROOT / "logs") / f"curriculum_{timestamp}"
    else:
        base_dir = Path(log_dir)
    base_dir.mkdir(parents=True, exist_ok=True)

    from .plant_contract import write_plant_identity

    write_plant_identity(base_dir / "plant_identity.json", plant_identity)

    # D-A25: ``--trunk-from auto`` picks the trunk among this run's siblings
    # (the runs beside ``base_dir``): the one whose certified ancestors cover
    # the most of the chain root-first under the §4.2 rule, the greatest
    # directory name on a tie (the newest timestamp id).
    # Printed in full; a run it refuses is named with the rule that refused it.
    if isinstance(trunk_from, str) and trunk_from == AUTO_TRUNK:
        selection = select_trunk(
            base_dir.resolve().parent,
            model_id=model_id,
            chain=chain,
            stage_configs=stage_configs,
            plant_identity=plant_identity,
            exclude=(base_dir,),
            retrain_from=retrain_entry,
            algorithm=algorithm,
        )
        trunk_from = selection.run_dir
        if trunk_from is None and retrain_entry is not None:
            logger.info(
                "retrain_from %r has nothing to cover: no sibling run covers the chain, every node is trained in this run.",
                retrain_entry.id,
            )

    logger.info("=" * 60)
    logger.info(
        "Starting automated curriculum training (target %r, its chain in manifest order): %s",
        target_entry.id,
        " -> ".join(entry.id for entry in chain),
    )
    logger.info("Base directory: %s", base_dir)
    logger.info("=" * 60)

    # Nodes with a certified handoff, by id: trained here and passed, or
    # reused from ``trunk_from``.  Each node resolves its parent from this
    # map through its edge; nothing is carried from one iteration to the next.
    resolved: dict[str, _ResolvedNode] = {}

    for entry in manifest.stages:
        if entry not in chain and entry in advancing:
            # D-A24: an advancing node off the target's chain — after a
            # locomote-only target on every committed manifest — is not walked.
            logger.info(
                "Skipping advancing stage %r (position %d/%d): it is not on the chain of this run's target %r (%s).",
                entry.id,
                entry.position,
                len(manifest.stages),
                target_entry.id,
                " -> ".join(node.id for node in chain),
            )
            continue
        if entry not in chain:
            gate_kind = stage_configs.get(entry.reference, {}).get("curriculum_kwargs", {}).get("gate_kind")
            logger.warning(
                "Skipping non-advancing stage %r (position %d/%d, gate_kind %s): the automated "
                "curriculum trains only the manifest's advancing stages, and the next stage "
                "enters on the previous ADVANCING stage's checkpoint. Train it on its own with "
                "`train --stage %s`.",
                entry.id,
                entry.position,
                len(manifest.stages),
                gate_kind,
                entry.id,
            )
            continue
        stage = entry.reference
        config = stage_configs[stage]
        cur_kwargs = config.get("curriculum_kwargs", {})
        total_timesteps = cur_kwargs.get("timesteps", 500000)
        parent = manifest.parent_of(stage)

        logger.info("=" * 60)
        logger.info("Model: %s", model_display_name(model_id))
        logger.info(
            "Curriculum stage %s (%s, position %d/%d): %s",
            stage,
            entry.id,
            entry.position,
            len(manifest.stages),
            stage_display_name(stage, config["name"]),
        )
        logger.info("Description: %s", config["description"])
        logger.info("Timesteps: %s", f"{total_timesteps:,}")
        logger.info("=" * 60)

        # With the command section of a live stage's [commands], as train() derives it.
        task_fingerprint = stage_task_fingerprint(model_id, stage, stage_config=config, plant_identity=plant_identity)

        # The parent resolves first, for a reused node as much as a trained
        # one: a node is satisfied — by a checkpoint from anywhere — only on
        # top of its declared parent's certified checkpoint.
        if parent is not None and parent.id not in resolved:
            logger.warning(
                "Skipping %r: its declared parent %r has no certified checkpoint in this run or "
                "--trunk-from; not training it from scratch. Stopping the curriculum here — every "
                "later advancing node's chain runs through it.",
                entry.id,
                parent.id,
            )
            break
        parent_node = resolved[parent.id] if parent is not None else None

        # D-A19: the retrain-from node and its descendants never consult the
        # trunk; the certified ancestors strictly above it still do.
        retrain_covers = retrain_entry is not None and (
            entry == retrain_entry or retrain_entry in manifest.ancestors(entry.id)
        )

        if trunk_from is not None and retrain_covers:
            logger.info(
                "Not reusing %r from --trunk-from %s: --retrain-from %r covers it. Training it here.",
                entry.id,
                trunk_from,
                retrain_entry.id if retrain_entry is not None else None,
            )
        elif trunk_from is not None and entry is target_entry:
            logger.info(
                "Not reusing %r from --trunk-from %s: it is this run's target, and the target is always "
                "trained here (an earlier run's certified %r is that run's deliverable).",
                entry.id,
                trunk_from,
                entry.id,
            )
        elif trunk_from is not None and parent_node is not None and parent_node.run_id is None:
            logger.info(
                "Not reusing %r from --trunk-from %s: its parent %r was trained in this run, and no earlier "
                "run's checkpoint descends from a checkpoint this run produced. Training it here.",
                entry.id,
                trunk_from,
                parent.id if parent is not None else None,
            )
        elif trunk_from is not None:
            # Reuse before training: a certified ancestor satisfies the node
            # outright.  Every refusal is logged with its reason and the
            # node is trained here instead — never silently either way.
            try:
                # ``trunk_from`` is another run by construction (the CLI
                # never passes this run's own directory), so a node it
                # only reused is followed to the run that certified it
                # (D-A23); the notebook, which tries its own RUN_DIR first,
                # must not opt in for that candidate.
                ancestor = find_certified_ancestor(
                    trunk_from,
                    model_id=model_id,
                    entry=entry,
                    current_task_sha256=task_fingerprint.get("task_sha256"),
                    plant_identity=plant_identity,
                    parent_model_sha256=parent_node.model_sha256 if parent_node is not None else None,
                    follow_records=True,
                    # D-A22 (rule 7): the block this run would judge the node
                    # under; the candidate's verdict must have been judged
                    # under the same gate.
                    current_gate_config=cur_kwargs,
                )
            except AncestorReuseError as exc:
                logger.warning(
                    "Not reusing %r from --trunk-from %s: %s. Training it in this run instead.",
                    entry.id,
                    trunk_from,
                    exc,
                )
            else:
                # D-A21: reuse carries the ancestor's recipe.  An edit to
                # this node's algorithm block or shaping keys since the
                # ancestor was trained is ignored — say so, and say how to
                # train it here instead.
                ignored_edits = ignored_hyperparameter_edits(config, algorithm, ancestor.stage_dir)
                if ignored_edits:
                    logger.warning(
                        "Reusing certified %r from run %s ignores this run's hyperparameter edit: %s differ "
                        "from the ancestor's recorded stage_config.json, and reuse trains nothing. "
                        "Pass --retrain-from %s to train %r here under the edited configuration.",
                        entry.id,
                        ancestor.run_id,
                        ", ".join(ignored_edits),
                        entry.id,
                        entry.id,
                    )
                record_ancestor(base_dir, ancestor)
                resolved[entry.id] = _ResolvedNode(
                    model_stem=ancestor.model_stem,
                    vecnorm_path=str(ancestor.normalization_path),
                    stage_dir=ancestor.stage_dir,
                    run_id=ancestor.run_id,
                    model_sha256=ancestor.model_sha256,
                )
                logger.info(
                    "Reusing certified %r from run %s: %s (%s) with VecNormalize: %s",
                    entry.id,
                    ancestor.run_id,
                    ancestor.handoff_name,
                    ancestor.model_stem,
                    ancestor.normalization_path,
                )
                # The manager judges by integer stage: a reused non-final
                # node advances it exactly once so the next node is judged
                # against its own thresholds.
                if not manager.is_final_stage:
                    manager.advance()
                    logger.info("Auto-advanced to stage %d", manager.current_stage)
                continue

        # D-A15: the node is trained here, and its duration runs from here to its final save.
        node_start = time.monotonic()
        load_path = parent_node.model_stem if parent_node is not None else None
        parent_vecnorm_path = parent_node.vecnorm_path if parent_node is not None else None
        if parent_node is not None:
            _warn_on_heading_probe_handoff(parent_node.stage_dir, stage=entry.id)
        # The warm-start drop's record (a phase parent into a node without [ppo] critic_phase), or its refusal,
        # before the node's stage directory exists.
        warm_start_record = _warm_start_record(
            base_dir / stage_dirname(model_id, stage),
            critic_phase_dropped=_critic_phase_drop_record(
                config,
                stage=stage,
                algorithm=algorithm,
                task_load_mode="initialize_next_stage",
                parent_id=entry.warm_start_from,
                load_path=load_path,
            ),
            # The node's warm_start_log_std, when its entry sets one (the body applies it).
            log_std=_warm_start_log_std(
                config,
                stage=stage,
                algorithm=algorithm,
                task_load_mode="initialize_next_stage",
                parent_id=entry.warm_start_from,
                load_path=load_path,
            ),
            task_load_mode="initialize_next_stage",
            load_path=load_path,
        )

        stage_dir = base_dir / stage_dirname(model_id, stage)
        # D-A20: the curriculum has no resume mode, so a stage directory
        # that already records a stage is never written into.  The mode
        # passed is the one recorded below (a root loads nothing).
        refuse_occupied_stage_dir(stage_dir, task_load_mode="initialize_next_stage" if load_path else None)
        stage_dir.mkdir(exist_ok=True)
        model_dir = stage_dir / "models"
        model_dir.mkdir(exist_ok=True)

        save_stage_config(
            stage_dir,
            stage,
            config,
            algorithm.upper(),
            extra={
                "seed": seed,
                "n_envs": n_envs,
                "timesteps": total_timesteps,
                "eval_freq": eval_freq,
                "evaluation_seed": in_training_evaluation_seed(config, seed),
                **warm_start_record,
            },
            env_class=species_cfg.env_class,
            model_id=model_id,
            plant_identity=plant_identity,
            task_fingerprint=task_fingerprint,
            # The parent's handoff checkpoint this node enters on (review
            # RP4); a root, loading nothing, records no lineage keys, and
            # parent_run_id is written only for a parent reused from
            # another run.
            load_path=load_path,
            load_mode="initialize_next_stage" if load_path else None,
            parent_run_id=parent_node.run_id if parent_node is not None else None,
            label=label,
        )

        # The previous node's result, environments and callbacks still hold its
        # model (with SAC's replay buffer): released here, before this node
        # builds its own, so two nodes' models are never held through learn().
        trained = train_env = eval_env = eval_callback = curriculum_cb = None
        trained = _train_stage_body(
            sb3,
            species_cfg,
            stage_configs,
            stage,
            log_path=stage_dir,
            model_dir=model_dir,
            total_timesteps=total_timesteps,
            n_envs=n_envs,
            seed=seed,
            eval_freq=eval_freq,
            save_freq=save_freq,
            use_subproc=use_subproc,
            verbose=verbose,
            algorithm=algorithm,
            use_tensorboard=use_tensorboard,
            plant_identity=plant_identity,
            task_fingerprint=task_fingerprint,
            # A node with an edge enters on its parent's promoted checkpoint —
            # the same initialize_next_stage boundary recorded above; a root
            # gets no shaping.
            parent_id=entry.warm_start_from,
            load_path=load_path,
            # Inside the curriculum loop, load_path is only ever the declared
            # parent's promoted checkpoint (resolved through the node's edge
            # above), so every load here crosses a stage/task boundary
            # deliberately and is recorded as lineage.  Stage boundary:
            # obs_rms carries, ret_rms resets (the reward distribution changes
            # with the new stage's terms).
            task_load_mode="initialize_next_stage",
            vecnorm_load_path=parent_vecnorm_path,
            # Normally unreachable: _select_handoff_checkpoint only promotes
            # complete pairs, so this fires only when the sidecar vanished
            # afterwards (e.g. a lost mount write).
            allow_fresh_vecnorm=allow_fresh_vecnorm,
            # Called by the body with its eval_env and EvalCallback, after the
            # entropy decay and before the shaping: this node's arguments are
            # evaluated there, where the inline body evaluated them.
            stage_callback=lambda eval_env, eval_callback: CurriculumCallback(
                curriculum_manager=manager,
                eval_env=eval_env,
                eval_freq=eval_freq,
                n_eval_episodes=_eval_episodes_for_stage(config),
                eval_callback=eval_callback,
                supplementary_episodes=cur_kwargs.get("supplementary_episodes", 10),
                # The horizon eval_env runs: this run's (possibly overridden)
                # stage config, not the TOML the manager re-reads.
                eval_horizon=int(config.get("env_kwargs", {}).get("max_episode_steps", 1000)),
                success_keys=species_cfg.success_keys,
            ),
            # A Ctrl-C ends the node: it is saved, records no verdict, and stops the curriculum.
            save_on_interrupt=True,
            announce=False,
        )
        train_env, eval_env, eval_callback = trained.train_env, trained.eval_env, trained.eval_callback
        curriculum_cb, final_path, interrupted = trained.stage_callback, trained.final_path, trained.interrupted
        actual_timesteps = trained.actual_timesteps
        # learn() alone: curriculum_results.csv's training_duration_seconds.
        stage_duration = trained.learn_seconds
        # The node's whole time, recorded at its final save as train() records it (D-A15).
        record_stage_duration(stage_dir, time.monotonic() - node_start)

        # Prefer loading the risk-adjusted robust_best_model (highest
        # mean - std eval, saved by RobustBestModelCallback), then SB3's
        # mean-reward best_model, then the final checkpoint — each with
        # its matched VecNormalize so obs normalization matches the
        # policy weights.
        handoff_stem = str(final_path)
        handoff_vecnorm = str(final_path) + "_vecnorm.pkl"
        handoff = _select_handoff_checkpoint(model_dir)
        if handoff is not None:
            candidate, handoff_stem, handoff_vecnorm = handoff
            logger.info(
                "Next stage will load %s (%s) with VecNormalize: %s",
                candidate,
                handoff_stem,
                handoff_vecnorm,
            )

        # The per-node verdict record (decision D-A5): the manager's
        # in-training decision, hash-bound to the handoff pair, which is
        # what lets this run serve as a later run's --trunk-from.  Never
        # raises: a lost verdict file must not cost the run its results
        # (the node can be re-judged by generate_stage_artifacts).
        #
        # An INTERRUPTED node gets no verdict at all: a Ctrl-C partway
        # through the budget is not a gate failure, and a FAILED record
        # would read as one to every later --trunk-from.  Absence never
        # reads as a pass, so the node stays exactly what it is — unjudged
        # until it is resumed or re-judged.
        passed = bool(curriculum_cb.ready_to_advance) and not interrupted
        verdict_failures = [] if passed else ["stage budget exhausted without meeting advancement thresholds"]
        verdict_judged_by = CURRICULUM_MANAGER_JUDGED_BY
        verdict_stage_result: "dict[str, Any] | None" = None
        if not interrupted and cur_kwargs.get("gate_kind") in FLOOR_TRUTH_STANCE_GATE_KINDS:
            # The manager refuses hold_quality/v2 and the six-heading
            # certificate in-training, so the node is judged here instead,
            # after its budget: the floor-truth report (the certificate's six
            # panels for the heading kind) on the handoff pair, judged by
            # evaluate_stage_gate (D-D23, D-D32).
            passed, verdict_failures, verdict_stage_result = _post_training_stance_verdict(
                model_id, stage, config, stage_dir=stage_dir, model_dir=model_dir
            )
            verdict_judged_by = (
                STANCE_HEADING_POST_TRAINING_JUDGED_BY
                if cur_kwargs.get("gate_kind") == STANCE_HEADING_GATE_KIND
                else STANCE_V2_POST_TRAINING_JUDGED_BY
            )
        if not interrupted and cur_kwargs.get("gate_kind") == COMMAND_TRACKING_GATE_KIND:
            # The manager refuses command_tracking/v1 in-training too (D-D61):
            # the command panel on the handoff the gated statistic chose,
            # judged by evaluate_stage_gate.  Its own statement, not an elif
            # of the hold branch: the kinds are disjoint.
            passed, verdict_failures, verdict_stage_result = _post_training_command_verdict(
                model_id, stage, config, stage_dir=stage_dir, model_dir=model_dir
            )
            verdict_judged_by = COMMAND_TRACKING_POST_TRAINING_JUDGED_BY
        if interrupted:
            logger.warning(
                "Stage %s was interrupted before its budget ran out; no gate verdict recorded "
                "(resume it, or re-judge it with generate_stage_artifacts, before reusing it).",
                stage,
            )
        else:
            try:
                write_gate_verdict(
                    stage_dir,
                    model_id=model_id,
                    stage=stage,
                    stage_id=entry.id,
                    gate_kind=cur_kwargs.get("gate_kind"),
                    gate_schema_version=cur_kwargs.get("gate_schema_version"),
                    passed=passed,
                    failures=verdict_failures,
                    task_sha256=task_fingerprint.get("task_sha256"),
                    judged_by=verdict_judged_by,
                    checkpoint=Path(handoff_stem + ".zip"),
                    normalization=Path(handoff_vecnorm),
                    # D-A22: the manager judged under this run's block.
                    gate_config=gate_config_view(cur_kwargs),
                    stage_result=verdict_stage_result,
                )
            except Exception:  # noqa: BLE001 - the verdict file must never sink the run
                logger.warning("Stage %s gate verdict could not be recorded", stage, exc_info=True)
        # Only a node that passed feeds anything forward (the 2026-08-23
        # lineage rule): a failed node's children find no parent and stop.
        if passed:
            resolved[entry.id] = _ResolvedNode(
                model_stem=handoff_stem,
                vecnorm_path=handoff_vecnorm,
                stage_dir=stage_dir,
                run_id=None,
            )

        train_env.close()
        eval_env.close()

        # Record stage result to CSV
        _record_stage_result(
            model_id,
            algorithm,
            timestamp,
            base_dir,
            stage,
            config,
            cur_kwargs,
            eval_callback,
            stage_dir,
            seed,
            n_envs,
            actual_timesteps,
            curriculum_cb,
            training_duration_seconds=stage_duration,
            plant_identity=plant_identity,
            # A floor-truth hold or command-tracking node's verdict is the
            # post-training judgement above, not the manager's (which refuses
            # the kind); the row records it.
            stage_passed=passed if cur_kwargs.get("gate_kind") in POST_TRAINING_JUDGED_GATE_KINDS else None,
            stance_result=(
                verdict_stage_result if cur_kwargs.get("gate_kind") in POST_TRAINING_JUDGED_GATE_KINDS else None
            ),
        )

        if interrupted:
            break

        # The manager is keyed over the full advancing ladder and advances
        # once per node that passed, so the next chain node is judged
        # against its own thresholds; it is never advanced past the target
        # (D-A24: a locomote-only target leaves it mid-ladder, which is fine —
        # nothing after the target is walked).
        if passed and entry is not target_entry and not manager.is_final_stage:
            manager.advance()
            logger.info("Auto-advanced to stage %d", manager.current_stage)
        elif not passed and entry is not target_entry:
            logger.warning(
                "Stage %s timestep budget exhausted without meeting advancement "
                "thresholds. Stopping curriculum — advancing with a weak policy "
                "causes catastrophic forgetting.",
                stage,
            )
            break

    logger.info("=" * 60)
    logger.info("Curriculum training complete!")
    logger.info("Results directory: %s", base_dir)
    logger.info("=" * 60)


def _record_stage_result(
    model_id: ModelId,
    algorithm,
    timestamp,
    base_dir,
    stage,
    config,
    cur_kwargs,
    eval_callback,
    stage_dir,
    seed,
    n_envs,
    total_timesteps,
    curriculum_cb,
    training_duration_seconds: float | None = None,
    plant_identity: PlantIdentity | None = None,
    stage_passed: bool | None = None,
    stance_result: Mapping[str, Any] | None = None,
):
    """Record stage hyperparameters and outcome to CSV.

    ``stage_passed`` overrides the manager's ``ready_to_advance`` as the
    recorded outcome -- a ``hold_quality/v2`` or six-heading certificate
    node is judged after training, not by the manager -- and
    ``stance_result`` is that judgement's ``stage_result`` (its clean count
    and bound; the certificate's grouped ones; a ``command_tracking/v1``
    node's family counts and bounds, decision D-D61).
    """
    import numpy as _np

    from .config import append_stage_result_csv

    algo_prefix = "sac" if algorithm == "sac" else "ppo"
    algo_key = f"{algo_prefix}_kwargs"
    algo_kwargs = config[algo_key]
    env_kwargs = config["env_kwargs"]

    best_mean_reward: float | str = eval_callback.best_mean_reward
    best_mean_episode_length: float | str = ""
    last_mean_reward: float | str = ""
    last_mean_episode_length: float | str = ""
    eval_npz = stage_dir / "evaluations.npz"
    if eval_npz.exists():
        eval_data = _np.load(str(eval_npz))
        eval_rewards = eval_data["results"]
        eval_lengths = eval_data["ep_lengths"]
        mean_rewards_per_eval = eval_rewards.mean(axis=1)
        best_idx = int(mean_rewards_per_eval.argmax())
        best_mean_reward = round(float(mean_rewards_per_eval[best_idx]), 2)
        best_mean_episode_length = round(float(eval_lengths[best_idx].mean()), 1)
        # Last eval as "final" metrics
        last_mean_reward = round(float(mean_rewards_per_eval[-1]), 2)
        last_mean_episode_length = round(float(eval_lengths[-1].mean()), 1)

    net_arch_val = algo_kwargs.get("policy_kwargs", {}).get("net_arch", "")
    if isinstance(net_arch_val, (list, tuple)):
        net_arch_str = str(list(net_arch_val))
    else:
        net_arch_str = str(net_arch_val) if net_arch_val else ""

    # Use canonical column names matching CSV_METRIC_COLUMNS and the prefixed
    # <algo>_* / env_* hyperparameter columns of build_results_csv_rows.
    result_row: dict = {
        **model_id.record(),
        "algorithm": algorithm.upper(),
        "run_date": timestamp,
        "run_dir": base_dir.name,
        "stage": stage,
        "stage_name": config["name"],
        "seed": seed,
        "n_envs": n_envs,
        # Prefixed hyperparameters (the <algo>_* / env_* columns)
        f"{algo_prefix}_learning_rate": algo_kwargs.get("learning_rate", ""),
        f"{algo_prefix}_batch_size": algo_kwargs.get("batch_size", ""),
        f"{algo_prefix}_gamma": algo_kwargs.get("gamma", ""),
        f"{algo_prefix}_net_arch": net_arch_str,
        "env_alive_bonus": env_kwargs.get("alive_bonus", ""),
        "env_energy_penalty_weight": env_kwargs.get("energy_penalty_weight", ""),
        "env_forward_vel_weight": env_kwargs.get("forward_vel_weight", ""),
        "env_posture_weight": env_kwargs.get("posture_weight", ""),
        # Canonical metric columns
        "best_mean_reward": best_mean_reward,
        "best_mean_episode_length": best_mean_episode_length,
        "last_mean_reward": last_mean_reward,
        "last_mean_episode_length": last_mean_episode_length,
        "training_duration_seconds": (
            round(training_duration_seconds, 1) if training_duration_seconds is not None else ""
        ),
        "reward_threshold": cur_kwargs.get("min_avg_reward", ""),
        "ep_length_threshold": cur_kwargs.get("min_avg_episode_length", ""),
        "forward_vel_threshold": cur_kwargs.get("min_avg_forward_vel", ""),
        # hold_quality/v1. A hold-gated stage otherwise records only its
        # reward rail, which reads as though reward were the gate.
        "gate_kind": cur_kwargs.get("gate_kind", ""),
        "full_horizon_fraction_threshold": cur_kwargs.get("min_full_horizon_fraction", ""),
        "unsupported_duty_ceiling": cur_kwargs.get("max_unsupported_duty", ""),
        "unsupported_duty_ucb_ceiling": cur_kwargs.get("max_unsupported_duty_ucb", ""),
        "stage_passed": (
            stage_passed
            if stage_passed is not None
            else bool(curriculum_cb is not None and curriculum_cb.ready_to_advance)
        ),
    }
    if cur_kwargs.get("gate_kind") == STANCE_GATE_V2_KIND:
        # hold_quality/v2: the certifying bar, its panel size, and what the
        # post-training judgement measured -- the same columns
        # reporting.csv_output adds to a v2 row, and only on one.
        judged = stance_result or {}
        result_row.update(
            {
                "clean_stance_lcb_threshold": cur_kwargs.get("min_clean_stance_lcb", ""),
                "stance_eval_episodes": cur_kwargs.get("min_eval_episodes", ""),
                "stance_clean_count": judged.get("stance_clean_count", ""),
                "stance_clean_lcb": judged.get("stance_clean_lcb", ""),
            }
        )
    elif cur_kwargs.get("gate_kind") == STANCE_HEADING_GATE_KIND:
        # The six-heading certificate (D-D32): the same bar and panel size, and
        # the grouped count and bound -- reporting.csv_output's heading columns.
        judged = stance_result or {}
        result_row.update(
            {
                "clean_stance_lcb_threshold": cur_kwargs.get("min_clean_stance_lcb", ""),
                "stance_eval_episodes": cur_kwargs.get("min_eval_episodes", ""),
                "stance_heading_clean_seeds": judged.get("stance_heading_clean_seeds", ""),
                "stance_heading_clean_seed_lcb": judged.get("stance_heading_clean_seed_lcb", ""),
            }
        )
    elif cur_kwargs.get("gate_kind") == COMMAND_TRACKING_GATE_KIND:
        # command_tracking/v1 (D-D61): the profile, each family's counts and
        # bounds -- reporting.csv_output's command columns, on such a row only.
        from .reporting.csv_output import command_tracking_columns

        result_row.update(command_tracking_columns(cur_kwargs, stance_result or {}))
    if plant_identity is not None:
        result_row.update({f"plant_{key}": value for key, value in plant_identity.to_dict().items()})
    append_stage_result_csv(base_dir / "curriculum_results.csv", result_row)
    logger.info(
        "Stage %d result appended to: %s",
        stage,
        base_dir / "curriculum_results.csv",
    )


# ── Backward-compatible re-exports ──────────────────────────────────────
# These were extracted to dedicated modules but are re-exported here so
# existing ``from environments.shared.train_base import ...`` continues
# to work without changes.

from . import policy_loading as _policy_loading  # noqa: E402
from .cli import _apply_overrides, _cast_value, main  # noqa: E402, F401
from .evaluation import eval_policy  # noqa: E402

# Moved to policy_loading (cleanup CU-8b) and bound here for importers that
# predate the move. Assignments, not imports: this module's own functions
# import the names from policy_loading at call time, so one patch there
# reaches them, and a module-level import of the same names would make each
# of those a redefinition that ruff's F811 autofix deletes.
_ensure_sb3 = _policy_loading._ensure_sb3
_resolve_vecnorm_sidecar = _policy_loading._resolve_vecnorm_sidecar
_PERIODIC_CHECKPOINT_RE = _policy_loading._PERIODIC_CHECKPOINT_RE

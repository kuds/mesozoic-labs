"""The handoff a stage chooses by its gated statistic, never by reward (decisions D-D61, D-D80).

Training saves up to three checkpoints a stage could hand on: the
risk-adjusted ``robust_best_model``, SB3's mean-reward ``best_model`` and the
final pair, the first two ranked on the in-training evaluation's reward.  The
reward is not what a stage's gate certifies, so a stage whose gate is judged
after training on a panel of its own chooses among them by that gate's
statistic instead:

* ``command_tracking/v1`` (the locomote stage, D-D61):
  ``command_tracking_report.choose_command_handoff``;
* ``hold_quality_heading/v1`` (the six-heading hold certificate, D-D80):
  :func:`choose_stance_heading_handoff`;
* ``recover_quality/v1`` (the pushed recovery panel, D-D80):
  :func:`choose_recovery_handoff`.

Each complete candidate (:func:`handoff_candidates`) is rolled on a SELECTION
panel planned from ``constants.HANDOFF_SELECTION_SEED_START`` (2042), the
certification panel's size, whose seeds are checked disjoint from the
certification panel's, judged by the gate and ranked by the kind's
selection key (``command_tracking_gate.handoff_selection_key``,
``stance_heading_gate.handoff_selection_key``, :func:`recovery_selection_key`:
passed first, then the certifying bound; ties keep
the candidate order, so a tie hands on what the reward rule did).  The hold
and recover choosers roll candidates that are one policy once
(``robust_best_model`` and ``best_model`` are often the same checkpoint, saved
twice) and choose without a panel when every candidate is one policy; the
locomote stage's chooser rolls each candidate.  The choice is written to
``models/handoff_choice.json`` (``curriculum.checkpoints.write_handoff_choice``),
which ``select_handoff_checkpoint`` honours, so every reader of the handoff
follows it; the chosen pair is then certified on the certification panel,
whose draws played no part in the choice.  Choosing and certifying on one
panel would certify the best of three draws on the same seeds.

The judge (``reporting.gates``) refuses a stage of these kinds whose choice is
absent, was made under another gate, task or (recover) frozen resolution,
names another pair than the handoff, no longer ranks exactly the stage's
pairs, or was made on seeds the certificate shares.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from ..constants import HANDOFF_SELECTION_SEED_START, PUBLICATION_SEED_START
from ..curriculum.checkpoints import REWARD_HANDOFF_NAMES
from ..curriculum.command_tracking_gate import COMMAND_TRACKING_GATE_KIND
from ..curriculum.recovery_gate import RECOVERY_GATE_KIND
from ..curriculum.stance_heading_gate import STANCE_HEADING_GATE_KIND
from ..model_id import ModelId

logger = logging.getLogger(__name__)

#: The reward-chosen handoff names a choice considers, in ``select_handoff_checkpoint``'s order; the stage's
#: final pair follows them.
HANDOFF_CANDIDATE_NAMES: tuple[str, ...] = REWARD_HANDOFF_NAMES
#: The gate kinds whose stage hands on the checkpoint its gated statistic chooses (D-D61, D-D80).
HANDOFF_CHOICE_GATE_KINDS: frozenset[str] = frozenset(
    {COMMAND_TRACKING_GATE_KIND, STANCE_HEADING_GATE_KIND, RECOVERY_GATE_KIND}
)
#: The chooser each kind's judge names when a stage has no valid choice.
CHOOSER_NAMES: dict[str, str] = {
    COMMAND_TRACKING_GATE_KIND: "reporting.command_tracking_report.choose_command_handoff",
    STANCE_HEADING_GATE_KIND: "reporting.handoff_choice.choose_stance_heading_handoff",
    RECOVERY_GATE_KIND: "reporting.handoff_choice.choose_recovery_handoff",
}


#: The note of a choice among a single distinct pair, which is chosen without rolling a selection panel.
ONLY_PAIR_NOTE = "the stage's only distinct candidate pair: chosen without a selection panel"


class HandoffChoiceError(RuntimeError):
    """No handoff can be chosen for a reason the caller should see (an ``Exception``, never a SystemExit)."""


def shared_panel_seeds(selection: Sequence[Any], certification: Sequence[Any]) -> list[int]:
    """The seeds a handoff choice's selection panel and a certification panel share, ascending (empty: disjoint)."""
    return sorted(set(int(seed) for seed in selection) & set(int(seed) for seed in certification))


def handoff_candidates(model_dir: "str | Path", final_stem: "str | Path | None" = None) -> list[tuple[str, str, str]]:
    """The complete pairs a handoff choice ranks: ``robust_best_model``, ``best_model``, then the final pair.

    Each ``(name, stem, vecnorm path)``, only when both its ``.zip`` and its
    ``_vecnorm.pkl`` exist; *final_stem* is the final checkpoint's stem
    (``models/<stage_label>_final``), skipped when ``None``.
    """
    directory = Path(model_dir)
    stems = [directory / name for name in HANDOFF_CANDIDATE_NAMES]
    if final_stem is not None:
        stems.append(Path(final_stem))
    candidates: list[tuple[str, str, str]] = []
    for stem in stems:
        if stem.parent.resolve() != directory.resolve():
            raise ValueError(f"the candidate {stem} is not in {directory}; a handoff is a pair in the stage's models/")
        zip_path, vecnorm_path = Path(f"{stem}.zip"), Path(f"{stem}_vecnorm.pkl")
        if zip_path.is_file() and vecnorm_path.is_file() and stem.name not in {name for name, _, _ in candidates}:
            candidates.append((stem.name, str(stem), str(vecnorm_path)))
    return candidates


def _pair_record(model_path: str | None, vecnorm_path: str | None) -> dict[str, Any]:
    from ..result_bundle.hashing import sha256_file

    return {
        "checkpoint": None if model_path is None else Path(model_path).name,
        "checkpoint_sha256": None if model_path is None else sha256_file(model_path),
        "normalization_sha256": None if vecnorm_path is None else sha256_file(vecnorm_path),
    }


def _pair_content(model_path: "str | Path", vecnorm_path: "str | Path") -> str:
    """A digest of what a pair IS: each archive member's name and bytes, then the normalizer's bytes.

    Two saves of one policy are one pair whatever their file digests say: SB3
    stamps each archive member with the time it was written (2-second DOS
    resolution), so ``robust_best_model.zip`` and ``best_model.zip`` saved
    from one evaluation a few seconds apart differ as files while every member
    is identical.  A file that is not a zip archive is read whole.  Used only
    to roll one pair once; the record keeps the files' own digests.
    """
    import hashlib
    import zipfile

    digest = hashlib.sha256()
    try:
        with zipfile.ZipFile(model_path) as archive:
            for name in sorted(archive.namelist()):
                digest.update(name.encode("utf-8") + b"\0")
                digest.update(hashlib.sha256(archive.read(name)).digest())
    except zipfile.BadZipFile:
        digest.update(b"file\0" + Path(model_path).read_bytes())
    digest.update(b"\0normalization\0" + Path(vecnorm_path).read_bytes())
    return digest.hexdigest()


def _json_ready(value: Any) -> Any:
    """*value* with every non-finite float as ``None`` (the record is strict JSON)."""
    if isinstance(value, Mapping):
        return {key: _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _rank(
    candidates: Sequence[tuple[str, str, str]],
    score: Callable[[str, str, str], tuple[dict[str, Any], tuple[float, ...]]],
    *,
    stage: "int | str",
) -> tuple[list[dict[str, Any]], dict[str, Any], tuple[float, ...]]:
    """``(scored, winner, key)``: every candidate's entry and the one that ranks first.

    *score(name, stem, vecnorm)* returns the candidate's recorded numbers and
    its key; one that raises is recorded with its error and ranks last.  A
    candidate whose pair is an earlier candidate's (:func:`_pair_content`:
    the same archive members and normalizer, whatever the files' save
    times) is not scored again: it carries that candidate's numbers and
    ``same_pair_as``.
    The first candidate in order wins a tie.  When every candidate is one
    pair (a stage whose only complete pair is its final one, with no
    evaluation), nothing is scored: that pair is the choice, recorded with
    :data:`ONLY_PAIR_NOTE`.  Raises :class:`HandoffChoiceError` when no
    candidate could be scored.
    """
    entries = [{"name": name, **_pair_record(f"{stem}.zip", vecnorm)} for name, stem, vecnorm in candidates]
    contents = [_pair_content(f"{stem}.zip", vecnorm) for _, stem, vecnorm in candidates]
    if len(set(contents)) == 1:
        for index, entry in enumerate(entries):
            entry.update(passed=None, key=None, note=ONLY_PAIR_NOTE)
            if index:
                entry["same_pair_as"] = entries[0]["name"]
        return entries, entries[0], ()
    scored: list[dict[str, Any]] = []
    ranked: list[tuple[tuple[float, ...], int, str]] = []
    by_pair: dict[str, tuple[str, dict[str, Any], tuple[float, ...]]] = {}
    for index, ((name, stem, vecnorm), entry, pair) in enumerate(zip(candidates, entries, contents)):
        if pair in by_pair:
            first, fields, key = by_pair[pair]
            entry.update(fields, same_pair_as=first)
        else:
            try:
                fields, key = score(name, stem, vecnorm)
            except Exception as exc:  # noqa: BLE001 - one candidate that cannot be scored ranks last, and says why
                logger.warning(
                    "Handoff choice for stage %s: candidate %s could not be scored", stage, name, exc_info=True
                )
                fields, key = {"passed": False, "key": None, "error": f"{type(exc).__name__}: {exc}"}, (-math.inf,)
            by_pair[pair] = (name, fields, key)
            entry.update(fields)
        scored.append(entry)
        ranked.append((key, -index, name))
    if all(entry.get("key") is None for entry in scored):
        raise HandoffChoiceError(
            f"stage {stage}: no candidate's selection panel could be rolled ("
            + "; ".join(f"{entry['name']}: {entry.get('error')}" for entry in scored)
            + "), so no handoff is chosen"
        )
    best_key, _, best_name = max(ranked)
    winner = next(entry for entry in scored if entry["name"] == best_name)
    return scored, winner, best_key


def _record_choice(
    model_dir: "str | Path",
    *,
    model_id: ModelId,
    stage: "int | str",
    stage_config: Mapping[str, Any],
    kind: str,
    rule: str,
    seed_start: int,
    plan: Mapping[str, Any],
    scored: list[dict[str, Any]],
    winner: Mapping[str, Any],
    best_key: tuple[float, ...],
    extra: "Mapping[str, Any] | None" = None,
) -> dict[str, Any]:
    """Write the choice record (schema ``checkpoints.HANDOFF_CHOICE_SCHEMA``) and return it."""
    from ..curriculum.checkpoints import HANDOFF_CHOICE_SCHEMA, write_handoff_choice
    from ..curriculum.gate_schema import gate_config_sha256, gate_config_view
    from ..task_fingerprint import stage_task_fingerprint

    curriculum = stage_config["curriculum_kwargs"]
    record = {
        "schema": HANDOFF_CHOICE_SCHEMA,
        **model_id.record(),
        "stage": stage,
        "gate_kind": kind,
        "gate_sha256": gate_config_sha256(gate_config_view(curriculum)),
        "rule": rule,
        "selection_seed_start": int(seed_start),
        "plan": dict(plan),
        **dict(extra or {}),
        "task_sha256": stage_task_fingerprint(model_id, stage, env_kwargs=dict(stage_config["env_kwargs"]))[
            "task_sha256"
        ],
        "selected": winner["name"],
        "checkpoint_sha256": winner["checkpoint_sha256"],
        "normalization_sha256": winner["normalization_sha256"],
        "candidates": scored,
    }
    record = dict(_json_ready(record))
    write_handoff_choice(model_dir, record)
    logger.info(
        "Handoff chosen by the gated statistic for stage %s: %s (%s; key %s) among %s",
        stage,
        winner["name"],
        rule,
        list(best_key),
        ", ".join(entry["name"] for entry in scored),
    )
    return record


# ── the six-heading hold certificate ─────────────────────────────────────────


def stance_certificate_episodes(curriculum: Mapping[str, Any]) -> int:
    """The six-heading certificate's seeds per heading: ``stance_report_episodes``, else ``min_eval_episodes``.

    The count ``stage_artifacts`` rolls the certificate with, so the
    selection grid ranks candidates on the panel size the gate certifies at.
    """
    from ..curriculum.stance_gate import DEFAULT_MIN_EVAL_EPISODES_STANCE

    declared = int(curriculum.get("min_eval_episodes", DEFAULT_MIN_EVAL_EPISODES_STANCE))
    report = curriculum.get("stance_report_episodes")
    return declared if report is None else int(report)


def stance_selection_plan(curriculum: Mapping[str, Any], *, seed_start: int = HANDOFF_SELECTION_SEED_START) -> dict:
    """The selection grid a ``hold_quality_heading/v1`` choice rolls: its seeds, size, headings and protocol."""
    from ..curriculum.stance_heading_gate import HEADING_GRID_DEG, HEADING_PROTOCOL

    episodes = stance_certificate_episodes(curriculum)
    return {
        "seeds": [int(seed_start) + index for index in range(episodes)],
        "episodes": episodes,
        "heading_grid_deg": list(HEADING_GRID_DEG),
        "protocol": HEADING_PROTOCOL,
    }


def choose_stance_heading_handoff(
    model_id: ModelId,
    stage: "int | str",
    *,
    stage_config: Mapping[str, Any],
    model_dir: "str | Path",
    final_stem: "str | Path | None" = None,
    seed_start: int = HANDOFF_SELECTION_SEED_START,
) -> dict[str, Any] | None:
    """Choose a ``hold_quality_heading/v1`` stage's handoff by the certificate's statistic and record it.

    ``None`` when no candidate is complete.  Every distinct complete
    candidate is rolled on the six-heading selection grid from *seed_start*
    (``reporting.stance_report.roll_stance_heading_grid``: the certificate's
    headings, seeds per heading and statue references, the statue grid
    rolled once and shared), judged by the certificate's own gate and ranked
    by ``curriculum.stance_heading_gate.handoff_selection_key``.  Raises
    :class:`HandoffChoiceError` (writing nothing) when the stage is not of
    the kind, its certificate rolls no episode, the selection seeds meet the
    certification panel's, or no candidate could be rolled.
    """
    from ..curriculum.stance_heading_gate import HANDOFF_SELECTION_RULE, handoff_selection_key
    from .stance_report import roll_stance_heading_grid

    curriculum = stage_config["curriculum_kwargs"]
    if curriculum.get("gate_kind") != STANCE_HEADING_GATE_KIND:
        raise HandoffChoiceError(
            f"stage {stage} declares gate_kind {curriculum.get('gate_kind')!r}, not {STANCE_HEADING_GATE_KIND!r}"
        )
    candidates = handoff_candidates(model_dir, final_stem)
    if not candidates:
        return None
    plan = stance_selection_plan(curriculum, seed_start=seed_start)
    episodes = int(plan["episodes"])
    if episodes < 1:
        raise HandoffChoiceError(
            f"stage {stage} rolls its certificate on {episodes} episodes (stance_report_episodes), so there is no "
            "grid to choose its handoff on"
        )
    certification = [PUBLICATION_SEED_START + index for index in range(episodes)]
    shared = shared_panel_seeds(plan["seeds"], certification)
    if shared:
        raise HandoffChoiceError(
            f"stage {stage}: the selection grid from seed {seed_start} shares {len(shared)} seed(s) with the "
            f"certification panel from seed {PUBLICATION_SEED_START} (first {shared[0]}); a handoff chosen on the "
            "certification draws would certify the best of several, so no handoff is chosen"
        )
    statue_cache: dict[Any, Any] = {}

    def score(name: str, stem: str, vecnorm: str) -> tuple[dict[str, Any], tuple[float, ...]]:
        report, verdict = roll_stance_heading_grid(
            model_id,
            stage,
            stage_config=dict(stage_config),
            model_path=f"{stem}.zip",
            vecnorm_path=vecnorm,
            episodes=episodes,
            seed=seed_start,
            statue_cache=statue_cache,
        )
        if report.get("seeds") != plan["seeds"]:  # the grid rolled is the plan recorded
            raise HandoffChoiceError(f"the selection grid of {name} rolled seeds other than the plan's")
        key = handoff_selection_key(verdict)
        return {
            "passed": verdict.passed,
            "key": list(key),
            "n_seeds": verdict.n_seeds,
            "n_clean_seeds": verdict.n_clean_seeds,
            "clean_seed_lcb": verdict.clean_seed_lcb,
            "headings_passed": [float(yaw) for yaw, heading in verdict.per_heading if heading.passed],
            "failures": list(verdict.failures),
        }, key

    scored, winner, best_key = _rank(candidates, score, stage=stage)
    return _record_choice(
        model_dir,
        model_id=model_id,
        stage=stage,
        stage_config=stage_config,
        kind=STANCE_HEADING_GATE_KIND,
        rule=HANDOFF_SELECTION_RULE,
        seed_start=seed_start,
        plan=plan,
        scored=scored,
        winner=winner,
        best_key=best_key,
    )


# ── the recover gate ─────────────────────────────────────────────────────────

#: The rule a ``recover_quality/v1`` stage's handoff is chosen by (decision D-D80), as the choice record states it:
#: the gate's own verdict and bounds on a selection panel of each candidate, paired against the required nulls
#: rolled on the same seeds, never its reward (:func:`recovery_selection_key`).  Kept here rather than beside the gate
#: in ``curriculum.recovery_gate``, whose source the recovery calibration's measurement records.
RECOVERY_SELECTION_RULE = (
    "passed, then the episode success LCB95, then the smallest paired policy-minus-null success LCB95 "
    "(larger first); ties keep the candidate order"
)


def recovery_selection_key(result: Any) -> tuple[float, ...]:
    """How a candidate checkpoint's recover selection panel ranks for the handoff: by the gated statistic, larger first.

    ``(passed, success_lcb, paired_delta_lcb)`` of a
    ``curriculum.recovery_gate.RecoveryGateResult``: a panel the gate would
    pass before one it would fail, then the certifying success bound, then
    the weakest paired bound against the required nulls (the combined result
    reports the minimum).  A value the panel did not measure (NaN, or no
    paired criterion) ranks below every measured one.  The order is
    :data:`RECOVERY_SELECTION_RULE`.
    """

    def measured(value: float | None) -> float:
        return float(value) if value is not None and math.isfinite(value) else -math.inf

    return (
        1.0 if result.passed else 0.0,
        measured(result.success_lcb),
        measured(result.paired_delta_lcb),
    )


def choose_recovery_handoff(
    model_id: ModelId,
    stage: "int | str",
    *,
    stage_config: Mapping[str, Any],
    model_dir: "str | Path",
    final_stem: "str | Path | None" = None,
    seed_start: int = HANDOFF_SELECTION_SEED_START,
    algorithm: str = "ppo",
) -> dict[str, Any] | None:
    """Choose a ``recover_quality/v1`` stage's handoff by the frozen gate's statistic and record it.

    ``None`` when no candidate is complete.  The stage directory is
    *model_dir*'s parent, whose ``gate_resolution.json`` holds the frozen
    gate.  Every distinct complete candidate, and the comparison family's
    nulls, are rolled on the selection panel from *seed_start*
    (``harnesses.freeze_recovery_gate.roll_recovery_selection``: the frozen
    judge, the frozen panel's size), judged by
    ``curriculum.gate_resolver.evaluate_recovery_selection`` and ranked by
    :func:`recovery_selection_key`.  *algorithm* is the
    stage's (``"ppo"`` or ``"sac"``): the candidates are loaded as it, as the
    certification panel loads the handoff.  The record also binds the frozen
    ``resolution_sha256`` and records the algorithm.  Raises (writing nothing) when
    the stage is not of the kind, its resolution is missing, stale or
    invalid, the selection seeds meet the certification panel's, or no
    candidate could be rolled.
    """
    from ..curriculum.gate_resolver import evaluate_recovery_selection
    from ..harnesses.freeze_recovery_gate import roll_recovery_selection

    curriculum = stage_config["curriculum_kwargs"]
    if curriculum.get("gate_kind") != RECOVERY_GATE_KIND:
        raise HandoffChoiceError(
            f"stage {stage} declares gate_kind {curriculum.get('gate_kind')!r}, not {RECOVERY_GATE_KIND!r}"
        )
    candidates = handoff_candidates(model_dir, final_stem)
    if not candidates:
        return None
    distinct: dict[str, tuple[str, str, str]] = {}
    for name, stem, vecnorm in candidates:
        distinct.setdefault(_pair_content(f"{stem}.zip", vecnorm), (name, f"{stem}.zip", vecnorm))
    # One distinct pair is the choice whatever it scores (_rank): the resolution is still validated and the
    # selection seeds checked, but nothing is rolled.
    selection = roll_recovery_selection(
        Path(model_dir).parent,
        list(distinct.values()) if len(distinct) > 1 else [],
        model_id=model_id,
        stage=stage,
        seed_start=seed_start,
        algorithm=algorithm,
    )

    def score(name: str, stem: str, vecnorm: str) -> tuple[dict[str, Any], tuple[float, ...]]:
        rolled = selection.policies[name]
        if isinstance(rolled, Exception):
            raise rolled
        result = evaluate_recovery_selection(selection.resolution, rolled, selection.nulls)
        key = recovery_selection_key(result)
        return {
            "passed": result.passed,
            "key": list(key),
            "n_episodes": len(rolled),
            "n_successes": sum(1 for outcome in rolled.values() if outcome),
            "success_lcb": result.success_lcb,
            "paired_delta_lcb": result.paired_delta_lcb,
            "failures": list(result.failures),
        }, key

    scored, winner, best_key = _rank(candidates, score, stage=stage)
    return _record_choice(
        model_dir,
        model_id=model_id,
        stage=stage,
        stage_config=stage_config,
        kind=RECOVERY_GATE_KIND,
        rule=RECOVERY_SELECTION_RULE,
        seed_start=seed_start,
        plan={
            "seeds": list(selection.seeds),
            "episodes": len(selection.seeds),
            "required_nulls": list(selection.required_nulls),
            "null_successes": {
                controller: sum(1 for outcome in outcomes.values() if outcome)
                for controller, outcomes in selection.nulls.items()
            },
        },
        scored=scored,
        winner=winner,
        best_key=best_key,
        extra={"resolution_sha256": selection.resolution_sha256, "algorithm": algorithm.lower()},
    )


# ── whether a recorded choice still stands ───────────────────────────────────


def recorded_choice_problem(
    *,
    model_id: ModelId,
    stage: "int | str",
    stage_config: Mapping[str, Any],
    model_dir: "str | Path",
) -> str | None:
    """Why the stage's recorded choice must be made again (``None``: it stands), for the kinds of D-D80.

    It stands when ``models/handoff_choice.json`` is valid
    (``checkpoints.recorded_handoff_choice``), was made under the gate kind,
    gate and task the stage declares now, still ranks exactly the stage's
    pairs (``checkpoints.handoff_choice_candidates_problem``), scored every
    one of them (none recorded with an ``error``), and was made on the
    selection plan the stage would make now (the hold grid's seeds; the
    recover stage's frozen ``resolution_sha256``).
    """
    from ..curriculum.checkpoints import handoff_choice_candidates_problem, recorded_handoff_choice
    from ..curriculum.gate_resolver import require_gate_resolution
    from ..curriculum.gate_schema import gate_config_sha256, gate_config_view
    from ..task_fingerprint import stage_task_fingerprint

    curriculum = stage_config["curriculum_kwargs"]
    kind = curriculum.get("gate_kind")
    choice, problem = recorded_handoff_choice(model_dir)
    if choice is None:
        return problem or "handoff_choice.json is absent"
    if choice.get("gate_kind") != kind or choice.get("gate_sha256") != gate_config_sha256(gate_config_view(curriculum)):
        return "it was made under another gate"
    task = stage_task_fingerprint(model_id, stage, env_kwargs=dict(stage_config["env_kwargs"]))["task_sha256"]
    if choice.get("task_sha256") != task:
        return "it was made on another task"
    stale = handoff_choice_candidates_problem(choice, model_dir)
    if stale is not None:
        return stale
    unscored = [
        entry.get("name") for entry in choice.get("candidates", ()) if isinstance(entry, Mapping) and entry.get("error")
    ]
    if unscored:
        # A candidate whose panel raised (a transient I/O or memory fault) ranked last; roll the choice again rather
        # than keep a ranking that never measured it.
        return f"its selection panel of {', '.join(map(str, unscored))} could not be rolled"
    plan = choice.get("plan")
    seeds = plan.get("seeds") if isinstance(plan, Mapping) else None
    if kind == STANCE_HEADING_GATE_KIND:
        start = choice.get("selection_seed_start")
        if (
            isinstance(start, bool)
            or not isinstance(start, int)
            or seeds != stance_selection_plan(curriculum, seed_start=start)["seeds"]
        ):
            return "its selection grid is not the one the stage's certificate size plans now"
    elif kind == RECOVERY_GATE_KIND:
        stage_dir = Path(model_dir).parent
        resolution = require_gate_resolution(stage_dir, current_task_sha256=task)
        if choice.get("resolution_sha256") != resolution.get("resolution_sha256"):
            return "it was made under another frozen gate resolution"
    return None


def choose_handoff(
    model_id: ModelId,
    stage: "int | str",
    *,
    stage_config: Mapping[str, Any],
    model_dir: "str | Path",
    final_stem: "str | Path | None" = None,
    algorithm: str = "ppo",
) -> dict[str, Any] | None:
    """Choose the handoff of a ``hold_quality_heading/v1`` or ``recover_quality/v1`` stage (D-D80).

    *algorithm* is the stage's; the recover stage loads its candidates as it (the
    hold's loader reads it from each archive).
    """
    kind = stage_config["curriculum_kwargs"].get("gate_kind")
    if kind == STANCE_HEADING_GATE_KIND:
        return choose_stance_heading_handoff(
            model_id, stage, stage_config=stage_config, model_dir=model_dir, final_stem=final_stem
        )
    if kind == RECOVERY_GATE_KIND:
        return choose_recovery_handoff(
            model_id, stage, stage_config=stage_config, model_dir=model_dir, final_stem=final_stem, algorithm=algorithm
        )
    raise HandoffChoiceError(f"stage {stage}'s gate kind {kind!r} does not choose its handoff here")

"""Refusals for a notebook session that re-enters an existing run directory.

The SB3 notebook names its run directory with ``RUN_ID`` (configuration cell):
``""`` keeps the run the storage cell resolved last in the runtime (a fresh
timestamped run on the first pass), a new id starts a fresh run, and an existing
run's id re-enters that run in place.  What the run directory already holds
constrains such a session.  Each check here reads the directory (and the chain
the resolve cell resolved), writes nothing, and raises :class:`ResultBundleError`
naming the way out:

* **A complete bundle is immutable** (``docs/RESULT_BUNDLES.md``).  Once
  ``artifact_manifest.json`` records ``status: "complete"`` the run may be
  re-entered to REUSE its certified nodes in place, never to judge or train a
  node into it: ``reporting.bundles.save_result_bundle`` refuses the next
  bundle write ("certified artifact(s) changed after publication"), and the
  chain loop reaches that write only after the node has trained.
  :func:`refuse_complete_run_session` (the resolve cell) predicts, per chain
  node, what the chain loop will do and refuses the session when any node
  would be judged or trained; :func:`refuse_write_into_complete_run` is the
  one-write form the chain loop (before a node's first write, for what the
  prediction cannot see without the reuse rule), the manual and the resume
  cells call.
* **A root widened on the command line** (``widen_checkpoint --to-stage-dir
  <run>/<stage_dirname(model_id, root)>``; decision D-D14 removed the notebook's
  widen cell) records ``widened_from_run_id`` in its ``stage_config.json`` run
  block and keeps its parent run's ``seed``, while the provenance the storage
  cell mints publishes ``training_seed = SEED`` (decision D-C14):
  :func:`refuse_widened_seed_mismatch` (the storage cell, before
  ``initialize_result_bundle``) refuses another ``SEED``.  Until the chain
  loop has judged that root, a trunk run would satisfy the root from another
  run and bypass it (decision D-C13):
  :func:`refuse_trunk_over_unjudged_widened_root` refuses such a trunk.  The
  resolve cell called it until cleanup ROW-4/6 (2026-10-03); the notebook no
  longer does, because its chain loop now judges a widened root before it
  consults any trunk (decision 6 (b), below), and refuses one widened into a
  run that already holds that root as an ``ancestors/`` record.  It stays
  exported.
* **The trunk a run's ancestor records came through** (cleanup ROW-4/6,
  decision 4 (a)): ``trunk_run.json`` records the trunk a session resolved
  for the run and is fixed once the run holds an ``ancestors/`` record, the
  trunk those records came through when the resolve cell ran before the
  chain loop that recorded them (:mod:`.trunk_record`; the resolve cell
  writes it).
  :func:`refuse_trunk_other_than_recorded` (the RESUME cell calls it before
  it trains) refuses a resume under another trunk than the recorded one, and
  a resume of a node the run holds as such a record.
* **A node this run trained but never judged** (cleanup ROW-4/6, decision
  6 (b)), which the chain loop judges before it consults any trunk:
  :func:`unjudged_stage_dir` names its loop directory (a reader; it refuses
  only a root widened into a run that already holds it as an ``ancestors/``
  record), and :func:`refuse_judging_off_the_resolved_parent` refuses to
  judge it there unless it was trained on the parent this session resolved
  (rule 4 of the reuse rule).
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

from ..config import read_recorded_stage_config
from ..curriculum.gate_schema import RENAMED_ARTIFACT_NAMES, renamed_record_notes
from ..file_io import read_json_object
from ..model_id import ModelId
from ..run_layout import RunLayout, stage_file
from ..stage_manifest import retired_stage_dir_note, stage_dir_candidates, stage_dirname
from .constants import ANCESTOR_RECORD_NAME, ANCESTORS_DIRNAME, DEFAULT_PROVENANCE_NAME, TRUNK_RECORD_NAME
from .errors import ResultBundleError
from .gate_verdict import GATE_VERDICT_FILENAME
from .manifest import read_bundle_status
from .trunk_record import _names_trunk, ancestor_record_ids, read_trunk_record, trunk_from_value

if TYPE_CHECKING:
    from ..stage_manifest import StageEntry

#: The run-block key that marks a stage directory as a root ``widen_checkpoint``
#: wrote (one of ``config.WIDEN_LINEAGE_KEYS``, pinned by
#: ``test_result_bundle_reentry.py``; ``result_schema`` keys its widened-root
#: rules on the same field).
WIDENED_FROM_RUN_ID = "widened_from_run_id"


def _fresh_run_remedy(run_path: Path, fresh_run_id: "str | None") -> str:
    fresh = fresh_run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    return (
        "Nothing has been trained or written. Work in a fresh run instead: in the configuration cell set "
        f'RUN_ID = "{fresh}" (any id no run uses yet; RUN_ID = "" would re-enter this run through this runtime\'s '
        f'_ACTIVE_RUN_ID memo) and TRUNK_FROM = "{run_path.name}", which reuses this run\'s certified nodes '
        "across runs, then run the notebook again from the configuration cell."
    )


def complete_run_writes(
    run_dir: "str | Path",
    *,
    model_id: ModelId,
    chain: "Sequence[StageEntry]",
    target: "StageEntry",
    trunk_dir: "str | Path | None",
) -> tuple[str, ...]:
    """The ids of the *chain* nodes the SB3 notebook's chain loop would judge or train into *run_dir*.

    Read from the directory alone, node by node, without applying the reuse
    rule (``RETRAIN_FROM`` is :func:`refuse_complete_run_session`'s concern):

    * a node whose loop directory ``stage_dirname(model_id, ref)`` holds a
      ``gate_verdict.json`` writes nothing: the loop reuses it in place, or its
      verdict branch raises before any write (a verdict the reuse rule refuses
      is never judged or trained over);
    * a node other than *target* that the run holds only as an
      ``ancestors/<id>/ancestor.json`` record (no stage directory in any layout
      generation) writes nothing when *trunk_dir* is set: the loop re-resolves
      it through the trunk, and ``record_ancestor`` is a no-op for the same
      record and refuses a different one before it writes;
    * every other node — no directory, a directory without a verdict (JUDGE,
      or the interrupted-node refusal the RESUME cell then follows), or the
      target without one, which the loop looks for in this run only — would be
      judged or trained.

    Conservative on purpose: a verdict in a legacy ``stage{N}`` or bare-id
    directory does not count, because the loop judges and trains only the
    ``stage_dirname`` directory.  What this cannot see without applying the
    reuse rule — a trunk that no longer certifies a record-held node, or a
    run's own verdict refused while the trunk's copy is accepted (a record the
    run lacks) — the chain loop refuses with
    :func:`refuse_write_into_complete_run` before that node's first write.
    """
    run_path = Path(run_dir)
    writes: list[str] = []
    for entry in chain:
        if stage_file(
            RunLayout(run_path).stages_dir / stage_dirname(model_id, entry.reference), GATE_VERDICT_FILENAME
        ).is_file():
            continue
        held_as_record = (
            entry.id != target.id
            and trunk_dir is not None
            and (run_path / ANCESTORS_DIRNAME / entry.id / ANCESTOR_RECORD_NAME).is_file()
            and not any(
                (RunLayout(run_path).stages_dir / name).is_dir()
                for name in stage_dir_candidates(model_id, entry.reference)
            )
        )
        if not held_as_record:
            writes.append(entry.id)
    return tuple(writes)


def refuse_complete_run_session(
    run_dir: "str | Path",
    *,
    model_id: ModelId,
    chain: "Sequence[StageEntry]",
    target: "StageEntry",
    retrain_from: "StageEntry | None",
    trunk_dir: "str | Path | None",
    fresh_run_id: "str | None" = None,
) -> None:
    """Refuse a session that would judge or train a node into a run whose bundle is complete.

    Returns without reading anything else when *run_dir* holds no manifest or a
    ``partial`` / ``failed`` one (the writer rebuilds over those, so such a run
    is continued in place).  On a ``complete`` one it raises
    :class:`ResultBundleError` when *retrain_from* is set (every node it covers
    trains, into an occupied directory that D-A20 refuses or into a new one the
    bundle write then refuses) or when :func:`complete_run_writes` names any
    node; a session that only reuses the run's certified nodes passes.  The
    message names the remedy: a fresh ``RUN_ID`` (*fresh_run_id*, else a
    timestamp taken now) with ``TRUNK_FROM`` set to this run.  The SB3
    notebook's storage cell writes nothing into a complete run
    (``initialize_result_bundle`` records no session there), so the end of the
    resolve cell, where this is called, comes before any write.
    """
    if read_bundle_status(run_dir) != "complete":
        return
    run_path = Path(run_dir)
    header = (
        f"This session re-enters run {run_path.name!r} ({run_path}), whose result bundle is complete "
        '(artifact_manifest.json records status "complete"). A complete bundle is immutable: a node judged or '
        'trained into it makes the next bundle write fail ("certified artifact(s) changed after publication") '
        "after the node has trained."
    )
    if retrain_from is not None:
        raise ResultBundleError(
            f"{header} RETRAIN_FROM = {retrain_from.id!r} trains {retrain_from.id!r} and every node below it here, "
            "and a variant is a new run (decisions D-A19, D-A20); keep RETRAIN_FROM in the fresh run. "
            + _fresh_run_remedy(run_path, fresh_run_id)
        )
    nodes = complete_run_writes(run_path, model_id=model_id, chain=chain, target=target, trunk_dir=trunk_dir)
    if nodes:
        raise ResultBundleError(
            f"{header} The chain loop would judge or train {', '.join(repr(node) for node in nodes)} here. "
            + _fresh_run_remedy(run_path, fresh_run_id)
        )


def refuse_pre_rename_run(
    run_dir: "str | Path",
    *,
    model_id: ModelId,
    chain: "Sequence[StageEntry]",
) -> None:
    """Refuse a session that re-enters a run written before decision D-D82 renamed its stage ids.

    For each node of *chain* that has no folder in *run_dir* under any name
    :func:`stage_dir_candidates` gives, a sibling folder named with the
    node's retired id (``01_stance/``, ``02_recovery/``, ``03_locomotion/``,
    or ``ancestors/stance/``) is explained by
    :func:`~environments.shared.stage_manifest.retired_stage_dir_note`.  Any
    such note raises :class:`ResultBundleError`: the run's results are not
    migrated (decision D-D82 (6)), a node judged here would be written
    beside its old folder, and a pre-rename run cannot be a trunk, so the
    remedy is a new run.  A run with no such folder returns silently.
    """
    run_path = Path(run_dir)
    if not run_path.is_dir():
        return
    notes: list[str] = []
    for node in chain:
        if any(
            (RunLayout(run_path).stages_dir / name).is_dir() for name in stage_dir_candidates(model_id, node.reference)
        ):
            continue
        for within in (None, ANCESTORS_DIRNAME):
            note = retired_stage_dir_note(run_path, node.reference, within=within)
            if note is not None and note not in notes:
                notes.append(note)
    if notes:
        raise ResultBundleError(
            f"Run {run_path.name!r} ({run_path}) was written before decision D-D82 renamed its stage ids: "
            + "; ".join(notes)
            + '. Nothing has been trained or written. Start a new run: in the configuration cell set RUN_ID = "" '
            "(or any id no run uses yet) and leave TRUNK_FROM empty; a run from before the rename cannot be a trunk."
        )


def renamed_stage_notes(stage_dir: "str | Path") -> list[str]:
    """Why a stage folder written before decision D-D82's third change is not read; empty when nothing is renamed.

    One note per file in *stage_dir*'s top level named before D-D82 renamed it
    (``gate_schema.RENAMED_ARTIFACT_NAMES``: the hold reports, panels and probe
    reports), then one per renamed ``[curriculum]`` key its recorded
    ``stage_config.json`` sets (``gate_schema.RENAMED_CURRICULUM_KEYS``; the
    record's ``curriculum`` block, or ``curriculum_kwargs`` in an older
    layout), each ``"<folder>/<file>: <one-hop text>"``.  Never raises: a
    missing folder or an unreadable record gives no note.  Shared by
    :func:`refuse_pre_report_rename_run`, the Drive summary and the
    command-line resume (D-D82 as amended 2026-12-10 (R3) (vi)).
    """
    path = Path(stage_dir)
    if not path.is_dir():
        return []
    record = read_recorded_stage_config(path) or {}
    block = record.get("curriculum", record.get("curriculum_kwargs"))
    present = [name for name in RENAMED_ARTIFACT_NAMES if stage_file(path, name).is_file()]
    return [f"{path.name}/{note}" for note in renamed_record_notes(present, block if isinstance(block, dict) else None)]


def refuse_pre_report_rename_run(
    run_dir: "str | Path",
    *,
    model_id: ModelId,
    chain: "Sequence[StageEntry]",
) -> None:
    """Refuse a session that re-enters a run written before decision D-D82 renamed its hold reports and keys.

    The third change of D-D82 renamed the hold report schema ids, the stage
    files that carry them and the ``[curriculum]`` keys that name the hold
    (``gate_schema.RENAMED_REPORT_SCHEMAS``, ``RENAMED_ARTIFACT_NAMES``,
    ``RENAMED_CURRICULUM_KEYS``).  A run started after the second change and
    before the third has its stage folders under the new ids but its hold
    files and recorded keys under the old names: no reader accepts both, so
    a node judged or resumed there would be written beside files nothing
    reads (D-D82 as amended 2026-12-10 (R3) (vi)).  For each node of *chain*,
    every folder :func:`stage_dir_candidates` names in *run_dir* and the
    node's ``ancestors/<id>/`` record are read by :func:`renamed_stage_notes`;
    any note raises :class:`ResultBundleError` naming the remedy, a new run.
    A run with none returns silently.  Called right after
    :func:`refuse_pre_rename_run`.
    """
    run_path = Path(run_dir)
    if not run_path.is_dir():
        return
    notes: list[str] = []
    for node in chain:
        folders = [RunLayout(run_path).stages_dir / name for name in stage_dir_candidates(model_id, node.reference)]
        folders.append(run_path / ANCESTORS_DIRNAME / node.id)
        for folder in folders:
            for note in renamed_stage_notes(folder):
                shown = f"{folder.relative_to(run_path).parent.as_posix()}/{note}".removeprefix("./")
                if shown not in notes:
                    notes.append(shown)
    if notes:
        raise ResultBundleError(
            f"Run {run_path.name!r} ({run_path}) was written before decision D-D82 renamed its hold report files "
            "and [curriculum] keys (its third change, R3): "
            + "; ".join(notes)
            + '. Nothing has been trained or written. Start a new run: in the configuration cell set RUN_ID = "" '
            "(or any id no run uses yet) and leave TRUNK_FROM empty; a run from before the rename cannot be a trunk."
        )


def refuse_write_into_complete_run(
    run_dir: "str | Path",
    *,
    what: str,
    fresh_run_id: "str | None" = None,
) -> None:
    """Refuse one write (*what*: "Resuming 2", "The manual node 'recover'") into a run whose bundle is complete.

    The one-write form of :func:`refuse_complete_run_session`, called right
    before the first write it guards; a run without a manifest, or with a
    ``partial`` / ``failed`` one, passes.
    """
    if read_bundle_status(run_dir) != "complete":
        return
    run_path = Path(run_dir)
    raise ResultBundleError(
        f"{what} would write into run {run_path.name!r} ({run_path}), whose result bundle is complete "
        '(artifact_manifest.json records status "complete"), and a complete bundle is immutable. '
        + _fresh_run_remedy(run_path, fresh_run_id)
    )


def _run_block(stage_dir: Path) -> "dict[str, Any] | None":
    """The ``run`` block of *stage_dir*'s ``stage_config.json``; None when it is absent or unreadable."""
    config = read_recorded_stage_config(stage_dir)
    run = config.get("run") if config is not None else None
    return run if isinstance(run, dict) else None


def refuse_widened_seed_mismatch(run_dir: "str | Path", *, seed: int) -> None:
    """Refuse a *seed* other than the ``run.seed`` a widened root of *run_dir* kept from its parent (D-C14).

    Every stage directory of the run whose run block records
    ``widened_from_run_id`` is checked; a run with none (every fresh run, and
    every run the notebook trained itself) passes, and so does a directory
    that does not exist yet.  Called by the storage cell before
    ``initialize_result_bundle``, so a refused pass writes nothing.  The
    storage cell may have minted the run's ``provenance.json`` on an earlier
    pass, before the root was widened into the run: one that records another
    ``training_seed`` can never publish the widened root whatever *seed* is,
    and is refused with the remedy that works (widen again into a new run id).
    """
    run_path = Path(run_dir)
    if not run_path.is_dir():
        return
    provenance = read_json_object(run_path / DEFAULT_PROVENANCE_NAME) or {}
    minted = provenance.get("training_seed")
    layout = RunLayout(run_path, provenance)
    for stage in sorted(layout.stages_dir.glob("*")):
        if layout.is_report_tree(stage) or not stage.is_dir():
            continue
        run = _run_block(stage)
        if run is None or WIDENED_FROM_RUN_ID not in run:
            continue
        recorded = run.get("seed")
        held = f"{stage.name} in {run_path} holds a root widened from run {run[WIDENED_FROM_RUN_ID]!r}"
        if not isinstance(recorded, int) or isinstance(recorded, bool):
            raise ResultBundleError(
                f"{held} without an integer run seed ({recorded!r}): a widened root keeps its parent's run facts, "
                "so this run's training seed cannot be checked against it (decision D-C14). The storage cell "
                "refused before writing anything."
            )
        if minted is not None and minted != recorded:
            raise ResultBundleError(
                f"{held} that keeps that run's seed {recorded}, but {run_path / DEFAULT_PROVENANCE_NAME} records "
                f"training_seed {minted!r}: it was minted under another SEED before the root was widened into this "
                "run, so this run can never publish the widened root (decision D-C14). The storage cell refused "
                "before writing anything, but no SEED fixes this run: widen the parent again into a run id no run "
                f"uses yet (widen_checkpoint --to-stage-dir <LOG_BASE>/<species>/<embodiment>/<algo>/<new run id>/"
                f"{stage.name}), then set RUN_ID to that id and SEED = {recorded}."
            )
        if recorded != seed:
            raise ResultBundleError(
                f"SEED = {seed}, but {held} that keeps that run's seed {recorded}: this run's provenance "
                "publishes training_seed = SEED and seed replication counts it, so the two must agree (decision "
                f"D-C14). The storage cell refused before writing anything: set SEED = {recorded} in the "
                "configuration cell and run the notebook again from there."
            )


def refuse_trunk_over_unjudged_widened_root(
    run_dir: "str | Path",
    *,
    model_id: ModelId,
    chain: "Sequence[StageEntry]",
    target: "StageEntry",
    retrain_from: "StageEntry | None",
    trunk_dir: "str | Path | None",
) -> None:
    """Refuse a trunk while the chain's root in *run_dir* is a widened root without a verdict (D-C13).

    The chain loop tries this run's root directory first; a widened root holds
    no ``gate_verdict.json`` until the loop's JUDGE branch writes one, so the
    loop would take the root from the trunk instead and never judge the
    widened copy.  Passes when there is no trunk, when the root is the target
    (the loop never consults a trunk for it, D-A18) or is named by
    ``RETRAIN_FROM`` (it then trains, and D-A20 refuses the occupied directory
    before any write), and once the root holds a verdict.

    The resolve cell called this once the trunk was known until cleanup
    ROW-4/6 (2026-10-03).  The notebook no longer calls it: its chain loop
    judges a node the run holds trained but unjudged, a widened root among
    them, before it consults any trunk (decision 6 (b), amending D-C13;
    :func:`unjudged_stage_dir`, which refuses a root widened into a run that
    already holds that root as an ``ancestors/`` record).  It stays exported,
    with its message and its tests, for a notebook copy older than that
    change.
    """
    chain = tuple(chain)
    if trunk_dir is None or not chain:
        return
    root = chain[0]
    if root.id == target.id or (retrain_from is not None and retrain_from.id == root.id):
        return
    stage_dir = RunLayout(Path(run_dir)).stages_dir / stage_dirname(model_id, root.reference)
    run = _run_block(stage_dir)
    if run is None or WIDENED_FROM_RUN_ID not in run or stage_file(stage_dir, GATE_VERDICT_FILENAME).is_file():
        return
    raise ResultBundleError(
        f"{stage_dir} holds {root.id!r} widened from run {run[WIDENED_FROM_RUN_ID]!r} and not judged yet, and this "
        f"session has a trunk run ({trunk_dir}): the chain loop would reuse {root.id!r} from the trunk and never "
        "judge the widened root (decision D-C13). Nothing has been trained or judged; this run's provenance.json "
        "(minted by the storage cell) already fixes SEED, N_ENVS and the plant for this run, so change only "
        'TRUNK_FROM: set TRUNK_FROM = "" in the configuration cell for the session that judges it (no node below a '
        "widened root is reusable from another run anyway: reuse chains on the parent's checkpoint digest) and run "
        "the notebook again from there."
    )


def refuse_trunk_other_than_recorded(
    run_dir: "str | Path",
    *,
    trunk_dir: "str | Path | None",
    log_dir: "str | Path",
    what: str,
    resumed: "StageEntry | None" = None,
) -> None:
    """Refuse *what* ("Resuming 2") in a run whose ``trunk_run.json`` names another trunk.

    Cleanup ROW-4/6, decision 4 (a), for the SB3 notebook's RESUME cell
    before it trains: ``trunk_run.json`` (:mod:`.trunk_record`) names the
    trunk a session resolved for *run_dir*, fixed once the run holds an
    ``ancestors/`` record (the trunk those records came through when the
    resolve cell ran before the chain loop that recorded them), and
    *trunk_dir* / *log_dir* are this session's ``TRUNK_DIR`` and the
    directory a ``TRUNK_FROM`` id resolves under
    (``trunk_record.trunk_from_value``).  Under another trunk the chain loop
    refuses a second parent for a recorded node that trunk certifies
    (``record_ancestor``) only after the resume has trained, and stops at a
    recorded node it does not certify (every one, under ``TRUNK_FROM =
    ""``; decision D-D79: a QUICK_TEST trains it again here).  With *resumed* (the node to resume), a node
    the run holds as an ``ancestors/`` record is refused first: that record
    stays the node in the run (the chain loop takes it while a trunk
    certifies the node, and otherwise the bundle write refuses a node both
    trained in the run and reused), so a resume of it would never be judged
    into the run's bundle.

    Passes when the bundle is ``complete`` (:func:`refuse_write_into_complete_run`
    refuses that), when the run holds no record (any trunk is consistent with
    it), when no trunk record exists (a run opened before ROW-4/6: the resume
    recipe's manual route), and when the recorded trunk is this session's
    (an absolute recorded value compared as the directory it names).
    A trunk record that cannot be read, in a run holding records, is refused.
    A session trunk that differs from the recorded one but reaches the same
    sources (itself trunked from it) is refused too; pinning the recorded
    ``TRUNK_FROM`` is the remedy either way.  Writes nothing.
    """
    if read_bundle_status(run_dir) == "complete":
        return
    run_path = Path(run_dir)
    records = ancestor_record_ids(run_path)
    if resumed is not None and resumed.id in records:
        record = run_path / ANCESTORS_DIRNAME / resumed.id / ANCESTOR_RECORD_NAME
        raise ResultBundleError(
            f"{what} is refused before anything is trained: this run holds {resumed.id!r} as a reused ancestor "
            f"({record}), and that record stays the node in this run: the chain loop takes it, never this run's own "
            "checkpoints of it, while a trunk certifies the node, and otherwise the next bundle write refuses a node "
            f"recorded both as trained in this run and as reused, so a resumed {resumed.id!r} would never be judged "
            f"into this run's bundle. Train {resumed.id!r} again in a fresh RUN_ID, with TRUNK_FROM naming this run "
            "for its certified ancestors."
        )
    if not records:
        return
    held = f"this run's ancestor records ({', '.join(repr(node) for node in records)})"
    try:
        recorded = read_trunk_record(run_path)
    except ResultBundleError as exc:
        raise ResultBundleError(
            f"{what} is refused before anything is trained: {exc}, so the trunk {held} were reused through is "
            "unknown. Remove that file and pin TRUNK_FROM by the recipe's manual route (section 5, step 1), then "
            "re-run sections 2-3."
        ) from exc
    if recorded is None:
        return
    session = trunk_from_value(trunk_dir, log_dir=log_dir)
    if _names_trunk(recorded, session, log_dir=log_dir):
        return
    raise ResultBundleError(
        f'{what} under TRUNK_FROM = "{session}" is refused before anything is trained: {held} were reused '
        f'through TRUNK_FROM = "{recorded}" ({run_path / TRUNK_RECORD_NAME}). Under another trunk the chain loop '
        "would refuse a second parent for a recorded node after this resume trained, or train the recorded nodes "
        f'again here. Set TRUNK_FROM = "{recorded}" in the configuration cell and re-run sections 2-3, then this cell.'
    )


def unjudged_stage_dir(run_dir: "str | Path", *, model_id: ModelId, entry: "StageEntry") -> "Path | None":
    """*entry*'s loop directory in *run_dir* when it holds checkpoints this run trained but never judged.

    Cleanup ROW-4/6, decision 6 (b), amending D-A17 and D-C13, has the chain
    loop judge such a directory before it consults any trunk, so a trunk's
    copy never stands in for this run's own training (except where the run
    already holds the trunk's copy as an ``ancestors/`` record, below).  The
    directory is ``stage_dirname(model_id, entry.reference)``, the one the
    loop judges and trains (as in :func:`complete_run_writes`), and it is
    returned when it holds any ``models/*.zip`` and no
    ``gate_verdict.json``: an intact final pair is what the loop's JUDGE
    branch takes, anything else (periodic checkpoints only, a final pair cut
    short) its interrupted-node refusal, which points at the RESUME cell.
    The verdict is tested by presence (``read_gate_verdict`` is None exactly
    when the file is absent), so a malformed one still reaches the reuse
    rule and the loop's verdict branch.  None otherwise, and None when the
    run holds *entry* as an ``ancestors/<id>`` record (a run opened before
    ROW-4/6 that took the trunk's copy over its own): that record is the
    node in this run, and judging the directory too would make the next
    bundle write refuse ("recorded both as trained in this run and as reused
    ancestors").  A root widened into the run beside such a record
    (``widen_checkpoint`` into a run that already took that root from a
    trunk) is refused with :class:`ResultBundleError` instead: the record
    would stand in for it and it would never be judged, which D-C13 refused
    before ROW-4/6.  Reads nothing else (that directory's
    ``stage_config.json`` run block, only then) and writes nothing.
    """
    run_path = Path(run_dir)
    stage_dir = RunLayout(run_path).stages_dir / stage_dirname(model_id, entry.reference)
    if stage_file(stage_dir, GATE_VERDICT_FILENAME).is_file():
        return None
    if not any(stage_file(stage_dir, "models").glob("*.zip")):
        return None
    record = run_path / ANCESTORS_DIRNAME / entry.id / ANCESTOR_RECORD_NAME
    if record.is_file():
        run = _run_block(stage_dir)
        if run is not None and WIDENED_FROM_RUN_ID in run:
            raise ResultBundleError(
                f"{stage_dir} holds {entry.id!r} widened from run {run[WIDENED_FROM_RUN_ID]!r} and not judged yet, "
                f"but this run already holds {entry.id!r} as a reused ancestor ({record}): that record stays the node "
                "in this run (the chain loop takes it while a trunk certifies the node, and a bundle refuses a node "
                "both trained in this run and reused), so the widened root would never be judged into this run's "
                "bundle (decision D-C13, as amended by decision 6 (b)). Nothing has been judged or trained. A root is "
                f"widened into a run id no run uses yet: move {stage_dir.name} out of this run, widen the parent again "
                "with widen_checkpoint --to-stage-dir "
                f"<LOG_BASE>/<species>/<embodiment>/<algo>/<new run id>/{stage_dir.name}, "
                "then set RUN_ID to that new run id."
            )
        return None
    return stage_dir


def refuse_judging_off_the_resolved_parent(
    stage_dir: "str | Path",
    *,
    entry: "StageEntry",
    parent_model_sha256: "str | None",
) -> None:
    """Refuse to judge *stage_dir* ahead of the trunk unless it was trained on the parent resolved here.

    Rule 4 of the reuse rule (D-A17, ``ancestors._check_chain``) applied to a
    node judged before any trunk is consulted (decision 6 (b), cleanup
    ROW-4/6; :func:`unjudged_stage_dir`): its recorded load lineage must name
    the checkpoint this session resolved for *entry*'s declared parent
    (*parent_model_sha256*; None for a root, which must not have entered
    from a parent).  The JUDGE branch applies no chain check of its own, and
    a node whose parent this session resolved elsewhere would otherwise be
    judged on a parent the session did not resolve, with the trunk kept out.
    A resumed node keeps its edge (``config.RESUME_LINEAGE_KEYS``); a widened
    root records none.  The refusal names the remedy, a fresh ``RUN_ID``.
    Writes nothing.
    """
    from ..ancestors import AncestorReuseError, _check_chain

    try:
        _check_chain(Path(stage_dir), entry=entry, parent_model_sha256=parent_model_sha256)
    except AncestorReuseError as exc:
        raise ResultBundleError(
            f"{entry.id!r} in {stage_dir} was trained in this run but never judged, so the chain loop judges it "
            f"before it consults the trunk (decision 6 (b)); but it does not chain onto the parent this session "
            f"resolved: {exc}. Nothing has been judged or trained for {entry.id!r}, and neither its checkpoints nor "
            f"the trunk's copy may stand in for it here. Train {entry.id!r} in a fresh RUN_ID, with TRUNK_FROM naming "
            "the run that holds the parent it should descend from."
        ) from exc

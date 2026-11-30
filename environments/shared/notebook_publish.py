"""The SB3 notebook's publish cell (section 6, ``PUBLISH_RUN``): write a run's summary and bundle from what it holds.

The chain loop writes a run's training summary and result bundle only when it trains or judges a node, so a session
that reuses every node from the run's own records writes neither. Two kinds of run need them written anyway: a run cut
off after its last gate verdict but before its bundle, and a ``partial`` run that should count a seed replicate which
certified after its bundle was written (decision D-B10). The publish cell of ``notebooks/sb3_training.ipynb`` is one
call of :func:`publish_run`, which re-enters every judged node of ``BEHAVIOR``'s chain from its ``gate_verdict.json``
(as the chain loop's REUSE branch re-enters a node of the run) and lets an ancestor's ``ancestors/`` record stand for
it (as the chain loop's reuse across runs does), then writes with the chain loop's own two calls: the helpers cell's
``write_training_summary`` and ``save_run_bundle``, passed in with its ``chain_results``. It trains, judges, probes and
releases nothing, and changes no stage file.

A run whose bundle is ``complete`` is already published and immutable: the function prints so, writes nothing and
returns ``None``, so Run all goes on to section 9. Every other refusal is raised before anything is written. The
functions of ``curriculum`` and ``result_bundle`` are looked up when the run is published, never when this module is
imported. Nothing here imports Stable-Baselines3 or ``google.colab``; the bare environment that answers a node's
control step is built from the species' registry entry passed in.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, MutableMapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from environments.shared.model_id import ModelId

if TYPE_CHECKING:
    from environments.shared.stage_manifest import StageEntry, StageManifest

#: What the notebook names when the publish cell has to send the reader back for ``BEHAVIOR``.
_PUBLISH_AGAIN = "set BEHAVIOR as the run's session had it and re-run sections 2-3 and the helpers cell, then this cell"


def publish_run(
    run_dir: str | Path,
    *,
    model_id: ModelId,
    manifest: StageManifest,
    chain: Sequence[StageEntry],
    target: StageEntry,
    behavior: str,
    species_cfg: Any,
    stage_configs: Mapping[Any, Mapping[str, Any]],
    node_results: MutableMapping[str, Any],
    chain_results: Callable[[], list[dict[str, Any]]],
    write_training_summary: Callable[[Any, list[dict[str, Any]]], Any],
    save_run_bundle: Callable[..., Any],
) -> dict[str, Any] | None:
    """Publish *run_dir* from its records: the ``validate_result_bundle`` report, or ``None`` when already published.

    *chain* and *target* are the resolve cell's ``CHAIN`` and ``TARGET_NODE`` for *behavior*; *species_cfg* and
    *stage_configs* (``SPECIES_CFG``, ``STAGE_CONFIGS``) build the bare environment that gives each node its ``dt``.
    *node_results* is the helpers cell's ``NODE_RESULTS``, which *chain_results* reads: it holds the run's re-entered
    results while *write_training_summary* (called as ``(run_dir, chain_results())``) and *save_run_bundle* (called as
    ``(chain_results(), model_id=model_id)``) write, and the session's own are put back when the bundle write fails.

    A ``complete`` run is reported and skipped. Then, before anything is written, this refuses: a run whose
    ``provenance.json`` records another target deliverable than *target*; a run that holds no node of the model; a node
    of the chain, walked root first up to the first failed verdict, that is neither judged in the run nor (an ancestor)
    recorded as reused from another run; a verdict without a ``stage_result``; a judged node the bundle would leave out;
    a checkpoint judged under another root whose hash-bound pair is not in this run; and a passed node whose stage no
    longer hands on the pair its verdict hashes. A bundle write the writer refuses puts the summary written ahead of it
    back. The bundle is checked with ``validate_result_bundle`` (``require_complete=False``) and what it certified is
    printed.
    """
    from environments.shared import result_bundle
    from environments.shared.file_io import read_json_object
    from environments.shared.stage_manifest import stage_dir_candidates

    run = Path(run_dir)
    ids = {entry.key: entry.id for entry in manifest.stages}

    # A complete bundle is published and immutable: nothing to write, not even a changed replication record (this
    # check writes nothing; an unreadable manifest is refused with its own reason). Reported, never raised, so a Run all
    # that left PUBLISH_RUN on in a session that completed the run goes on to section 9's auto-disconnect.
    try:
        result_bundle.refuse_write_into_complete_run(run_dir, what="Publishing this run")
    except result_bundle.ResultBundleError:
        if result_bundle.read_bundle_status(run_dir) != "complete":
            raise
        print(
            f"Run {run.name!r} is already published: its result bundle is complete, and a complete bundle is "
            "immutable, so this cell has nothing to write and has written nothing; Run all goes on. Set PUBLISH_RUN = "
            "False. A seed replicate that certified after the run was published is counted by a "
            "hand-typed save_run_bundle(chain_results(), model_id=MODEL_ID) once the chain loop (section 6) has "
            "re-entered the run, in a session run up to the chain loop rather than Run all, which ends in section 9's "
            "auto-disconnect: the writer regenerates a complete bundle when its replication record is the only change "
            "(docs/RESULT_BUNDLES.md)."
        )
        return None
    # Nor is the run retargeted: the target its last bundle recorded is the one BEHAVIOR must resolve to (a run that
    # never wrote a bundle records none). A shallower target would drop the nodes below it from a bundle sealed complete
    # under it, which then stays immutable.
    recorded_target = (read_json_object(run / "provenance.json") or {}).get("target_deliverable")
    if recorded_target is not None and str(recorded_target) != target.key:
        recorded_id = ids.get(str(recorded_target), str(recorded_target))
        raise RuntimeError(
            f"Publishing this run is refused before anything is written: its provenance.json records the target "
            f"deliverable {recorded_id!r}, and BEHAVIOR={behavior!r} resolves to {target.id!r}, so "
            f"publishing would retarget the run. Set BEHAVIOR = {recorded_id!r} and re-run sections 2-3 and "
            "the helpers cell, then this cell."
        )

    # A run that holds no node of the model, neither a stage directory nor an ancestors/ record, is no run to publish:
    # RUN_ID names the wrong run, or RUN_ID = "" in a fresh runtime let the storage cell open a new one. Running the
    # chain loop on it would train the whole chain into that run.
    if not (run / result_bundle.ANCESTORS_DIRNAME).is_dir() and not any(
        (run / name).is_dir() for stage in manifest.stages for name in stage_dir_candidates(model_id, stage.reference)
    ):
        raise RuntimeError(
            f"Publishing this run is refused before anything is written: run {run.name!r} ({run}) "
            f"holds no node of {model_id.species} {model_id.embodiment}, neither a stage directory nor an "
            f"{result_bundle.ANCESTORS_DIRNAME}/ record, so there is nothing to publish. Set RUN_ID to the run to "
            'publish (RUN_ID = "" keeps the run this runtime opened last and, in a fresh runtime, opens a new one) and '
            "re-run sections 2-3 and the helpers cell, then this cell; the chain loop is not needed. If the storage "
            "cell printed this run as a new run, this session created it: it holds only the records written before "
            "training and certifies nothing."
        )

    judged, reused = _walk_records(
        run, model_id=model_id, manifest=manifest, chain=chain, target=target, behavior=behavior
    )
    results = _judged_results(run, judged, species_cfg=species_cfg, stage_configs=stage_configs)

    # The bundle is rebuilt from the run's files alone: nothing a session left in NODE_RESULTS (another RUN_ID or
    # BEHAVIOR) enters it.
    session = dict(node_results)
    node_results.clear()
    node_results.update(results)

    # The chain loop's two writes, through the helpers cell's wrappers: the training summary, then the bundle, which
    # counts the sibling runs that certified the same recipe on another seed (decision D-B10). A bundle write the
    # writer refuses puts the summary written ahead of it back, so the run's summary never describes a bundle that was
    # not written.
    summary = run / "training_summary.txt"
    summary_before = summary.read_bytes() if summary.is_file() else None
    write_training_summary(run_dir, chain_results())
    try:
        save_run_bundle(chain_results(), model_id=model_id)
    except Exception:
        if summary_before is None:
            summary.unlink(missing_ok=True)
        else:
            summary.write_bytes(summary_before)
        node_results.clear()
        node_results.update(session)
        raise

    # Checked with validate_result_bundle, rewriting nothing (the verify cell, section 8, then says whether the bundle
    # is complete); then what the bundle certified.
    published = result_bundle.validate_result_bundle(run_dir, require_complete=False)
    print(
        f"\nResult bundle published and checked: {published['manifest_status']} ({published['status']}), "
        f"target {target.id!r}"
    )
    for key, record in published["deliverables"].items():
        node_id = ids.get(key, key)
        if not record.get("certified"):
            print(f"  {node_id}: NOT certified")
            continue
        runs, seeds = record["replication"]["count"], record["certification_seeds"]
        print(
            f"  {node_id}: certified, {runs} run{'' if runs == 1 else 's'} of {seeds} "
            f"seed{'' if seeds == 1 else 's'}" + ("; provisional" if record["provisional"] else "")
        )
    if not published["deliverables"]:
        print("  nothing certified (the bundle has no summary.json)")
    for node_id in reused:
        print(f"  {node_id}: reused from another run (ancestors/{node_id}/), published by that run")
    return published


def _walk_records(
    run: Path,
    *,
    model_id: ModelId,
    manifest: StageManifest,
    chain: Sequence[StageEntry],
    target: StageEntry,
    behavior: str,
) -> tuple[dict[str, tuple[StageEntry, Path, dict[str, Any]]], list[str]]:
    """Walk *chain* root first through the run's own records, as the chain loop would meet them; refuse what it cannot
    publish. Returns the judged nodes (id -> entry, stage directory, verdict) and the ids of the reused ancestors.

    An ancestor's ``ancestors/<id>`` record stands for it, as in the chain loop's cross-run reuse (the bundle writer
    reads it, and a verdict of the run's own beside it is not published); the target never is reused from another run
    (D-A18). Every other node is judged in this run (a ``gate_verdict.json`` in its stage directory) and re-enters the
    bundle from that verdict, as the chain loop's REUSE branch re-enters a node of this run. The walk stops after the
    first FAILED verdict, where the chain loop halted after publishing it. Any other node is refused by name, and so is
    a verdict this publication would leave out (a node off the chain, or below the failed one).
    """
    from environments.shared import result_bundle
    from environments.shared.stage_manifest import stage_dir_candidates

    verdict_name = result_bundle.GATE_VERDICT_FILENAME
    judged: dict[str, tuple[StageEntry, Path, dict[str, Any]]] = {}
    reused: list[str] = []
    failed = None
    for entry in chain:
        # In any layout generation, as the reuse rule finds a stage directory (stage_dir_candidates).
        names = stage_dir_candidates(model_id, entry.reference)
        stage_dir = next((run / name for name in names if (run / name).is_dir()), run / names[0])
        record = run / result_bundle.ANCESTORS_DIRNAME / entry.id / result_bundle.ANCESTOR_RECORD_NAME
        if entry.id != target.id and record.is_file():
            reused.append(entry.id)
            continue
        verdict = result_bundle.read_gate_verdict(stage_dir)
        if verdict is None:
            why = (
                "and the target is never reused from another run"
                if entry.id == target.id
                else f"nor recorded as a reused ancestor (no {record})"
            )
            raise RuntimeError(
                f"Publishing this run is refused before anything is written: {entry.id!r} is not judged in "
                f"run {run.name!r} (no {verdict_name} in {stage_dir}), {why}. Run the "
                f"chain loop (section 6) first: it judges or trains {entry.id!r} (or names the RESUME step "
                f"for an interrupted node) and publishes the run itself. BEHAVIOR={behavior!r} resolves to "
                f"{target.id!r}: if the run was trained toward another node, {_PUBLISH_AGAIN}."
            )
        if not isinstance(verdict.get("stage_result"), dict):
            raise RuntimeError(
                f"{stage_dir / verdict_name} records no stage_result to re-enter the bundle with. Nothing "
                "has been written. Re-judge the node first: run scripts/backfill_gate_verdict.py --force on that "
                "directory, or remove the file so the chain loop's JUDGE branch re-judges the node; either writes a "
                "verdict that records one."
            )
        judged[entry.id] = (entry, stage_dir, verdict)
        if not verdict["passed"]:
            failed = entry.id
            break
    # A verdict this publication would leave out (a node off the chain, or below the failed one, as the manual cell
    # writes them) would drop that node from the run's bundle: refused, before anything is written.
    for entry in manifest.stages:
        if entry.id in judged or entry.id in reused:
            continue
        left = [
            run / name / verdict_name
            for name in stage_dir_candidates(model_id, entry.reference)
            if (run / name / verdict_name).is_file()
        ]
        if left:
            where = (
                f"it lies below {failed!r}, whose verdict FAILED, where the chain loop stops"
                if entry in chain
                else f"it is not on the chain of BEHAVIOR={behavior!r} ({' -> '.join(node.id for node in chain)})"
            )
            raise RuntimeError(
                f"Publishing this run is refused before anything is written: {entry.id!r} is judged in run "
                f"{run.name!r} ({left[0]}), and {where}, so the bundle would leave it out. "
                f"If the run was trained toward another node, {_PUBLISH_AGAIN}. A node the manual cell (section 7) "
                "judged is published by that cell's own write, not by this one."
            )
    return judged, reused


def _judged_results(
    run: Path,
    judged: Mapping[str, tuple[StageEntry, Path, dict[str, Any]]],
    *,
    species_cfg: Any,
    stage_configs: Mapping[Any, Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Each judged node's results, from its verdict, by node id; refused before anything is written when a node cannot
    re-enter the bundle.

    A checkpoint the verdict was judged on under another root (a run copied off Drive, or opened under another mount)
    is found again from the verdict's stage-directory-relative, hash-bound pair. A passed verdict re-enters only while
    its stage hands on the pair the verdict hashes, as the chain loop's reuse of a node of this run checks it
    (``find_certified_ancestor``, rule 5): the pair ``select_handoff_checkpoint`` picks now, which on the
    command-driven walk, the six-heading stance and the recovery is the pair its handoff choice
    (``models/handoff_choice.json``) names (decisions D-D61, D-D80). A failed verdict is published as the chain loop's
    write published it. The control step the summary multiplies episode lengths by comes from a bare env of the node's
    task, as ``generate_stage_artifacts`` takes it (the Compsognathus pair steps at 0.02 s), even when the verdict
    records one: a verdict written before ``sim_dt`` was persisted has none, and one ``backfill_gate_verdict.py``
    writes records the 0.01 s fallback.
    """
    from environments.shared import curriculum, result_bundle

    verdict_name = result_bundle.GATE_VERDICT_FILENAME
    results: dict[str, dict[str, Any]] = {}
    for node_id, (entry, stage_dir, verdict) in judged.items():
        result = dict(verdict["stage_result"])
        for key, field in (("model_path", "checkpoint"), ("vecnorm_path", "normalization")):
            recorded = result.get(key)
            if not recorded or not Path(str(recorded)).is_absolute():
                continue
            if Path(str(recorded)).resolve().is_relative_to(run.resolve()):
                continue
            relative = verdict.get(field)
            here = stage_dir / relative if isinstance(relative, str) and not Path(relative).is_absolute() else None
            if here is None or not here.is_file() or result_bundle.sha256_file(here) != verdict.get(f"{field}_sha256"):
                raise RuntimeError(
                    f"Publishing this run is refused before anything is written: {node_id!r} was judged with its "
                    f"{key} at {recorded}, outside run {run.name!r} ({run}), and "
                    f"its {verdict_name} records no {field} in {stage_dir} with the digest it "
                    "was judged on. Open the run where it was judged."
                )
            result[key] = str(here)
        if verdict["passed"]:
            handoff = curriculum.select_handoff_checkpoint(stage_dir / "models")
            pair = (
                None
                if handoff is None
                else (result_bundle.sha256_file(f"{handoff[1]}.zip"), result_bundle.sha256_file(handoff[2]))
            )
            if pair != (verdict.get("checkpoint_sha256"), verdict.get("normalization_sha256")):
                now = "no complete pair" if handoff is None else repr(handoff[0])
                raise RuntimeError(
                    f"Publishing this run is refused before anything is written: {node_id!r} passed its gate "
                    f"in run {run.name!r} on the pair {verdict.get('checkpoint')!r}, but its stage "
                    f"directory hands on {now} now (select_handoff_checkpoint, which on the walk, the six-heading "
                    "stance and the recovery follows models/handoff_choice.json), so the chain loop's reuse refuses "
                    "the node and the bundle would certify a pair the chain does not hand on. Re-judge the node "
                    f"first: remove that directory's {verdict_name} so the chain loop's JUDGE branch re-judges it on "
                    "the pair it hands on."
                )
        env = species_cfg.env_class(**stage_configs[entry.reference].get("env_kwargs", {}))
        try:
            result["sim_dt"] = float(env.dt)
        finally:
            env.close()
        results[node_id] = result
    return results

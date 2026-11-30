"""The SB3 notebook's session: open the run and resolve the chain.

Section 3 of ``notebooks/sb3_training.ipynb`` is two cells, and each is a few calls here:

* the storage cell places the logs (``notebook_runtime.place_log_base``), opens this session's run directory
  (:func:`resolve_run_dir`), records the run's provenance (:func:`initialize_session_provenance`), resolves a
  pinned ``TRUNK_FROM`` (:func:`resolve_trunk_from`) and prints the head of the model's run index
  (``reporting.run_index.print_index_head``);
* the resolve cell resolves ``BEHAVIOR``'s chain through the model's stage manifest and prints it with each node's
  recipe status, warning before a held node trains (:func:`resolve_chain`), then
  selects the trunk run under ``TRUNK_FROM = "auto"``, refuses a session that would write into a ``complete`` run
  and records the trunk in the run's ``trunk_run.json`` (:func:`settle_trunk`).

Each function returns values and the cell binds the notebook's globals from them (``RUN_DIR``, ``CHAIN``,
``TRUNK_DIR`` and the rest), so later cells read the same names as before. What must survive a second pass of a cell
in one runtime (the run this runtime opened last, ``RUN_DIR`` and ``_ACTIVE_RUN_ID``) stays in the notebook and is
passed in. The refusals come in the order the cells always applied them. Every refusal of :func:`resolve_run_dir`
comes before anything is written; :func:`resolve_trunk_from` runs after the run's ``provenance.json`` is recorded.

The functions look up ``result_bundle``, ``plant_contract`` and ``ancestors`` functions when they are called, never
when this module is imported, so a test that replaces one of them (``initialize_result_bundle``, say) reaches the
call. Nothing here imports Stable-Baselines3, MuJoCo or ``google.colab``.
"""

from __future__ import annotations

import os
from collections.abc import Callable, MutableMapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

from environments.shared.model_id import ModelId
from environments.shared.run_tree import (
    RunModel,
    new_run_id_characters_ok,
    new_run_id_start_ok,
    refuse_run_id_of_another_model,
    refuse_run_id_of_another_tree,
    refuse_uncertified_trunk,
    run_id_namesakes,
    run_kind_of,
    run_tree_name,
    trunk_id_hint,
)

if TYPE_CHECKING:
    from environments.shared.ancestors import TrunkSelection
    from environments.shared.stage_manifest import StageEntry, StageManifest


def certification_tree(log_base: "str | Path", model_id: ModelId, algorithm: str) -> Path:
    """``LOG_BASE/<species>/<embodiment>/<algo>``: where a ``TRUNK_FROM`` run id resolves and ``"auto"`` scans."""
    return model_id.path(Path(log_base)) / algorithm.lower()


def _run_model(model_id: ModelId, log_base: Path) -> RunModel:
    from environments.shared.species_names import model_display_name

    return RunModel(model_id.species, model_id.embodiment, model_display_name(model_id), model_id.path(log_base))


def resolve_run_dir(
    run_id: str,
    *,
    log_base: "str | Path",
    model_id: ModelId,
    algorithm: str,
    run_kind: str,
    quick_test: bool,
    trunk_from: str,
    seed: int,
    active_run_dir: "str | Path | None",
    active_run_id: str,
    now: Callable[[], datetime],
) -> tuple[str, Path]:
    """Resolve the ``RUN_ID`` knob into this session's run id and run directory, refusing before anything is written.

    The run lives in the tree *algorithm*, *run_kind* and *quick_test* select (``run_tree.run_tree_name``). *run_id*
    ``""`` re-enters the run this runtime opened last (*active_run_dir* and *active_run_id*, the notebook's
    ``RUN_DIR`` and ``_ACTIVE_RUN_ID``) while it is in that tree, and otherwise mints a fresh ``YYYYmmdd_HHMMSS``
    id from *now*, so re-running the configuration cell (which resets ``RUN_ID`` to ``""``) never moves the run. An
    explicit id wins over the memo: a new one starts a fresh run, an existing one re-enters that run in place.

    In this order, each before anything is written: an id that is no plain directory name; an explicit id that
    names a run only in another tree of the model (``run_tree.refuse_run_id_of_another_tree``) or that the rules of
    ``run_tree.refuse_run_id_of_another_model`` refuse; a certification run's ``TRUNK_FROM`` that pins a screen or a
    quick test; and a *seed* other than the one a root widened into the run kept
    (``result_bundle.refuse_widened_seed_mismatch``). Then an explicit id prints a banner naming the model, the
    algorithm, the run tree, whether the run is new or re-entered and every other run of the id under *log_base*,
    and the ``Run directory:`` line is printed. Returns ``(run_id, run_dir)``; the caller creates the directory.
    """
    from environments.shared import result_bundle
    from environments.shared.species_names import model_ids

    log_base = Path(log_base)
    runs_root = model_id.path(log_base) / run_tree_name(algorithm, run_kind=run_kind, quick_test=quick_test)
    if run_id != run_id.strip() or run_id in (".", "..") or (run_id and Path(run_id).name != run_id):
        raise ValueError(
            f"RUN_ID={run_id!r} is not a run id: it names a run directory under "
            f"{runs_root}, with no path and no surrounding whitespace "
            "(TRUNK_FROM is the knob that also takes a path)"
        )
    memo_id = active_run_id if active_run_dir is not None and Path(active_run_dir).parent == runs_root else ""
    resolved_id = run_id or memo_id or now().strftime("%Y%m%d_%H%M%S")
    run_dir = runs_root / resolved_id

    refuse_run_id_of_another_tree(run_id, algorithm=algorithm, run_dir=run_dir)
    session = _run_model(model_id, log_base)
    namesakes = run_id_namesakes(
        run_id, models=[session, *(_run_model(model, log_base) for model in model_ids())], algorithm=algorithm
    )
    refuse_run_id_of_another_model(run_id, model=session, algorithm=algorithm, run_dir=run_dir, namesakes=namesakes)
    refuse_uncertified_trunk(trunk_from, log_dir=certification_tree(log_base, model_id, algorithm), run_dir=run_dir)
    result_bundle.refuse_widened_seed_mismatch(run_dir, seed=seed)

    if run_dir.is_dir():
        held = ", ".join(sorted(path.name for path in run_dir.iterdir() if path.is_dir())) or "no directory"
        status = result_bundle.read_bundle_status(run_dir) or "none"
        run_state = f"re-entering run {resolved_id!r}: holds {held}; bundle status {status}"
    else:
        run_state = "new run" + (": RUN_ID names no existing run" if run_id else "")
    if run_id:
        kind = run_kind_of(run_dir)
        banner = [
            f"RUN_ID {run_id!r} {'RE-ENTERS the existing run' if run_dir.is_dir() else 'starts a NEW run'} of "
            f"{session.display_name}: species {model_id.species}, embodiment {model_id.embodiment}, algorithm "
            f"{algorithm.upper()}, run tree {runs_root.name}/ "
            f"({'certification' if kind == 'certify' else kind.replace('_', ' ')})."
        ]
        if not new_run_id_characters_ok(run_id):
            banner.append(
                "Note: this id has characters a new RUN_ID may not use (only letters, digits, '_' and '-'); it is "
                "re-entered because this tree already holds that run."
            )
        elif not new_run_id_start_ok(run_id):
            banner.append(
                "Note: this id starts with a character a new RUN_ID may not start with (only a letter or a digit); "
                "it is re-entered because this tree already holds that run."
            )
        banner.extend(
            f"Note: {namesake.path}, a run of {namesake.model.display_name}, has this id too (reached with "
            f"{namesake.reach})."
            for namesake in namesakes
            if namesake.path != run_dir
        )
        banner.append(
            "SPECIES and EMBODIMENT select the model, never RUN_ID: stop here if this is not the run the id is meant for."
        )
        print("\n" + "\n".join(["!" * 72, *banner, "!" * 72]))
    print(f"Run directory: {run_dir} ({run_state})")
    return resolved_id, run_dir


class SessionProvenance(NamedTuple):
    """What :func:`initialize_session_provenance` records and the notebook binds, in the cell's order."""

    checkpoint_selection_seed: int
    evaluation_seed: int
    hardware_label: str
    plant_identity: Any
    provenance_path: Path


def initialize_session_provenance(
    run_dir: "str | Path",
    *,
    run_id: str,
    model_id: ModelId,
    algorithm: str,
    seed: int,
    n_envs: int,
    in_colab: bool,
    repository_root: "str | Path",
) -> SessionProvenance:
    """Record (or, on re-entry, check) *run_dir*'s ``provenance.json`` for this session, before anything trains.

    The checkpoint-selection evaluation is seeded ``seed + 1000`` (``train_base.eval_env_seed``, the seed training
    evaluates on), the publication evaluation ``seed + 3000``, and the certification panel starts at
    ``constants.PUBLICATION_SEED_START``. ``result_bundle.initialize_result_bundle`` refuses a run another session
    recorded (another seed, plant, model or algorithm), so a refused id never becomes the runtime's run: the
    caller binds ``RUN_DIR`` only once this returns.
    """
    from environments.shared import plant_contract, result_bundle
    from environments.shared.constants import PUBLICATION_SEED_START

    checkpoint_selection_seed = seed + 1000
    evaluation_seed = seed + 3000
    hardware_label = "Google Colab" if in_colab else "local"
    plant_identity = plant_contract.current_plant_identity(model_id)
    provenance_path = result_bundle.initialize_result_bundle(
        run_dir,
        model_id=model_id,
        algorithm=algorithm,
        backend="stable-baselines3",
        seed=seed,
        evaluation_seeds=[checkpoint_selection_seed, evaluation_seed],
        seed_roles={
            "training": seed,
            "checkpoint_selection_evaluation": checkpoint_selection_seed,
            "publication_evaluation": evaluation_seed,
            # The 40-seed certification panel (3042-3081) the stance report and the recovery resolver both roll
            # from; the audit binds their evidence to it.
            "certification_panel": PUBLICATION_SEED_START,
        },
        evaluation_episodes=30,
        parallel_envs=n_envs,
        hardware=hardware_label,
        plant_identity=plant_identity.to_dict(),
        run_id=run_id,
        repository_root=repository_root,
    )
    return SessionProvenance(
        checkpoint_selection_seed, evaluation_seed, hardware_label, plant_identity, provenance_path
    )


def resolve_trunk_from(
    trunk_from: str,
    *,
    log_base: "str | Path",
    model_id: ModelId,
    algorithm: str,
    run_dir: "str | Path",
    run_id: str,
) -> tuple["Path | None", bool]:
    """Resolve ``TRUNK_FROM``, the earlier run whose certified ancestors the chain loop may reuse; ``(TRUNK_DIR, AUTO_TRUNK)``.

    ``""`` is no trunk and ``"auto"`` defers the choice to the resolve cell (:func:`settle_trunk`), which knows the
    chain. A run id resolves under the certification tree ``<algo>/`` whatever the session's kind, read lexically so
    ``../<algo>_screen/<id>`` names a screen even while the model has no ``<algo>/``; an absolute path names a run
    anywhere. The run must hold a ``provenance.json`` naming the same model, algorithm and backend, and must not
    be this session's run (*run_dir*, whose id *run_id* the refusal names); its bundle status does not matter, since
    the chain loop reuses only a node the reuse rule certifies. Raises ``RuntimeError``; prints the trunk.
    """
    from environments.shared import result_bundle

    log_dir = certification_tree(log_base, model_id, algorithm)
    if not trunk_from:
        return None, False
    if trunk_from == "auto":
        print(f"Trunk run:     auto (selected in the resolve cell from {log_dir})")
        return None, True
    trunk_dir = Path(trunk_from)
    if not trunk_dir.is_absolute():
        trunk_dir = Path(os.path.normpath(log_dir / trunk_from))
    if trunk_dir.resolve() == Path(run_dir).resolve():
        raise RuntimeError(
            f"TRUNK_FROM={trunk_from!r} is the run RUN_ID resolved to ({run_id!r}); a trunk is an EARLIER "
            'run. To add a node on top of that run, set RUN_ID to a new id no run uses (RUN_ID = "" keeps this '
            "run through the memo) and keep TRUNK_FROM"
        )
    try:
        provenance = result_bundle.load_provenance(trunk_dir)
    except result_bundle.ResultBundleError as exc:
        raise RuntimeError(
            f"TRUNK_FROM={trunk_from!r} ({trunk_dir}) is not a run with a provenance.json, so nothing in it "
            f"can be a certified ancestor: {exc}" + trunk_id_hint(trunk_from, log_dir=log_dir, run_dir=run_dir)
        ) from exc
    trunk_identity = {key: provenance.get(key) for key in ("species", "embodiment", "algorithm", "backend")}
    this_identity = {
        **model_id.record(),
        "algorithm": result_bundle.canonical_algorithm(algorithm),
        "backend": "stable-baselines3",
    }
    if trunk_identity != this_identity:
        raise RuntimeError(
            f"TRUNK_FROM={trunk_from!r} was trained as {trunk_identity}, not {this_identity}; a certified "
            "ancestor must come from the same model (species and embodiment), algorithm and backend"
        )
    print(f"Trunk run:     {trunk_dir} (run_id {provenance.get('run_id')!r})")
    return trunk_dir, False


class ResolvedChain(NamedTuple):
    """``BEHAVIOR``'s chain as the resolve cell binds it: ``MANIFEST, TARGET_NODE, CHAIN, RETRAIN_NODE``."""

    manifest: "StageManifest"
    target: "StageEntry"
    chain: "tuple[StageEntry, ...]"
    retrain_node: "StageEntry | None"


def resolve_chain(
    model_id: ModelId,
    stage_configs: MutableMapping[Any, Any],
    *,
    behavior: str,
    retrain_from: str,
    critic_phase: bool,
    env_class: "type[Any]",
) -> ResolvedChain:
    """Resolve ``BEHAVIOR``'s chain once, through the model's stage manifest, and print it.

    *behavior* names a deliverable node: a recipe label resolves to the deepest deliverable carrying it, an id to
    itself. The chain is that node's ancestors root-first, then the node, the order the chain loop walks. With
    *critic_phase*, ``[ppo] critic_phase = true`` is written into *stage_configs* for every node of the chain
    before anything records or trains a stage config. *retrain_from* (``RETRAIN_FROM``) names a node of the chain
    by its manifest id, trained here with every node below it even when a certified copy exists; one off the chain
    raises ``RuntimeError``. Then one *env_class* environment is built to print its spaces, and the manifest's
    stages are printed as a table with the chain's nodes starred and each node's recipe status. Last, for each node
    this session trains (the target, and every node *retrain_from* covers), a held recipe is warned of and a pilot
    noted, with its reason and doc (:func:`recipe_status_notice`); neither is a refusal.
    """
    from environments.shared.species_names import model_display_name
    from environments.shared.stage_manifest import RECIPE_STATUS_LEGEND, load_stage_manifest, stage_display_name

    manifest = load_stage_manifest(model_id)
    target = manifest.resolve_behavior(behavior)
    chain = manifest.chain_for(target.id)
    if critic_phase:
        for node in chain:
            stage_configs[node.reference].setdefault("ppo_kwargs", {})["critic_phase"] = True
        print(f"Critic phase on: [ppo] critic_phase = true on {[node.id for node in chain]}")
    retrain_node = manifest.resolve(retrain_from) if retrain_from else None
    if retrain_node is not None and retrain_node not in chain:
        raise RuntimeError(
            f"RETRAIN_FROM={retrain_from!r} is not on the chain of behavior {behavior!r} "
            f"({[node.id for node in chain]}); name one of its nodes or leave it empty"
        )

    env = env_class()
    try:
        print(f"Model: {model_display_name(model_id)}")
        print(f"Environment: {env_class.__name__}")
        print(f"Observation space: {env.observation_space.shape}")
        print(f"Action space: {env.action_space.shape}")
        print(f"Number of actuators: {env.model.nu}")
    finally:
        env.close()

    print(f"\nBehavior {behavior!r} -> deliverable {target.id!r}; chain: {' -> '.join(node.id for node in chain)}")
    if retrain_node is not None:
        print(f"RETRAIN_FROM {retrain_node.id!r}: it and every node below it train here (no reuse)")
    print(f"\n  {'#':>2}  {'id':<12} {'name':<30} {'parent':<12} {'recipe':<8} {'deliverable':<12} {'status':<7} gate")
    for entry in manifest.stages:
        cfg = stage_configs[entry.reference]
        mark = "*" if entry in chain else " "
        gate = cfg.get("curriculum_kwargs", {}).get("gate_kind", "?")
        print(
            f"{mark} {entry.position:>2}  {entry.id:<12} {stage_display_name(entry.reference, cfg['name']):<30} "
            f"{entry.warm_start_from or '-':<12} {entry.recipe or '-':<8} {'yes' if entry.deliverable else 'no':<12} "
            f"{entry.status or '-':<7} {gate}"
        )
    print("  (* = on this behavior's chain)")
    print(f"  ({RECIPE_STATUS_LEGEND})")
    # One behavior a session: the target trains here, and so does every node RETRAIN_FROM covers (the chain loop's
    # own rule); an ancestor is reused, so its status is only shown above.
    for node in chain:
        if node.id == target.id or (
            retrain_node is not None and (node.id == retrain_node.id or retrain_node in manifest.ancestors(node.id))
        ):
            notice = recipe_status_notice(node)
            if notice is not None:
                print(f"\n{notice}")
    return ResolvedChain(manifest, target, chain, retrain_node)


def recipe_status_notice(node: "StageEntry") -> "str | None":
    """What the resolve cell prints before *node* trains in this session, from its manifest status; None if nothing.

    A held recipe gets a warning and a pilot a note, each with the node's ``status_reason`` and, when declared, its
    ``status_doc``. A tuned recipe, or a node with no status, gets nothing. It is never a refusal: the session goes on.
    """
    if node.status not in ("held", "pilot"):
        return None
    see = f" See {node.status_doc}." if node.status_doc else ""
    if node.status == "held":
        return (
            f"WARNING: this session trains {node.id!r}, whose recipe is held. {node.status_reason}{see} A held recipe "
            "is not trained for a result: treat this run as a trial. This is a warning, not a refusal."
        )
    return (
        f"Note: {node.id!r} is a pilot recipe. {node.status_reason}{see} It trains, but a result may need retraining."
    )


def settle_trunk(
    model_id: ModelId,
    *,
    manifest: "StageManifest",
    chain: "Sequence[StageEntry]",
    target: "StageEntry",
    retrain_node: "StageEntry | None",
    stage_configs: MutableMapping[Any, Any],
    algorithm: str,
    log_base: "str | Path | None",
    run_dir: "str | Path | None",
    trunk_dir: "str | Path | None",
    auto_trunk: bool,
    plant_identity: Any,
    quick_test: bool,
) -> tuple[Any, "TrunkSelection | None"]:
    """Settle the session's trunk once the chain is known; ``(TRUNK_DIR, TRUNK_SELECTION)``.

    With *auto_trunk* (``TRUNK_FROM = "auto"``), ``ancestors.select_trunk`` picks the run of the certification
    tree whose certified ancestors cover the most of *chain* (never *run_dir*, never a screen or a quick test), and
    its summary is printed: the choice, what it rests on, every run refused and why. Otherwise *trunk_dir* (the
    storage cell's ``TRUNK_DIR``) stands and the selection is ``None``. Then, outside a quick test, a note names the
    ancestors the chain loop must reuse, since one session trains one behavior. Last, when the storage cell has run
    (*run_dir* set), a session that would judge or train a node into a ``complete`` run is refused
    (``result_bundle.refuse_complete_run_session``) and the trunk is recorded in the run's ``trunk_run.json``
    (``result_bundle.record_trunk_run``), whose line is printed: nothing is written before the refusal.
    """
    from environments.shared import result_bundle

    selection = None
    if auto_trunk:
        from environments.shared import ancestors

        assert log_base is not None and run_dir is not None, "the storage cell sets AUTO_TRUNK, LOG_BASE and RUN_DIR"
        selection = ancestors.select_trunk(
            certification_tree(log_base, model_id, algorithm),
            model_id=model_id,
            chain=chain,
            stage_configs=stage_configs,
            plant_identity=plant_identity,
            exclude=(run_dir,),
            retrain_from=retrain_node,
            algorithm=algorithm,
        )
        trunk_dir = selection.run_dir
        print("\n" + selection.describe())

    ancestors_here = [
        node.id
        for node in chain[:-1]
        if retrain_node is None or not (node.id == retrain_node.id or retrain_node in manifest.ancestors(node.id))
    ]
    if ancestors_here and not quick_test:
        print(
            f"\nOne behavior a session: the chain loop trains only {target.id!r}; "
            f"{', '.join(repr(node_id) for node_id in ancestors_here)} must be reused, certified in this run or the "
            "trunk, or the loop stops before it writes anything for it (RETRAIN_FROM trains it here on purpose)."
        )

    if run_dir is not None:
        assert log_base is not None, "RUN_DIR is bound by the storage cell, which binds LOG_BASE"
        result_bundle.refuse_complete_run_session(
            run_dir, model_id=model_id, chain=chain, target=target, retrain_from=retrain_node, trunk_dir=trunk_dir
        )
        print(
            result_bundle.record_trunk_run(
                run_dir, trunk_dir=trunk_dir, log_dir=certification_tree(log_base, model_id, algorithm)
            )
        )
    return trunk_dir, selection

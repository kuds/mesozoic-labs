"""Staged SB3 training, checkpoint reuse, gate enforcement and result publication.

A Curriculum owns one invocation. Its methods share the selected model, the
resolved chain and its handoffs, never state from the notebook's namespace.
"""

from __future__ import annotations

from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any

from environments.shared.config import load_all_stages, read_stage_duration
from environments.shared.constants import PUBLICATION_SEED_START
from environments.shared.evaluation import evaluate
from environments.shared.notebook_runtime import display_stage_videos, halt
from environments.shared.reporting import evaluate_stage_checkpoints, generate_stage_artifacts
from environments.shared.reporting.stage_artifacts import EVALUATION_PANEL_EPISODES
from environments.shared.result_bundle import validate_result_bundle
from environments.shared.stage_manifest import (
    load_stage_manifest,
    retired_stage_dir_note,
    stage_dirname,
    stage_display_name,
    stage_label,
)
from notebook_support.sb3 import saved_reports
from notebook_support.sb3.session import TrainingSession, log_directory


def apply_critic_phase_switch(chain: Any, stage_configs: dict[Any, dict[str, Any]], env_class: Any) -> list[str]:
    """The notebook's ``CRITIC_PHASE = True``: ``[ppo] critic_phase = true`` on the *chain* nodes that need it (D-D83).

    A node needs it when its env, built from the node's own ``env_kwargs``, declares a reward term that reads the
    episode step count (``reward_step_gates``). A node whose reward is step-free keeps a stock critic, because no
    clock is left to explain. Writes *stage_configs* in place, prints which nodes the switch reached and which it did
    not, and returns the ids of the nodes it set.
    """
    from environments.shared.reward_step_gates import last_gated_step, stage_reward_step_gates

    phased: dict[str, int] = {}
    step_free: list[str] = []
    for node in chain:
        gates = stage_reward_step_gates(env_class, stage_configs[node.reference])
        if gates:
            stage_configs[node.reference].setdefault("ppo_kwargs", {})["critic_phase"] = True
            phased[node.id] = last_gated_step(gates)
        else:
            step_free.append(node.id)
    if phased:
        named = [f"{node_id} (step gates through step {last})" for node_id, last in phased.items()]
        print(f"Critic phase on: [ppo] critic_phase = true on {named}")
    if step_free:
        print(
            f"Critic phase not applied to {step_free}: no reward term there reads the step count (D-D83), so their "
            "critic stays stock"
        )
    return list(phased)


class Curriculum:
    """A fresh run context for one configured behavior."""

    def __init__(self, session: TrainingSession):
        if session.config is None or session.species_config is None:
            raise ValueError("Configure a registered model before starting a curriculum.")
        self.session = session
        self.config = session.config
        self.model_id = session.model_id
        self.repo_root = session.repo_root
        self.species_cfg = session.species_config
        self.model_display_name = session.display_name
        self.in_colab = session.in_colab
        self.repo_ref = session.repo_ref
        self.resume_info: dict | None = None

    def open_run(self) -> None:
        runtime = self.session.runtime
        action = self.session.action
        ALGORITHM = self.config.algorithm
        IN_COLAB = self.in_colab
        MODEL_ID = self.model_id
        N_ENVS = self.config.n_envs
        QUICK_TEST = self.config.quick_test
        REPO_REF = self.repo_ref
        RUN_ID = self.config.run_id
        RUN_KIND = self.config.run_kind
        SEED = self.config.seed
        TRUNK_FROM = self.config.trunk_from
        USE_GOOGLE_DRIVE = self.config.use_google_drive
        repo_root = self.repo_root

        # Storage Configuration
        LOG_BASE = log_directory(repo_root, in_colab=IN_COLAB, use_drive=USE_GOOGLE_DRIVE)
        RUNS_ON_DRIVE = bool(USE_GOOGLE_DRIVE and IN_COLAB) and not runtime.vm_disk
        if USE_GOOGLE_DRIVE and IN_COLAB and not RUNS_ON_DRIVE:
            print(
                "Note: an earlier run kept a run on this VM's disk, so AUTO_DISCONNECT still does not "
                "release this runtime: download that run, then disconnect by hand."
            )

        # QUICK_TEST runs live in their own tree, <algo>_quick_test/, beside the real runs:
        # the trunk selection scans <algo>/ only and seed-replicate discovery scans RUN_DIR's
        # own siblings, so a 50k-step quick test can never become a TRUNK_FROM = "auto"
        # parent or a replicate of a real run (quick tests may still count one another).
        # RUN_KIND = "screen" puts a branch screen, pilot or experiment under <algo>_screen/ for
        # the same reason (screens may count one another), and a quick test stays under
        # <algo>_quick_test/ whatever RUN_KIND says (environments/shared/run_tree.py).
        import re

        try:
            from environments.shared.run_tree import (
                TREE_KNOBS,
                refuse_run_id_of_another_tree,
                refuse_uncertified_trunk,
                run_kind_of,
                run_tree_name,
                run_tree_names,
                trunk_id_hint,
            )
        except ImportError as _error:
            # REPO_REF in setup installed a library from before the run-tree change.
            raise RuntimeError(
                f"REPO_REF={REPO_REF!r} installed a library without environments/shared/run_tree.py "
                "(a commit from before 2026-11-24), which the trainer needs. Set REPO_REF to main or a later "
                "commit (the change moved no recipe, task or plant digest), restart the runtime and run setup again; "
                "or open this notebook at that commit instead. No run directory has been written."
            ) from _error
        from environments.shared.species_names import model_display_name, model_ids

        _runs_root = MODEL_ID.path(LOG_BASE) / run_tree_name(ALGORITHM, run_kind=RUN_KIND, quick_test=QUICK_TEST)

        # RUN_ID (configuration cell) names this session's run directory. "" re-enters the
        # run this cell resolved last in this runtime (_ACTIVE_RUN_ID, the memo every later
        # cell reads as this run's id) and mints a fresh timestamped run only when there is
        # none, so re-running the configuration cell (which resets RUN_ID to "") never moves
        # the run. The memo counts only in the tree it was opened in: after SPECIES,
        # EMBODIMENT, ALGORITHM, RUN_KIND or QUICK_TEST changed, "" mints a fresh run instead of reusing its id in
        # another tree. An explicit RUN_ID always wins over the memo and, once the provenance
        # accepts it, is memoised in turn: a new id is how to start a fresh run in this
        # runtime. An existing run's id re-enters that run in place, to finish an
        # interrupted or partial run; certified nodes of an EARLIER run come in through
        # TRUNK_FROM (below), never by pointing RUN_ID at that run, and a run whose bundle
        # is complete takes no new node (refused before anything is written: by the resolve
        # cell, or by the chain loop for a node the resolve cell cannot predict). RUN_DIR
        # follows RUN_ID only through this cell: run it again after changing RUN_ID.
        if RUN_ID != RUN_ID.strip() or RUN_ID in (".", "..") or (RUN_ID and Path(RUN_ID).name != RUN_ID):
            raise ValueError(
                f"RUN_ID={RUN_ID!r} is not a run id: it names a run directory under "
                f"{_runs_root}, with no path and no surrounding whitespace "
                "(TRUNK_FROM is the knob that also takes a path)"
            )
        _memo_dir = runtime.run_dir
        _memo_id = runtime.active_run_id if _memo_dir is not None and Path(_memo_dir).parent == _runs_root else ""
        _run_id = RUN_ID or _memo_id or datetime.now().strftime("%Y%m%d_%H%M%S")
        _run_dir = _runs_root / _run_id

        # Four refusals, all before anything is written. A run id names one run of this model,
        # whatever its tree: an explicit RUN_ID that names no run in the tree RUN_KIND and
        # QUICK_TEST select but a run in another tree is refused, so a screen resumed in a fresh
        # runtime (RUN_KIND back at "certify") never opens a certification run under its id.
        refuse_run_id_of_another_tree(RUN_ID, algorithm=ALGORITHM, run_dir=_run_dir)
        # SPECIES and EMBODIMENT select the model, never RUN_ID (the maintainer's decisions of
        # 2026-11-26): a fresh runtime opens on the Velociraptor, and a T. rex RUN_ID typed there
        # opened velociraptor_mongoliensis/anatomical/ppo/stance6_r10LTSB_s60 on 2026-10-27.
        # _namesakes holds every run directory an explicit RUN_ID names under LOG_BASE, in each
        # manifest model's trees for this session's ALGORITHM and for both of the knob's values
        # ("ppo" and "sac"), with the knobs that reach it. An explicit RUN_ID that names no run of
        # this model in its trees for ALGORITHM but a run of another model in that model's trees
        # for ALGORITHM is refused, naming every run of the id; a run of the id under the other
        # algorithm alone is not refused. A new explicit RUN_ID uses only letters, digits, "_" and
        # "-", while a run this tree already holds is re-entered whatever its characters (Drive
        # holds one named 'stance screen LTSB s52'). Neither refusal writes anything, and the
        # banner below names every other run of the id, so re-entering a run of this model whose
        # id another model's run also has (the 2026-10-27 run itself) says so. A run directory
        # named on the command line (--output-dir, widen_checkpoint --to-stage-dir) is held to
        # none of this. All of it uses only names run_tree.py has had since 2026-11-24, so a
        # REPO_REF at any commit that has it still runs this cell.
        _session_trees = run_tree_names(ALGORITHM)
        _namesakes = [
            (
                _model,
                _model.path(LOG_BASE) / _tree / RUN_ID,
                f"SPECIES = {_model.species!r}, EMBODIMENT = {_model.embodiment!r}, ALGORITHM = {_algorithm!r}, "
                + TREE_KNOBS[run_kind_of(Path(_tree, RUN_ID))],
            )
            for _model in dict.fromkeys((MODEL_ID, *model_ids()))
            for _algorithm in dict.fromkeys((ALGORITHM.lower(), "ppo", "sac"))
            for _tree in run_tree_names(_algorithm)
            if RUN_ID and (_model.path(LOG_BASE) / _tree / RUN_ID).is_dir()
        ]
        _namesakes_named = "; ".join(
            f"{_path}, a run of {model_display_name(_model)} (reached with {_reach})"
            for _model, _path, _reach in _namesakes
        )
        _session_trees_named = ", ".join(_tree + "/" for _tree in _session_trees[:-1]) + f" and {_session_trees[-1]}/"
        _plain_run_id = re.fullmatch(r"[A-Za-z0-9_-]+", RUN_ID) is not None
        if RUN_ID and not any(
            _model == MODEL_ID and _path.parent.name in _session_trees for _model, _path, _ in _namesakes
        ):
            if any(_model != MODEL_ID and _path.parent.name in _session_trees for _model, _path, _ in _namesakes):
                raise ValueError(
                    f"RUN_ID={RUN_ID!r} names no run of {model_display_name(MODEL_ID)} in its {_session_trees_named} trees "
                    f"under {MODEL_ID.path(LOG_BASE)}, but it names {_namesakes_named}. SPECIES and EMBODIMENT select the "
                    "model, never RUN_ID: to re-enter or resume one of those runs, set the knobs named to match it in the "
                    "settings and select Run all. To start a new run of "
                    f"{model_display_name(MODEL_ID)}, choose a RUN_ID that no model uses. Nothing has been written."
                )
            if not _plain_run_id:
                _suggestion = re.sub(r"[^A-Za-z0-9-]+", "_", RUN_ID).strip("_")
                raise ValueError(
                    f"RUN_ID={RUN_ID!r} names no run of this model in its {_session_trees_named} trees, and a new RUN_ID may "
                    "use only letters (A-Z, a-z), digits (0-9), '_' and '-' (the maintainer's decision of 2026-11-26); only "
                    f"a run that already exists under {_runs_root} is re-entered whatever its characters. "
                    + (f"It names {_namesakes_named}. " if _namesakes else "")
                    + "Choose a new RUN_ID of only those characters"
                    + (f" (such as {_suggestion!r})" if _suggestion else "")
                    + ", or set the knobs that reach the run you mean. Nothing has been written."
                )
        # And a run in the certification tree builds only on certification runs: a TRUNK_FROM that
        # resolves into <algo>_screen/ or <algo>_quick_test/ is refused (a screen or a quick test
        # may pin either; "auto" scans <algo>/ only).
        refuse_uncertified_trunk(TRUNK_FROM, log_dir=MODEL_ID.path(LOG_BASE) / ALGORITHM.lower(), run_dir=_run_dir)

        # D-C14: a root widened into this run on the command line (widen_checkpoint
        # --to-stage-dir) keeps its parent run's seed, and the provenance minted below
        # publishes training_seed = SEED, so any other SEED refuses here: before anything
        # is written. RUN_DIR and the memo move only once the provenance accepts the run.
        from environments.shared.result_bundle import read_bundle_status, refuse_widened_seed_mismatch

        refuse_widened_seed_mismatch(_run_dir, seed=SEED)
        if action in ("resume", "repair", "publish") and not _run_dir.is_dir():
            raise ValueError(f"Choose an existing RUN_ID for {action}. No run was found at {_run_dir}.")
        if _run_dir.is_dir():
            _held = ", ".join(sorted(path.name for path in _run_dir.iterdir() if path.is_dir())) or "no directory"
            _run_state = (
                f"re-entering run {_run_id!r}: holds {_held}; bundle status {read_bundle_status(_run_dir) or 'none'}"
            )
        else:
            _run_state = "new run" + (": RUN_ID names no existing run" if RUN_ID else "")
        if RUN_ID:
            # An explicit RUN_ID says loudly which model, algorithm and tree it opens, whether the
            # run is new or re-entered, and every other run of the id under LOG_BASE (the
            # maintainer's decision of 2026-11-26).
            _kind = run_kind_of(_run_dir)
            _banner = [
                f"RUN_ID {RUN_ID!r} {'RE-ENTERS the existing run' if _run_dir.is_dir() else 'starts a NEW run'} of "
                f"{model_display_name(MODEL_ID)}: species {MODEL_ID.species}, embodiment {MODEL_ID.embodiment}, algorithm "
                f"{ALGORITHM.upper()}, run tree {_runs_root.name}/ "
                f"({'certification' if _kind == 'certify' else _kind.replace('_', ' ')})."
            ]
            if not _plain_run_id:
                _banner.append(
                    "Note: this id has characters a new RUN_ID may not use (only letters, digits, '_' and '-'); it is "
                    "re-entered because this tree already holds that run."
                )
            _banner.extend(
                f"Note: {_path}, a run of {model_display_name(_model)}, has this id too (reached with {_reach})."
                for _model, _path, _reach in _namesakes
                if _path != _run_dir
            )
            _banner.append(
                "SPECIES and EMBODIMENT select the model, never RUN_ID: stop here if this is not the run the id is meant for."
            )
            print("\n" + "\n".join(["!" * 72, *_banner, "!" * 72]))
        print(f"Run directory: {_run_dir} ({_run_state})")
        _run_dir.mkdir(parents=True, exist_ok=True)
        if IN_COLAB and not RUNS_ON_DRIVE:
            runtime.vm_disk = True

        # Capture immutable code, runtime, seed, and plant provenance before training.
        # Re-running this cell is safe when the identifying settings are unchanged.
        from environments.shared.constants import PUBLICATION_SEED_START
        from environments.shared.plant_contract import current_plant_identity
        from environments.shared.reporting.stage_artifacts import EVALUATION_PANEL_EPISODES
        from environments.shared.result_bundle import initialize_result_bundle
        from environments.shared.run_layout import RunLayout

        # These two seeds cover ordinary evaluations. The hold selection and
        # certification grids use their own fixed seeds shown in the plan.
        CHECKPOINT_SELECTION_SEED = SEED + 1000
        EVALUATION_SEED = SEED + 3000
        HARDWARE_LABEL = "Google Colab" if IN_COLAB else "local"
        PLANT_IDENTITY = current_plant_identity(MODEL_ID)
        PROVENANCE_PATH = initialize_result_bundle(
            _run_dir,
            model_id=MODEL_ID,
            algorithm=ALGORITHM,
            backend="stable-baselines3",
            seed=SEED,
            evaluation_seeds=[CHECKPOINT_SELECTION_SEED, EVALUATION_SEED],
            seed_roles={
                "training": SEED,
                "checkpoint_selection_evaluation": CHECKPOINT_SELECTION_SEED,
                "publication_evaluation": EVALUATION_SEED,
                # The certification panel the hold report and the
                # recover resolver both roll from; the audit binds their evidence to it
                # (BEHAVIOR_RECIPES_PLAN §4.5, decision D-B17).
                "certification_panel": PUBLICATION_SEED_START,
            },
            evaluation_episodes=EVALUATION_PANEL_EPISODES,
            parallel_envs=N_ENVS,
            hardware=HARDWARE_LABEL,
            plant_identity=PLANT_IDENTITY.to_dict(),
            run_id=_run_id,
            repository_root=repo_root,
            # A report-only repair checks identity without appending to a partial bundle's provenance.
            record_session=not (action == "repair" and RunLayout(_run_dir).uses_run_reports),
        )
        # Only a run whose provenance accepted this session becomes this runtime's run: a
        # refused RUN_ID (another run's seed or plant) never reaches the memo.
        _ACTIVE_RUN_ID, RUN_DIR = _run_id, _run_dir
        runtime.active_run_id, runtime.run_dir = _run_id, _run_dir
        print(f"Provenance:    {PROVENANCE_PATH}")

        # TRUNK_FROM: an earlier run whose certified ancestors the chain loop may reuse
        # (BEHAVIOR_RECIPES_PLAN §4.2). A run id resolves under this model/algorithm
        # log directory, the certification tree <algo>/ whatever RUN_KIND says (a screen names
        # a screen trunk as ../<algo>_screen/<id>); an absolute path names a run directory
        # anywhere (a certification run refuses one in a screen or quick-test tree, above). It must be a
        # run whose provenance.json names the SAME model (species and embodiment),
        # algorithm and backend, and
        # never this run; its bundle status does not matter (complete, partial or
        # failed): the chain loop reuses a node only when the §4.2 rule certifies that
        # node itself.
        import os

        from environments.shared.result_bundle import ResultBundleError, canonical_algorithm, load_provenance

        TRUNK_DIR = None
        AUTO_TRUNK = False
        if TRUNK_FROM:
            if TRUNK_FROM == "auto":
                # D-A25: the trunk run is selected in the resolve cell, once the chain and
                # RETRAIN_FROM are known, from the runs of the certification tree <algo>/, whatever RUN_KIND says.
                AUTO_TRUNK = True
                print(f"Trunk run:     auto (selected from {MODEL_ID.path(LOG_BASE) / ALGORITHM.lower()})")
            else:
                TRUNK_DIR = Path(TRUNK_FROM)
                if not TRUNK_DIR.is_absolute():
                    # Lexically, as refuse_uncertified_trunk reads it: ../<algo>_screen/<id> names a screen
                    # trunk even while this model has no <algo>/ directory yet.
                    TRUNK_DIR = Path(os.path.normpath(MODEL_ID.path(LOG_BASE) / ALGORITHM.lower() / TRUNK_FROM))
                if TRUNK_DIR.resolve() == RUN_DIR.resolve():
                    raise RuntimeError(
                        f"TRUNK_FROM={TRUNK_FROM!r} is the run RUN_ID resolved to ({_ACTIVE_RUN_ID!r}); a trunk is an EARLIER "
                        'run. To add a node on top of that run, set RUN_ID to a new id no run uses (RUN_ID = "" keeps this '
                        "run through the memo) and keep TRUNK_FROM"
                    )
                try:
                    _trunk_provenance = load_provenance(TRUNK_DIR)
                except ResultBundleError as exc:
                    raise RuntimeError(
                        f"TRUNK_FROM={TRUNK_FROM!r} ({TRUNK_DIR}) is not a run with a provenance.json, so nothing in it "
                        f"can be a certified ancestor: {exc}"
                        + trunk_id_hint(
                            TRUNK_FROM, log_dir=MODEL_ID.path(LOG_BASE) / ALGORITHM.lower(), run_dir=RUN_DIR
                        )
                    ) from exc
                _trunk_identity = {
                    "species": _trunk_provenance.get("species"),
                    "embodiment": _trunk_provenance.get("embodiment"),
                    "algorithm": _trunk_provenance.get("algorithm"),
                    "backend": _trunk_provenance.get("backend"),
                }
                _this_identity = {
                    **MODEL_ID.record(),
                    "algorithm": canonical_algorithm(ALGORITHM),
                    "backend": "stable-baselines3",
                }
                if _trunk_identity != _this_identity:
                    raise RuntimeError(
                        f"TRUNK_FROM={TRUNK_FROM!r} was trained as {_trunk_identity}, not {_this_identity}; a certified "
                        "ancestor must come from the same model (species and embodiment), algorithm and backend"
                    )
                print(f"Trunk run:     {TRUNK_DIR} (run_id {_trunk_provenance.get('run_id')!r})")

        # The model's run index (environments/shared/scripts/run_report.py writes it beside the run trees, outside every
        # run): its first lines, when it exists. Read only, and never fatal: every check is inside the try, so a Drive I/O
        # error or a reports/ folder this session cannot read costs this print alone.
        _index_md = MODEL_ID.path(LOG_BASE) / "reports" / "INDEX.md"
        try:
            _index_lines = _index_md.read_text(encoding="utf-8").splitlines()
        except (FileNotFoundError, NotADirectoryError):
            _index_lines = None  # no index yet
        except (OSError, ValueError) as _index_error:
            _index_lines = None
            print(f"Run index:     {_index_md} cannot be read ({_index_error})")
        if _index_lines is not None:
            print(f"\nRun index ({_index_md}), first lines:")
            print("\n".join(_index_lines[:12]))
            if len(_index_lines) > 12:
                print(f"... ({len(_index_lines) - 12} more lines)")

        self.log_base = LOG_BASE
        self.run_dir = RUN_DIR
        self.runs_on_drive = RUNS_ON_DRIVE
        self._active_run_id = _ACTIVE_RUN_ID
        self.checkpoint_selection_seed = CHECKPOINT_SELECTION_SEED
        self.evaluation_seed = EVALUATION_SEED
        self.hardware_label = HARDWARE_LABEL
        self.plant_identity = PLANT_IDENTITY
        self.trunk_dir = TRUNK_DIR
        self.auto_trunk = AUTO_TRUNK

    def resolve(self) -> None:
        TRUNK_DIR = self.trunk_dir
        ALGORITHM = self.config.algorithm
        AUTO_TRUNK = self.auto_trunk
        BEHAVIOR = self.config.behavior
        MANUAL_NODE = self.config.manual_node
        CRITIC_PHASE = self.config.critic_phase
        LOG_BASE = self.log_base
        MODEL_DISPLAY_NAME = self.model_display_name
        MODEL_ID = self.model_id
        PLANT_IDENTITY = self.plant_identity
        QUICK_TEST = self.config.quick_test
        REPAIR_MEDIA = self.config.repair_media
        RETRAIN_FROM = self.config.retrain_from
        RUN_DIR = self.run_dir
        SPECIES_CFG = self.species_cfg

        from environments.shared import reporting
        from environments.shared.run_layout import RunLayout

        TRUNK_SELECTION = None
        EnvClass = SPECIES_CFG.env_class

        # Stage files and ordering are resolved by the model's stage manifest.
        STAGE_CONFIGS = load_all_stages(MODEL_ID)

        # The behavior chain is resolved ONCE, here, through the manifest: BEHAVIOR
        # names a deliverable node (a recipe label resolves to the deepest deliverable
        # carrying it, an id to itself) and CHAIN is that node's ancestors root-first,
        # then the node. The chain loop walks CHAIN in this order.
        MANIFEST = load_stage_manifest(MODEL_ID)
        # A manual run previews and trains only the selected stage, even if
        # it is a prerequisite of the behavior in the main selector.
        TARGET_NODE = MANIFEST.resolve(MANUAL_NODE) if MANUAL_NODE is not None else MANIFEST.resolve_behavior(BEHAVIOR)
        CHAIN = (TARGET_NODE,) if MANUAL_NODE is not None else MANIFEST.chain_for(TARGET_NODE.id)
        # CRITIC_PHASE (configuration cell): [ppo] critic_phase = true on every node of the chain whose env declares a
        # reward term that reads the episode step count (decision D-D83: reward_step_gates), before anything records or
        # trains a stage config. A node whose reward is step-free trains a stock critic: no clock is left to explain.
        # Off, STAGE_CONFIGS is the TOMLs' exactly.
        if CRITIC_PHASE:
            apply_critic_phase_switch(CHAIN, STAGE_CONFIGS, EnvClass)
        # RETRAIN_FROM (D-A19) names a chain node by its manifest id: it and every
        # node below it train here even when a certified copy exists.
        RETRAIN_NODE = MANIFEST.resolve(RETRAIN_FROM) if RETRAIN_FROM else None
        if RETRAIN_NODE is not None and RETRAIN_NODE not in CHAIN:
            raise RuntimeError(
                f"RETRAIN_FROM={RETRAIN_FROM!r} is not on the chain of behavior {BEHAVIOR!r} "
                f"({[node.id for node in CHAIN]}); name one of its nodes or leave it empty"
            )

        env = EnvClass()
        try:
            print(f"Model: {MODEL_DISPLAY_NAME}")
            print(f"Environment: {EnvClass.__name__}")
            print(f"Observation space: {env.observation_space.shape}")
            print(f"Action space: {env.action_space.shape}")
            print(f"Number of actuators: {env.model.nu}")
        finally:
            env.close()

        if MANUAL_NODE is not None:
            print(f"\nManual stage {TARGET_NODE.id!r}")
        else:
            print(
                f"\nBehavior {BEHAVIOR!r} -> deliverable {TARGET_NODE.id!r}; chain: {' -> '.join(node.id for node in CHAIN)}"
            )
        if RETRAIN_NODE is not None:
            print(f"RETRAIN_FROM {RETRAIN_NODE.id!r}: it and every node below it train here (no reuse)")
        print(f"\n  {'#':>2}  {'id':<18} {'name':<30} {'parent':<12} {'recipe':<8} {'deliverable':<12} gate")
        for entry in MANIFEST.stages:
            cfg = STAGE_CONFIGS[entry.reference]
            mark = "*" if entry in CHAIN else " "
            criteria = cfg.get("curriculum_kwargs", {})
            gate = criteria.get("gate_kind", "?")
            if criteria.get("profile"):
                gate += f" ({criteria['profile']})"
            print(
                f"{mark} {entry.position:>2}  {entry.id:<18} {stage_display_name(entry.reference, cfg['name']):<30} {entry.warm_start_from or '-':<12} "
                f"{entry.recipe or '-':<8} {'yes' if entry.deliverable else 'no':<12} {gate}"
            )
        print("  (* = on this behavior's chain)")
        for entry in CHAIN:
            if requirements := reporting.render_hold_requirements(STAGE_CONFIGS[entry.reference]):
                print("\n" + requirements)

        # TRUNK_FROM = "auto" (decision D-A25): now that the chain and RETRAIN_FROM are
        # known, pick the trunk run — the run under LOG_BASE/<species>/<embodiment>/<algo>, the
        # certification tree, whatever RUN_KIND says (a screen builds on certified ancestors, and
        # no screen or quick test is a candidate), whose
        # certified ancestors cover the most of this chain root-first under the §4.2
        # rule, the greatest run directory name on a tie (the newest timestamp id) —
        # and print the choice, what it rests on, every run
        # refused and why, and any older-interface parent the command-line widen tool
        # could widen. The chain loop then reuses from TRUNK_DIR exactly as for a
        # hand-picked run.
        if AUTO_TRUNK:
            from environments.shared.ancestors import select_trunk

            TRUNK_SELECTION = select_trunk(
                MODEL_ID.path(LOG_BASE) / ALGORITHM.lower(),
                model_id=MODEL_ID,
                chain=CHAIN,
                stage_configs=STAGE_CONFIGS,
                plant_identity=PLANT_IDENTITY,
                exclude=(RUN_DIR,),
                retrain_from=RETRAIN_NODE,
                algorithm=ALGORITHM,
            )
            TRUNK_DIR = TRUNK_SELECTION.run_dir
            print("\n" + TRUNK_SELECTION.describe())

        # One behavior a session (decision D-D79): the chain loop trains only the deliverable (and what RETRAIN_FROM covers;
        # QUICK_TEST trains the chain). Said here, beside the trunk selection, whose summary is the command line's too.
        _ancestors_here = [
            node.id
            for node in CHAIN[:-1]
            if RETRAIN_NODE is None or not (node.id == RETRAIN_NODE.id or RETRAIN_NODE in MANIFEST.ancestors(node.id))
        ]
        if _ancestors_here and not QUICK_TEST:
            print(
                f"\nOne behavior a session: the chain loop trains only {TARGET_NODE.id!r}; "
                f"{', '.join(repr(node_id) for node_id in _ancestors_here)} must be reused, certified in this run or the "
                "trunk, or the loop stops before it writes anything for it (RETRAIN_FROM trains it here on purpose)."
            )

        # What RUN_DIR already holds constrains this session, and nothing has been trained
        # yet. A run whose result bundle is complete is immutable, so a session that would
        # judge or train a node into it is refused and pointed at a fresh RUN_ID trunked
        # from it, before anything is written (on a complete run the storage cell writes
        # nothing; docs/RESULT_BUNDLES.md); the chain loop refuses, before its first write,
        # a node this cannot predict (one held only as an ancestors/ record that the trunk
        # no longer certifies). Then RUN_DIR/trunk_run.json records the trunk this session resolved, which the RESUME cell and
        # section 5's recipe read (decision 4 (a)): never into a complete run, and never once the run holds an ancestors/
        # record (a WARNING under another trunk), the recorded one being the trunk those records came through when this
        # cell ran before the chain loop (docs/KNOWN_ISSUES.md: the other order). Skipped when the storage cell has not run.
        if RUN_DIR is not None:
            from environments.shared.result_bundle import (
                record_trunk_run,
                refuse_complete_run_session,
                refuse_pre_rename_run,
                refuse_pre_report_rename_run,
            )

            refuse_pre_rename_run(RUN_DIR, model_id=MODEL_ID, chain=CHAIN)
            refuse_pre_report_rename_run(RUN_DIR, model_id=MODEL_ID, chain=CHAIN)
            # Derived media repair never trains a node or changes the trunk recorded by training.
            if not (REPAIR_MEDIA and RunLayout(RUN_DIR).uses_run_reports):
                refuse_complete_run_session(
                    RUN_DIR,
                    model_id=MODEL_ID,
                    chain=CHAIN,
                    target=TARGET_NODE,
                    retrain_from=RETRAIN_NODE,
                    trunk_dir=TRUNK_DIR,
                )
                print(
                    record_trunk_run(RUN_DIR, trunk_dir=TRUNK_DIR, log_dir=MODEL_ID.path(LOG_BASE) / ALGORITHM.lower())
                )

        self.stage_configs = STAGE_CONFIGS
        self.manifest = MANIFEST
        self.target_node = TARGET_NODE
        self.chain = CHAIN
        self.retrain_node = RETRAIN_NODE
        self.trunk_dir = TRUNK_DIR
        self.trunk_selection = TRUNK_SELECTION

    def node_budget(self, stage) -> int:
        """Use the same budget for planning, training, judging and checkpoint resumes."""
        if self.config.total_timesteps is not None:
            return self.config.total_timesteps
        return 50_000 if self.config.quick_test else self.stage_configs[stage]["curriculum_kwargs"]["timesteps"]

    def preflight(self) -> dict:
        CHAIN = self.chain
        MODEL_ID = self.model_id
        TRUNK_DIR = self.trunk_dir

        # SB3 archive load preflight (KNOWN_ISSUES "Training / RL": SB3 archives are bound to the interpreter that saved them)
        # An SB3 archive's schedule members (learning_rate / lr_schedule / clip_range) are cloudpickled closures that
        # carry the bytecode of the Python that SAVED the archive, and a bare PPO.load executes them while it rebuilds
        # the optimizer: under another Python minor version the kernel dies with no traceback. Colab's image moved from
        # Python 3.12.13 (the August 2026 runs) to 3.13.15 (already the image of the 2026-09-14/15 runs), and the first
        # sessions that loaded an archive saved under the older image died exactly there, inside the widen tool's
        # self-verification. Every load in this repository goes through policy_loading.load_sb3_model, which supplies
        # those members instead of unpickling them; policy_loading.sb3_archive_load_preflight proves that path on a REAL
        # archive before anything is trained: the trunk run's root handoff when there is one, else a throwaway model
        # saved by this very runtime. It flushes its print before the load, so a kernel death here is attributable to
        # the load. A failure raises and halts Run all before any training (the infrastructure cell and its disconnect
        # helper come later).
        from environments.shared.policy_loading import sb3_archive_load_preflight

        return {"archive": sb3_archive_load_preflight(MODEL_ID, CHAIN[0].reference, trunk_dir=TRUNK_DIR)}

    def baseline(self) -> dict:
        LOG_BASE = self.log_base
        MODEL_ID = self.model_id
        RUN_DIR = self.run_dir
        STAGE_CONFIGS = self.stage_configs

        # ============================================================
        # Pre-flight: zero-action baseline (stage-1 gate calibration)
        # ============================================================
        # Save each model's zero-action results with the plant identity and environment settings.
        # For a six-heading hold, the notebook checks only the zero-degree heading here.

        from environments.shared import reporting
        from environments.shared.constants import PUBLICATION_SEED_START
        from environments.shared.curriculum.stance_gate import DEFAULT_MIN_EVAL_EPISODES_STANCE
        from environments.shared.scripts import zero_action_baseline

        BASELINE_MODELS = [MODEL_ID]
        BASELINE_STAGE = 1
        # Match the certificate's reset count. Keep preflight useful even if
        # this configuration disables the certificate.
        gate = STAGE_CONFIGS[BASELINE_STAGE]["curriculum_kwargs"]
        BASELINE_EPISODES = reporting.stance_certificate_episodes(gate) or gate.get(
            "min_eval_episodes", DEFAULT_MIN_EVAL_EPISODES_STANCE
        )
        BASELINE_SEED = PUBLICATION_SEED_START  # certification panel resets at 0° only

        # One record per model under <LOG_BASE>/<species>/<embodiment>/zero_action_baselines/, and a copy
        # in RUN_DIR (what curriculum.baseline_watch reads) unless that run's bundle is complete.
        results = zero_action_baseline.preflight(
            BASELINE_MODELS,
            stage=BASELINE_STAGE,
            episodes=BASELINE_EPISODES,
            seed=BASELINE_SEED,
            model_id=MODEL_ID,
            log_base=LOG_BASE,
            run_dir=RUN_DIR,
        )
        return {"seed": BASELINE_SEED, **results[MODEL_ID]}

    def prepare_trainer(self) -> None:
        ALGORITHM = self.config.algorithm
        CHECKPOINT_EVERY = self.config.checkpoint_interval
        CHECKPOINT_SELECTION_SEED = self.checkpoint_selection_seed
        EVALUATION_SEED = self.evaluation_seed
        HARDWARE_LABEL = self.hardware_label
        LOG_BASE = self.log_base
        MANIFEST = self.manifest
        MODEL_ID = self.model_id
        N_ENVS = self.config.n_envs
        PLANT_IDENTITY = self.plant_identity
        QUICK_TEST = self.config.quick_test
        RUN_DIR = self.run_dir
        SEED = self.config.seed
        SPECIES_CFG = self.species_cfg
        STAGE_CONFIGS = self.stage_configs
        TARGET_NODE = self.target_node
        VERBOSE = self.config.verbose
        _ACTIVE_RUN_ID = self._active_run_id
        repo_root = self.repo_root
        progress_for = self.session.progress_for

        from environments.shared import train_base
        from environments.shared.replication import discover_replicates_for_run
        from environments.shared.reporting import (
            save_result_bundle as _lib_save_result_bundle,
        )
        from environments.shared.reporting import (
            write_training_summary as _lib_write_training_summary,
        )

        # Chain state (BEHAVIOR_RECIPES_PLAN §4.7). The chain loop fills these as it
        # walks BEHAVIOR's chain; the tail cells read them instead of hand-threaded
        # per-stage variables.
        #   completed_stages: (stage reference, stage_dir) for every node trained or
        #     judged in THIS run, in completion order — what the curves cells plot.
        #   NODE_RESULTS: stage id -> stage_results dict for every node this run
        #     holds results for. A cross-run reused ancestor has none: it writes no
        #     CSV row here — its record lives under ancestors/.
        #   NODE_HANDOFF: stage id -> the certified handoff its children load from:
        #     {"model": <stem>, "vecnorm": <path>, "stage_dir": Path, "run_dir": Path,
        #      "run_id": <str | None>, "model_sha256": str, "normalization_sha256": str, "reused": bool}.
        #     run_id is the ancestor's run for a CROSS-run reuse (the child records
        #     it as parent_run_id) and None for a node from this run; model_sha256
        #     is the digest the next node's reuse rule chains on (D-A17). Certified
        #     nodes only — a node that failed its gate never enters it.
        completed_stages: list[tuple[int | str, Path]] = []
        NODE_RESULTS: dict[str, dict[str, Any]] = {}
        NODE_HANDOFF: dict[str, dict[str, Any]] = {}

        def chain_results():
            """NODE_RESULTS' values in manifest order — the list every summary and bundle write passes."""
            return [NODE_RESULTS[entry.id] for entry in MANIFEST.stages if entry.id in NODE_RESULTS]

        def train_stage(
            stage,
            timesteps,
            *,
            load_path=None,
            run_dir,
            vecnorm_path=None,
            task_load_mode,
            parent_run_id=None,
            label=None,
            eval_freq=100_000,  # constants.DEFAULT_EVAL_FREQ (2026-11-28; 50,000 before); stage_config.json records it
            save_freq=CHECKPOINT_EVERY,
            evaluate=True,
        ):
            """Train one node of the behavior chain with ``train_base.train``, the CLI's trainer, then evaluate it.

            ``run_dir`` is required: a node trains only into a run directory.
            ``task_load_mode`` is REQUIRED and never inferred. The chain loop passes
            ``"initialize_next_stage"`` when the node loads its parent's handoff
            (its declared edge, recorded as lineage) and ``"resume_same_stage"`` for
            a root that loads nothing; the RESUME cell passes ``"resume_same_stage"``
            for a load of this node's OWN periodic checkpoint. A checkpoint and its
            VecNormalize sidecar always travel together. ``parent_run_id`` names
            the run a reused certified ancestor came from (``None`` for a parent
            trained in this run); ``label`` is the free-text run label recorded
            beside the hyperparameter digest (decision D-A21). What ``train`` refuses
            and records, and the two switches passed here, are in its docstring; the
            gate is judged afterwards by ``generate_stage_artifacts`` and enforced by
            the chain loop. ``evaluate=False`` (the RESUME cell) skips the evaluation
            of the final and selected checkpoints (up to 60 episodes): the chain
            loop's JUDGE branch evaluates that node from disk before anything
            certifies it.

            Returns (model, best_model_path, final_model_path, stage_dir, vecnorm_save_path, stage_results); without the
            evaluation, (model, None, final_model_path, stage_dir, None, None).
            """
            from environments.shared.run_layout import RunLayout, StageLayout
            from environments.shared.stage_manifest import stage_display_name
            from notebook_support.sb3.experiment import evaluation_interval

            NODE = MANIFEST.resolve(stage)
            if task_load_mode not in ("initialize_next_stage", "resume_same_stage"):
                raise ValueError(
                    "task_load_mode must be declared as 'initialize_next_stage' (the parent's handoff) or "
                    f"'resume_same_stage' (this node's own checkpoint, or nothing), not {task_load_mode!r}"
                )
            if bool(load_path) != bool(vecnorm_path):
                raise ValueError(
                    "load_path and vecnorm_path must be given together: a checkpoint is only ever loaded under "
                    "the VecNormalize statistics it was trained with"
                )
            if task_load_mode == "initialize_next_stage" and not load_path:
                raise ValueError(
                    f"{NODE.id!r}: 'initialize_next_stage' declares a load from the parent's handoff, but no load_path was given"
                )
            if task_load_mode == "initialize_next_stage" and NODE.warm_start_from is None:
                raise ValueError(
                    f"{NODE.id!r} is a root of the {MODEL_ID} manifest (no warm_start_from), so it cannot enter from a "
                    "parent under 'initialize_next_stage'; a root trains from scratch or resumes its own checkpoint"
                )
            if vecnorm_path and not Path(vecnorm_path).is_file():
                # Refused here, before train() writes the stage config, so a corrected re-run is not an occupied directory.
                raise FileNotFoundError(
                    f"VecNormalize sidecar not found: {vecnorm_path}. Refusing to train the loaded checkpoint under "
                    "fresh normalization statistics."
                )
            # Directory names sort in curriculum order and carry the id (01_hold,
            # 02_recover, ...); files inside keep their stage_label prefixes.
            stage_dir = RunLayout(Path(run_dir)).stages_dir / stage_dirname(MODEL_ID, stage)
            config = STAGE_CONFIGS[stage]
            print(f"{'=' * 60}")
            print(f"Node {NODE.id} (stage {stage}): {stage_display_name(stage, config['name'])} ({ALGORITHM})")
            print(f"Description: {config['description']}")
            print(f"Timesteps: {timesteps:,}")
            print(f"Log dir: {stage_dir}")
            if vecnorm_path:
                print(f"VecNormalize loaded from: {vecnorm_path}")
            print(f"{'=' * 60}")

            model = train_base.train(
                SPECIES_CFG,
                STAGE_CONFIGS,
                stage,
                timesteps,
                n_envs=N_ENVS,
                seed=SEED,
                load_path=load_path,
                vecnorm_path=vecnorm_path,
                # A node shorter than the cadence (a QUICK_TEST node's 50,000 steps) still evaluates once, at its end, so
                # it has the robust-best and best pairs its handoff and gate read.
                # A resume (a load of the node's own checkpoint) keeps the cadence: its first session evaluated already.
                eval_freq=eval_freq
                if (load_path and task_load_mode == "resume_same_stage")
                else evaluation_interval(config, ALGORITHM, N_ENVS, timesteps, eval_freq),
                save_freq=save_freq,
                verbose=VERBOSE,
                algorithm=ALGORITHM.lower(),
                output_dir=str(stage_dir),
                task_load_mode=task_load_mode,
                parent_run_id=parent_run_id,
                label=label,
                report_metrics=False,
                save_on_interrupt=False,
                on_progress=progress_for(NODE.id),
            )
            final_path = StageLayout(stage_dir).checkpoints / f"{stage_label(stage)}_final"
            print(f"\nFinal model saved to: {final_path}.zip")

            # Without the evaluation: the trained model and its final path, and None for what only the evaluation
            # selects or measures (the handoff pair and stage_results).
            _model, _handoff_stem, _final_model_path, _handoff_vecnorm, _stage_results = (
                model,
                None,
                str(final_path),
                None,
                None,
            )
            if evaluate:
                _model, _handoff_stem, _final_model_path, _handoff_vecnorm, _stage_results = evaluate_stage_checkpoints(
                    SPECIES_CFG,
                    config,
                    stage,
                    ALGORITHM,
                    stage_dir,
                    final_path=final_path,
                    final_vecnorm_path=f"{final_path}_vecnorm.pkl",
                    timesteps=int(model.num_timesteps),
                    duration_seconds=read_stage_duration(stage_dir),
                    plant_identity=PLANT_IDENTITY,
                    evaluation_seed=EVALUATION_SEED,
                    model=model,
                )
            return _model, _handoff_stem, _final_model_path, stage_dir, _handoff_vecnorm, _stage_results

        def write_training_summary(run_dir, stage_results_list):
            """Write a training summary text file to the run directory."""
            path = _lib_write_training_summary(
                run_dir,
                stage_results_list,
                model_id=MODEL_ID,
                algorithm=ALGORITHM,
                seed=SEED,
                n_envs=N_ENVS,
                quick_test=QUICK_TEST,
            )
            summary_text = path.read_text()
            print(f"\nTraining summary saved to: {path}")
            print(summary_text)

        def write_run_report_quietly():
            """Refresh the run's report and the model's index without changing training evidence.

            New reports live inside the run. Older runs keep their mirrored report beside the model index.
            Reporting errors print one warning and never stop the session.
            """
            try:
                from environments.shared.scripts.run_report import write_run_report

                written = write_run_report(RUN_DIR, model_dir=MODEL_ID.path(LOG_BASE))
                print(f"Run report: {written['report']} (model index: {written['model_index']})")
            except Exception as exc:  # noqa: BLE001 - a report must never stop the session or touch the run
                print(
                    f"WARNING: the run report was not written ({type(exc).__name__}: {exc}); the run is unaffected. "
                    "Rebuild it later with `python -m environments.shared.scripts.run_report <RUN_DIR>`, or by running "
                    "the Drive summary notebook."
                )

        def save_run_bundle(stage_results_list, model_id=MODEL_ID):
            """Regenerate the canonical, Drive-portable bundle for the nodes this run holds results for.

            The bundle is `complete` only when BEHAVIOR's node (the target
            deliverable) is present and certified and every deliverable present is
            certified; a chain stopped above the target leaves it `partial`, which
            still publishes every certified deliverable (result schema v4).

            Seed replication (BEHAVIOR_RECIPES_PLAN §4.5, decision D-B16): the sibling
            runs under this model/algorithm log directory that certified the same
            recipe (same task, plant, gate and hyperparameter digests) on another seed
            are recorded as each deliverable's replicates, and a deliverable with fewer
            certifying runs than its config's `certification_seeds` is labelled
            provisional. Once a replicate finishes, the publish cell (section 6,
            PUBLISH_RUN = True) counts it into a partial bundle, which is rebuilt; a
            complete one, which that cell refuses, regenerates its derived artifacts
            through a hand-typed call when the replication record is its only change
            (everything else in it stays immutable). Then the run's report and the model's run index are rewritten
            (write_run_report_quietly).
            """
            from environments.shared.reporting.stage_artifacts import EVALUATION_PANEL_EPISODES

            paths = _lib_save_result_bundle(
                stage_results_list,
                target_deliverable=TARGET_NODE.key,
                stage_configs=STAGE_CONFIGS,
                model_id=model_id,
                algorithm=ALGORITHM,
                seed=SEED,
                run_dir=RUN_DIR,
                backend="stable-baselines3",
                hardware=HARDWARE_LABEL,
                parallel_envs=N_ENVS,
                evaluation_episodes=EVALUATION_PANEL_EPISODES,
                evaluation_seeds=[CHECKPOINT_SELECTION_SEED, EVALUATION_SEED],
                seed_roles={
                    "training": SEED,
                    "checkpoint_selection_evaluation": CHECKPOINT_SELECTION_SEED,
                    "publication_evaluation": EVALUATION_SEED,
                    "certification_panel": PUBLICATION_SEED_START,
                },
                plant_identity=PLANT_IDENTITY.to_dict(),
                run_id=_ACTIVE_RUN_ID,
                repository_root=repo_root,
                replicates=discover_replicates_for_run(RUN_DIR, model_id=model_id, plant_identity=PLANT_IDENTITY),
            )
            print("\nResult bundle updated:")
            for name, path in paths.items():
                print(f"  {name}: {path}")
            write_run_report_quietly()
            return paths

        self.completed_stages = completed_stages
        self.node_results = NODE_RESULTS
        self.node_handoff = NODE_HANDOFF
        self.chain_results = chain_results
        self.train_stage = train_stage
        self.write_training_summary = write_training_summary
        self.save_run_bundle = save_run_bundle
        self.write_run_report_quietly = write_run_report_quietly

    def prepare_plots(self) -> None:
        MODEL_ID = self.model_id

        import matplotlib.pyplot as plt

        from environments.shared.visualization import (
            plot_diagnostics_graphs as _lib_plot_diagnostics_graphs,
        )
        from environments.shared.visualization import (
            plot_training_curves as _lib_plot_training_curves,
        )

        def plot_training_curves(stage_dirs, stage_configs, algo_name):
            """Show the evaluation reward, episode length, tilt angle and forward velocity curves inline.

            Display only: each node's saved figures are the figures/ set generate_stage_artifacts writes.
            """
            _lib_plot_training_curves(stage_dirs, stage_configs, model_id=MODEL_ID, algorithm=algo_name)
            plt.show()

        def plot_diagnostics_graphs(stage_dirs, stage_configs, algo_name):
            """Show the locomotion-health and behavioral-metrics figures inline (display only, like the curves)."""
            _lib_plot_diagnostics_graphs(stage_dirs, stage_configs, model_id=MODEL_ID, algorithm=algo_name)
            plt.show()

        self.plot_training_curves = plot_training_curves
        self.plot_diagnostics_graphs = plot_diagnostics_graphs

    def resume(self) -> None:
        ALGORITHM = self.config.algorithm
        BEHAVIOR = self.config.behavior
        CHAIN = self.chain
        LOG_BASE = self.log_base
        MANIFEST = self.manifest
        MODEL_ID = self.model_id
        RESUME_STAGE = self.config.resume_stage
        RETRAIN_NODE = self.retrain_node
        RUN_DIR = self.run_dir
        RUN_LABEL = self.config.run_label
        TRUNK_DIR = self.trunk_dir
        node_budget = self.node_budget
        train_stage = self.train_stage

        # ===== RESUME AN INTERRUPTED STAGE — opt-in escape hatch =====
        resume_info = None

        if RESUME_STAGE is not None:
            from environments.shared.config import get_git_commit, read_recorded_stage_config
            from environments.shared.curriculum import checkpoint_pair_problem, newest_intact_periodic_pair
            from environments.shared.file_io import read_json_object
            from environments.shared.result_bundle import (
                read_gate_verdict,
                refuse_trunk_other_than_recorded,
                refuse_write_into_complete_run,
            )
            from environments.shared.run_layout import DEFAULT_PROVENANCE_NAME, RunLayout, StageLayout
            from environments.shared.stage_manifest import retired_stage_dir_note, stage_dirname, stage_label
            from notebook_support.sb3.experiment import recorded_checkpoint_interval

            # An id or a number, as in the manual cell: STAGE_CONFIGS, the checkpoint
            # names and the chain loop use the stage's reference, its number when it has one.
            entry_res = MANIFEST.resolve(RESUME_STAGE)
            if entry_res not in CHAIN:
                raise RuntimeError(
                    f"STAGE_OVERRIDE={RESUME_STAGE!r} is {entry_res.id!r}, which is not on the chain of behavior "
                    f"{BEHAVIOR!r} ({[node.id for node in CHAIN]}): the chain loop would never judge it. Set SPECIES, "
                    "EMBODIMENT, BEHAVIOR and SEED as the interrupted session had them and select Run all."
                )
            # RETRAIN_FROM trains every node it covers from its parent instead of judging it, and D-A20
            # refuses that node's occupied directory: a node resumed under it could never be judged.
            retrain_res = RETRAIN_NODE
            if retrain_res is not None and (
                entry_res == retrain_res or retrain_res in MANIFEST.ancestors(entry_res.id)
            ):
                raise RuntimeError(
                    f"STAGE_OVERRIDE={RESUME_STAGE!r} is {entry_res.id!r}, which RETRAIN_FROM (it resolved to "
                    f"{retrain_res.id!r}) covers: the chain loop would train it again from its parent instead of judging "
                    'the resumed node, and refuses its occupied directory. Set RETRAIN_FROM = "" and select Run all: '
                    "the loop then judges the resumed node before it consults any trunk."
                )
            stage_res = entry_res.reference
            budget_res = node_budget(stage_res)
            label_res = stage_label(stage_res)
            stage_dir_res = RunLayout(RUN_DIR).stages_dir / stage_dirname(MODEL_ID, stage_res)
            if not stage_dir_res.is_dir():
                _note = retired_stage_dir_note(RUN_DIR, stage_res)
                if _note is not None:
                    raise RuntimeError(f"STAGE_OVERRIDE={RESUME_STAGE!r}: {_note}. Start a new run (a fresh RUN_ID).")
            model_dir_res = StageLayout(stage_dir_res).checkpoints

            # A node that holds a verdict or an intact final pair has nothing to resume, whatever its
            # periodic checkpoints say (an early stop, or an N_ENVS that does not divide the
            # checkpoint cadence, leaves the newest one short of the budget): the chain loop
            # reuses or refuses a judged node and judges a finished one with its JUDGE branch. A
            # final pair a reclaim cut short during the final save (on a mount, the placeholder or the
            # published zip without its sidecar; elsewhere, a truncated file) is resumed over when the budget was spent (below).
            verdict_res = read_gate_verdict(stage_dir_res)
            final_pair_res = [model_dir_res / f"{label_res}_final{suffix}" for suffix in (".zip", "_vecnorm.pkl")]
            final_problem_res = checkpoint_pair_problem(*final_pair_res) if final_pair_res[0].exists() else None
            if verdict_res is not None or (final_pair_res[0].exists() and final_problem_res is None):
                held_res = "a gate verdict" if verdict_res is not None else f"its final pair {final_pair_res[0].name}"
                print(
                    f"Nothing to resume: {entry_res.id!r} already holds {held_res} in {stage_dir_res}; a finished node "
                    "is never retrained. The chain loop reuses or refuses a judged node and judges a finished "
                    "one with its JUDGE branch; training it further is a new attempt, in a fresh RUN_ID."
                )
            else:
                # Only PPO continues a periodic checkpoint in place (train_base._is_resume_continuation): a SAC load
                # restarts the step counter with an empty replay buffer and seeds nothing, so its first evaluation would
                # rewrite this node's evaluation history, ledgers and best models from the new session alone.
                # train_base.train refuses that load into this directory; refused here first, before anything is written.
                if ALGORITHM.lower() != "ppo":
                    raise RuntimeError(
                        f"ALGORITHM={ALGORITHM!r}: an interrupted {ALGORITHM.upper()} node cannot be continued in place. "
                        "Only PPO continues its step counter, best-model trackers and records from a periodic checkpoint; "
                        f"nothing persists {ALGORITHM.upper()}'s replay buffer, so a resume would rewrite {entry_res.id!r}'s "
                        "records from the new session alone. Train the node again in a fresh RUN_ID, with TRUNK_FROM naming "
                        "this run for its certified ancestors."
                    )
                print(f"Resuming {entry_res.id!r} (stage {stage_res!r}) from {model_dir_res}")
                # Warned, not refused: the chain loop after this cell trains toward BEHAVIOR's deliverable under this
                # checkout's code (the trainer itself refuses a changed recipe digest or label, before it writes anything).
                target_res = CHAIN[-1]  # BEHAVIOR's deliverable, TARGET_NODE: the chain ends at it
                keep_target_res = (
                    "To keep the run's target, interrupt the run before the chain loop (section 6) starts. "
                    "Restore the original BEHAVIOR and select Run all again. A finished node is skipped."
                )
                recorded_target_res = (read_json_object(RUN_DIR / DEFAULT_PROVENANCE_NAME) or {}).get(
                    "target_deliverable"
                )
                if recorded_target_res is not None and str(recorded_target_res) != target_res.key:
                    print(
                        f"WARNING: this run's provenance.json records the target deliverable {recorded_target_res!r}, and "
                        f"BEHAVIOR={BEHAVIOR!r} resolves to {target_res.key!r} ({target_res.id!r}): the chain loop after this "
                        f"resume would retarget the run. {keep_target_res}"
                    )
                record_res = read_recorded_stage_config(stage_dir_res) or {}
                run_res = record_res.get("run")
                recorded_budget_res = run_res.get("timesteps") if isinstance(run_res, dict) else None
                if type(recorded_budget_res) is int and recorded_budget_res > 0 and recorded_budget_res != budget_res:
                    raise ValueError(
                        f"The interrupted stage was started with {recorded_budget_res:,} timesteps. "
                        f"Restore the original settings (TOTAL_TIMESTEPS = {recorded_budget_res} for a custom budget) "
                        "before resuming."
                    )
                recorded_commit_res = record_res.get("git_commit")
                if isinstance(recorded_commit_res, str) and recorded_commit_res not in ("", "unknown"):
                    checkout_commit_res = get_git_commit()
                    if checkout_commit_res not in ("unknown", recorded_commit_res):
                        print(
                            f"WARNING: {entry_res.id!r} recorded git_commit {recorded_commit_res} in its stage_config.json, "
                            f"and this checkout is at {checkout_commit_res}: the rest of the node trains under this "
                            "checkout's code, and the trainer refuses the resume if its recipe digest, task or label differs "
                            "from the record. To use the recorded code, set REPO_REF (section 1) to "
                            f"{recorded_commit_res} in a fresh runtime only if that commit has compatible notebook helpers."
                        )

                # The newest periodic pair (SB3's {prefix}_{steps}_steps.zip and its matched
                # {prefix}_vecnormalize_{steps}_steps.pkl) that passes checkpoint_pair_problem, walked newest step
                # first: the newest pair is exactly the one an ungraceful runtime reclaim may have left truncated or
                # orphaned mid-write, so a bad newest candidate falls back to the next older step-point instead of
                # killing the resume. The library walks; the warnings, the two refusals and the report are this cell's.
                pair_res, skipped_res = newest_intact_periodic_pair(model_dir_res, label_res)
                for reason in skipped_res:
                    print(f"WARNING: skipping {reason}")
                if pair_res is None and not skipped_res:
                    raise RuntimeError(
                        f"No periodic checkpoint {label_res}_*_steps.zip in {model_dir_res} — "
                        "check that RUN_ID names the interrupted run and RUN_KIND matches the original session. "
                        f"Check that STAGE_OVERRIDE names its node (it resolved to "
                        f"{entry_res.id!r}: a number is the N of the stageN_* checkpoint names, not the resolve table's # "
                        "or the NN_ prefix)."
                    )
                if pair_res is None:
                    raise FileNotFoundError(
                        f"No intact periodic checkpoint pair {label_res}_<steps>_steps.zip + "
                        f"{label_res}_vecnormalize_<steps>_steps.pkl in {model_dir_res}. Skipped: "
                        + "; ".join(skipped_res)
                        + ". Deleting a corrupt newest pair by hand is no longer needed — the "
                        "trainer already fell back through every older step-point."
                    )
                steps_res, ckpt_res, vecnorm_ckpt_res = pair_res
                remaining_res = max(budget_res - steps_res, 0)
                print(f"Newest intact periodic checkpoint: {ckpt_res}")
                print(f"Matched VecNormalize:              {vecnorm_ckpt_res}")
                if skipped_res:
                    print(f"({len(skipped_res)} newer candidate(s) skipped as incomplete/corrupt — see warnings above)")
                print(f"Checkpoint steps: {steps_res:,} of {budget_res:,} — remaining budget: {remaining_res:,}")

                # A broken final pair means learn() returned and the final save began. Within one checkpoint cadence
                # of the budget that is a finished budget whose final save a reclaim cut short: the resume below
                # trains what is left and its final save replaces the pair. Further short it was an early stop, and
                # training such a node further is a new attempt (D-D16).
                cadence_res = recorded_checkpoint_interval(run_res)
                if final_problem_res is not None and remaining_res > cadence_res:
                    raise RuntimeError(
                        f"The final pair of {entry_res.id!r} is incomplete ({final_problem_res}), and its training ended "
                        f"{remaining_res:,} steps short of the {budget_res:,}-step budget, beyond the {cadence_res:,}-step "
                        "checkpoint cadence: an early stop whose final save was cut short, not an interruption. Training "
                        "it further is a new attempt: train the node again in a fresh RUN_ID, with TRUNK_FROM naming this "
                        "run for its certified ancestors."
                    )
                if final_problem_res is not None and remaining_res > 0:
                    print(
                        f"WARNING: the final pair of {entry_res.id!r} is incomplete ({final_problem_res}): the runtime "
                        "stopped during the final save, so the node resumes from its newest intact periodic pair, and "
                        "that resume's final save replaces the broken pair."
                    )
                if remaining_res == 0:
                    # The final save follows the last periodic one; a runtime stopped between the two, or
                    # during the final save, leaves a spent budget with no intact final pair, which the
                    # chain loop's JUDGE branch needs.
                    lost_res = (
                        "was never saved" if final_problem_res is None else f"is incomplete ({final_problem_res})"
                    )
                    raise RuntimeError(
                        f"{ckpt_res.name} already covers the {budget_res:,}-step budget of {entry_res.id!r}, but its final "
                        f"pair {final_pair_res[0].name} {lost_res} (the runtime stopped before the final save completed), so "
                        "the chain loop's JUDGE branch cannot judge it and there is nothing left to train: train the node "
                        "again in a fresh RUN_ID, with TRUNK_FROM naming this run for its certified ancestors."
                    )
                else:
                    # A complete bundle is immutable: nothing is resumed into it (this refusal writes nothing).
                    refuse_write_into_complete_run(RUN_DIR, what=f"Resuming {stage_res!r}")
                    # Nor a node the run holds as an ancestors/ record, nor under another trunk than trunk_run.json records
                    # (decision 4 (a); docs/KNOWN_ISSUES.md for cells run out of order): this refusal writes nothing either.
                    refuse_trunk_other_than_recorded(
                        RUN_DIR,
                        trunk_dir=TRUNK_DIR,
                        log_dir=MODEL_ID.path(LOG_BASE) / ALGORITHM.lower(),
                        what=f"Resuming {stage_res!r}",
                        resumed=entry_res,
                    )
                    resume_info = {
                        "stage": entry_res.id,
                        "checkpoint": str(ckpt_res),
                        "normalization": str(vecnorm_ckpt_res),
                        "completed": steps_res,
                        "remaining": remaining_res,
                    }
                    model_res, path_res, final_path_res, dir_res, vecnorm_res, results_res = train_stage(
                        stage=stage_res,
                        timesteps=remaining_res,
                        load_path=str(ckpt_res),
                        run_dir=RUN_DIR,
                        vecnorm_path=str(vecnorm_ckpt_res),
                        task_load_mode="resume_same_stage",
                        label=RUN_LABEL or None,
                        evaluate=False,  # the chain loop's JUDGE branch evaluates the node from disk
                    )

        self.resume_info = resume_info

    def train_chain(self, CHAIN=None) -> None:
        TRUNK_DIR = self.trunk_dir
        ALGORITHM = self.config.algorithm
        AUTO_DISCONNECT = self.config.auto_disconnect
        AUTO_TRUNK = self.auto_trunk
        BEHAVIOR = self.config.behavior
        EVALUATION_SEED = self.evaluation_seed
        IN_COLAB = self.in_colab
        LOG_BASE = self.log_base
        MANIFEST = self.manifest
        MODEL_ID = self.model_id
        NODE_HANDOFF = self.node_handoff
        NODE_RESULTS = self.node_results
        PLANT_IDENTITY = self.plant_identity
        QUICK_TEST = self.config.quick_test
        RETRAIN_FROM = self.config.retrain_from
        RETRAIN_NODE = self.retrain_node
        RUNS_ON_DRIVE = self.runs_on_drive
        RUN_DIR = self.run_dir
        RUN_LABEL = self.config.run_label
        SEED = self.config.seed
        SPECIES_CFG = self.species_cfg
        STAGE_CONFIGS = self.stage_configs
        TARGET_NODE = self.target_node
        TRUNK_FROM = self.config.trunk_from
        TRUNK_SELECTION = self.trunk_selection
        chain_results = self.chain_results
        completed_stages = self.completed_stages
        node_budget = self.node_budget
        plot_diagnostics_graphs = self.plot_diagnostics_graphs
        plot_training_curves = self.plot_training_curves
        save_run_bundle = self.save_run_bundle
        train_stage = self.train_stage
        write_training_summary = self.write_training_summary

        # ===== BEHAVIOR CHAIN LOOP =====
        # The notebook submits one resolved entry at a time. Python callers
        # may also run the entire chain with the same reuse and gate checks.
        if CHAIN is None:
            CHAIN = self.chain
        # Walks BEHAVIOR's chain root-first (BEHAVIOR_RECIPES_PLAN §4.7, decision D5)
        # and, per node, does exactly one of:
        #   (1) REUSE — a certified checkpoint already exists in RUN_DIR (a same-run
        #       re-run) or, for an ancestor, in TRUNK_FROM's run (§4.2: passed verdict,
        #       same gate, task digest and plant, chained by digest onto the parent resolved
        #       here — D-A17). TRUNK_FROM = "auto" (D-A25) selects TRUNK_DIR in the
        #       resolve cell: the run of the certification tree <algo>/ covering the most of the chain. A cross-run
        #       ancestor is recorded under ancestors/ and its handoff is loaded from the
        #       run that certified it (A10); the target node is never reused across runs (D-A18).
        #       A node RUN_DIR holds trained but unjudged (and not as an ancestors/ record) never comes from
        #       the trunk (decision 6 (b)): JUDGE below takes it, the RESUME cell does, or rule 4 refuses it.
        #   (2) JUDGE — trained (an intact final pair; the RESUME cell spent
        #       its budget, or the command-line widen tool wrote a widened root) but never
        #       judged: evaluate, then gate it like a trained node.
        #   (3) TRAIN — otherwise, from the parent's handoff along the declared edge
        #       ("initialize_next_stage"); a root loads nothing.
        # A frozen-null gate kind (recover) freezes its resolution BEFORE the node
        # trains and rolls the policy panel after. Every trained or judged node writes
        # its artifacts and the run bundle BEFORE the verdict is enforced — a failed
        # gate still publishes every certified deliverable above it — then releases
        # the runtime and raises. RETRAIN_FROM (D-A19) removes reuse for the named node
        # and its descendants; a recorded stage directory refuses to be overwritten
        # (D-A20), so every variant is a new run.
        from environments.shared import reporting
        from environments.shared.ancestors import AncestorReuseError, find_certified_ancestor, record_ancestor
        from environments.shared.config import ignored_hyperparameter_edits
        from environments.shared.curriculum import FROZEN_NULL_GATE_KINDS, checkpoint_pair_problem
        from environments.shared.harnesses.freeze_recovery_gate import (
            freeze_recovery_gate,
            roll_policy_panel,
            validate_recovery_resolution,
        )
        from environments.shared.recovery_evaluation import write_recovery_evidence
        from environments.shared.result_bundle import (
            ANCESTOR_RECORD_NAME,
            ANCESTORS_DIRNAME,
            read_gate_verdict,
            refuse_judging_off_the_resolved_parent,
            refuse_write_into_complete_run,
            sha256_file,
            unjudged_stage_dir,
        )
        from environments.shared.run_layout import RunLayout, StageLayout, stage_file
        from environments.shared.stage_manifest import stage_display_name
        from environments.shared.task_fingerprint import stage_task_fingerprint

        print(f"Behavior {BEHAVIOR!r} -> {TARGET_NODE.id}; chain: {' -> '.join(node.id for node in CHAIN)}")
        if AUTO_TRUNK:
            # D-A25: under TRUNK_FROM = "auto" the trunk is the resolve cell's selection for THIS
            # log directory — never a TRUNK_DIR the storage cell reset on a rerun (it starts at
            # None and only a pinned TRUNK_FROM fills it there).
            _selection = TRUNK_SELECTION
            if _selection is None or _selection.log_dir != MODEL_ID.path(LOG_BASE) / ALGORITHM.lower():
                raise RuntimeError(
                    "TRUNK_FROM = 'auto' but there is no trunk selection for this log directory in this "
                    "kernel. Check the settings and select Run all again."
                )
            TRUNK_DIR = _selection.run_dir
        stages_dir = RunLayout(Path(RUN_DIR)).stages_dir
        for NODE in CHAIN:
            stage = NODE.reference
            config = STAGE_CONFIGS[stage]
            stage_dir = stages_dir / stage_dirname(MODEL_ID, stage)
            if not stage_dir.is_dir():
                _note = retired_stage_dir_note(RUN_DIR, stage)
                if _note is not None:
                    raise RuntimeError(f'Node {NODE.id!r}: {_note}. Start a new run (RUN_ID = "").')
            gate_kind = config.get("curriculum_kwargs", {}).get("gate_kind")
            budget = node_budget(stage)
            print(
                f"\n{'#' * 60}\n# Node {NODE.id} (stage {stage}): {stage_display_name(stage, config['name'])} — gate {gate_kind}\n{'#' * 60}"
            )

            # The parent resolves first: a node is satisfied — by a checkpoint from
            # anywhere — only on top of its declared parent's certified handoff.
            parent = MANIFEST.parent_of(NODE.id)
            if parent is not None and parent.id not in NODE_HANDOFF:
                raise RuntimeError(
                    f"{NODE.id!r} warm-starts from {parent.id!r}, which is not certified in this session (NODE_HANDOFF). "
                    "Select Run all to retry from the start of the chain. a parent that failed its gate stops the chain there."
                )
            parent_handoff = NODE_HANDOFF[parent.id] if parent is not None else None
            task_sha256 = stage_task_fingerprint(MODEL_ID, stage, stage_config=config, plant_identity=PLANT_IDENTITY)[
                "task_sha256"
            ]

            # D-A19: RETRAIN_FROM covers the named node and every descendant — no reuse
            # candidates at all, they train here. D-A18: the target is only ever reused
            # from THIS run (an earlier run's target is that run's deliverable);
            # ancestors also look in TRUNK_DIR. RUN_DIR is tried first; only the
            # trunk candidate may follow ancestor records (D-A23). Decision 6 (b)
            # (ROW-4/6, amending D-A17 and D-C13): an ancestor RUN_DIR holds trained but unjudged is never taken from
            # the trunk; it is judged here, or refused as an interrupted node or (rule 4) as trained on another parent.
            # One the run holds as an ancestors/ record still consults the trunk (a root widened beside it is refused).
            covered = RETRAIN_NODE is not None and (
                NODE.id == RETRAIN_NODE.id or RETRAIN_NODE in MANIFEST.ancestors(NODE.id)
            )
            if covered:
                candidates = []
                print(f"Not reusing {NODE.id!r}: RETRAIN_FROM={RETRAIN_FROM!r} covers it. Training it here.")
            elif NODE.id == TARGET_NODE.id:
                candidates = [RUN_DIR]
            else:
                unjudged = unjudged_stage_dir(RUN_DIR, model_id=MODEL_ID, entry=NODE)
                if unjudged is not None and TRUNK_DIR is not None:
                    refuse_judging_off_the_resolved_parent(
                        unjudged,
                        entry=NODE,
                        parent_model_sha256=parent_handoff["model_sha256"] if parent_handoff is not None else None,
                    )
                    print(
                        f"Not consulting the trunk for {NODE.id!r}: {unjudged} holds checkpoints this run trained but never judged."
                    )
                candidates = [RUN_DIR] + ([TRUNK_DIR] if TRUNK_DIR is not None and unjudged is None else [])

            # (1) REUSE — every refusal is printed with its reason, never silent.
            ancestor = None
            for candidate in candidates:
                try:
                    ancestor = find_certified_ancestor(
                        candidate,
                        model_id=MODEL_ID,
                        entry=NODE,
                        current_task_sha256=task_sha256,
                        plant_identity=PLANT_IDENTITY,
                        # D-A22 (rule 7): the block this session would judge the node under —
                        # the one save_stage_config records as 'curriculum'.
                        current_gate_config=config.get("curriculum_kwargs", {}),
                        parent_model_sha256=parent_handoff["model_sha256"] if parent_handoff is not None else None,
                        # D-A23: a trunk that itself reused a node resolves it through its
                        # ancestors/ record to the run that certified it. Never for RUN_DIR:
                        # this run's own record marks a cross-run reuse, not a node of ours.
                        follow_records=candidate is not RUN_DIR,
                    )
                    break
                except AncestorReuseError as exc:
                    print(f"Not reusing {NODE.id!r} from {candidate}: {exc}")
            if ancestor is not None:
                same_run = candidate == RUN_DIR
                # D-A21: reuse carries the ancestor's recipe. An edit to this node's
                # algorithm block or shaping keys since the ancestor was trained is
                # IGNORED — say so, and say how to train it here. Never a refusal.
                ignored_edits = ignored_hyperparameter_edits(config, ALGORITHM, ancestor.stage_dir)
                if ignored_edits:
                    if ignored_edits == ["ppo.critic_phase"]:
                        # CRITIC_PHASE alone differs from the certified node's recipe: nothing to do. The next node's warm
                        # start drops or re-phases the critic's phase inputs as that node declares.
                        print(
                            f"Note: certified {NODE.id!r} from run {ancestor.run_id} was trained with another [ppo] "
                            "critic_phase than CRITIC_PHASE gives it here; reuse keeps it as it was certified, and the next "
                            "node's warm start drops or re-phases its critic's phase inputs as that node declares (the actor "
                            "is unchanged). Nothing to do: RETRAIN_FROM would train it again here."
                        )
                    else:
                        print(
                            f"WARNING: reusing certified {NODE.id!r} from run {ancestor.run_id} ignores this run's "
                            f"hyperparameter edit: {', '.join(ignored_edits)} differ from the ancestor's recorded "
                            f"stage_config.json, and reuse trains nothing. Set RETRAIN_FROM = {NODE.id!r} to train "
                            f"{NODE.id!r} here under the edited configuration."
                        )
                if same_run:
                    # This run's own certified node (a re-run of this cell in the same
                    # RUN_DIR): its results re-enter the bundle from the verdict.
                    stage_result = ancestor.verdict.get("stage_result")
                    if not isinstance(stage_result, dict):
                        raise RuntimeError(
                            f"{stage_file(ancestor.stage_dir, 'gate_verdict.json')} records no stage_result to re-enter the bundle with"
                        )
                    NODE_RESULTS[NODE.id] = dict(stage_result)
                    completed_stages.append((stage, ancestor.stage_dir))
                    print(f"Reusing this run's certified {NODE.id!r}: {ancestor.handoff_name} ({ancestor.model_stem})")
                else:
                    # A cross-run ancestor is recorded under ancestors/ with its original
                    # provenance (small JSON records, never the checkpoint pair); the
                    # handoff loads it from the run that certified it (A10). A complete
                    # bundle is immutable: a record it does not hold yet is refused.
                    if not (Path(RUN_DIR) / ANCESTORS_DIRNAME / NODE.id / ANCESTOR_RECORD_NAME).is_file():
                        refuse_write_into_complete_run(
                            RUN_DIR, what=f"Recording {NODE.id!r} from run {ancestor.run_id}"
                        )
                    record_ancestor(RUN_DIR, ancestor)
                    print(
                        f"Reusing certified {NODE.id!r} from run {ancestor.run_id}: {ancestor.handoff_name} ({ancestor.model_stem})"
                    )
                reporting.print_stage_diagnostics(
                    ancestor.stage_dir, model_id=MODEL_ID, reused_verdict=ancestor.verdict
                )
                NODE_HANDOFF[NODE.id] = {
                    "model": ancestor.model_stem,
                    "vecnorm": str(ancestor.normalization_path),
                    "stage_dir": ancestor.stage_dir,
                    "run_dir": ancestor.source_run_dir,
                    "run_id": None if same_run else ancestor.run_id,
                    "model_sha256": ancestor.model_sha256,
                    "normalization_sha256": ancestor.normalization_sha256,
                    "reused": True,
                    "decision": "reuse",
                }
                continue

            # What the stage directory already holds decides between JUDGE and TRAIN.
            # An existing verdict the reuse rule refused is never retrained over.
            model_dir = StageLayout(stage_dir).checkpoints
            final_stem = model_dir / f"{stage_label(stage)}_final"
            final_vecnorm = f"{final_stem}_vecnorm.pkl"
            verdict = read_gate_verdict(stage_dir)
            if verdict is not None and not covered:
                if not verdict["passed"]:
                    raise RuntimeError(
                        f"{NODE.id!r} already holds a FAILED gate verdict in {stage_dir}: "
                        + "; ".join(verdict["failures"])
                        + ". A failed node is never silently retrained: start a new run (a fresh RUN_ID, an id no run uses: "
                        'RUN_ID = "" re-enters this run through the memo) for a new attempt.'
                    )
                raise RuntimeError(
                    f"{NODE.id!r} holds a passed gate verdict in {stage_dir} that the reuse rule refused (the reason is "
                    "printed above). Preserve the existing verdict and completed bundle. Backfill only reads existing "
                    "evidence. Older single-heading holds need fresh checkpoint selection and six-heading certification "
                    "with matching VecNormalize statistics. For a new training attempt, set a fresh explicit RUN_ID "
                    '(RUN_ID = "" can re-enter this run through the memo).'
                )
            # A complete bundle is immutable (docs/RESULT_BUNDLES.md). The resolve cell refused every session it could
            # predict would judge or train into one; this catches the rest (a node held only as an ancestors/ record that
            # TRUNK_DIR no longer certifies) before the node's first write.
            refuse_write_into_complete_run(RUN_DIR, what=f"Judging or training {NODE.id!r}")
            # Only an intact final pair is a finished node: one a reclaim cut short during the final save is
            # an interrupted node, which the RESUME cell resumes over (the same check as its periodic walk).
            final_problem = None
            if not covered and verdict is None and Path(f"{final_stem}.zip").exists():
                final_problem = checkpoint_pair_problem(Path(f"{final_stem}.zip"), Path(final_vecnorm))
            if (
                not covered
                and verdict is None
                and Path(f"{final_stem}.zip").exists()
                and Path(final_vecnorm).exists()
                and final_problem is None
            ):
                # (2) JUDGE
                decision = "judge"
                print(f"Judging {NODE.id!r}: {stage_dir} holds trained checkpoints but no gate verdict.")
                model, handoff_stem, final_model_path, handoff_vecnorm, results = evaluate_stage_checkpoints(
                    SPECIES_CFG,
                    STAGE_CONFIGS[stage],
                    stage,
                    ALGORITHM,
                    stage_dir,
                    final_path=final_stem,
                    final_vecnorm_path=final_vecnorm,
                    timesteps=budget,
                    duration_seconds=read_stage_duration(stage_dir) or 0.0,
                    plant_identity=PLANT_IDENTITY,
                    evaluation_seed=EVALUATION_SEED,
                )
            elif not covered and verdict is None and any(model_dir.glob("*.zip")):
                raise RuntimeError(
                    f"{stage_dir} holds checkpoints but no completed stage "
                    f"({final_problem or final_stem.name + '.zip is missing'}): an interrupted node. Set MODE to resume and STAGE_OVERRIDE = "
                    f"{stage!r} in section 2 and select Run all again: it finishes the budget (resuming over a "
                    "final pair cut short at the end of it), then this loop judges the node (a budget its periodic checkpoints already spent "
                    "without an intact final pair is refused there: that node trains again in a fresh RUN_ID). It is never "
                    "retrained from scratch over them."
                )
            else:
                # (3) TRAIN
                decision = "train"
                # One behavior a session (2026-11-28): only BEHAVIOR's deliverable trains here, besides a node RETRAIN_FROM
                # covers and a QUICK_TEST pipeline check. Any other node is an ancestor this session could not reuse (the
                # reasons are printed above): stop before anything is written for it rather than spend the session on it.
                if NODE.id != TARGET_NODE.id and not covered and not QUICK_TEST:
                    if (Path(RUN_DIR) / ANCESTORS_DIRNAME / NODE.id / ANCESTOR_RECORD_NAME).is_file():
                        # A node this run reuses through its own ancestors/ record: another trunk is refused as a second
                        # parent, and a retrain as a node both reused and trained, so only the recorded trunk serves it.
                        _remedy = (
                            "this run reuses it through its ancestors/ record, which no trunk certifies in this session: set "
                            "TRUNK_FROM to the trunk trunk_run.json records if that run still certifies it, or start a fresh "
                            "RUN_ID"
                        )
                    else:
                        _remedy = (
                            f"train it in a session of its own (BEHAVIOR = {NODE.recipe or NODE.id!r}) and point TRUNK_FROM "
                            "at that run, or "
                            if NODE.deliverable
                            else ""
                        ) + f"set RETRAIN_FROM = {NODE.id!r} to train it here on purpose"
                    _where = "this run or the trunk" if TRUNK_DIR is not None else "this run, and no trunk was selected"
                    halt(
                        f"Refusing to train {NODE.id!r} on the way to {TARGET_NODE.id!r}: one session trains one behavior, "
                        f"and {NODE.id!r} could not be reused from {_where} (TRUNK_FROM = "
                        f"{TRUNK_FROM!r}; the reasons are printed above). Nothing was written for it: "
                        f"{_remedy}.",
                        in_colab=IN_COLAB,
                        auto=AUTO_DISCONNECT,
                        flush_drive=RUNS_ON_DRIVE,
                    )
                if parent_handoff is not None:
                    load_path, vecnorm_path, task_load_mode = (
                        parent_handoff["model"],
                        parent_handoff["vecnorm"],
                        "initialize_next_stage",
                    )
                else:
                    load_path, vecnorm_path, task_load_mode = None, None, "resume_same_stage"
                # PRE-REGISTRATION for a frozen-null gate kind (recover): thresholds and
                # null panels freeze BEFORE the policy trains, so it is never judged
                # against a moving target. The brace null is the parent's handoff held
                # at its post-settle mean action, so a root has nothing to freeze from.
                if gate_kind in FROZEN_NULL_GATE_KINDS and parent_handoff is None:
                    raise RuntimeError(
                        f"{NODE.id!r} is judged by the frozen-null gate {gate_kind}, whose brace null needs a parent "
                        "checkpoint, but it is a root of the manifest"
                    )
                if gate_kind in FROZEN_NULL_GATE_KINDS and not stage_file(stage_dir, "gate_resolution.json").exists():
                    assert parent_handoff is not None
                    print(f"Freezing the {gate_kind} resolution for {NODE.id!r} (statue + brace null panels)...")
                    freeze_recovery_gate(
                        stage_dir,
                        model_id=MODEL_ID,
                        stage=stage,
                        policy_zip=f"{parent_handoff['model']}.zip",
                        vecnorm=parent_handoff["vecnorm"],
                        algorithm=ALGORITHM,
                    )
                if gate_kind in FROZEN_NULL_GATE_KINDS:
                    assert parent_handoff is not None
                    # Refuse stale calibrations or abbreviated rehearsal panels before
                    # spending the training budget.
                    validate_recovery_resolution(
                        stage_dir,
                        model_id=MODEL_ID,
                        stage=stage,
                        policy_zip=f"{parent_handoff['model']}.zip",
                        vecnorm=parent_handoff["vecnorm"],
                        algorithm=ALGORITHM,
                    )
                model, handoff_stem, final_model_path, _stage_dir, handoff_vecnorm, results = train_stage(
                    stage=stage,
                    timesteps=budget,
                    run_dir=RUN_DIR,
                    load_path=load_path,
                    vecnorm_path=vecnorm_path,
                    task_load_mode=task_load_mode,
                    parent_run_id=parent_handoff["run_id"] if parent_handoff is not None else None,
                    label=RUN_LABEL or None,
                )

            # A frozen-null kind rolls the trained policy over EXACTLY the frozen panel:
            # same seeds, same push schedules, same calibrated judge as the frozen
            # nulls. A missing, tampered or stale-task resolution refuses here.
            panel_successes = None
            if gate_kind in FROZEN_NULL_GATE_KINDS:
                panel_evidence = roll_policy_panel(
                    stage_dir,
                    f"{handoff_stem}.zip",
                    handoff_vecnorm,
                    model_id=MODEL_ID,
                    stage=stage,
                    algorithm=ALGORITHM,
                )
                write_recovery_evidence(stage_dir, panel_evidence)
                panel_successes = panel_evidence.successes_by_seed()
                print(
                    f"Policy panel on the frozen seeds: {sum(panel_successes.values())}/{len(panel_successes)} episodes recovered"
                )

            # Artifacts: summary, videos, graphs — and the gate verdict, judged through
            # the one shared reporting.gates.evaluate_stage_gate, recorded onto the
            # results dict and written to gate_verdict.json (what reuse reads later).
            results = generate_stage_artifacts(
                species_cfg=SPECIES_CFG,
                stage_config=config,
                stage=stage,  # type: ignore[arg-type]  # Stage references may also be manifest IDs.
                algorithm=ALGORITHM,
                stage_dir=stage_dir,
                seed=SEED,
                stage_results=results,
                recovery_successes_by_seed=panel_successes,
            )
            reporting.print_stage_diagnostics(stage_dir, results, model_id=MODEL_ID)
            NODE_RESULTS[NODE.id] = results
            completed_stages.append((stage, stage_dir))
            display_stage_videos(stage_dir)
            plot_training_curves([(stage, stage_dir)], STAGE_CONFIGS, ALGORITHM)
            plot_diagnostics_graphs([(stage, stage_dir)], STAGE_CONFIGS, ALGORITHM)

            # Summary and bundle BEFORE the gate check, so every certified deliverable
            # above a failure is published (result schema v4: the bundle is `partial`).
            write_training_summary(RUN_DIR, chain_results())
            save_run_bundle(chain_results(), model_id=MODEL_ID)

            # Enforce the recorded verdict. halt releases the runtime, then raises: the raise
            # stops "Run all", so the auto-disconnect cell at the end would never execute.
            if not results["publication_gate_passed"]:
                _gate_msg = f"{NODE.id} failed its curriculum gate: " + "; ".join(results["gate_failures"]) + "."
                halt(_gate_msg, in_colab=IN_COLAB, auto=AUTO_DISCONNECT, flush_drive=RUNS_ON_DRIVE)
            print(f"{NODE.id}: gate PASSED ({gate_kind}); handoff {handoff_stem}.zip")
            NODE_HANDOFF[NODE.id] = {
                "model": handoff_stem,
                "vecnorm": handoff_vecnorm,
                "stage_dir": stage_dir,
                "run_dir": RUN_DIR,
                "run_id": None,
                "model_sha256": sha256_file(f"{handoff_stem}.zip"),
                "normalization_sha256": sha256_file(handoff_vecnorm),
                "reused": False,
                "decision": decision,
            }

    def repair(self) -> None:
        ALGORITHM = self.config.algorithm
        BEHAVIOR = self.config.behavior
        CHAIN = self.chain
        MANIFEST = self.manifest
        MODEL_ID = self.model_id
        REPAIR_MEDIA = self.config.repair_media
        RUN_DIR = self.run_dir
        SEED = self.config.seed
        SPECIES_CFG = self.species_cfg
        STAGE_CONFIGS = self.stage_configs
        TARGET_NODE = self.target_node
        write_run_report_quietly = self.write_run_report_quietly

        # ===== REGENERATE MISSING MEDIA — opt-in =====

        if REPAIR_MEDIA:
            from environments.shared import reporting as _repair_reporting
            from environments.shared.file_io import read_json_object
            from environments.shared.plant_contract import PlantCompatibilityError
            from environments.shared.reporting import missing_stage_media, regenerate_stage_media
            from environments.shared.reporting.media_runtime import (
                UNFINISHED_MEDIA_STATUSES,
                read_media_status,
                unfinished_media_entries,
                unfinished_media_steps,
            )
            from environments.shared.result_bundle import (
                ANCESTOR_RECORD_NAME,
                ANCESTORS_DIRNAME,
                GATE_VERDICT_FILENAME,
                read_bundle_status,
                read_gate_verdict,
            )
            from environments.shared.run_layout import DEFAULT_PROVENANCE_NAME, RunLayout, stage_file
            from environments.shared.stage_manifest import stage_dir_candidates

            # The library of 2026-12-10 that first had this cell raised the task-or-gate refusal as a plain ValueError: at a
            # stage's training commit (REPO_REF) that refusal does not arise, and any other is said as one.
            StageConfigMismatchError: type[ValueError] = getattr(
                _repair_reporting, "StageConfigMismatchError", None
            ) or type("StageConfigMismatchError", (ValueError,), {})
            _repair_run = Path(RUN_DIR)
            _repair_provenance = read_json_object(_repair_run / DEFAULT_PROVENANCE_NAME)
            _layout = RunLayout(_repair_run, provenance=_repair_provenance)
            _repair_stages = _layout.stages_dir
            # The nodes the publish cell publishes, walked as it walks them: root first, an ancestor this run reused from
            # another run skipped (its media are that run's), and stopping after the first FAILED verdict. Nothing is written
            # while the walk reads.
            _repair_todo, _repair_judged_ids, _repair_reused_ids, _repair_unjudged, _repair_failed = (
                [],
                [],
                [],
                [],
                None,
            )
            for _repair_entry in CHAIN:
                # In any layout generation, as the publish cell finds a stage directory.
                _repair_names = stage_dir_candidates(MODEL_ID, _repair_entry.reference)
                _repair_dir = next(
                    (_repair_stages / name for name in _repair_names if (_repair_stages / name).is_dir()),
                    _repair_stages / _repair_names[0],
                )
                _repair_reused = _repair_run / ANCESTORS_DIRNAME / _repair_entry.id / ANCESTOR_RECORD_NAME
                if _repair_entry.id != TARGET_NODE.id and _repair_reused.is_file():
                    print(f"{_repair_entry.id}: reused from another run; skipped (its media belong to that run)")
                    _repair_reused_ids.append(_repair_entry.id)
                    continue
                _repair_verdict = read_gate_verdict(_repair_dir)
                if _repair_verdict is None:
                    print(
                        f"{_repair_entry.id}: no gate verdict in this run; skipped (the chain loop judges a node and draws its media)"
                    )
                    _repair_unjudged.append(_repair_entry.id)
                    continue
                _repair_judged_ids.append(_repair_entry.id)
                for _repair_line in unfinished_media_steps(read_media_status(_repair_dir)):
                    print(f"{_repair_entry.id}: the last attempt: {_repair_line}")
                _repair_missing = missing_stage_media(_repair_dir)
                if _repair_missing:
                    _repair_todo.append((_repair_entry, _repair_dir, _repair_missing))
                else:
                    print(f"{_repair_entry.id}: has its figures and replays; nothing to regenerate")
                if not _repair_verdict["passed"]:
                    _repair_failed = _repair_entry.id
                    break

            # Only legacy bundles must publish the regenerated files and every judged node together.
            for _repair_entry in MANIFEST.stages:
                if (
                    _repair_todo
                    and not _layout.uses_run_reports
                    and _repair_entry.id not in _repair_judged_ids
                    and _repair_entry.id not in _repair_reused_ids
                ):
                    _other_verdicts = [
                        _path
                        for name in stage_dir_candidates(MODEL_ID, _repair_entry.reference)
                        if (_path := stage_file(_repair_stages / name, GATE_VERDICT_FILENAME)).is_file()
                    ]
                    if _other_verdicts:
                        _repair_where = (
                            f"it lies below {_repair_failed!r}, whose verdict FAILED, where the chain loop stops"
                            if _repair_entry in CHAIN
                            else f"it is not on the chain of BEHAVIOR={BEHAVIOR!r} ({' -> '.join(node.id for node in CHAIN)})"
                        )
                        print(
                            f"WARNING: nothing regenerated: {_repair_entry.id!r} is judged in run {_repair_run.name!r} "
                            f"({_other_verdicts[0]}), and {_repair_where}, so the publisher would refuse to publish the run "
                            "and the new files would stay undeclared. If the run was trained toward another node, set "
                            "BEHAVIOR to the original target and select Run all."
                        )
                        _repair_todo = []

            if _repair_todo and not _layout.uses_run_reports and read_bundle_status(RUN_DIR) == "complete":
                print(
                    f"WARNING: nothing regenerated: run {_repair_run.name!r}'s result bundle is complete, and a complete bundle "
                    f"is immutable, so the media of {', '.join(entry.id for entry, _, _ in _repair_todo)} cannot be added to it. "
                    "Remove repair_media from ADVANCED."
                )
                _repair_todo = []
            # Never regenerate media under another target.
            _repair_target = (_repair_provenance or {}).get("target_deliverable")
            if _repair_todo and _repair_target is not None and str(_repair_target) != TARGET_NODE.key:
                raise RuntimeError(
                    f"Regenerating this run's media is refused before anything is written: its provenance.json records the "
                    f"target deliverable {_repair_target!r}, and BEHAVIOR={BEHAVIOR!r} resolves to {TARGET_NODE.id!r}. "
                    "Restore the original BEHAVIOR and select Run all."
                )

            _repair_done, _repair_unfinished = [], []
            # What was drawn again and again did not finish, by step: the replays (a renderer that stalled, crashed or raised)
            # and the figures (drawn with matplotlib, which no runtime changes); a node refused for another task or gate (drawn
            # at its training commit); and one refused for a cause its warning names (fixed here).
            _repair_replays_left, _repair_figures_left, _repair_refused, _repair_errors = [], [], [], []
            for _repair_entry, _repair_dir, _repair_missing in _repair_todo:
                print(
                    f"{_repair_entry.id}: regenerating its {' and '.join(_repair_missing)} in "
                    f"{_layout.stage_reports(_repair_dir)}"
                )
                _repair_drawn = set(_repair_missing)
                _repair_record: dict[str, Any] | None
                try:
                    _repair_record = regenerate_stage_media(
                        SPECIES_CFG,
                        STAGE_CONFIGS[_repair_entry.reference],
                        _repair_entry.reference,
                        ALGORITHM,
                        _repair_dir,
                        SEED,
                        figures="figures" in _repair_missing,
                        replays="replays" in _repair_missing,
                    )
                except PlantCompatibilityError as _repair_refusal:
                    # The figures step ran first; the replays were refused: the checkpoint is of another plant of the model,
                    # which no runtime or commit changes, so they are not left to draw. The figures are read as any are.
                    _repair_unfinished.append(f"{_repair_entry.id}: replays refused: {_repair_refusal}")
                    _repair_record, _repair_drawn = read_media_status(_repair_dir), _repair_drawn - {"replays"}
                except StageConfigMismatchError as _repair_refusal:
                    # Refused before it wrote anything: a verdict judged on another task or gate than this checkout's.
                    _repair_refused.append(_repair_entry.id)
                    _repair_unfinished.append(f"{_repair_entry.id}: not regenerated: {_repair_refusal}")
                    continue
                except ValueError as _repair_refusal:
                    # Refused before it wrote anything, for a cause the message names (a mistyped MESOZOIC_REPLAY_* variable,
                    # a plant contract this checkout cannot read).
                    _repair_errors.append(_repair_entry.id)
                    _repair_unfinished.append(f"{_repair_entry.id}: not regenerated: {_repair_refusal}")
                    continue
                # The outcome of each step drawn here, as media_status.json records it.
                _repair_steps = (_repair_record or {}).get("steps")
                _repair_steps = {
                    _repair_step: _repair_outcome
                    for _repair_step, _repair_outcome in (
                        _repair_steps.items() if isinstance(_repair_steps, dict) else ()
                    )
                    if _repair_step in _repair_drawn and isinstance(_repair_outcome, dict)
                }
                for _repair_status, _repair_line in unfinished_media_entries({"steps": _repair_steps}):
                    _repair_unfinished.append(f"{_repair_entry.id}: {_repair_line}")
                _repair_left = {
                    _repair_step
                    for _repair_step, _repair_outcome in _repair_steps.items()
                    if _repair_outcome.get("status") in UNFINISHED_MEDIA_STATUSES
                }
                if _repair_left - {"figures"}:
                    _repair_replays_left.append(_repair_entry.id)
                if "figures" in _repair_left:
                    _repair_figures_left.append(_repair_entry.id)
                if _repair_drawn and not _repair_left:
                    _repair_done.append(_repair_entry.id)
                if "replays" in _repair_drawn:
                    display_stage_videos(_repair_dir)
            for _repair_line in _repair_unfinished:
                print(f"WARNING: {_repair_line}")
            if _repair_replays_left:
                print(
                    f"WARNING: the replays of {', '.join(_repair_replays_left)} did not finish again (above). When the "
                    "renderer stalled, crashed or raised, retry the repair on a runtime whose setup render check passes (a "
                    "GPU runtime: Runtime > Change runtime type); a replay that fails the same way there fails for another "
                    "cause."
                )
            if _repair_figures_left:
                print(
                    f"WARNING: figures of {', '.join(_repair_figures_left)} failed again (the traceback is above). Figures are "
                    "drawn with matplotlib, not the renderer, so repair fails the same way on any runtime until that cause "
                    "is fixed."
                )
            if _repair_refused:
                print(
                    f"WARNING: {', '.join(_repair_refused)} was not regenerated (above): draw its media first at the commit "
                    "its stage was trained at."
                )
            if _repair_errors:
                print(
                    f"WARNING: {', '.join(_repair_errors)} was not regenerated (above): fix the cause its warning names, then "
                    "retry the repair."
                )
            if _layout.uses_run_reports and _repair_todo:
                if _repair_done:
                    print(f"Regenerated the media of {', '.join(_repair_done)}. No need to republish the bundle.")
                # A configuration refusal happens before rendering and leaves the entire report untouched.
                if _repair_done or _repair_replays_left or _repair_figures_left:
                    write_run_report_quietly()
            elif _repair_replays_left or _repair_figures_left or _repair_refused or _repair_errors:
                # Publishing a run whose target passed seals it complete: the media it lacks then are given up for good.
                print(
                    (f"Regenerated the media of {', '.join(_repair_done)}. " if _repair_done else "")
                    + "Publish the run only once the media above are drawn, or to give them up for good: a run whose target "
                    "passed is sealed complete when it is published (by the publisher, or by the chain loop once it judges "
                    "a node), and a complete bundle is immutable, so they could never be added."
                )
            elif _repair_done and _repair_unjudged:
                # The publish cell refuses a run with a node of the chain it cannot judge: the chain loop judges it first.
                print(
                    f"Regenerated the media of {', '.join(_repair_done)}. {', '.join(_repair_unjudged)} is not judged in this "
                    "run. Remove repair_media from ADVANCED. For interrupted PPO training, select resume, set STAGE_OVERRIDE and "
                    "restore TRUNK_FROM. Select Run all to finish judging and publish the run with the new files."
                )
            elif _repair_done:
                print(
                    f"Regenerated the media of {', '.join(_repair_done)}. Publish the run now. "
                    "Replace repair_media with publish_run in ADVANCED, keeping its value True and the same run_id. "
                    "Select Run all so the result bundle declares the new files."
                )
            elif not _repair_unfinished:
                print("Nothing regenerated.")

    def publish(self) -> None:
        BEHAVIOR = self.config.behavior
        CHAIN = self.chain
        MANIFEST = self.manifest
        MODEL_ID = self.model_id
        NODE_RESULTS = self.node_results
        PUBLISH_RUN = self.config.publish_run
        RUN_DIR = self.run_dir
        SPECIES_CFG = self.species_cfg
        STAGE_CONFIGS = self.stage_configs
        TARGET_NODE = self.target_node
        chain_results = self.chain_results
        save_run_bundle = self.save_run_bundle
        write_training_summary = self.write_training_summary

        # ===== PUBLISH THIS RUN — opt-in =====

        if PUBLISH_RUN:
            from environments.shared.curriculum import select_handoff_checkpoint
            from environments.shared.file_io import read_json_object
            from environments.shared.result_bundle import (
                ANCESTOR_RECORD_NAME,
                ANCESTORS_DIRNAME,
                GATE_VERDICT_FILENAME,
                ResultBundleError,
                read_bundle_status,
                read_gate_verdict,
                refuse_write_into_complete_run,
                sha256_file,
                validate_result_bundle,
            )
            from environments.shared.run_layout import DEFAULT_PROVENANCE_NAME, RunLayout, StageLayout, stage_file
            from environments.shared.stage_manifest import stage_dir_candidates

            _publish_run = Path(RUN_DIR)
            _publish_ids = {entry.key: entry.id for entry in MANIFEST.stages}
            _publish_again = "restore the original BEHAVIOR and select Run all"

            # A complete bundle is published and immutable: nothing to write, not even a changed replication record (this
            # refusal writes nothing; an unreadable manifest is refused with its own reason).
            try:
                refuse_write_into_complete_run(RUN_DIR, what="Publishing this run")
            except ResultBundleError as _publish_refusal:
                if read_bundle_status(RUN_DIR) != "complete":
                    raise
                raise ResultBundleError(
                    f"Run {_publish_run.name!r} is already published. Its result bundle is complete and immutable. "
                    "Nothing was written. Remove publish_run from ADVANCED. For a seed replicate that certified "
                    "after publication, see docs/RESULT_BUNDLES.md. Only the replication record can be refreshed."
                ) from _publish_refusal
            # Nor is the run retargeted: the target its last bundle recorded is the one BEHAVIOR must resolve to (a run that
            # never wrote a bundle records none). A shallower target would drop the nodes below it from a bundle sealed
            # complete under it, which then stays immutable.
            _publish_provenance = read_json_object(_publish_run / DEFAULT_PROVENANCE_NAME)
            _publish_stages = RunLayout(_publish_run, provenance=_publish_provenance).stages_dir
            _publish_target = (_publish_provenance or {}).get("target_deliverable")
            if _publish_target is not None and str(_publish_target) != TARGET_NODE.key:
                _publish_target_id = _publish_ids.get(str(_publish_target), str(_publish_target))
                raise RuntimeError(
                    f"Publishing this run is refused before anything is written: its provenance.json records the target "
                    f"deliverable {_publish_target_id!r}, and BEHAVIOR={BEHAVIOR!r} resolves to {TARGET_NODE.id!r}, so "
                    f"publishing would retarget the run. Set BEHAVIOR = {_publish_target_id!r} and select Run all."
                )

            # A run that holds no node of the model, neither a stage directory nor an ancestors/ record, is no run to
            # publish: RUN_ID names the wrong run, or RUN_ID = "" in a fresh runtime let the storage cell open a new one.
            # Running the chain loop on it would train the whole chain into that run.
            if not (_publish_run / ANCESTORS_DIRNAME).is_dir() and not any(
                (_publish_stages / name).is_dir()
                for _publish_stage in MANIFEST.stages
                for name in stage_dir_candidates(MODEL_ID, _publish_stage.reference)
            ):
                raise RuntimeError(
                    f"Publishing this run is refused before anything is written: run {_publish_run.name!r} ({_publish_run}) "
                    f"holds no node of {MODEL_ID.species} {MODEL_ID.embodiment}, neither a stage directory nor an "
                    f"{ANCESTORS_DIRNAME}/ record, so there is nothing to publish. Set run_id in ADVANCED to the "
                    "existing run to publish and select Run all. Keep publish_run enabled to skip training."
                )

            # BEHAVIOR's chain, root first, read from the run's own records as the chain loop would meet it. An ancestor's
            # ancestors/<id> record stands for it, as in the chain loop's cross-run reuse (the bundle writer reads it, and a
            # verdict of the run's own beside it is not published); the target never is reused from another run (D-A18).
            # Every other node is judged in this run (a gate_verdict.json in its stage directory) and re-enters the bundle
            # from that verdict, as the chain loop's REUSE branch re-enters a node of this run. The walk stops after the first
            # FAILED verdict, where the chain loop halted after publishing it. Any other node is refused by name.
            _publish_judged, _publish_reused, _publish_failed = {}, [], None
            for _publish_entry in CHAIN:
                # In any layout generation, as the reuse rule finds a stage directory (stage_dir_candidates).
                _publish_names = stage_dir_candidates(MODEL_ID, _publish_entry.reference)
                _publish_dir = next(
                    (_publish_stages / name for name in _publish_names if (_publish_stages / name).is_dir()),
                    _publish_stages / _publish_names[0],
                )
                _publish_record = _publish_run / ANCESTORS_DIRNAME / _publish_entry.id / ANCESTOR_RECORD_NAME
                if _publish_entry.id != TARGET_NODE.id and _publish_record.is_file():
                    _publish_reused.append(_publish_entry.id)
                    continue
                _publish_verdict = read_gate_verdict(_publish_dir)
                if _publish_verdict is None:
                    _publish_why = (
                        "and the target is never reused from another run (D-A18)"
                        if _publish_entry.id == TARGET_NODE.id
                        else f"nor recorded as a reused ancestor (no {_publish_record})"
                    )
                    raise RuntimeError(
                        f"Publishing this run is refused before anything is written: {_publish_entry.id!r} is not judged in "
                        f"run {_publish_run.name!r} (no {GATE_VERDICT_FILENAME} in {_publish_dir}), {_publish_why}. "
                        f"BEHAVIOR={BEHAVIOR!r} resolves to {TARGET_NODE.id!r}. If the target is wrong, {_publish_again}. "
                        "Otherwise remove publish_run from ADVANCED and select Run all to judge or train this stage. "
                        "For interrupted PPO training, select resume, set STAGE_OVERRIDE and restore TRUNK_FROM."
                    )
                if not isinstance(_publish_verdict.get("stage_result"), dict):
                    raise RuntimeError(
                        f"{stage_file(_publish_dir, GATE_VERDICT_FILENAME)} records no stage_result to re-enter the bundle with. Nothing "
                        "has been written. Only for an incomplete run with admissible evidence, "
                        "run environments/shared/scripts/backfill_gate_verdict.py --force on that directory. "
                        "A single-heading hold needs fresh selection and six-heading certification. See section 6."
                    )
                _publish_judged[_publish_entry.id] = (_publish_entry, _publish_dir, _publish_verdict)
                if not _publish_verdict["passed"]:
                    _publish_failed = _publish_entry.id
                    break
            # A verdict this publication would leave out (a node off the chain, or below the failed one, as the manual cell
            # writes them) would drop that node from the run's bundle: refused, before anything is written.
            for _publish_entry in MANIFEST.stages:
                if _publish_entry.id in _publish_judged or _publish_entry.id in _publish_reused:
                    continue
                _publish_left = [
                    _path
                    for name in stage_dir_candidates(MODEL_ID, _publish_entry.reference)
                    if (_path := stage_file(_publish_stages / name, GATE_VERDICT_FILENAME)).is_file()
                ]
                if _publish_left:
                    _publish_where = (
                        f"it lies below {_publish_failed!r}, whose verdict FAILED, where the chain loop stops"
                        if _publish_entry in CHAIN
                        else f"it is not on the chain of BEHAVIOR={BEHAVIOR!r} ({' -> '.join(node.id for node in CHAIN)})"
                    )
                    raise RuntimeError(
                        f"Publishing this run is refused before anything is written: {_publish_entry.id!r} is judged in run "
                        f"{_publish_run.name!r} ({_publish_left[0]}), and {_publish_where}, so the bundle would leave it out. "
                        f"If the run was trained toward another node, {_publish_again}. "
                        "Manual training publishes its own result."
                    )

            # Each judged node's results, from its verdict. A checkpoint the verdict was judged on under another root (a run
            # copied off Drive, or opened under another mount) is found again from the verdict's stage-directory-relative,
            # hash-bound pair. The control step the summary multiplies episode lengths by is not in a verdict: a bare env of
            # the node's task answers it, as generate_stage_artifacts takes it (the Compsognathus pair steps at 0.02 s).
            _publish_results = {}
            for _publish_id, (_publish_entry, _publish_dir, _publish_verdict) in _publish_judged.items():
                _publish_result = dict(_publish_verdict["stage_result"])
                for _publish_key, _publish_field in (("model_path", "checkpoint"), ("vecnorm_path", "normalization")):
                    _publish_recorded = _publish_result.get(_publish_key)
                    if not _publish_recorded or not Path(str(_publish_recorded)).is_absolute():
                        continue
                    if Path(str(_publish_recorded)).resolve().is_relative_to(_publish_run.resolve()):
                        continue
                    _publish_relative = _publish_verdict.get(_publish_field)
                    _publish_here = (
                        _publish_dir / _publish_relative
                        if isinstance(_publish_relative, str) and not Path(_publish_relative).is_absolute()
                        else None
                    )
                    if (
                        _publish_here is None
                        or not _publish_here.is_file()
                        or sha256_file(_publish_here) != _publish_verdict.get(f"{_publish_field}_sha256")
                    ):
                        raise RuntimeError(
                            f"Publishing this run is refused before anything is written: {_publish_id!r} was judged with its "
                            f"{_publish_key} at {_publish_recorded}, outside run {_publish_run.name!r} ({_publish_run}), and "
                            f"its {GATE_VERDICT_FILENAME} records no {_publish_field} in {_publish_dir} with the digest it "
                            "was judged on. Open the run where it was judged."
                        )
                    _publish_result[_publish_key] = str(_publish_here)
                # A passed verdict re-enters only while its stage hands on the pair the verdict hashes, as the chain loop's
                # reuse of a node of this run checks it (find_certified_ancestor, rule 5): the pair select_handoff_checkpoint
                # picks now, which on the locomote and follow stages, the six-heading hold and the recover stage is the pair
                # its handoff choice (handoff_choice.json) names (decisions D-D61, D-D80). A failed verdict is published
                # as the chain loop's write published it.
                if _publish_verdict["passed"]:
                    _publish_checkpoints = StageLayout(_publish_dir).checkpoints
                    _publish_handoff = select_handoff_checkpoint(_publish_checkpoints)
                    _publish_pair = (
                        None
                        if _publish_handoff is None
                        else (sha256_file(f"{_publish_handoff[1]}.zip"), sha256_file(_publish_handoff[2]))
                    )
                    if _publish_pair != (
                        _publish_verdict.get("checkpoint_sha256"),
                        _publish_verdict.get("normalization_sha256"),
                    ):
                        _publish_now = "no complete pair" if _publish_handoff is None else repr(_publish_handoff[0])
                        raise RuntimeError(
                            f"Publishing this run is refused before anything is written: {_publish_id!r} passed its gate "
                            f"in run {_publish_run.name!r} on the pair {_publish_verdict.get('checkpoint')!r}, but its stage "
                            f"directory hands on {_publish_now} now (select_handoff_checkpoint, which on the locomote and follow stages, the "
                            f"six-heading hold and the recover stage follows {_publish_checkpoints.name}/handoff_choice.json), "
                            "so the chain loop's reuse refuses the node and the bundle would "
                            "certify a pair the chain does not hand on. Restore the original matched pair from a trusted "
                            "backup or certify the new pair in a fresh run. Preserve the original verdict."
                        )
                if "sim_dt" not in _publish_result:
                    _publish_env = SPECIES_CFG.env_class(
                        **STAGE_CONFIGS[_publish_entry.reference].get("env_kwargs", {})
                    )
                    try:
                        _publish_result["sim_dt"] = float(_publish_env.dt)
                    finally:
                        _publish_env.close()
                _publish_results[_publish_id] = _publish_result
            # The bundle is rebuilt from the run's files alone: nothing a session left in NODE_RESULTS (another RUN_ID or
            # BEHAVIOR) enters it.
            _publish_session = dict(NODE_RESULTS)
            NODE_RESULTS.clear()
            NODE_RESULTS.update(_publish_results)

            # The chain loop's two writes, through the helpers cell's wrappers: the training summary, then the bundle,
            # which counts the sibling runs that certified the same recipe on another seed (decision D-B10). A bundle
            # write the writer refuses puts the summary written ahead of it back, so the run's summary never describes a
            # bundle that was not written.
            _publish_summary = _publish_run / "training_summary.txt"
            _publish_summary_before = _publish_summary.read_bytes() if _publish_summary.is_file() else None
            write_training_summary(RUN_DIR, chain_results())
            try:
                save_run_bundle(chain_results(), model_id=MODEL_ID)
            except Exception:
                if _publish_summary_before is None:
                    _publish_summary.unlink(missing_ok=True)
                else:
                    _publish_summary.write_bytes(_publish_summary_before)
                NODE_RESULTS.clear()
                NODE_RESULTS.update(_publish_session)
                raise

            # Checked with validate_result_bundle, rewriting nothing (the verification step then says whether the
            # bundle is complete); then what the bundle certified.
            _published = validate_result_bundle(RUN_DIR, require_complete=False)
            print(
                f"\nResult bundle published and checked: {_published['manifest_status']} ({_published['status']}), "
                f"target {TARGET_NODE.id!r}"
            )
            for _published_key, _published_record in _published["deliverables"].items():
                _published_id = _publish_ids.get(_published_key, _published_key)
                if not _published_record.get("certified"):
                    print(f"  {_published_id}: NOT certified")
                    continue
                _runs, _seeds = _published_record["replication"]["count"], _published_record["certification_seeds"]
                print(
                    f"  {_published_id}: certified, {_runs} run{'' if _runs == 1 else 's'} of {_seeds} "
                    f"seed{'' if _seeds == 1 else 's'}" + ("; provisional" if _published_record["provisional"] else "")
                )
            if not _published["deliverables"]:
                print("  nothing certified (the bundle has no summary.json)")
            for _publish_id in _publish_reused:
                print(f"  {_publish_id}: reused from another run (ancestors/{_publish_id}/), published by that run")

    def manual(self) -> None:
        ALGORITHM = self.config.algorithm
        MANIFEST = self.manifest
        MANUAL_LOAD_MODE = self.config.manual_load_mode
        MANUAL_LOAD_PATH = self.config.manual_load_path
        MANUAL_NODE = self.config.manual_node
        MANUAL_TIMESTEPS = self.config.manual_timesteps
        MANUAL_VECNORM_PATH = self.config.manual_vecnorm_path
        MODEL_ID = self.model_id
        NODE_RESULTS = self.node_results
        RUN_DIR = self.run_dir
        RUN_LABEL = self.config.run_label
        SEED = self.config.seed
        SPECIES_CFG = self.species_cfg
        STAGE_CONFIGS = self.stage_configs
        chain_results = self.chain_results
        completed_stages = self.completed_stages
        node_budget = self.node_budget
        save_run_bundle = self.save_run_bundle
        train_stage = self.train_stage
        write_training_summary = self.write_training_summary

        # ===== MANUAL SINGLE NODE — debugging escape hatch =====

        if MANUAL_NODE is not None:
            from environments.shared import reporting
            from environments.shared.curriculum import FROZEN_NULL_GATE_KINDS
            from environments.shared.harnesses.freeze_recovery_gate import (
                freeze_recovery_gate,
                roll_policy_panel,
                validate_recovery_resolution,
            )
            from environments.shared.recovery_evaluation import write_recovery_evidence
            from environments.shared.result_bundle import (
                ResultBundleError,
                read_gate_verdict,
                refuse_write_into_complete_run,
            )
            from environments.shared.run_layout import RunLayout, stage_file

            _manual_entry = MANIFEST.resolve(MANUAL_NODE)
            # A complete bundle is immutable: refused here, before the freeze or the training below writes anything.
            refuse_write_into_complete_run(RUN_DIR, what=f"The manual node {_manual_entry.id!r}")
            _manual_stage = _manual_entry.reference
            _manual_config = STAGE_CONFIGS[_manual_stage]
            _manual_dir = RunLayout(Path(RUN_DIR)).stages_dir / stage_dirname(MODEL_ID, _manual_stage)
            if not _manual_dir.is_dir():
                _note = retired_stage_dir_note(RUN_DIR, _manual_stage)
                if _note is not None:
                    raise RuntimeError(f"STAGE_OVERRIDE={MANUAL_NODE!r}: {_note}. Start a new run (a fresh RUN_ID).")
            # Nor is a judged node trained further in place, under any MANUAL_LOAD_MODE (D-D16; D-A20 as amended
            # 2026-11-24): refused here, before the freeze or the training below writes anything. A same-stage resume
            # would rewrite its final pair, and generate_stage_artifacts below its verdict (a PASS can become a FAIL).
            if read_gate_verdict(_manual_dir) is not None:
                raise RuntimeError(
                    f"The manual node {_manual_entry.id!r} already holds a gate verdict in {_manual_dir}; a judged node is "
                    "never trained further in place. The chain loop reuses or refuses a judged node; training "
                    "it further is a new attempt, in a fresh RUN_ID (with TRUNK_FROM naming this run for its certified "
                    "ancestors)."
                )
            _manual_gate_kind = _manual_config.get("curriculum_kwargs", {}).get("gate_kind")
            _manual_budget = MANUAL_TIMESTEPS or node_budget(_manual_stage)
            _manual_policy_zip = f"{MANUAL_LOAD_PATH}.zip" if MANUAL_LOAD_PATH else None

            # A frozen-null kind (recover) pre-registers its gate before training,
            # exactly as the chain loop does.
            if (
                _manual_gate_kind in FROZEN_NULL_GATE_KINDS
                and not stage_file(_manual_dir, "gate_resolution.json").exists()
            ):
                print(f"Freezing the {_manual_gate_kind} resolution for {_manual_entry.id!r}...")
                freeze_recovery_gate(
                    _manual_dir,
                    model_id=MODEL_ID,
                    stage=_manual_stage,
                    policy_zip=_manual_policy_zip,
                    vecnorm=MANUAL_VECNORM_PATH,
                    algorithm=ALGORITHM,
                )
            if _manual_gate_kind in FROZEN_NULL_GATE_KINDS:
                validate_recovery_resolution(
                    _manual_dir,
                    model_id=MODEL_ID,
                    stage=_manual_stage,
                    policy_zip=_manual_policy_zip,
                    vecnorm=MANUAL_VECNORM_PATH,
                    algorithm=ALGORITHM,
                )

            _manual_model, _manual_handoff, _manual_final, _manual_dir, _manual_vecnorm, _manual_results = train_stage(
                stage=_manual_stage,
                timesteps=_manual_budget,
                run_dir=RUN_DIR,
                load_path=MANUAL_LOAD_PATH,
                vecnorm_path=MANUAL_VECNORM_PATH,
                task_load_mode=MANUAL_LOAD_MODE if MANUAL_LOAD_PATH else "resume_same_stage",
                label=RUN_LABEL or None,
            )

            _manual_panel = None
            if _manual_gate_kind in FROZEN_NULL_GATE_KINDS:
                _manual_evidence = roll_policy_panel(
                    _manual_dir,
                    f"{_manual_handoff}.zip",
                    _manual_vecnorm,
                    model_id=MODEL_ID,
                    stage=_manual_stage,
                    algorithm=ALGORITHM,
                )
                write_recovery_evidence(_manual_dir, _manual_evidence)
                _manual_panel = _manual_evidence.successes_by_seed()

            _manual_results = generate_stage_artifacts(
                species_cfg=SPECIES_CFG,
                stage_config=_manual_config,
                stage=_manual_stage,  # type: ignore[arg-type]  # Stage references may also be manifest IDs.
                algorithm=ALGORITHM,
                stage_dir=_manual_dir,
                seed=SEED,
                stage_results=_manual_results,
                recovery_successes_by_seed=_manual_panel,
            )
            reporting.print_stage_diagnostics(_manual_dir, _manual_results, model_id=MODEL_ID)
            NODE_RESULTS[_manual_entry.id] = _manual_results
            completed_stages.append((_manual_stage, _manual_dir))
            display_stage_videos(_manual_dir)

            # Recorded, never enforced: this cell is a probe, not a chain step, so a
            # failed verdict raises nothing and disconnects nothing — and it never
            # feeds NODE_HANDOFF.
            if _manual_results["publication_gate_passed"]:
                print(f"{_manual_entry.id}: gate verdict PASS ({_manual_gate_kind})")
            else:
                print(
                    f"{_manual_entry.id}: gate verdict FAIL ({_manual_gate_kind}) —",
                    "; ".join(_manual_results["gate_failures"]),
                )

            try:
                write_training_summary(RUN_DIR, chain_results())
                save_run_bundle(chain_results(), model_id=MODEL_ID)
            except ResultBundleError as exc:
                # Never swallowed silently (D-A11): a manual node that the bundle
                # cannot place (e.g. its parent is not in this run) is reported.
                print(f"Result bundle not rewritten for the manual node: {exc}")

    def evaluate_target(self, n_episodes: int = EVALUATION_PANEL_EPISODES) -> dict[str, Any]:
        ALGORITHM = self.config.algorithm
        BEHAVIOR = self.config.behavior
        NODE_HANDOFF = self.node_handoff
        SPECIES_CFG = self.species_cfg
        STAGE_CONFIGS = self.stage_configs
        TARGET_NODE = self.target_node

        # Evaluate BEHAVIOR's deliverable — the target node's certified handoff checkpoint —
        # using the library's evaluate() function, which provides full locomotion metrics
        # (velocity consistency, posture, termination reasons and, on a model with a success event, the success rate)
        # via LocomotionMetrics.
        if TARGET_NODE.id not in NODE_HANDOFF:
            raise RuntimeError(
                f"{TARGET_NODE.id!r} (behavior {BEHAVIOR!r}) is not certified in this session; run the chain loop "
                "to the end first"
            )
        if type(n_episodes) is not int or n_episodes < 1:
            raise ValueError("Choose a positive integer number of evaluation episodes.")
        from environments.shared.evaluation import DEFAULT_EVAL_SEED

        checkpoint = NODE_HANDOFF[TARGET_NODE.id]["model"] + ".zip"
        print(f"Diagnostic evaluation • {BEHAVIOR!r} ({ALGORITHM}) • {n_episodes} episodes • seed {DEFAULT_EVAL_SEED}")
        print("Certification unchanged.")
        print(f"Checkpoint: {checkpoint}")
        metrics = evaluate(
            species_cfg=SPECIES_CFG,
            stage_configs=STAGE_CONFIGS,
            model_path=NODE_HANDOFF[TARGET_NODE.id]["model"] + ".zip",
            n_episodes=n_episodes,
            seed=DEFAULT_EVAL_SEED,
            render=False,
            stage=TARGET_NODE.reference,
            algorithm=ALGORITHM.lower(),
        )
        return {
            "source": "live",
            "checkpoint": checkpoint,
            "n_episodes": n_episodes,
            "seed": DEFAULT_EVAL_SEED,
            "metrics": metrics,
        }

    def plots(self) -> tuple[saved_reports.Media, ...]:
        """Collect live plots for completed stages in this run, with no writes to the sealed bundle."""
        items = []
        for stage_ref, stage_dir in self.completed_stages:
            stage_id = self.manifest.resolve(stage_ref).id
            for title, plot in (
                ("Training curves", self.plot_training_curves),
                ("Diagnostics", self.plot_diagnostics_graphs),
            ):
                draw = partial(plot, [(stage_ref, stage_dir)], self.stage_configs, self.config.algorithm)
                items.append(saved_reports.Media(f"{stage_id} · {title}", Path(stage_dir), draw))
            # Actuator saturation and at-rail pages, drawn with the stage's training history (report only).
            items.extend(saved_reports.saturation_figures(Path(stage_dir), f"{stage_id} · "))
        return tuple(items)

    def replays(self) -> tuple[saved_reports.Media, ...]:
        """List each certified stage's videos from the run that produced its handoff."""
        items: list[saved_reports.Media] = []
        for entry in self.chain:
            handoff = self.node_handoff.get(entry.id)
            if handoff is None:
                print(f"{entry.id}: not certified in this session (no videos)")
                continue
            origin = f"reused from run {handoff['run_id']}" if handoff["run_id"] else "this run"
            videos = saved_reports.stage_replays(handoff["stage_dir"], f"{entry.id} ({origin})")
            if not videos:
                print(f"No videos found in {handoff['stage_dir']}")
            items.extend(videos)
        return tuple(items)

    def show_plots(self) -> None:
        saved_reports.display_media(self.plots(), "plots")

    def show_videos(self) -> None:
        saved_reports.display_media(self.replays(), "replays")

    def verify_bundle(self) -> None:
        ALGORITHM = self.config.algorithm
        BEHAVIOR = self.config.behavior
        CHAIN = self.chain
        NODE_HANDOFF = self.node_handoff
        RUN_DIR = self.run_dir
        TARGET_NODE = self.target_node
        write_run_report_quietly = self.write_run_report_quietly

        # Verify the bundle without rewriting immutable artifacts. Every deliverable
        # this run certified is published (result schema v4); the bundle is
        # `complete` only when its target — BEHAVIOR's node — and every recorded
        # deliverable are certified. A chain that stopped above its target (or a
        # manual node that failed its gate) leaves the bundle publishable but
        # `partial`: report which deliverable is uncertified instead of failing.
        from environments.shared.result_bundle import ResultBundleError

        try:
            bundle_report = validate_result_bundle(RUN_DIR, require_complete=True)
        except ResultBundleError as incomplete:
            bundle_report = validate_result_bundle(RUN_DIR, require_complete=False, require_publishable=True)
            _uncertified = sorted(
                key for key, record in bundle_report["deliverables"].items() if not record["certified"]
            )
            print(
                f"Result bundle is publishable but not complete ({bundle_report['status']}): uncertified {_uncertified}"
            )
            print(f"  {incomplete}")
        print(f"Result bundle verified: {bundle_report['status']}")

        print("Training complete!")
        print(f"\nBehavior: {BEHAVIOR} -> {TARGET_NODE.id}")
        print(f"Algorithm: {ALGORITHM}")
        print(f"Run directory: {RUN_DIR}")
        for entry in CHAIN:
            handoff = NODE_HANDOFF.get(entry.id)
            if handoff is None:
                print(f"  {entry.id}: NOT certified in this session")
            elif handoff["run_id"]:
                print(f"  {entry.id}: reused from run {handoff['run_id']} — {handoff['model']}.zip")
            else:
                print(f"  {entry.id}: certified in this run — {handoff['model']}.zip")
        print("\nTo run the other algorithm, change ALGORITHM at the top and re-run all cells.")
        # The run's report and the model's run index, refreshed (best-effort; written outside the run).
        write_run_report_quietly()

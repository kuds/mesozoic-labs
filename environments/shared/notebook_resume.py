"""The SB3 notebook's RESUME cell (section 5): plan the resume of a node the Colab runtime cap cut off.

Colab reclaims a runtime at its session cap, and a node cut off there holds only its periodic checkpoints. The
RESUME cell of ``notebooks/sb3_training.ipynb`` is one call of :func:`plan_node_resume`, which resolves
``RESUME_STAGE`` on ``BEHAVIOR``'s chain, refuses every resume that could not be judged or would rewrite a node's
records, prints the warnings and the resume report, and returns what ``train_stage`` trains: the node, the steps left
of its budget and the newest intact periodic checkpoint pair. It returns ``None`` when the node has nothing left to
resume (a ``RESUME_STAGE`` left set never stops a later Run all). The cell then calls its own ``train_stage``
(``evaluate=False``: the chain loop's JUDGE branch evaluates and judges the node from disk), which stays in the
notebook with the chain state and ``node_budget``; the budget and the checkpoint cadence come in as arguments.

Every refusal comes before anything is written: the two that guard the run's records, a complete bundle
(``result_bundle.refuse_write_into_complete_run``) and the trunk the run records
(``result_bundle.refuse_trunk_other_than_recorded``), come last, right before the plan is returned. The functions of
``config``, ``curriculum`` and ``result_bundle`` are looked up when the plan is made, never when this module is
imported, so a test that replaces one (``config.get_git_commit``, say) reaches the call. Nothing here imports
Stable-Baselines3, MuJoCo or ``google.colab``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from environments.shared.model_id import ModelId
from environments.shared.notebook_session import certification_tree

if TYPE_CHECKING:
    from environments.shared.stage_manifest import StageEntry, StageManifest


@dataclass(frozen=True)
class NodeResume:
    """A resume :func:`plan_node_resume` cleared: what the RESUME cell passes ``train_stage``.

    *node* is the resolved stage entry and *stage* its reference (its number when it has one, else its id), the key of
    ``STAGE_CONFIGS`` and of the checkpoint names. *timesteps* is what is left of the node's budget after *checkpoint*,
    the newest intact periodic checkpoint, whose VecNormalize sidecar is *vecnorm*.
    """

    node: StageEntry
    stage: int | str
    timesteps: int
    checkpoint: Path
    vecnorm: Path


def plan_node_resume(
    resume_stage: int | str,
    *,
    manifest: StageManifest,
    chain: Sequence[StageEntry],
    behavior: str,
    model_id: ModelId,
    run_dir: str | Path,
    log_base: str | Path,
    algorithm: str,
    budget: Callable[[Any], int],
    cadence: int,
    retrain_node: StageEntry | None = None,
    trunk_dir: str | Path | None = None,
) -> NodeResume | None:
    """Plan the resume of *resume_stage* (a node id or its stage number) in *run_dir*; ``None`` when nothing is left.

    *budget* is the notebook's ``node_budget`` (the node's step budget, by stage reference) and *cadence* the periodic
    checkpoint cadence ``train_stage`` saves at. *retrain_node* is the resolve cell's ``RETRAIN_NODE`` and *trunk_dir*
    the session's ``TRUNK_DIR``; a ``TRUNK_FROM`` id resolves under the certification tree of *log_base*
    (``notebook_session.certification_tree``).

    In this order: a node off *chain* is refused (the chain loop would never judge it), and so is one ``RETRAIN_FROM``
    covers (the chain loop would train it again instead of judging it). A node that holds a gate verdict or an intact
    final pair is finished: that is printed and ``None`` returned. Otherwise only PPO continues a periodic checkpoint
    in place, so another *algorithm* is refused; ``Resuming ...`` is printed, then a warning when the run's
    ``provenance.json`` records another target deliverable than *chain* ends at and one when this checkout is at
    another commit than the node's ``stage_config.json`` records. The newest intact periodic pair is found with
    ``curriculum.newest_intact_periodic_pair``: each skipped candidate is warned about, and no candidate at all, or
    none intact, is refused. The report follows (the pair, its sidecar, the skipped count, the steps left). A broken
    final pair more than *cadence* steps short of the budget is an early stop and refused, and within it warned about;
    a spent budget without an intact final pair is refused. Last, a complete run and a resume under another trunk than
    the run records are refused, and the plan is returned.
    """
    from environments.shared import curriculum, result_bundle
    from environments.shared.stage_manifest import stage_dirname, stage_label

    # An id or a number, as in the manual cell: STAGE_CONFIGS, the checkpoint names and the chain loop use the
    # stage's reference, its number when it has one.
    entry = manifest.resolve(resume_stage)
    if entry not in chain:
        raise RuntimeError(
            f"RESUME_STAGE={resume_stage!r} is {entry.id!r}, which is not on the chain of behavior "
            f"{behavior!r} ({[node.id for node in chain]}): the chain loop would never judge it. Set SPECIES, "
            "EMBODIMENT, BEHAVIOR and SEED as the interrupted session had them and re-run sections 2-3."
        )
    # RETRAIN_FROM trains every node it covers from its parent instead of judging it, and D-A20 refuses that node's
    # occupied directory: a node resumed under it could never be judged.
    if retrain_node is not None and (entry == retrain_node or retrain_node in manifest.ancestors(entry.id)):
        raise RuntimeError(
            f"RESUME_STAGE={resume_stage!r} is {entry.id!r}, which RETRAIN_FROM (it resolved to "
            f"{retrain_node.id!r}) covers: the chain loop would train it again from its parent instead of judging "
            'the resumed node, and refuses its occupied directory. Set RETRAIN_FROM = "" and re-run sections 2-3: '
            "the loop then judges the resumed node before it consults any trunk."
        )
    stage = entry.reference
    stage_budget = budget(stage)
    label = stage_label(stage)
    stage_dir = Path(run_dir) / stage_dirname(model_id, stage)
    model_dir = stage_dir / "models"

    # A node that holds a verdict or an intact final pair has nothing to resume, whatever its periodic checkpoints say
    # (an early stop, or an N_ENVS that does not divide the checkpoint cadence, leaves the newest one short of the
    # budget): the chain loop reuses or refuses a judged node and judges a finished one with its JUDGE branch. A final
    # pair a reclaim cut short during the final save (on a mount, the placeholder or the published zip without its
    # sidecar; elsewhere, a truncated file) is resumed over when the budget was spent (below).
    verdict = result_bundle.read_gate_verdict(stage_dir)
    final_pair = [model_dir / f"{label}_final{suffix}" for suffix in (".zip", "_vecnorm.pkl")]
    final_problem = curriculum.checkpoint_pair_problem(*final_pair) if final_pair[0].exists() else None
    if verdict is not None or (final_pair[0].exists() and final_problem is None):
        held = "a gate verdict" if verdict is not None else f"its final pair {final_pair[0].name}"
        print(
            f"Nothing to resume: {entry.id!r} already holds {held} in {stage_dir}; a finished node "
            "is never retrained. The chain loop (section 6) reuses or refuses a judged node and judges a finished "
            "one with its JUDGE branch; training it further is a new attempt, in a fresh RUN_ID."
        )
        return None

    # Only PPO continues a periodic checkpoint in place (train_base._is_resume_continuation): a SAC load restarts the
    # step counter with an empty replay buffer and seeds nothing, so its first evaluation would rewrite this node's
    # evaluation history, ledgers and best models from the new session alone. train_base.train refuses that load into
    # this directory; refused here first, before anything is written.
    if algorithm.lower() != "ppo":
        raise RuntimeError(
            f"ALGORITHM={algorithm!r}: an interrupted {algorithm.upper()} node cannot be continued in place. "
            "Only PPO continues its step counter, best-model trackers and records from a periodic checkpoint; "
            f"nothing persists {algorithm.upper()}'s replay buffer, so a resume would rewrite {entry.id!r}'s "
            "records from the new session alone. Train the node again in a fresh RUN_ID, with TRUNK_FROM naming "
            "this run for its certified ancestors."
        )
    print(f"Resuming {entry.id!r} (stage {stage!r}) from {model_dir}")
    _warn_about_the_session(entry, target=chain[-1], behavior=behavior, run_dir=Path(run_dir), stage_dir=stage_dir)

    # The newest periodic pair (SB3's {prefix}_{steps}_steps.zip and its matched {prefix}_vecnormalize_{steps}_steps.pkl)
    # that passes checkpoint_pair_problem, walked newest step first: the newest pair is exactly the one an ungraceful
    # runtime reclaim may have left truncated or orphaned mid-write, so a bad newest candidate falls back to the next
    # older step-point instead of killing the resume.
    pair, skipped = curriculum.newest_intact_periodic_pair(model_dir, label)
    for reason in skipped:
        print(f"WARNING: skipping {reason}")
    if pair is None and not skipped:
        raise RuntimeError(
            f"No periodic checkpoint {label}_*_steps.zip in {model_dir} — "
            "check that RUN_ID in the configuration cell names the interrupted run (with RUN_KIND and "
            "QUICK_TEST as its session had them), and run the storage "
            f"cell (section 3) after changing it; and that RESUME_STAGE names its node (it resolved to "
            f"{entry.id!r}: a number is the N of the stageN_* checkpoint names, not the resolve table's # "
            "or the NN_ prefix)."
        )
    if pair is None:
        raise FileNotFoundError(
            f"No intact periodic checkpoint pair {label}_<steps>_steps.zip + "
            f"{label}_vecnormalize_<steps>_steps.pkl in {model_dir}. Skipped: "
            + "; ".join(skipped)
            + ". Deleting a corrupt newest pair by hand is no longer needed — this "
            "cell already fell back through every older step-point."
        )
    steps, checkpoint, vecnorm = pair
    remaining = max(stage_budget - steps, 0)
    print(f"Newest intact periodic checkpoint: {checkpoint}")
    print(f"Matched VecNormalize:              {vecnorm}")
    if skipped:
        print(f"({len(skipped)} newer candidate(s) skipped as incomplete/corrupt — see warnings above)")
    print(f"Checkpoint steps: {steps:,} of {stage_budget:,} — remaining budget: {remaining:,}")

    # A broken final pair means learn() returned and the final save began. Within one checkpoint cadence of the budget
    # that is a finished budget whose final save a reclaim cut short: the resume trains what is left and its final save
    # replaces the pair. Further short it was an early stop, and training such a node further is a new attempt (D-D16).
    if final_problem is not None and remaining > cadence:
        raise RuntimeError(
            f"The final pair of {entry.id!r} is incomplete ({final_problem}), and its training ended "
            f"{remaining:,} steps short of the {stage_budget:,}-step budget, beyond the {cadence:,}-step "
            "checkpoint cadence: an early stop whose final save was cut short, not an interruption. Training "
            "it further is a new attempt: train the node again in a fresh RUN_ID, with TRUNK_FROM naming this "
            "run for its certified ancestors."
        )
    if final_problem is not None and remaining > 0:
        print(
            f"WARNING: the final pair of {entry.id!r} is incomplete ({final_problem}): the runtime "
            "stopped during the final save, so the node resumes from its newest intact periodic pair, and "
            "that resume's final save replaces the broken pair."
        )
    if remaining == 0:
        # The final save follows the last periodic one; a runtime stopped between the two, or during the final save,
        # leaves a spent budget with no intact final pair, which the chain loop's JUDGE branch needs.
        lost = "was never saved" if final_problem is None else f"is incomplete ({final_problem})"
        raise RuntimeError(
            f"{checkpoint.name} already covers the {stage_budget:,}-step budget of {entry.id!r}, but its final "
            f"pair {final_pair[0].name} {lost} (the runtime stopped before the final save completed), so "
            "the chain loop's JUDGE branch cannot judge it and there is nothing left to train: train the node "
            "again in a fresh RUN_ID, with TRUNK_FROM naming this run for its certified ancestors."
        )
    else:
        # A complete bundle is immutable: nothing is resumed into it (this refusal writes nothing).
        result_bundle.refuse_write_into_complete_run(run_dir, what=f"Resuming {stage!r}")
        # Nor a node the run holds as an ancestors/ record, nor under another trunk than trunk_run.json records
        # (decision 4 (a); docs/KNOWN_ISSUES.md for cells run out of order): this refusal writes nothing either.
        result_bundle.refuse_trunk_other_than_recorded(
            run_dir,
            trunk_dir=trunk_dir,
            log_dir=certification_tree(log_base, model_id, algorithm),
            what=f"Resuming {stage!r}",
            resumed=entry,
        )
        return NodeResume(node=entry, stage=stage, timesteps=remaining, checkpoint=checkpoint, vecnorm=vecnorm)


def _warn_about_the_session(
    entry: StageEntry, *, target: StageEntry, behavior: str, run_dir: Path, stage_dir: Path
) -> None:
    """Warned, not refused: the chain loop after the resume trains toward *target* (``BEHAVIOR``'s deliverable, where
    the chain ends) under this checkout's code; the trainer itself refuses a changed recipe digest or label before it
    writes anything."""
    from environments.shared import config
    from environments.shared.file_io import read_json_object

    keep_target = (
        "This cell trains the same node either way: to keep the run's target, interrupt the run before the chain "
        "loop (section 6) starts, set BEHAVIOR as the interrupted session had it and Run all again (this cell "
        "then resumes the node, or skips it once it is finished)."
    )
    recorded_target = (read_json_object(run_dir / "provenance.json") or {}).get("target_deliverable")
    if recorded_target is not None and str(recorded_target) != target.key:
        print(
            f"WARNING: this run's provenance.json records the target deliverable {recorded_target!r}, and "
            f"BEHAVIOR={behavior!r} resolves to {target.key!r} ({target.id!r}): the chain loop after this "
            f"resume would retarget the run. {keep_target}"
        )
    recorded_commit = (config.read_recorded_stage_config(stage_dir) or {}).get("git_commit")
    if isinstance(recorded_commit, str) and recorded_commit not in ("", "unknown"):
        checkout_commit = config.get_git_commit()
        if checkout_commit not in ("unknown", recorded_commit):
            print(
                f"WARNING: {entry.id!r} recorded git_commit {recorded_commit} in its stage_config.json, "
                f"and this checkout is at {checkout_commit}: the rest of the node trains under this "
                "checkout's code, and the trainer refuses the resume if its recipe digest, task or label differs "
                "from the record. To train under the recorded code instead, set REPO_REF (section 1) to "
                f"{recorded_commit} in a fresh runtime: this notebook needs a commit that has "
                "environments/shared/notebook_session.py."
            )

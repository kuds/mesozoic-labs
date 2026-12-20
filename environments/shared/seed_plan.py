"""SB3 training, checkpoint ranking and held-out panel reset seeds."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from .constants import HANDOFF_SELECTION_SEED_START, PUBLICATION_PANEL_EPISODES, PUBLICATION_SEED_START
from .run_tree import CERTIFY

# Reserve separate starts for measuring a certified Hold and deriving its constant brace.
RECOVERY_QUIET_SEEDS = range(12042, 12062)
RECOVERY_BRACE_SEEDS = range(6042, 6046)
RECOVERY_REFERENCE_SEEDS = frozenset((*RECOVERY_QUIET_SEEDS, *RECOVERY_BRACE_SEEDS))


def eval_env_seed(seed: int) -> int:
    """The evaluation environment starts one stream, even when it rolls many episodes."""
    return seed + 1000


def curriculum_seed_roles(seed: int) -> dict[str, int]:
    """Use the same seeds to open a run, train its stages and publish its provenance."""
    return {
        "training": seed,
        "checkpoint_selection_evaluation": eval_env_seed(seed),
        "publication_evaluation": seed + 3000,
        "certification_panel": PUBLICATION_SEED_START,
    }


def seed_role_collisions(
    seed_roles: Mapping[str, int],
    *,
    parallel_envs: int = 1,
    certifying: bool = True,
    certification_seeds: Iterable[int] = (),
    selection_seeds: Iterable[int] = (),
    recovery: bool = False,
) -> list[str]:
    """Check actual seeded resets. Publication and certification may share held-out draws.

    Every training rank starts its own stream. Ordinary evaluation starts
    only one, whereas each panel row resets on a specific seed. Reserve
    the registered hold/recover block in certification provenance even
    before the stages are known. Actual panels can extend beyond it.
    """
    held_out: dict[int, str] = {}
    selection = {seed: role for role, seed in seed_roles.items() if "selection" in role}
    training = seed_roles["training"]
    ranks = range(training, training + parallel_envs)
    if certifying:
        if "certification_panel" in seed_roles:
            start = seed_roles["certification_panel"]
            held_out.update(dict.fromkeys(range(start, start + PUBLICATION_PANEL_EPISODES), "certification_panel"))
            # Default provenance can omit this role. The trainer still creates its evaluation env.
            selection.setdefault(eval_env_seed(training), "checkpoint_selection_evaluation")
        held_out.update(dict.fromkeys(certification_seeds, "certification_panel"))
        selection.update(dict.fromkeys(selection_seeds, "handoff_selection"))
    if "publication_evaluation" in seed_roles:
        held_out[seed_roles["publication_evaluation"]] = "publication_evaluation"
    collisions = []
    if certifying:
        if recovery:
            for seed in sorted(RECOVERY_REFERENCE_SEEDS):
                if seed in ranks or seed in selection or seed in held_out:
                    collisions.append(f"recovery reference reuses seed {seed}")
        for seed, role in sorted(selection.items()):
            if seed in ranks:
                collisions.append(f"{role} reuses the training seed {seed}")
    for seed, role in sorted(held_out.items()):
        if seed in ranks:
            collisions.append(f"{role} reuses the training seed {seed}")
        if seed in selection:
            collisions.append(f"{role} reuses the {selection[seed]} seed {seed}")
    return collisions


def paired_panel_seeds(
    count: int, start: int = PUBLICATION_SEED_START, selection_start: int = HANDOFF_SELECTION_SEED_START
) -> tuple[range, range]:
    """Hold and recovery rank candidates on a separate panel of the same size."""
    return range(start, start + count), range(selection_start, selection_start + count)


def recovery_seed_collisions(
    provenance: Mapping[str, Any] | None, start: int, count: int, selection_start: int = HANDOFF_SELECTION_SEED_START
) -> list[str]:
    """A frozen recovery panel can exceed the minimum known at curriculum preflight."""
    certification, selection = paired_panel_seeds(count, start, selection_start)
    if provenance is None:
        overlap = (s for s in RECOVERY_REFERENCE_SEEDS if s in certification or s in selection)
        return [f"recovery reference reuses seed {seed}" for seed in sorted(overlap)]
    if provenance.get("run_kind", CERTIFY) != CERTIFY:
        return []
    return seed_role_collisions(
        provenance["seed_roles"],
        parallel_envs=provenance["parallel_envs"] or 1,
        certification_seeds=certification,
        selection_seeds=selection,
        recovery=True,
    )


def stage_seed_conflicts(run: Mapping[str, Any], provenance: Mapping[str, Any]) -> list[str]:
    """Cross-check a trained stage's recorded seed and rank count against its run.

    A non-null run.evaluation_seed restarts the checkpoint-ranking stream
    before every in-training evaluation. A null value means subsequent
    evaluations draw on from the same stream. Neither is a publication seed.
    """
    expected = {"seed": provenance["training_seed"], "n_envs": provenance["parallel_envs"]}
    if run.get("evaluation_seed") is not None:
        expected["evaluation_seed"] = provenance["seed_roles"].get(
            "checkpoint_selection_evaluation", eval_env_seed(expected["seed"])
        )
    return [
        f"run.{field}={run[field]!r} disagrees with provenance ({value})"
        for field, value in expected.items()
        if field in run and (type(run[field]) is not int or run[field] != value)
    ]


def validate_curriculum_seeds(seed: int, parallel_envs: int, stages: Iterable[Mapping[str, Any]]) -> None:
    """Refuse overlapping panel seeds before either curriculum entry point opens a run."""
    from .command_tracking_panel import plan_command_panel
    from .curriculum.command_tracking_gate import (
        COMMAND_TRACKING_GATE_KIND,
        command_config_from,
        thresholds_from_curriculum,
    )
    from .curriculum.gate_schema import FROZEN_NULL_GATE_KINDS, STANCE_GATE_KINDS
    from .reporting.handoff_choice import HANDOFF_CHOICE_GATE_KINDS, stance_certificate_episodes

    certification: set[int] = set()
    selection: set[int] = set()
    recovery = False
    for config in stages:
        curriculum = config.get("curriculum_kwargs", {})
        kind = curriculum.get("gate_kind")
        if kind == COMMAND_TRACKING_GATE_KIND:
            command = command_config_from(config["env_kwargs"].get("command_config"))
            if command is None:
                raise ValueError("A command panel requires a live command configuration")
            thresholds = thresholds_from_curriculum(curriculum)
            certification.update(plan_command_panel(thresholds, command).seeds)
            selection.update(plan_command_panel(thresholds, command, seed_start=HANDOFF_SELECTION_SEED_START).seeds)
        elif kind in STANCE_GATE_KINDS or kind in FROZEN_NULL_GATE_KINDS:
            recovery |= kind in FROZEN_NULL_GATE_KINDS
            count = (
                stance_certificate_episodes(curriculum)
                if kind in STANCE_GATE_KINDS
                else int(curriculum.get("min_eval_episodes", PUBLICATION_PANEL_EPISODES))
            )
            held_out, ranking = paired_panel_seeds(count)
            certification.update(held_out)
            if kind in HANDOFF_CHOICE_GATE_KINDS:
                selection.update(ranking)
    validate_panel_seeds(seed, parallel_envs, certification, selection, recovery=recovery)


def validate_panel_seeds(
    seed: int, parallel_envs: int, certification: Iterable[int], selection: Iterable[int], *, recovery: bool
) -> None:
    """Shared by curriculum planning and lightweight Batch launches."""
    collisions = seed_role_collisions(
        curriculum_seed_roles(seed),
        parallel_envs=parallel_envs,
        certification_seeds=certification,
        selection_seeds=selection,
        recovery=recovery,
    )
    if collisions:
        raise ValueError("Choose a SEED that keeps held-out panels independent: " + "; ".join(collisions))

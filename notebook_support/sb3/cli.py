"""Command-line controls for the managed SB3 session."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from environments.shared.paths import REPOSITORY_ROOT
from environments.shared.run_tree import RUN_KINDS

from .session import MODES, Runtime, TrainingConfig, TrainingSession


def add_behavior_argument(parser: argparse.ArgumentParser) -> None:
    """The launcher handles omission. Keep the raw stage or recipe for model-specific resolution."""
    parser.add_argument(
        "--behavior",
        help=f"hold, recover, locomote, follow_direction or a stage recipe label (default {TrainingConfig.behavior})",
    )


def add_interval_arguments(parser: argparse.ArgumentParser) -> None:
    """Keep save and evaluation controls identical in Batch and the managed CLI."""
    parser.add_argument("--checkpoint-every", help="Timesteps between saves. Swimmers accept zero for final only.")
    parser.add_argument("--eval-freq", help="Timesteps between evaluations. For swimmers, match --checkpoint-every.")


def add_swimmer_arguments(parser: argparse.ArgumentParser) -> None:
    """Keep the managed CLI and Batch swimmer controls in sync."""
    marine = parser.add_argument_group("swimmers (requires a source checkout)")
    marine.add_argument("--eval-seeds", help="Space-separated seeds in quotes")
    marine.add_argument("--eval-workers", type=int)
    marine.add_argument("--record-forces", action=argparse.BooleanOptionalAction)
    marine.add_argument("--allow-plant-change", action=argparse.BooleanOptionalAction)


def _parser(species: str, embodiment: str) -> argparse.ArgumentParser:
    # Omit unset controls so TrainingConfig owns every default, including
    # model-dependent budgets and checkpoint intervals.
    parser = argparse.ArgumentParser(
        prog=f"python -m environments.shared.train --species {species} --embodiment {embodiment} run",
        description="Run the same session as the SB3 notebook. Generated reports stay with the run.",
        allow_abbrev=False,
        argument_default=argparse.SUPPRESS,
    )
    parser.add_argument("--mode", choices=MODES, help=f"Session action (default {TrainingConfig.mode})")
    add_behavior_argument(parser)
    parser.add_argument("--algorithm", choices=("ppo", "sac"), help=f"Algorithm (default {TrainingConfig.algorithm})")
    parser.add_argument("--seed", type=int, help=f"Training seed (default {TrainingConfig.seed})")
    parser.add_argument("--total-timesteps", help="Budget per trained stage. Omit to use the model's recipe.")
    add_interval_arguments(parser)
    parser.add_argument("--checkpoint-path", help="Trusted policy archive for a manual stage or a swimmer")
    parser.add_argument("--report-dir", help="Absolute path of the saved run for view mode")

    land = parser.add_argument_group("staged runs")
    land.add_argument("--run-kind", choices=RUN_KINDS, help=f"Run tree (default {TrainingConfig.run_kind})")
    land.add_argument("--run-id", help="Name this run or reopen an existing one")
    land.add_argument("--run-label", help="Label for a new run")
    land.add_argument("--trunk-from", help="Prerequisite run ID, auto, or an empty string to disable reuse")
    land.add_argument("--retrain-from", help="First prerequisite to train again")
    land.add_argument("--stage-override", help="Stage ID or number for resume or manual mode")
    land.add_argument("--manual-vecnorm-path", help="Normalization file paired with a manual checkpoint")
    land.add_argument("--manual-load-mode", choices=("initialize_next_stage", "resume_same_stage"))
    land.add_argument("--n-envs", type=int, help=f"Parallel environments (default {TrainingConfig.n_envs})")
    land.add_argument("--verbose", type=int, choices=(0, 1, 2))
    land.add_argument(
        "--critic-phase",
        action=argparse.BooleanOptionalAction,
        help="Opt in to the PPO critic clock for stages with timed rewards (default off)",
    )
    land.add_argument(
        "--eval-episodes", type=int, help="Diagnostic episodes after training. Leaves gate panels unchanged."
    )

    add_swimmer_arguments(parser)
    return parser


def run(species: str, embodiment: str, argv: Sequence[str]) -> None:
    """Use the notebook's configuration, stage order, publication and verification."""
    parser = _parser(species, embodiment)
    settings = vars(parser.parse_args(argv))
    episodes = settings.pop("eval_episodes", None)
    session = TrainingSession(REPOSITORY_ROOT, display_inline=False)
    session.runtime = Runtime()  # A CLI invocation never reuses the notebook kernel's last run ID.
    try:
        session.configure_form(
            {}, species=species, embodiment=embodiment, use_google_drive=False, auto_disconnect=False, **settings
        )
        if episodes is not None and (
            episodes < 1 or session.species_config is None or session.action not in ("train", "resume")
        ):
            parser.error("--eval-episodes requires a positive count for staged train or resume.")
        session.run()
        session.report(n_episodes=episodes)
    except ValueError as exc:
        parser.error(str(exc))
    except (OSError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")

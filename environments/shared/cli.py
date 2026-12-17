"""CLI entry point for training a model.

Extracted from ``train_base.py`` for maintainability.  Provides the
``main()`` function that ``python -m environments.shared.train --species
<species> --embodiment <embodiment>`` hands the rest of its command line to
(there is no per-species wrapper script; decision D-D33), along with
argument parsing and config-override helpers.
"""

import argparse
import logging
import sys
import tomllib
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .constants import DEFAULT_EVAL_FREQ
from .species_names import model_display_name

if TYPE_CHECKING:
    from .model_id import ModelId

logger = logging.getLogger(__name__)


def _cast_value(v: str) -> Any:
    """Parse an override's value as the TOML value it spells.

    *v* is read as the right-hand side of ``v = <value>`` in a TOML file, so
    an override is typed exactly as the stage TOML types the same text:
    ``1.0`` stays a float and ``1`` an int (``--override ppo.x=1.0`` then
    gives the TOML ``x = 1.0``'s ``hyperparameters_sha256``; this used to
    turn it into the int 1), ``true``/``false`` are bools, and quoted
    strings, arrays and inline tables parse.  ``True``/``FALSE`` in any case
    stay bools (``bool("false")`` is truthy), and a number TOML refuses
    (``.5``, ``007``) is still read as a Python int or float.  Anything else
    that is not a TOML value, such as the bare word ``MlpPolicy``, stays the
    raw string.
    """
    if v.lower() in ("true", "false"):
        return v.lower() == "true"
    try:
        return tomllib.loads(f"v = {v}")["v"]
    except tomllib.TOMLDecodeError:
        pass
    for number in (int, float):
        try:
            return number(v)
        except ValueError:
            pass
    return v


def _resolve_override_stage_token(token: str, configs: dict, model_id: "ModelId | None") -> "int | str | None":
    """Map an override's leading token onto its ``configs`` key, if it is one.

    Digits mean a legacy stage number; a string token can be a semantic
    config key directly (``recover``) or, when *model_id* is known, any
    manifest stage id (``hold``, ``locomote``) resolved through the
    manifest.
    Returns ``None`` when the token does not name a stage — the override is
    then an all-stages ``section.key`` form.
    """
    if token.isdigit():
        return int(token)
    if token in configs:
        return token
    if model_id is not None:
        from .stage_manifest import StageManifestError, load_stage_manifest

        try:
            entry = load_stage_manifest(model_id).by_id(token)
        except StageManifestError:
            return None
        if entry.id in configs:
            return entry.id
        if entry.legacy_number is not None and entry.legacy_number in configs:
            return entry.legacy_number
    return None


def _kwargs_key(section: str) -> str:
    """The stage-config key holding an override section's table (``env`` -> ``env_kwargs``)."""
    return "env_kwargs" if section == "env" else f"{section}_kwargs"


def _check_override_path(key: str, stage: "int | str", stage_config: dict, section: str, path: list[str]) -> None:
    """Refuse an override whose dotted *path* does not end in a table of *stage_config*.

    Walks ``path[:-1]`` down from the section's table.  Each step must name a
    table the stage config has, except an algorithm block's
    ``policy_kwargs``, which SB3 takes as a dict and a stage TOML may leave
    out: it is created when the override is applied.  Anything else raises,
    naming the override, before any stage is written: the dotted rest used to
    be written as one flat key (``env_kwargs["a.b"]``), which failed only at
    env construction.
    """
    if _kwargs_key(section) not in stage_config:
        raise ValueError(f"--override {key!r} names unknown config section {section!r}")
    table: Any = stage_config[_kwargs_key(section)]
    for depth, name in enumerate(path[:-1], start=1):
        dotted = ".".join([section, *path[:depth]])
        if name not in table and depth == 1 and section in ("ppo", "sac") and name == "policy_kwargs":
            table = {}
        elif name not in table:
            raise ValueError(
                f"--override {key!r} sets a key inside {dotted!r}, a table stage {stage}'s config does not "
                f"declare; a nested key can only go into a declared table (or {section}.policy_kwargs)"
            )
        elif not isinstance(table[name], dict):
            raise ValueError(
                f"--override {key!r} sets a key inside {dotted!r}, which is not a table in stage {stage}'s "
                f"config (it is {table[name]!r})"
            )
        else:
            table = table[name]


def _apply_overrides(configs: dict, overrides: list | None, model_id: "ModelId | None" = None) -> None:
    """Apply dot-notation ``key=value`` overrides to stage configs.

    Two formats are supported:

    - ``section.key=value``       -- applies to **all** stages
    - ``STAGE.section.key=value`` -- applies to one stage only, where STAGE
      is a legacy number (``2``), a semantic config key (``recover``), or —
      when *model_id* is given — any manifest stage id (``hold``,
      ``locomote``)

    ``key`` may be a dotted path into a nested table, in either form:
    ``ppo.policy_kwargs.log_std_init=-1.5`` sets
    ``ppo_kwargs["policy_kwargs"]["log_std_init"]`` (see
    :func:`_check_override_path` for which tables a path may enter).  The
    value is parsed as a TOML value (:func:`_cast_value`); a top-level
    ``env`` array becomes a tuple, as
    :func:`~environments.shared.config.load_stage_config` makes it.

    Unknown stages and unknown config sections raise instead of silently
    no-opping or crashing with a bare ``KeyError``: a typo'd override used to
    train the full multi-hour stage budget at unmodified hyperparameters
    with nothing in the log but the absence of an "override" line, and the
    semantic ``recovery`` stage — the active training focus — could not be
    targeted at all (gap review TC10/CI6).  A retired stage id
    (``stage_manifest.RETIRED_STAGE_IDS``) is refused naming its
    replacement (decision D-D82 (5)).  A retired or renamed gate name is
    left to ``train()`` and the curriculum's schema, which refuse it before
    anything is built.
    """
    if not overrides:
        return
    from .config import _RETIRED_CURRICULUM_TABLE, validate_stage_ramps
    from .stage_manifest import RETIRED_STAGE_IDS, retired_stage_id_message

    def is_section(token: str) -> bool:
        return any(_kwargs_key(token) in cfg for cfg in configs.values())

    # Resolve the complete override list before changing any caller-owned table.
    # An all-stages override may be valid for hold but invalid for locomote.
    pending: dict[int | str, dict[str, dict]] = {}
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"--override {item!r} must use KEY=VALUE syntax")
        key, _, raw_value = item.partition("=")
        value = _cast_value(raw_value)
        parts = key.split(".")
        stage_key = _resolve_override_stage_token(parts[0], configs, model_id) if len(parts) >= 3 else None
        if len(parts) >= 3 and (stage_key is None or stage_key not in configs):
            # A retired stage id names its replacement (decision D-D82 (5)), with or without a model.
            if parts[0] in RETIRED_STAGE_IDS:
                raise ValueError(
                    f"--override {key!r} names unknown stage {parts[0]!r}: {retired_stage_id_message(parts[0])}"
                )
            # The token was meant as a stage whenever the MIDDLE token is a
            # real config section and the head is not: a typo'd semantic id
            # ('recvery.env.x') must get the stage-flavored error with the
            # available choices, not a misattributed unknown-section one,
            # while 'env.a.b' is a nested all-stages key.
            if parts[0].isdigit() or (is_section(parts[1]) and not is_section(parts[0])):
                raise ValueError(
                    f"--override {key!r} names unknown stage {parts[0]!r}; available: {sorted(map(str, configs))}"
                )
        if stage_key is not None and stage_key in configs:
            targets = {stage_key: configs[stage_key]}
            section, path = parts[1], parts[2:]
        else:
            targets = configs
            section, path = parts[0], parts[1:]
        if not path:
            raise ValueError(f"--override {key!r} names no key; write section.key=value or STAGE.section.key=value")
        if section == "curriculum" and path == ["timesteps"] and (type(value) is not int or value < 1):
            raise ValueError(f"--override {key!r} requires a positive integer, got {value!r}")
        if section == "curriculum" and path[0] == _RETIRED_CURRICULUM_TABLE:
            # The loader refuses this table in a stage TOML; an override sets the same key after loading,
            # where the single-stage ``train`` path runs no gate schema, so it is refused here for every path.
            raise ValueError(
                f"--override {key!r} sets [curriculum.{_RETIRED_CURRICULUM_TABLE}], which is refused: it overrode "
                "the shared [curriculum] thresholds for the JAX/MJX trainer, which D-D17 retired, so nothing would "
                "enforce it."
            )
        if section == "env" and len(path) == 1 and isinstance(value, list):
            value = tuple(value)
        section_key = _kwargs_key(section)
        for stage, stage_config in targets.items():
            changes = pending.setdefault(stage, {})
            _check_override_path(key, stage, stage_config | changes, section, path)
            if section_key not in changes:
                changes[section_key] = deepcopy(stage_config[section_key])
            table = changes[section_key]
            for name in path[:-1]:
                table = table.setdefault(name, {})
            table[path[-1]] = deepcopy(value)

    for stage, changes in pending.items():
        validate_stage_ramps(configs[stage] | changes, source=f"--override for stage {stage}")
    for stage, changes in pending.items():
        for section_key, table in changes.items():
            configs[stage][section_key].update(table)
    for item in overrides:
        logger.info("Override applied: %s", item)


def _non_negative_int(value: str) -> int:
    """argparse type for a count that may be zero but never negative.

    ``--post-eval-episodes`` was a bare ``int``, so ``-1`` sailed through
    to train() and ran both post-training panels over empty ranges.
    """
    try:
        count = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a non-negative integer, got {value!r}") from None
    if count < 0:
        raise argparse.ArgumentTypeError(f"expected a non-negative integer, got {count}")
    return count


def _positive_int(value: str) -> int:
    """Parse a strictly positive step interval or count.

    ``--eval-freq 0`` (or a negative value) reached the trainer as an
    evaluation interval that ``EvalCallback`` never reaches, so the stage
    trained with no evaluation, no best model and no gate.
    """
    try:
        steps = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value!r}") from None
    if steps < 1:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {steps}")
    return steps


def _parse_stage_ref(value: str) -> "int | str":
    """argparse type for --stage: digits mean a legacy stage number (their
    historical meaning, per the stage manifest), anything else a semantic
    stage ID such as "recover"."""
    return int(value) if value.isdigit() else value


def _default_resume_timesteps(
    load_path: "str | None", load_mode: str, stage_budget: int, *, stage_lbl: str, algorithm: str
) -> "int | None":
    """Subtract prior steps only when the trainer continues the loaded stage's counter."""
    from .train_base import resume_checkpoint_steps

    completed = resume_checkpoint_steps(load_path, task_load_mode=load_mode, stage_lbl=stage_lbl, algorithm=algorithm)
    return None if completed is None else max(stage_budget - completed, 0)


def _resolve_stage_ref(stage_ref: "int | str", stage_configs: dict, model_id: "ModelId") -> "int | str | None":
    """Map a --stage reference onto its ``stage_configs`` key.

    A ref that is already a config key passes through: legacy numbers
    (1-3) and semantic ids without a numeric history ("recover").  A
    semantic id naming a LEGACY stage resolves to its historical number,
    so ``--stage locomote`` works wherever ``--stage 2`` does.  Returns
    ``None`` for a ref this model cannot satisfy — the caller owns the
    friendly ``parser.error``.  Resolution must run before ANY
    ``stage_configs[...]`` lookup: the default-timesteps lookup used to
    run first and turned unknown refs into raw KeyErrors (F10).
    """
    if stage_ref in stage_configs:
        return stage_ref
    if isinstance(stage_ref, str):
        from .stage_manifest import StageManifestError, load_stage_manifest

        try:
            entry = load_stage_manifest(model_id).by_id(stage_ref)
        except StageManifestError:
            return None
        if entry.legacy_number is not None and entry.legacy_number in stage_configs:
            return entry.legacy_number
    return None


def _training_options(parser: argparse.ArgumentParser, *, output: str) -> None:
    """Options shared by standalone stages and curricula."""
    parser.add_argument(
        "--n-envs",
        type=_positive_int,
        default=None,
        help="Number of parallel environments (default: 4 for PPO, 8 for SAC)",
    )
    parser.add_argument("--seed", type=_non_negative_int, default=42, help="Random seed")
    parser.add_argument(
        "--eval-freq",
        type=_positive_int,
        default=None,
        help=f"Evaluation frequency in environment steps (default {DEFAULT_EVAL_FREQ:,}, capped for short new stages)",
    )
    parser.add_argument(
        "--save-freq",
        type=_positive_int,
        default=100000,
        help="Checkpoint frequency (default 100k: a lost Colab session then discards at most "
        "~30 min of training; retention keeps the newest 5 step-points either way)",
    )
    parser.add_argument("--log-dir", type=str, default=None, help="Custom log directory")
    parser.add_argument("--subproc", action="store_true", help="Use subprocess vectorization")
    parser.add_argument(
        "--verbose",
        type=int,
        choices=[0, 1, 2],
        default=1,
        help="Verbose level: 0=eval only, 1=progress bar (default), 2=debug",
    )
    parser.add_argument(
        "--algorithm",
        type=str,
        choices=["ppo", "sac"],
        default="ppo",
        help="RL algorithm",
    )
    parser.add_argument(
        "--override",
        action="extend",
        nargs="*",
        default=None,
        metavar="KEY=VALUE",
        help="Override config values, e.g. ppo.learning_rate=1e-4",
    )
    parser.add_argument("--output-dir", help=f"{output} directory (overrides --log-dir)")
    parser.add_argument(
        "--label",
        type=str,
        default=None,
        metavar="TEXT",
        help="Free-text label for this run, recorded in each trained stage's run block beside its "
        "hyperparameters_sha256 digest",
    )


def main(species_cfg):
    """Parse arguments and dispatch to train/curriculum/evaluate."""
    from .config import load_all_stages
    from .evaluation import DEFAULT_EVAL_SEED, evaluate
    from .stage_manifest import stage_label, unknown_stage_message
    from .train_base import evaluation_interval, train, train_curriculum

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stage_configs = load_all_stages(species_cfg.model_id)

    parser = argparse.ArgumentParser(
        description=f"Standalone training for {model_display_name(species_cfg.model_id)} with SB3.",
        epilog="For the managed notebook workflow and run reports, use run --help after the model flags.",
    )
    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # -- train ---------------------------------------------------------
    train_parser = subparsers.add_parser("train", help="Train a policy")
    _training_options(train_parser, output="Stage")
    train_parser.add_argument(
        "--stage",
        type=_parse_stage_ref,
        default=1,
        help=(
            f"Curriculum stage: a legacy number ({species_cfg.stage_descriptions}) "
            "or a semantic stage id from the model's manifest (e.g. 'recover')"
        ),
    )
    train_parser.add_argument(
        "--timesteps",
        type=_positive_int,
        default=None,
        help="Steps to train (additional steps on resume). Defaults to the stage budget minus steps already "
        "completed in a matching periodic PPO checkpoint.",
    )
    train_parser.add_argument("--load", type=str, default=None, help="Path to model to continue from")
    train_parser.add_argument(
        "--load-mode",
        choices=["resume_same_stage", "initialize_next_stage"],
        default="resume_same_stage",
        help=(
            "How the loaded checkpoint's task fingerprint is validated: resume_same_stage "
            "requires an exact task match; initialize_next_stage records the boundary as "
            "lineage (use it to warm-start a new stage, e.g. --stage recover from a "
            "hold checkpoint) and refuses a checkpoint whose recorded stage is not this "
            "node's declared warm_start_from parent in the model's stage manifest"
        ),
    )
    train_parser.add_argument(
        "--allow-fresh-vecnorm",
        action="store_true",
        help="Explicitly allow --load to proceed when its VecNormalize sidecar is missing "
        "(the loaded policy then trains under fresh normalization statistics — normally a "
        "fatal mistake, so this fails closed by default)",
    )
    train_parser.add_argument(
        "--post-eval-episodes",
        type=_non_negative_int,
        default=None,
        help="Episodes per post-training evaluation panel written to metrics.json (default: 50 for the "
        "quality panel and 30 for the velocity/success panel; 0 skips both panels — for smoke and CI "
        "runs, where they otherwise take roughly half the wall time)",
    )

    # -- curriculum ----------------------------------------------------
    cur_parser = subparsers.add_parser(
        "curriculum",
        help="Run the automated end-to-end curriculum to a target behavior (--target; default: the last "
        "advancing stage), walking the target's chain in manifest order; each node "
        "warm-starts from its manifest parent (warm_start_from) and a node whose parent has no certified "
        "checkpoint stops the curriculum (a non-advancing pilot stage such as tyrannosaurus_rex/anatomical "
        "'recover' is skipped with a log line; train it on its own with `train --stage recover`)",
    )
    cur_parser.add_argument(
        "--target",
        type=_parse_stage_ref,
        default=None,
        metavar="BEHAVIOR",
        help=(
            "The behavior this run certifies: a recipe label ('hold', 'locomote', 'follow') or a "
            "deliverable's stage id ('follow_direction'), resolved as the notebook's BEHAVIOR knob resolves them, or a "
            "legacy number (2), resolved as --stage resolves it. The run walks the target's chain of "
            "stages and stops there, so `--target locomote` certifies a locomote-only run and `--target hold` a "
            "hold-only one ('stance', the hold label until decision D-D82, and 'stand', until D-D38, are "
            "refused naming 'hold'; 'hunt', removed with the hunt nodes by decision D-D59, is refused "
            "naming 'locomote'). Default: the last advancing stage (the whole ladder, which ends at locomote). "
            "Use --target follow to continue locomote into changing planar commands. A chain through recover "
            "or one that skips a ladder stage is refused here. Use run --behavior recover for recovery."
        ),
    )
    _training_options(cur_parser, output="Run")
    cur_parser.add_argument(
        "--allow-fresh-vecnorm",
        action="store_true",
        help="Explicitly allow a stage handoff to proceed when its VecNormalize sidecar is missing",
    )
    cur_parser.add_argument(
        "--trunk-from",
        type=str,
        default=None,
        metavar="RUN_DIR|auto",
        help=(
            "Earlier run directory, or the literal 'auto' (the sibling run beside --output-dir / the log directory "
            "whose certified ancestors cover the most of the chain root-first, the greatest run directory name on a "
            "tie (the newest among timestamped run names); the selection and every refusal are logged), whose certified ancestors "
            "(gate_verdict.json passed under the current gate "
            "configuration — its gate_sha256 equals the digest of the node's [curriculum] thresholds, so a verdict "
            "judged before that digest existed or under an edited threshold is refused until re-judged — plant "
            "and task hash matching the current config, each child recorded as trained from the very parent "
            "checkpoint reused before it) satisfy nodes instead of training them, root-first; the "
            "run's target (--target; the last advancing stage by default) is always trained here. Reused records are copied "
            "into ancestors/ and the lineage records parent_run_id; a run that itself reused a node resolves "
            "it through its ancestor records to the run that certified it (the command line and the notebook's "
            "TRUNK_FROM both follow those records)"
        ),
    )
    cur_parser.add_argument(
        "--retrain-from",
        type=_parse_stage_ref,
        default=None,
        metavar="STAGE_ID",
        help=(
            "With --trunk-from: a stage of the target's chain (id or legacy number) to train in this run "
            "together with every chain stage after it, even when the trunk holds a certified copy; only "
            "the certified ancestors strictly above it are reused. A variant is a new run: pair it with a "
            "fresh --output-dir"
        ),
    )
    # -- eval ----------------------------------------------------------
    eval_parser = subparsers.add_parser("eval", help="Evaluate a trained policy")
    eval_parser.add_argument("model_path", type=str, help="Path to trained model")
    eval_parser.add_argument(
        "--stage",
        type=_parse_stage_ref,
        default=None,
        help=(
            "Curriculum stage (auto-detected if omitted): a legacy number "
            f"({species_cfg.stage_descriptions}) or a semantic stage id from "
            "the model's manifest (e.g. 'recover')"
        ),
    )
    eval_parser.add_argument("--episodes", type=_positive_int, default=10, help="Number of episodes")
    eval_parser.add_argument("--no-render", action="store_true", help="Disable rendering")
    eval_parser.add_argument("--algorithm", type=str, choices=["ppo", "sac"], default="ppo")
    eval_parser.add_argument(
        "--allow-unnormalized",
        action="store_true",
        help="Explicitly allow evaluation to proceed when the model's VecNormalize sidecar is missing "
        "(the policy is then scored on raw observations — a different policy — so this fails "
        "closed by default)",
    )
    eval_parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_EVAL_SEED,
        help="Evaluation environment seed (default: a fixed constant independent of any training "
        "seed, so evaluations of different checkpoints are paired)",
    )

    # -- dispatch ------------------------------------------------------
    # The bare model command is the same as an explicit standalone train.
    args = parser.parse_args(sys.argv[1:] or ["train"])
    if args.command in ("train", "curriculum"):
        if args.n_envs is None:
            args.n_envs = 8 if args.algorithm == "sac" else 4
        _apply_overrides(stage_configs, args.override, species_cfg.model_id)

    if args.command == "train":
        stage_ref = _resolve_stage_ref(args.stage, stage_configs, species_cfg.model_id)
        if stage_ref is None:
            parser.error(unknown_stage_message(args.stage, stage_configs))

        if args.load_mode == "initialize_next_stage" and not args.load:
            parser.error("--load-mode initialize_next_stage requires --load to name the parent checkpoint")

        # Resolve after overrides so --override curriculum.timesteps=... wins
        if args.timesteps is None:
            stage_budget = stage_configs[stage_ref].get("curriculum_kwargs", {}).get("timesteps", 500_000)
            remaining = _default_resume_timesteps(
                args.load, args.load_mode, stage_budget, stage_lbl=stage_label(stage_ref), algorithm=args.algorithm
            )
            if remaining is not None:
                args.timesteps = remaining
                logger.info(
                    "No --timesteps given: resuming a periodic checkpoint, so training the "
                    "REMAINING stage budget (%s of %s). Pass --timesteps to override.",
                    f"{remaining:,}",
                    f"{stage_budget:,}",
                )
                if remaining == 0:
                    logger.warning(
                        "Stage budget already exhausted by the loaded checkpoint; no further "
                        "training will run (artifacts and the post-training evaluation still will)."
                    )
            else:
                args.timesteps = stage_budget
                logger.info(
                    "No --timesteps given: using stage %s config value (%s)",
                    args.stage,
                    f"{args.timesteps:,}",
                )

        if args.eval_freq is None:
            args.eval_freq = (
                DEFAULT_EVAL_FREQ
                if args.load and args.load_mode == "resume_same_stage"
                else evaluation_interval(stage_configs[stage_ref], args.algorithm, args.n_envs, args.timesteps)
            )
        train(
            species_cfg=species_cfg,
            stage_configs=stage_configs,
            stage=stage_ref,
            total_timesteps=args.timesteps,
            n_envs=args.n_envs,
            seed=args.seed,
            load_path=args.load,
            task_load_mode=args.load_mode,
            eval_freq=args.eval_freq,
            save_freq=args.save_freq,
            log_dir=args.log_dir,
            use_subproc=args.subproc,
            verbose=args.verbose,
            algorithm=args.algorithm,
            output_dir=args.output_dir,
            allow_fresh_vecnorm=args.allow_fresh_vecnorm,
            post_eval_episodes=args.post_eval_episodes,
            label=args.label,
        )

    elif args.command == "curriculum":
        from .ancestors import AUTO_TRUNK

        trunk_from = args.trunk_from
        # D-A25: the literal "auto" asks train_curriculum to select the trunk
        # among the run's siblings; anything else names a run directory.
        if trunk_from is not None and trunk_from != AUTO_TRUNK and not Path(trunk_from).is_dir():
            parser.error(f"--trunk-from {trunk_from!r} is not a directory (or the literal {AUTO_TRUNK!r})")
        retrain_from = args.retrain_from
        target = args.target
        # D-A19: the retrain knob only means something against a trunk.
        if retrain_from is not None and trunk_from is None:
            parser.error(
                f"--retrain-from {retrain_from!r} requires --trunk-from: without a trunk every stage "
                "is trained in this run already"
            )
        if target is not None or retrain_from is not None:
            # D-A24 / D-A19: the target must resolve to a chain of advancing
            # stages and --retrain-from must name a node on that chain —
            # refused here, before train_curriculum creates the run
            # directory, with the same words train_curriculum would use.
            from .stage_manifest import load_stage_manifest
            from .train_base import _resolve_curriculum_target, _resolve_retrain_from

            manifest = load_stage_manifest(species_cfg.model_id)
            try:
                _, chain = _resolve_curriculum_target(manifest, target, flag="--target")
            except ValueError as exc:
                parser.error(str(exc))
            if retrain_from is not None:
                try:
                    _resolve_retrain_from(manifest, retrain_from, chain, flag="--retrain-from")
                except ValueError as exc:
                    parser.error(str(exc))
        train_curriculum(
            species_cfg=species_cfg,
            stage_configs=stage_configs,
            n_envs=args.n_envs,
            seed=args.seed,
            allow_fresh_vecnorm=args.allow_fresh_vecnorm,
            trunk_from=trunk_from,
            retrain_from=retrain_from,
            target=target,
            label=args.label,
            eval_freq=args.eval_freq,
            save_freq=args.save_freq,
            log_dir=args.log_dir,
            use_subproc=args.subproc,
            verbose=args.verbose,
            algorithm=args.algorithm,
            output_dir=args.output_dir,
        )

    elif args.command == "eval":
        # A misdetected checkpoint (a recover-stage model in an unrecognized
        # layout) must be overridable, so eval --stage accepts the full
        # manifest vocabulary — not int choices=[1, 2, 3] (F11).
        eval_stage = args.stage
        if eval_stage is not None:
            eval_stage = _resolve_stage_ref(args.stage, stage_configs, species_cfg.model_id)
            if eval_stage is None:
                parser.error(unknown_stage_message(args.stage, stage_configs))
        evaluate(
            species_cfg=species_cfg,
            stage_configs=stage_configs,
            model_path=args.model_path,
            n_episodes=args.episodes,
            render=not args.no_render,
            stage=eval_stage,
            algorithm=args.algorithm,
            allow_unnormalized=args.allow_unnormalized,
            seed=args.seed,
        )

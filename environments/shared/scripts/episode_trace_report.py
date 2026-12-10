"""Trace single episodes of a checkpoint or the statue step by step: per actuator, and in balance.

Per actuator: what the policy asks for and what the plant does.  In balance:
the root's tilt, the centre of mass over the feet, the feet's loads and each
leg joint's departure from home.

Report only.  For each episode seed it rolls the checkpoint on its stage's own
environment exactly as the stance judge does (the same reset seeds, frozen
VecNormalize statistics, ``predict(deterministic=True)`` and its clip), and
records at every step and for every actuator the raw Gaussian mean before
the clip, the command sent, ``data.ctrl``, the driven joint's position and
velocity, and the actuator force with its fraction of the force limit.  It
writes one CSV per episode and ``episode_trace.json``, a summary per episode
and per actuator over the stance gate's post-settle window: the window means
of the command and the raw mean, the shares of window steps at
``|command| >= 0.99`` (the gate's ``SATURATION_ABS``) and ``>= 0.9`` and with
``|raw mean| > 1``, the raw mean's extremes, the first step at the rail, and
the episode's return and length.  The library half is
:mod:`environments.shared.reporting.episode_trace`.

It also traces how an episode keeps or loses its balance, generic over
models (the feet from the model's ``Morphology``).  After every actuator
column, each step's CSV row ends with the root's pitch and roll
(``root_pitch_deg``, + nose up; ``root_roll_deg``, + left side up), the
whole animal's centre of mass less the feet's mean reference site along
the heading and to the animal's left (``com_fore_aft_m``,
``com_lateral_m``) and its velocity to the left (``com_lateral_vel_mps``,
from consecutive steps' CoM; step 0 empty), each foot's touch sensors over
the body weight (``<foot>_load_bw``) and its metatarsal pad's or sole's
share of them (``<foot>_touch_share_pad``, the training ledger's
classification; empty when the foot is unloaded), and each leg hinge's
angle less its home angle (``<joint>_error_deg`` for hip pitch, hip roll,
knee and ankle).  ``episode_trace.json`` adds, per episode, the spawn's
root velocity fore-aft and to the left (m/s, the training ledger's spawn
columns) and the first step at which any leg hinge is more than 6 degrees
from home, with that hinge: the onset marker of the Velociraptor's traced
slow falls to the left.  The existing columns and summary fields keep their
names, order and values; the module docstring defines every new one.

The default rollout is the judge's: the trace of ``--seed 3042`` is the first
episode of the stance panel.  Two flags make it a probe instead, and the
summary records both:

* ``--stochastic SEED`` samples the command from the policy's own Gaussian,
  ``clip(mean + exp(log_std) z)``, ``z`` from ``numpy.random.default_rng(SEED + i)``
  in episode ``i``: behaviour under the policy's own exploration noise;
* ``--hold NAME=VALUE`` (repeatable) replaces one actuator's command by a
  constant, e.g. ``--hold tail_3_pitch_act=0``: the counterfactual, while the
  raw mean still says what the policy would have commanded.

``--zero-action`` traces the statue instead of a checkpoint: action 0 (the
home control) on every step, as ``stance_gate_report.py --zero-action``
rolls it, so ``--seed 3042`` is the first episode of the statue's panel.
It takes no ``--model``, ``--vecnorm``, ``--stochastic``,
``--allow-unnormalized`` or ``--allow-legacy-plant``; ``--hold`` still
applies (a static hold on the statue).

The output goes to ``--out-dir`` (default ``episode_trace_<checkpoint stem>``,
or ``episode_trace_zero_action`` for the statue, in the current directory),
never into a run: a result bundle's manifest hashes every file under the run
directory, so an ``--out-dir`` inside a run directory (the nearest ancestor
holding ``provenance.json``), or inside the stage directory of the checkpoint
or its statistics, is refused (``result_bundle.refuse_output_inside_run``,
shared with ``stance_gate_report.py``).

Usage::

    python environments/shared/scripts/episode_trace_report.py \\
        --species tyrannosaurus_rex --embodiment anatomical \\
        --model path/to/run/01_stance/models/stage1_2097152_steps.zip \\
        --vecnorm path/to/run/01_stance/models/stage1_vecnormalize_2097152_steps.pkl \\
        --seed 3042 --episodes 3 --actuators tail --out-dir scratch/trace_s42_2.1M

    # the counterfactual: the same episodes with tail_3 held level
    python environments/shared/scripts/episode_trace_report.py \\
        --species tyrannosaurus_rex --embodiment anatomical \\
        --model ... --vecnorm ... --seeds 3042,3059 \\
        --hold tail_3_pitch_act=0 --out-dir scratch/trace_s42_2.1M_hold0

    # falls: a Velociraptor checkpoint's early ends on panel seeds 3063 and 3069, then the statue on them
    python environments/shared/scripts/episode_trace_report.py \\
        --species velociraptor_mongoliensis --embodiment anatomical \\
        --model path/to/run/01_stance/models/stage1_1000000_steps.zip \\
        --vecnorm path/to/run/01_stance/models/stage1_vecnormalize_1000000_steps.pkl \\
        --seeds 3063,3069 --actuators hip --actuators ankle --out-dir scratch/falls_1M
    python environments/shared/scripts/episode_trace_report.py \\
        --species velociraptor_mongoliensis --embodiment anatomical \\
        --zero-action --seeds 3063,3069 --out-dir scratch/falls_statue
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

_repo_root = str(Path(__file__).resolve().parents[3])
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

from environments.shared.constants import PUBLICATION_SEED_START  # noqa: E402
from environments.shared.species_names import add_model_arguments, parsed_model_id  # noqa: E402


def _seeds(parser: argparse.ArgumentParser, args: argparse.Namespace) -> list[int]:
    """The episode seeds: ``--seeds`` as given, else ``--episodes`` consecutive seeds from ``--seed``."""
    if args.seeds is not None:
        try:
            seeds = [int(part) for part in args.seeds.split(",") if part.strip()]
        except ValueError:
            parser.error(f"--seeds must be comma-separated whole numbers, got {args.seeds!r}")
        if not seeds:
            parser.error("--seeds names no seed")
        if len(set(seeds)) != len(seeds):
            parser.error(f"--seeds repeats a seed: {args.seeds!r}")
        return seeds
    if args.episodes < 1:
        parser.error(f"--episodes must be at least 1, got {args.episodes}")
    return [args.seed + index for index in range(args.episodes)]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_arguments(parser)
    parser.add_argument("--stage", type=int, default=1)
    parser.add_argument("--config", help="Explicit stage TOML path")
    parser.add_argument("--model", help="Path to a saved SB3 checkpoint (.zip); required unless --zero-action")
    parser.add_argument(
        "--vecnorm", help="Path to the checkpoint's VecNormalize .pkl (required unless --allow-unnormalized)"
    )
    parser.add_argument(
        "--zero-action",
        action="store_true",
        help="trace the statue (action 0, the home control, on every step) instead of a checkpoint: a reference",
    )
    parser.add_argument(
        "--allow-unnormalized",
        action="store_true",
        help="trace without VecNormalize statistics (the trace then describes a different policy)",
    )
    parser.add_argument(
        "--allow-legacy-plant",
        action="store_true",
        help="trace a checkpoint that predates the plant contract; the summary records checkpoint_plant_validated=false",
    )
    parser.add_argument(
        "--seed", type=int, default=PUBLICATION_SEED_START, help="First episode seed (default: publication seed)"
    )
    parser.add_argument("--episodes", type=int, default=1, help="Episodes from --seed (default 1)")
    parser.add_argument("--seeds", help="Comma-separated episode seeds, instead of --seed and --episodes")
    parser.add_argument(
        "--actuators",
        action="append",
        default=[],
        metavar="SUBSTRING",
        help="trace only the actuators whose name contains SUBSTRING (repeatable; default every actuator)",
    )
    parser.add_argument(
        "--stochastic",
        type=int,
        metavar="SEED",
        help="sample the command from the policy's own Gaussian, numpy default_rng(SEED + episode index): a probe",
    )
    parser.add_argument(
        "--hold",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="replace actuator NAME's command by VALUE (action units) on every step (repeatable): a probe",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        help="Where to write (default: episode_trace_<checkpoint stem>, or episode_trace_zero_action, here)",
    )
    args = parser.parse_args(argv)
    model_id = parsed_model_id(parser, args)
    if args.zero_action:
        named = [
            flag
            for flag, given in (
                ("--model", args.model is not None),
                ("--vecnorm", args.vecnorm is not None),
                ("--stochastic", args.stochastic is not None),
                ("--allow-unnormalized", args.allow_unnormalized),
                ("--allow-legacy-plant", args.allow_legacy_plant),
            )
            if given
        ]
        if named:
            parser.error(f"--zero-action traces the statue, which has no checkpoint: drop {', '.join(named)}")
    elif args.model is None:
        parser.error("pass --model, or --zero-action for the statue")
    seeds = _seeds(parser, args)

    from environments.shared.config import load_stage_config
    from environments.shared.reporting.episode_trace import (
        ActuatorHold,
        EpisodeTraceError,
        build_episode_trace,
        refuse_run_directory_output,
        render_episode_trace,
        write_episode_trace,
    )

    holds = []
    for text in args.hold:
        try:
            holds.append(ActuatorHold.parse(text))
        except ValueError as exc:
            parser.error(f"--hold: {exc}")
    stem = "zero_action" if args.zero_action else Path(args.model).stem
    out_dir = args.out_dir if args.out_dir is not None else Path.cwd() / f"episode_trace_{stem}"
    try:
        # Before anything is loaded or rolled: a refused destination costs nothing.
        refuse_run_directory_output(out_dir, [args.model, args.vecnorm])
        stage_config = load_stage_config(model_id, args.stage, config_path=args.config)
        report, traces = build_episode_trace(
            model_id,
            args.stage,
            stage_config=stage_config,
            model_path=args.model,
            vecnorm_path=args.vecnorm,
            seeds=seeds,
            actuators=args.actuators,
            holds=holds,
            stochastic_seed=args.stochastic,
            allow_unnormalized=args.allow_unnormalized,
            allow_legacy_plant=args.allow_legacy_plant,
            zero_action=args.zero_action,
        )
    except EpisodeTraceError as exc:
        # The CLI boundary is where a diagnosable failure becomes an exit status.
        raise SystemExit(str(exc)) from exc
    print(render_episode_trace(report), end="")
    for path in write_episode_trace(out_dir, report, traces).values():
        print(f"written: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Score a saved checkpoint against its stage's hold gate (``hold_quality/v1``, ``/v2`` or the heading certificate).

Answers one question: **would this policy advance?** It rolls the checkpoint
on the stage's own configured environment, reduces the episodes with the same
:mod:`~environments.shared.curriculum.stance_gate` code the training loop runs,
and prints the verdict criterion by criterion.

Why this exists as a script rather than a notebook cell: the gate's verdict is
the thing runs are judged on, and a verdict computed by hand-rolled
reimplementation is not the same verdict.  Everything here funnels through
``stance_panel_from_episode_duties`` and ``evaluate_stance_gate``, so what this
prints is what the curriculum would decide.

It also covers the case the training loop cannot: **an already-finished run**.
Run ``20260801_203206`` completed stage 1 under the old ``reward_and_length/v1``
gate and advanced on reward 2313.2 and length 1000 -- both of which a
zero-action statue clears.  Whether it would have passed the hold gate is a
question only a rollout can answer, and the checkpoint is a 4 MB binary that
lives next to the run, not in the repository.

Usage::

    python environments/shared/scripts/stance_gate_report.py \\
        --species tyrannosaurus_rex --embodiment anatomical \\
        --model  path/to/robust_best_model.zip \\
        --vecnorm path/to/robust_best_model_vecnorm.pkl

    # the do-nothing reference, for the same panel and seeds
    python environments/shared/scripts/stance_gate_report.py \\
        --species tyrannosaurus_rex --embodiment anatomical --zero-action

    # probe: does the pose this policy holds need feedback, or only a constant?
    python environments/shared/scripts/stance_gate_report.py \\
        --species tyrannosaurus_rex --embodiment anatomical \\
        --model path/to/robust_best_model.zip \\
        --vecnorm path/to/robust_best_model_vecnorm.pkl \\
        --hold-constant

A stage that declares ``hold_quality_heading/v1`` (decision D-D32) is
scored by its six-heading certificate (``build_stance_heading_report``: the
v2 panel and its statue at each whole-scene turn of -90, -45, 0, 45, 90 and
180 degrees), and ``--out-dir`` writes ``hold_heading_report.{txt,json}``
and ``hold_heading_panel_selected.csv``; the hold-constant and impulse
probes then annotate its 0 degree cell.  ``--seed 7042`` rolls the fresh
audit grid (seeds 7042-7081), which the judge refuses as evidence for the
gate -- it is the separately reported audit, a recorded manual step::

    python environments/shared/scripts/stance_gate_report.py \\
        --species tyrannosaurus_rex --embodiment anatomical \\
        --model path/to/robust_best_model.zip \\
        --vecnorm path/to/robust_best_model_vecnorm.pkl \\
        --seed 7042 --out-dir path/to/scratch/fresh_audit

``--out-dir`` is never inside a run: an ``--out-dir`` inside a run directory
(the nearest ancestor holding ``provenance.json``), or inside the stage
directory of ``--model`` or ``--vecnorm``, is refused before anything is
loaded or rolled (``result_bundle.refuse_output_inside_run``, shared with
``episode_trace_report.py``).  A run's result bundle hashes every file under
it, and the stage's ``hold_gate_report.json`` is its gate evidence, which a
fresh-seed audit written there would replace.

Thresholds come from the stage TOML, so the report re-anchors automatically
when the gate is retuned.  ``--episodes`` defaults to the stage's own
``min_eval_episodes``, because that is the panel size the bound's power is
specified at; overriding it downward makes the bound weaker than the gate
claims, and the report says so.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

if (_repo_root := str(Path(__file__).resolve().parents[3])) not in sys.path:
    sys.path.insert(0, _repo_root)

from environments.shared.config import load_stage_config
from environments.shared.constants import PUBLICATION_SEED_START
from environments.shared.curriculum.gate_schema import renamed_report_schema_message
from environments.shared.curriculum.stance_heading_gate import STANCE_HEADING_REPORT_SCHEMA
from environments.shared.reporting.stance_report import (
    _IMPULSE_SPEEDS,
    REPORT_SCHEMA,
    STANCE_PANEL_FIELDNAMES,
    ConstantHold,
    RootImpulse,
    StanceGateReportError,
    actuator_indices_matching,
    build_stance_gate_report,
    build_stance_heading_report,
    constant_hold_actions,
    constant_hold_release_variants,
    constant_hold_released,
    constant_hold_variants,
    heading_zero_panel,
    impulse_variants,
    probe_stem,
    render_constant_hold_ablation,
    render_constant_hold_probe,
    render_heading_probe,
    render_impulse_probe,
    render_stance_gate_report,
    run_panel,
    saturated_actuator_indices,
    spawn_yaw_variants,
    write_action_filter_sweep,
    write_constant_hold_ablation,
    write_constant_hold_probe,
    write_heading_probe,
    write_impulse_probe,
    write_stance_gate_report,
    write_stance_heading_report,
    write_stance_panel_evidence,
)
from environments.shared.species_names import add_model_arguments, parsed_model_id

#: The implementation lives in :mod:`environments.shared.reporting.stance_report`
#: (library code, so the artifact path can call it without importing a
#: script).  Re-exported so ``from environments.shared.scripts.stance_gate_report
#: import ...`` keeps working for callers that address the report by its
#: script path.
__all__ = [
    "REPORT_SCHEMA",
    "STANCE_PANEL_FIELDNAMES",
    "ConstantHold",
    "RootImpulse",
    "StanceGateReportError",
    "actuator_indices_matching",
    "build_stance_gate_report",
    "build_stance_heading_report",
    "constant_hold_actions",
    "constant_hold_release_variants",
    "constant_hold_released",
    "constant_hold_variants",
    "heading_zero_panel",
    "impulse_variants",
    "probe_stem",
    "render_constant_hold_ablation",
    "render_constant_hold_probe",
    "render_heading_probe",
    "render_impulse_probe",
    "render_stance_gate_report",
    "run_panel",
    "saturated_actuator_indices",
    "spawn_yaw_variants",
    "write_action_filter_sweep",
    "write_constant_hold_ablation",
    "write_constant_hold_probe",
    "write_heading_probe",
    "write_impulse_probe",
    "write_stance_gate_report",
    "write_stance_heading_report",
    "write_stance_panel_evidence",
]


def hold_source_report(path: "str | Path") -> dict[str, Any]:
    """The report ``--hold-from-report`` takes the constant from: the file at *path*, as the hold reads it.

    A ``hold_gate_report.json`` is itself; a six-heading certificate
    (``hold_heading_report.json``, the only hold report a stage that
    declares ``hold_quality_heading/v1`` writes) keeps its action
    statistics per heading, so it is read as its 0 deg cell
    (:func:`heading_zero_panel`), the panel at the training heading.  A
    report under a renamed schema id (``gate_schema.RENAMED_REPORT_SCHEMAS``,
    decision D-D82) is refused naming the new one
    (:class:`StanceGateReportError`); any other file is returned as it is.
    """
    report: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
    schema = report.get("schema") if isinstance(report, dict) else None
    renamed = renamed_report_schema_message(schema)
    if renamed is not None:
        raise StanceGateReportError(f"{path}: {renamed}")
    if schema == STANCE_HEADING_REPORT_SCHEMA:
        return heading_zero_panel(report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_arguments(parser)
    parser.add_argument("--stage", type=int, default=1)
    parser.add_argument("--model", help="Path to a saved SB3 checkpoint (.zip)")
    parser.add_argument("--vecnorm", help="Path to the checkpoint's VecNormalize .pkl")
    parser.add_argument(
        "--zero-action",
        action="store_true",
        help="Score the do-nothing policy instead of a checkpoint (the reference the gate is calibrated against)",
    )
    parser.add_argument("--episodes", type=int, default=None, help="Defaults to the stage's min_eval_episodes")
    parser.add_argument(
        "--allow-legacy-plant",
        action="store_true",
        help="Score a checkpoint that predates the plant contract. The verdict is then about a plant "
        "that may differ from the one in the tree, and the report records plant_validated=false.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=PUBLICATION_SEED_START,
        help="First evaluation seed (default: publication seed)",
    )
    parser.add_argument("--config", help="Explicit stage TOML path")
    parser.add_argument(
        "--out-dir",
        help="Also write hold_gate_report.{txt,json} (hold_heading_report.{txt,json} and the grid CSV for a "
        "stage that declares the six-heading certificate) to this directory, which may not lie inside a run "
        "directory or the checkpoint's stage directory",
    )
    parser.add_argument(
        "--filter-actions",
        type=float,
        metavar="HZ",
        help="Low-pass the policy's actions at HZ before they reach the plant, and score THAT. "
        "A probe for whether a policy's high-frequency action content is load-bearing: if it "
        "still stands, the tremor was waste and belongs on the action path; if it falls, the "
        "tremor is closed-loop stabilisation and the fix belongs elsewhere (issue #489).",
    )
    parser.add_argument(
        "--hold-constant",
        action="store_true",
        help="Replace the policy's action with the constant it commands ON AVERAGE partway through "
        "each episode, and score THAT, over a standard variant set with two controls. Separates "
        "'the pose needs feedback' from 'the tremor is waste the action penalties missed' -- the "
        "one question the low-pass probe cannot answer, because a filtered policy still responds.",
    )
    parser.add_argument(
        "--hold-from-report",
        metavar="JSON",
        help="Take the constant from an existing hold_gate_report.json (or, on a stage that declares the "
        "six-heading certificate, hold_heading_report.json, whose 0 deg cell is read) instead of measuring it. "
        "Skips the measurement panel when you already have one for this checkpoint.",
    )
    parser.add_argument(
        "--hold-episodes",
        type=int,
        default=10,
        help="Episodes per hold variant (default 10). The probe certifies nothing and the effect "
        "it measures is a fall or a full horizon, so it does not need the gate's panel size. The "
        "release ablation needs at least 3 per variant before any comparison can reach p <= 0.05.",
    )
    parser.add_argument(
        "--hold-ramp-steps",
        type=int,
        default=50,
        help="Steps to blend into the constant in the ramped variants (default 50).",
    )
    parser.add_argument(
        "--hold-release-ablation",
        action="store_true",
        help="Instead of the standard hold variants, ablate the held pose one actuator group at a "
        "time -- releasing each group back to the home control, and holding each group alone. "
        "Tests necessity and sufficiency for a held-pose fall only when the statue control stands "
        "and hold_all reaches the horizon significantly less often (a partial or complete fall); "
        "otherwise causal classification is not applicable. Each label rests on one-sided Fisher "
        "exact tests of full-horizon counts against both endpoints at p <= 0.05, unadjusted across "
        "groups. Implies --hold-constant.",
    )
    parser.add_argument(
        "--impulse-probe",
        action="store_true",
        help="Shove the animal mid-episode and see whether it recovers, against the zero-action "
        "statue as the control. Stage 1 declares no disturbance, so nothing in a training "
        "artifact can say whether a policy learned to CORRECT or only to stand still; this can. "
        "The statue cannot respond at all, so only the policy's margin over it is active control.",
    )
    parser.add_argument(
        "--impulse-speeds",
        default=",".join(str(speed) for speed in _IMPULSE_SPEEDS),
        help=f"Comma-separated impulse magnitudes in m/s (default {','.join(str(s) for s in _IMPULSE_SPEEDS)}). "
        "Each is run in both lateral directions.",
    )
    parser.add_argument(
        "--impulse-step",
        type=int,
        default=None,
        help="Step at which the impulse lands (default: the stage's settle_steps, so the policy "
        "has established its own state first).",
    )
    parser.add_argument(
        "--impulse-episodes",
        type=int,
        default=8,
        help="Episodes per impulse row (default 8).",
    )
    parser.add_argument(
        "--spawn-yaw-offsets",
        default=None,
        help="Comma-separated spawn headings in degrees, e.g. -90,-45,45,90: re-roll the policy and the "
        "zero-action statue with the spawn turned about vertical by each (the animal alone, and with the "
        "reward's reference heading), beside an unturned control. REPORT ONLY: the hold stage "
        "always spawns facing +x, so the v2 gate never sees a hold policy that reads its world heading (the "
        "six-heading certificate, D-D32, does, on the stages that declare it).",
    )
    parser.add_argument(
        "--spawn-yaw-episodes",
        type=int,
        default=8,
        help="Episodes per heading-probe row (default 8).",
    )
    args = parser.parse_args()
    model_id = parsed_model_id(parser, args)
    args.hold_constant = args.hold_constant or args.hold_release_ablation

    if not args.zero_action and not args.model:
        parser.error("pass --model, or --zero-action for the do-nothing reference")
    if args.hold_constant and args.filter_actions is not None:
        parser.error("--hold-constant and --filter-actions are different probes; run them separately")
    if args.hold_from_report and not args.hold_constant:
        parser.error("--hold-from-report requires --hold-constant (or --hold-release-ablation)")
    if args.hold_episodes < 1:
        parser.error(f"--hold-episodes must be at least 1, got {args.hold_episodes}")
    if args.impulse_episodes < 1:
        parser.error(f"--impulse-episodes must be at least 1, got {args.impulse_episodes}")
    if args.impulse_probe and args.zero_action:
        # The statue is this probe's CONTROL and is rolled automatically; making
        # it the subject too would compare it against itself and report a margin
        # of zero as if it meant something.
        parser.error("--impulse-probe rolls the statue as its own control; pass --model, not --zero-action")
    try:
        impulse_speeds = [float(part) for part in args.impulse_speeds.split(",") if part.strip()]
    except ValueError:
        parser.error(f"--impulse-speeds must be comma-separated numbers, got {args.impulse_speeds!r}")
    if args.impulse_probe and not any(speed > 0 for speed in impulse_speeds):
        parser.error("--impulse-speeds needs at least one positive magnitude")
    spawn_yaw_offsets: list[float] = []
    if args.spawn_yaw_offsets is not None:
        if args.zero_action:
            parser.error("--spawn-yaw-offsets rolls the statue as its own control; pass --model, not --zero-action")
        try:
            spawn_yaw_offsets = [float(part) for part in args.spawn_yaw_offsets.split(",") if part.strip()]
        except ValueError:
            parser.error(f"--spawn-yaw-offsets must be comma-separated numbers, got {args.spawn_yaw_offsets!r}")
        if not any(offset != 0.0 for offset in spawn_yaw_offsets):
            parser.error("--spawn-yaw-offsets needs at least one non-zero heading")
    if args.spawn_yaw_episodes < 1:
        parser.error(f"--spawn-yaw-episodes must be at least 1, got {args.spawn_yaw_episodes}")
    if args.hold_ramp_steps < 0:
        parser.error(f"--hold-ramp-steps cannot be negative, got {args.hold_ramp_steps}")
    if args.filter_actions is not None and args.filter_actions <= 0:
        parser.error(f"--filter-actions must be positive, got {args.filter_actions}")
    # `--episodes 0` used to fall through `episodes or min_eval_episodes` to the
    # stage default AND skip the under-powered-panel warning below, so it
    # silently produced a full-size panel while reading as an override.
    if args.episodes is not None and args.episodes < 1:
        parser.error(f"--episodes must be at least 1, got {args.episodes}")
    if args.out_dir:
        # Before anything is loaded or rolled: a refused destination costs nothing.
        from environments.shared.result_bundle import ResultBundleError, refuse_output_inside_run

        try:
            refuse_output_inside_run(args.out_dir, [args.model, args.vecnorm])
        except ResultBundleError as exc:
            raise SystemExit(str(exc)) from exc

    stage_config = load_stage_config(model_id, args.stage, config_path=args.config)
    # The six-heading certificate (D-D32) is the verdict of a stage that declares it; a filtered rollout is a
    # probe and keeps the v1-shaped report on any stage.
    certificate = (
        stage_config["curriculum_kwargs"].get("gate_kind") == "hold_quality_heading/v1" and args.filter_actions is None
    )
    report: dict[str, Any] | None = None
    source_report: dict[str, Any] | None = None
    if args.hold_from_report:
        try:
            source_report = hold_source_report(args.hold_from_report)
        except (StanceGateReportError, OSError, ValueError) as exc:
            raise SystemExit(f"cannot read --hold-from-report {args.hold_from_report}: {exc}") from exc
        if not isinstance(source_report, dict):
            raise SystemExit(f"--hold-from-report {args.hold_from_report} must contain a JSON object")
    else:
        try:
            if certificate:
                report = build_stance_heading_report(
                    model_id,
                    args.stage,
                    stage_config=stage_config,
                    model_path=args.model,
                    vecnorm_path=args.vecnorm,
                    zero_action=args.zero_action,
                    episodes=args.episodes,
                    seed=args.seed,
                    allow_legacy_plant=args.allow_legacy_plant,
                )
            else:
                report = build_stance_gate_report(
                    model_id,
                    args.stage,
                    stage_config=stage_config,
                    model_path=args.model,
                    vecnorm_path=args.vecnorm,
                    zero_action=args.zero_action,
                    episodes=args.episodes,
                    seed=args.seed,
                    allow_legacy_plant=args.allow_legacy_plant,
                    filter_actions_hz=args.filter_actions,
                )
        except StanceGateReportError as exc:
            # The CLI boundary is where a diagnosable failure becomes an exit
            # status; inside the library it stays an ordinary exception.
            raise SystemExit(str(exc)) from exc
        print()
        print(render_stance_gate_report(report))

        if args.out_dir:
            write_report = write_stance_heading_report if certificate else write_stance_gate_report
            for path in write_report(args.out_dir, report).values():
                print(f"written: {path}")
        if certificate and args.seed != PUBLICATION_SEED_START:
            print()
            print(
                f"NOTE: seeds {args.seed}-{args.seed + len(report['seeds']) - 1} are not the certification panel "
                f"({PUBLICATION_SEED_START}-...): this grid is an audit (the fresh audit at 7042 is one), reported "
                "beside the stage, and the judge refuses it as the gate's evidence."
            )
    # The probes below annotate the certificate's 0 deg cell, the v2 panel at the training heading.
    measured = (
        source_report
        if source_report is not None
        else (heading_zero_panel(report) if certificate and report is not None else report)
    )
    probe_ref = report if report is not None else measured
    probe_horizon = int((probe_ref or {}).get("horizon", stage_config["env_kwargs"]["max_episode_steps"]))
    probe_settle_steps = int(
        (probe_ref or {}).get(
            "settle_steps",
            stage_config["curriculum_kwargs"].get("settle_steps", 0),
        )
    )

    if args.hold_constant:
        assert measured is not None
        try:
            hold = constant_hold_actions(measured)
        except StanceGateReportError as exc:
            raise SystemExit(str(exc)) from exc
        variants = (
            constant_hold_release_variants(
                hold,
                measured,
                horizon=probe_horizon,
                ramp_steps=args.hold_ramp_steps,
            )
            if args.hold_release_ablation
            else constant_hold_variants(
                hold,
                settle_steps=probe_settle_steps,
                horizon=probe_horizon,
                ramp_steps=args.hold_ramp_steps,
            )
        )
        probes = [
            build_stance_gate_report(
                model_id,
                args.stage,
                stage_config=stage_config,
                model_path=args.model,
                vecnorm_path=args.vecnorm,
                zero_action=args.zero_action,
                episodes=args.hold_episodes,
                seed=args.seed,
                allow_legacy_plant=args.allow_legacy_plant,
                hold_constant=variant,
            )
            for variant in variants
        ]
        render = render_constant_hold_ablation if args.hold_release_ablation else render_constant_hold_probe
        write = write_constant_hold_ablation if args.hold_release_ablation else write_constant_hold_probe
        text, _ = render(probes, probe_episodes=args.hold_episodes)
        print()
        print(text, end="")
        if args.out_dir:
            for path in write(args.out_dir, probes, probe_episodes=args.hold_episodes).values():
                print(f"written: {path}")

    if args.impulse_probe:
        step = probe_settle_steps if args.impulse_step is None else args.impulse_step
        # Its own name: `variants` above holds ConstantHold entries, and
        # reusing it for RootImpulse entries conflates the two probe types.
        impulse_sweep = impulse_variants(impulse_speeds, step=step)

        def _sweep(zero_action: bool) -> list[dict[str, Any]]:
            return [
                build_stance_gate_report(
                    model_id,
                    args.stage,
                    stage_config=stage_config,
                    model_path=None if zero_action else args.model,
                    vecnorm_path=None if zero_action else args.vecnorm,
                    zero_action=zero_action,
                    episodes=args.impulse_episodes,
                    seed=args.seed,
                    allow_legacy_plant=args.allow_legacy_plant,
                    impulse=variant,
                )
                for variant in impulse_sweep
            ]

        # Rolled once and reused: each sweep is a few thousand simulated steps,
        # and calling the helper twice per output would silently double the cost
        # of the probe for nothing.
        policy_sweep = _sweep(zero_action=False)
        statue_sweep = _sweep(zero_action=True)
        text, _ = render_impulse_probe(policy_sweep, statue_sweep, probe_episodes=args.impulse_episodes)
        print()
        print(text, end="")
        if args.out_dir:
            written = write_impulse_probe(
                args.out_dir, policy_sweep, statue_sweep, probe_episodes=args.impulse_episodes
            )
            for path in written.values():
                print(f"written: {path}")

    if spawn_yaw_offsets:

        def _heading_sweep(zero_action: bool) -> list[dict[str, Any]]:
            return [
                build_stance_gate_report(
                    model_id,
                    args.stage,
                    stage_config=stage_config,
                    model_path=None if zero_action else args.model,
                    vecnorm_path=None if zero_action else args.vecnorm,
                    zero_action=zero_action,
                    episodes=args.spawn_yaw_episodes,
                    seed=args.seed,
                    allow_legacy_plant=args.allow_legacy_plant,
                    spawn_yaw=variant,
                )
                for variant in spawn_yaw_variants(spawn_yaw_offsets)
            ]

        policy_headings = _heading_sweep(zero_action=False)
        statue_headings = _heading_sweep(zero_action=True)
        text, _ = render_heading_probe(policy_headings, statue_headings, probe_episodes=args.spawn_yaw_episodes)
        print()
        print(text, end="")
        if args.out_dir:
            written = write_heading_probe(
                args.out_dir, policy_headings, statue_headings, probe_episodes=args.spawn_yaw_episodes
            )
            for path in written.values():
                print(f"written: {path}")

    if report is None:
        return 0
    declared = report["thresholds"]["min_eval_episodes"]
    if args.episodes is not None and args.episodes != declared:
        print()
        print(
            f"WARNING: --episodes {args.episodes} differs from the stage's min_eval_episodes "
            f"{declared}. The bound's power is specified at the latter; this panel does not "
            "certify what the gate claims."
        )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

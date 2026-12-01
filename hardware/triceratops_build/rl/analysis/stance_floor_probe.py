"""Report-only floor-truth probes of a stance checkpoint at one heading: the robot's stance diagnostic
(runs/trike60-main-stance-diag_STEPS.md).

The 60 cm Triceratops robot's two first stances (main 3b6b4576, seeds 42 and 43) failed main's six-heading
certificate because the policy steps in place. The repository's own probes (stance_gate_report.py --filter-actions and
--hold-constant) answer "does it fall?" on this stage (a stance_quality/v1 report: falls read from episode length,
plus reward; the front feet's touch duty is printed, not a bar), and these policies never fall. This tool rolls the certificate's 0 degree cell (seeds from 3042, the whole scene turned by --yaw,
floor truth) with one probe change at a time and scores every episode on the certificate's own per-episode bars, so
the probes can be read on touchdowns, support, displacement and the settle peak. It composes the repository's own
functions and changes none of them:

  stance_report._load_policy          the safe loader (load_sb3_checkpoint, plant identity checked, VecNormalize frozen)
  stance_report._zero_action_predict  the statue (action 0, the named home control, every step)
  stance_report._low_pass_predict     an extra first-order low-pass between policy and env (stacks on the robot's own
                                      5.2 Hz filter; the policy still sees unfiltered observations)
  stance_report._hold_constant_predict + ConstantHold + constant_hold_actions + heading_zero_panel
                                      the held mean pose, with the three hold variants of constant_hold_variants
  stance_report.run_panel(floor_truth=True, spawn_yaw=SpawnYaw(yaw, whole_scene=True))
                                      the certificate's cell, as roll_stance_heading_grid rolls it
  stance_gate_v2.evaluate_stance_v2_gate
                                      the per-episode reasons and the cell's v2 decision (report-only)

One addition, read from the recorder trace the panel already reduces: each foot's debounced window touchdowns per
second (the down mask and debounce of gait/stance_metrics.py), checked against the episode's touchdown_rate (their
mean must equal it). It is captured by wrapping the name stance_report imported, in this process only.

Nothing here is a gate verdict: the output says report_only, and the tool refuses an output inside a run directory
or a checkpoint's stage directory (result_bundle.refuse_output_inside_run, the check stance_gate_report.py makes). It
also refuses a tree whose environments/ or configs/ differ from main 3b6b4576 (tracked or untracked), and a held pose
taken from a certificate that scored another checkpoint. Its output records its own sha256 and the checkpoint's.

For the sheet's rehearsal only, --scripted-oscillation HZ AMP stands in for a policy: the statue's command plus a
sine of amplitude AMP at HZ on every actuator, each with its own fixed phase (numpy default_rng(0)), restarted every
episode. It is a positive control, to show the probes can register stepping and its removal; it is never a result.

Usage (the repository at main 3b6b4576 or a tree whose environments/ and configs/ equal it; the tool refuses
otherwise):
  python -I -B stance_floor_probe.py --repo REPO --model M.zip --vecnorm V.pkl --out OUT.json
      [--filter-hz HZ | --hold {after_settle,after_settle_ramped,from_reset} --hold-from-report CERT.json]
  python -I -B stance_floor_probe.py --repo REPO --zero-action --out OUT.json
  python -I -B stance_floor_probe.py --repo REPO --scripted-oscillation HZ AMP --out OUT.json [probe change]
Options: --yaw DEG (default 0), --episodes N (default 40), --seed S (default 3042).
Run with OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 when several run at once.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

JUDGED_COMMIT = "3b6b4576be686c7dff047a21f0d1399eabed550f"

# The three hold variants of stance_report.constant_hold_variants (handoff, ramp); the control and the statue are
# rolled as their own panels (no --hold, and --zero-action).
HOLD_VARIANTS = {
    "after_settle": ("settle", 0),
    "after_settle_ramped": ("settle", 50),
    "from_reset": (0, 50),
}

# Per-episode values written for every episode (StanceEpisodeMetrics fields).
FIELDS = (
    "length",
    "all_feet_support",
    "touchdown_rate",
    "window_displacement_m",
    "min_foot_load_share",
    "settle_peak_floor_force_bw",
    "settle_airborne_substeps",
    "episode_yaw_change_deg",
    "max_actuator_saturation_fraction",
    "foot_on_foot_fraction",
    "phantom_support_fraction",
    "nonfoot_load_fraction",
    "flight_fraction",
    "window_airborne_substeps",
    "window_peak_floor_force_bw",
    "settle_touchdowns",
    "max_foot_slide_m",
)


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)


def _check_tree(repo: Path) -> str:
    head = _git(repo, "rev-parse", "HEAD").stdout.strip()
    if _git(repo, "cat-file", "-e", JUDGED_COMMIT).returncode != 0:
        raise SystemExit(f"refusing: {repo} does not hold commit {JUDGED_COMMIT}")
    # Without refreshing the index (a read-only check), and with untracked files, which a diff does not see.
    diff = _git(repo, "-c", "diff.autoRefreshIndex=false", "diff", "--quiet", JUDGED_COMMIT, "--", "environments", "configs")
    if diff.returncode != 0:
        raise SystemExit(
            f"refusing: environments/ or configs/ at {repo} differ from {JUDGED_COMMIT}, or its index is stale "
            f"(git -C {repo} update-index --refresh)"
        )
    untracked = [
        line for line in _git(repo, "ls-files", "--others", "--", "environments", "configs").stdout.splitlines()
        if "/__pycache__/" not in f"/{line}"
    ]
    if untracked:
        raise SystemExit(f"refusing: untracked files under environments/ or configs/ at {repo}: {untracked[:5]}")
    return head


def _sha256(path: str | Path) -> str:
    return "sha256:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _chained(outer, inner):
    """Make *outer*'s per-episode reset also reset *inner* (run_panel resets only the predict it is given)."""
    resets = [r for r in (getattr(outer, "reset", None), getattr(inner, "reset", None)) if callable(r)]
    outer.reset = lambda: [r() for r in resets]
    return outer


def _median(values: list[float]) -> float:
    finite = sorted(v for v in values if isinstance(v, (int, float)) and math.isfinite(v))
    if not finite:
        return float("nan")
    mid = len(finite) // 2
    return finite[mid] if len(finite) % 2 else 0.5 * (finite[mid - 1] + finite[mid])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--model")
    parser.add_argument("--vecnorm")
    parser.add_argument("--zero-action", action="store_true")
    parser.add_argument("--scripted-oscillation", nargs=2, type=float, metavar=("HZ", "AMP"),
                        help="rehearsal only: a scripted oscillation in place of a policy (a positive control)")
    parser.add_argument("--filter-hz", type=float)
    parser.add_argument("--hold", choices=sorted(HOLD_VARIANTS))
    parser.add_argument("--hold-from-report", type=Path, help="a stance_heading_report.json: its 0 deg cell's DC")
    parser.add_argument("--yaw", type=float, default=0.0)
    parser.add_argument("--episodes", type=int, default=40)
    parser.add_argument("--seed", type=int, default=3042)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    if sum((args.zero_action, bool(args.model), args.scripted_oscillation is not None)) != 1:
        parser.error("give exactly one of --model, --zero-action and --scripted-oscillation")
    if args.model and not args.vecnorm:
        parser.error("--model needs --vecnorm (the loader would otherwise score the policy unnormalised)")
    if args.zero_action and (args.filter_hz is not None or args.hold):
        parser.error("--zero-action takes no probe change")
    if args.filter_hz is not None and args.hold:
        parser.error("one probe change at a time: --filter-hz or --hold")
    if bool(args.hold) != bool(args.hold_from_report):
        parser.error("--hold and --hold-from-report go together")
    if args.filter_hz is not None and not args.filter_hz > 0:
        parser.error("--filter-hz must be positive")
    if args.episodes < 1:
        parser.error("--episodes must be at least 1")

    repo = args.repo.resolve()
    head = _check_tree(repo)
    sys.path.insert(0, str(repo))

    from environments.shared.result_bundle import ResultBundleError, refuse_output_inside_run

    try:  # the check stance_gate_report.py makes: never write inside a run directory or a checkpoint's stage
        refuse_output_inside_run(args.out.resolve().parent, [args.model, args.vecnorm])
    except ResultBundleError as exc:
        raise SystemExit(str(exc)) from exc

    import numpy as np

    from environments.shared.config import load_stage_config
    from environments.shared.curriculum.stance_gate_v2 import StanceV2Thresholds, evaluate_stance_v2_gate
    from environments.shared.gait import events
    from environments.shared.gait.constants import DEBOUNCE_S
    from environments.shared.gait.morphology import Morphology
    from environments.shared.model_id import ModelId
    from environments.shared.plant_contract import current_plant_identity
    from environments.shared.reporting import stance_report as sr
    from environments.shared.species_registry import env_class as model_env_class
    from environments.shared.task_fingerprint import stage_task_fingerprint

    model_id = ModelId("triceratops_horridus", "robot")
    config = load_stage_config(model_id, 1)
    env_kwargs = dict(config["env_kwargs"])
    curriculum = config["curriculum_kwargs"]
    if curriculum.get("gate_kind") != "stance_quality_heading/v1":
        raise SystemExit(f"refusing: the stance's gate kind is {curriculum.get('gate_kind')!r}")
    thresholds = StanceV2Thresholds.from_curriculum(curriculum)
    if thresholds.declares_statue_criteria():
        raise SystemExit("refusing: this tool rolls no statue reference, and the stance declares statue criteria")
    horizon = int(env_kwargs["max_episode_steps"])
    control_dt = float(env_kwargs["timestep"]) * int(env_kwargs["frame_skip"])
    thresholds.validate_settle_window(control_dt)
    plant = current_plant_identity(model_id)
    env_class = model_env_class(model_id)

    if args.zero_action:
        predict = sr._zero_action_predict(env_class, env_kwargs)
        load_note = "zero action (the statue)"
    elif args.scripted_oscillation is not None:
        hz, amp = args.scripted_oscillation
        statue = sr._zero_action_predict(env_class, env_kwargs)
        phases = None
        clock = {"step": 0}

        def predict(obs):
            nonlocal phases
            base = np.asarray(statue(obs), dtype=np.float64)
            if phases is None:
                phases = np.random.default_rng(0).uniform(0.0, 2.0 * math.pi, base.shape)
            value = base + amp * np.sin(2.0 * math.pi * hz * clock["step"] * control_dt + phases)
            clock["step"] += 1
            return np.asarray(np.clip(value, -1.0, 1.0), dtype=np.float32)

        predict.reset = lambda: clock.update(step=0)
        load_note = f"scripted oscillation {hz:g} Hz, amplitude {amp:g} (rehearsal only: a positive control)"
    else:
        predict, load_note = sr._load_policy(
            args.model, args.vecnorm, lambda: env_class(**env_kwargs), plant_identity=plant
        )

    hold = None
    if args.hold:
        source = json.loads(args.hold_from_report.read_text(encoding="utf-8"))
        if source.get("headings"):
            if source.get("schema") != sr.STANCE_HEADING_REPORT_SCHEMA:
                raise SystemExit(f"refusing: {args.hold_from_report} is not a {sr.STANCE_HEADING_REPORT_SCHEMA} report")
            if args.model:
                recorded = (source.get("handoff") or {})
                wanted = {"checkpoint_sha256": _sha256(args.model), "normalization_sha256": _sha256(args.vecnorm)}
                if any(recorded.get(key) != value for key, value in wanted.items()):
                    raise SystemExit(f"refusing: {args.hold_from_report} scored another checkpoint ({recorded})")
            cell = sr.heading_zero_panel(source)
        elif args.scripted_oscillation is not None:
            cell = source  # the rehearsal's positive control holds its own control panel's mean
        else:
            raise SystemExit(f"refusing: {args.hold_from_report} is not a certificate report")
        actions = sr.constant_hold_actions(cell)
        handoff, ramp = HOLD_VARIANTS[args.hold]
        hold = sr.ConstantHold(
            actions,
            handoff_steps=thresholds.settle_steps if handoff == "settle" else handoff,
            ramp_steps=ramp,
            label=args.hold,
            source=str(args.hold_from_report),
        )
        predict = _chained(sr._hold_constant_predict(predict, hold), predict)
    if args.filter_hz is not None:
        predict = _chained(sr._low_pass_predict(predict, args.filter_hz, control_dt), predict)

    per_foot: list[list[float]] = []
    original = sr.episode_stance_metrics

    def capturing(trace, *, settle_steps):
        down = events.down_mask(trace.leg_down_frac)
        k = events.steps_for(DEBOUNCE_S, float(trace.dt))
        seconds = max(trace.leg_down_frac.shape[0] - settle_steps, 0) * float(trace.dt)
        counts = [
            int(np.sum(events.rising_edges(events.debounce(down[:, foot], k)) >= settle_steps))
            for foot in range(down.shape[1])
        ]
        per_foot.append([count / seconds if seconds else float("nan") for count in counts])
        return original(trace, settle_steps=settle_steps)

    sr.episode_stance_metrics = capturing
    try:
        result = sr.run_panel(
            model_id,
            predict=predict,
            episodes=args.episodes,
            seed=args.seed,
            settle_steps=thresholds.settle_steps,
            horizon=horizon,
            env_kwargs=env_kwargs,
            plant_identity=plant,
            control_dt=control_dt,
            floor_truth=True,
            spawn_yaw=sr.SpawnYaw(args.yaw, whole_scene=True),
        )
    finally:
        sr.episode_stance_metrics = original

    metrics = result["stance_metrics"]
    if len(per_foot) != len(metrics):
        raise SystemExit(f"per-foot capture saw {len(per_foot)} episodes, the panel {len(metrics)}")
    decision = evaluate_stance_v2_gate(metrics, thresholds, horizon=horizon, statue=None, control_dt=control_dt)

    probe_env = env_class(**env_kwargs)
    try:
        feet = [foot.label for foot in Morphology.from_env(probe_env, model_id).feet]
    finally:
        probe_env.close()

    rows = []
    for index, (episode, rates) in enumerate(zip(metrics, per_foot)):
        row = {"episode": index, "panel_seed": args.seed + index}
        row.update({field: getattr(episode, field) for field in FIELDS})
        row["clean"] = not decision.episode_reasons[index]
        row["reasons"] = list(decision.episode_reasons[index])
        row["touchdown_rate_per_foot"] = dict(zip(feet, rates))
        mean_rate = float(np.mean(rates))
        finite = math.isfinite(row["touchdown_rate"])
        if finite != math.isfinite(mean_rate) or (finite and abs(mean_rate - row["touchdown_rate"]) > 1e-9):
            raise SystemExit(
                f"per-foot check failed on episode {index}: mean {mean_rate!r} != touchdown_rate {row['touchdown_rate']!r}"
            )
        rows.append(row)

    summary = {
        "n_episodes": decision.n_episodes,
        "n_full_horizon": decision.n_full_horizon,
        "n_clean": decision.n_clean,
        "criterion_failures": dict(decision.criterion_failures),
        "median": {field: _median([row[field] for row in rows]) for field in FIELDS},
        "worst": {
            field: (min if field in ("all_feet_support", "min_foot_load_share", "length") else max)(
                (row[field] for row in rows if math.isfinite(row[field])), default=float("nan")
            )
            for field in FIELDS
        },
        "n_finite": {
            field: sum(isinstance(row[field], (int, float)) and math.isfinite(row[field]) for row in rows)
            for field in FIELDS
        },
        "touchdown_rate_per_foot_median": {
            foot: _median([row["touchdown_rate_per_foot"][foot] for row in rows]) for foot in feet
        },
        "mean_reward": decision.mean_reward,
    }
    action = result.get("action") or {}
    out = {
        "schema": "triceratops-build.stance-floor-probe/v1",
        "report_only": True,
        "not_a_verdict": "a probe panel at one heading; it certifies nothing and changes no bar",
        "repo_head": head,
        "tool_sha256": _sha256(__file__),
        "model_sha256": _sha256(args.model) if args.model else None,
        "vecnorm_sha256": _sha256(args.vecnorm) if args.vecnorm else None,
        "judged_commit_tree": JUDGED_COMMIT,
        "task_sha256": stage_task_fingerprint(model_id, 1, env_kwargs=env_kwargs, plant_identity=plant)["task_sha256"],
        "model": args.model,
        "vecnorm": args.vecnorm,
        "load_note": load_note,
        "zero_action": args.zero_action,
        "scripted_oscillation": args.scripted_oscillation,
        "probe": {
            "filter_hz": args.filter_hz,
            "hold": None if hold is None else hold.as_dict(),
        },
        "yaw_deg": args.yaw,
        "seed": args.seed,
        "episodes": args.episodes,
        "settle_steps": thresholds.settle_steps,
        "horizon": horizon,
        "control_dt": control_dt,
        "observation_noise_eval": env_kwargs.get("observation_noise_eval"),
        "cell_v2_passed": decision.passed,
        "cell_v2_failures": list(decision.failures),
        "summary": summary,
        "action": {
            "describes": "the command the plant was sent before the robot's own filter (the probe's output)",
            "dc_rms": action.get("dc_rms"),
            "ac_rms": action.get("ac_rms"),
            "effective_freq_hz": action.get("effective_freq_hz"),
            "per_actuator": [
                {key: entry.get(key) for key in ("index", "joint", "dc", "ac_rms")} for entry in action.get("per_actuator", [])
            ],
        },
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1, allow_nan=True), encoding="utf-8")
    median = summary["median"]
    print(
        f"{args.out.name}: {summary['n_full_horizon']}/{summary['n_episodes']} full horizon, "
        f"{summary['n_clean']}/{summary['n_episodes']} clean; median touchdown {median['touchdown_rate']:.4g}/s, "
        f"all-feet support {median['all_feet_support']:.4g}, displacement {median['window_displacement_m']:.4g} m, "
        f"settle peak {median['settle_peak_floor_force_bw']:.4g} BW (report only, not a verdict)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

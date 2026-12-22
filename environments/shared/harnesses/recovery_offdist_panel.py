"""Hand-run historical T. rex recovery diagnostics on and off distribution.

Runs the §6.1 off-distribution generalization test and the §6.2 checkpoint
comparison from docs/investigations/TREX_RECOVERY_STAGE_FIRST_RUNS_2026_08.md:
rolls a controller (statue null, brace null, or a trained SB3 policy) over
the seeded pushed panel at the training schedule or at schedules the policy
never trained on, judged under either the provisional safe set or the P3
calibrated posture-only set.

Like the viewers and smoke checks in harnesses/, this is hand-run
instrumentation, not part of the gated pipeline: it re-rolls panels on
demand, while the frozen gate_resolution.json — written once by
``freeze_recovery_gate.py`` — is what any gate actually consumes.  The calibrated option reproduces the retired physics-r7 judge for comparison.
Its output cannot certify the current plant.

Examples (repo root, the anatomical T-Rex):

    # Measure the statue under the provisional diagnostic judge
    python -m environments.shared.harnesses.recovery_offdist_panel \
        --controller statue --schedule on --safe-set provisional

    # §6.1 timing variant for a trained policy
    python -m environments.shared.harnesses.recovery_offdist_panel \
        --controller policy --schedule timing --safe-set calibrated \
        --policy-zip <robust_best_model.zip> --vecnorm <..._vecnorm.pkl>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from environments.shared.config import load_stage_config
from environments.shared.curriculum.recovery_gate import binomial_lcb, binomial_ucb

# The panel geometry, the recovery clock, and the checkpoint forward pass
# are the P5-frozen ones, taken from the freeze producer under this
# harness's historical names: a hand panel that used a different dwell,
# seed block, or inference path would not be comparable with the frozen
# record it exists to probe — §9's panels ran the producer's NumPy
# fallback, which is why the loader lives there and is shared.  The
# brace null lives in recovery_evaluation, which both import, so the
# dependency stays one-way.
from environments.shared.harnesses.freeze_recovery_gate import (
    DWELL_STEPS,
    T_RECOVER_STEPS,
    policy_controller,
)
from environments.shared.harnesses.freeze_recovery_gate import MIN_EVAL_EPISODES as PANEL_EPISODES
from environments.shared.harnesses.freeze_recovery_gate import PANEL_SEED_START as PANEL_SEED
from environments.shared.model_id import ModelId

# The P3-calibrated posture-only judge (first-runs record §4.1/§4.3),
# re-exported under the names this harness has always used.  Its
# derivation record — including why there is no per-step support term —
# lives with the definition in recovery_evaluation.
from environments.shared.recovery_evaluation import (
    CALIBRATED_HEIGHT_REFERENCE_M,
    CALIBRATED_POSTURE_ONLY,
    DEFAULT_SAFE_SET,
    brace_controller,
    roll_recovery_panel,
    zero_action_controller,
)

#: The model the §6.1 schedules below are derived on (decision D-D33 names it
#: as a model; the harness rolls no other).
SCHEDULE_MODEL_ID = ModelId("tyrannosaurus_rex", "anatomical")

#: §6.1 schedules.  "on" is the training distribution (recover.toml);
#: the off-distribution rows change exactly one thing each: the timing row
#: its interval and jitter, the magnitude rows the push, to the newtons of
#: :data:`MAGNITUDE_TARGETS_N`.
SCHEDULES: dict[str, dict[str, float]] = {
    "on": {},
    "timing": {"perturbation_interval": 3.5, "perturbation_jitter": 1.5},
    "mag120": {},
    "mag210": {},
}
#: The §6.1 magnitude rows' pushes, in newtons.  The env's parameter is the
#: capture-velocity multiple, whose push ``derive_push_parameters`` derives
#: from the plant (linear in the multiple), so :func:`multiple_for_force`
#: converts on the current plant: 120 N and 210 N on every physics revision.
#: (Physics r13 derives 143.7 N at the training multiple 1.5, between them.
#: Through 2026-11 the rows were fixed multiples, 1.5 x target / 165.501,
#: the r7 plant's push at 1.5; on physics r12, which derives 159.7 N there,
#: they pushed about 115.8 N and 203.0 N.)
MAGNITUDE_TARGETS_N = {"mag120": 120.0, "mag210": 210.0}


def multiple_for_force(env: Any, force_n: float, *, duration_s: float) -> float:
    """The capture-velocity multiple whose derived push on *env*'s plant is *force_n* for *duration_s*.

    Derived as the env derives its own push (``base_env``): the plant's home
    keyframe through ``derive_push_parameters``, at multiple 1.
    """
    from environments.shared.perturbation import derive_push_parameters

    unit = derive_push_parameters(
        env.model,
        capture_velocity_multiple=1.0,
        duration_s=duration_s,
        keyframe_id=int(getattr(env, "_reset_keyframe_id", 0)),
    )
    return float(force_n) / float(unit["force_n"])


def build_env(schedule: str, *, model_id: ModelId) -> Any:
    from environments.shared.species_registry import env_class

    config = load_stage_config(model_id, "recover")
    env_kwargs = dict(config["env_kwargs"])
    env_kwargs.update(SCHEDULES[schedule])
    if schedule in MAGNITUDE_TARGETS_N:
        probe = env_class(model_id)(**env_kwargs)
        try:
            env_kwargs["perturbation_capture_velocity_multiple"] = multiple_for_force(
                probe, MAGNITUDE_TARGETS_N[schedule], duration_s=float(env_kwargs["perturbation_duration"])
            )
        finally:
            probe.close()
    return env_class(model_id)(**env_kwargs)


def roll_panel(
    env: Any,
    predict: Callable[[Any], np.ndarray],
    *,
    controller_id: str,
    safe_set: dict[str, float],
    height_reference: "float | None",
) -> dict[str, Any]:
    """Roll the seeded panel; a fixed height_reference selects the calibrated judge.

    Delegates the rolling and the judging to
    ``recovery_evaluation.roll_recovery_panel`` — since P5 the stock roller
    takes the ``height_reference`` this harness used to need its own loop
    for — and adds only the summary statistics a hand run wants to read
    (the bounds, the per-shove totals, the schedule the panel actually
    ran).  One roller means a hand panel and the frozen record cannot drift
    apart in their event logic.
    """
    evidence = roll_recovery_panel(
        env,
        predict,
        controller_id=controller_id,
        episodes=PANEL_EPISODES,
        seed=PANEL_SEED,
        t_recover_steps=T_RECOVER_STEPS,
        dwell_steps=DWELL_STEPS,
        safe_set=safe_set,
        height_reference=height_reference,
    )
    episodes: list[dict[str, Any]] = [
        {
            "seed": record.panel_seed,
            "length": record.length,
            "full_horizon": record.full_horizon,
            "terminated": record.terminated,
            "truncated": record.truncated,
            "termination_reason": record.termination_reason,
            "n_pushes": record.n_pushes,
            "n_recovered": record.n_recovered,
            "success": record.success,
            "reward": record.reward,
        }
        for record in evidence.episodes
    ]
    shove_total = len(evidence.shoves)
    shove_recovered = sum(1 for shove in evidence.shoves if shove.recovered)

    successes = sum(1 for e in episodes if e["success"])
    rewards = np.array([e["reward"] for e in episodes])
    lengths = np.array([e["length"] for e in episodes])
    return {
        "controller": controller_id,
        "certification_eligible": False,
        "judge": "historical T. rex physics r7" if height_reference is not None else "provisional",
        "push_force_n": float(env._push_force_n),
        "interval_s": float(env.perturbation_interval),
        "jitter_s": float(env.perturbation_jitter),
        "safe_set": dict(safe_set),
        "height_reference": height_reference,
        "successes": successes,
        "episodes": PANEL_EPISODES,
        "success_lcb95": binomial_lcb(successes, PANEL_EPISODES),
        "success_ucb95": binomial_ucb(successes, PANEL_EPISODES),
        "full_horizon": sum(1 for e in episodes if e["full_horizon"]),
        "shoves_judged": shove_total,
        "shoves_recovered": shove_recovered,
        "mean_length": float(lengths.mean()),
        "mean_reward": float(rewards.mean()),
        "std_reward": float(rewards.std()),
        "per_episode": episodes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller", choices=["statue", "brace", "policy"], required=True)
    parser.add_argument("--schedule", choices=sorted(SCHEDULES), default="on")
    parser.add_argument(
        "--safe-set",
        choices=["provisional", "calibrated"],
        default="provisional",
        help="calibrated reproduces the historical physics-r7 judge, for diagnostics only",
    )
    parser.add_argument("--policy-zip", help="SB3 checkpoint (.zip); required for policy and brace")
    parser.add_argument("--vecnorm", help="matching VecNormalize stats (.pkl)")
    parser.add_argument(
        "--inference",
        choices=("auto", "sb3", "numpy"),
        default="auto",
        help="forward pass for the checkpoint; 'numpy' skips PPO.load entirely (the §9 path)",
    )
    parser.add_argument(
        "--out",
        help=(
            "write the full result (per-episode rows included) as JSON; refused inside a run directory or the "
            "stage directory of --policy-zip / --vecnorm (result_bundle.refuse_output_inside_run)"
        ),
    )
    args = parser.parse_args()
    if args.out:
        # Before anything is rolled: a file added to a run stops its result bundle's manifest verifying.
        from environments.shared.result_bundle import ResultBundleError, refuse_output_inside_run

        try:
            refuse_output_inside_run(args.out, [args.policy_zip, args.vecnorm])
        except ResultBundleError as exc:
            parser.error(str(exc))

    env = build_env(args.schedule, model_id=SCHEDULE_MODEL_ID)
    try:
        if args.controller == "statue":
            predict = zero_action_controller(env.action_space.shape[0])
        else:
            if not (args.policy_zip and args.vecnorm):
                parser.error("--policy-zip and --vecnorm are required for policy/brace controllers")
            predict = policy_controller(
                args.policy_zip, args.vecnorm, action_space=env.action_space, inference=args.inference
            )
            if args.controller == "brace":
                predict = brace_controller(env, predict)

        if args.safe_set == "provisional":
            safe_set, height_reference = dict(DEFAULT_SAFE_SET), None
        else:
            safe_set, height_reference = dict(CALIBRATED_POSTURE_ONLY), CALIBRATED_HEIGHT_REFERENCE_M

        result = roll_panel(
            env,
            predict,
            controller_id=f"{args.controller}/{args.schedule}/{args.safe_set}",
            safe_set=safe_set,
            height_reference=height_reference,
        )
    finally:
        env.close()

    summary = {k: v for k, v in result.items() if k != "per_episode"}
    print(json.dumps(summary, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()

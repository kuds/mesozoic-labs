#!/usr/bin/env python3
"""Report how far a policy's raw actions leave the declared action bound.

The action space is ``Box(-1, 1)``, but SB3's Gaussian policy is unbounded, so
the sampled action routinely lands outside it.  SB3 clips before stepping the
environment -- in ``OnPolicyAlgorithm.collect_rollouts`` and in
``BasePolicy.predict`` (``on_policy_algorithm.py:216`` and ``policies.py:379``
in Stable-Baselines3 2.9.0) -- so the plant and the reward both see an in-bound
action.  What the clip hides is how hard the policy is pushing
against the bound, and that is what this script measures.

It matters because PPO stores the *raw* action and its ``log_prob`` while the
environment responds to the *clipped* one.  Once a large fraction of components
is saturated, most of the policy's output distribution sits where moving the
mean further does not move the plant at all.

Reading the ``diagnostics/`` scalars correctly
----------------------------------------------

For PPO with an unbounded Gaussian policy:

* ``action_mean``, ``action_std``, ``action_abs_max``, ``raw_action_saturation``
  come from ``DiagnosticsCallback._on_step`` (``environments/shared/diagnostics.py``),
  which reads ``self.locals["actions"]`` --
  SB3's raw Gaussian sample, before the clip.
* ``policy_action_delta`` reads that same sample. ``clipped_action_delta``
  reads the command after clipping and ``filtered_action_delta`` after the
  task guide and filter. The older ``action_delta`` reads whichever of the
  last two the smoothness reward prices, where available.

This script reports the pre-clip family at the same 0.99 threshold (``SATURATION_ABS``)
``DiagnosticsCallback`` uses, so its output is directly comparable to the
``diagnostics/raw_action_saturation`` scalar already in tensorboard -- but
offline, per-actuator, and without waiting for a run to finish. (The env's
``diagnostics/action_saturation`` is the ramp fraction behind
``reward_action_saturation``, which uses the stage's action penalty source.)

Two modes:

* ``--model`` given: measures a trained checkpoint's *deterministic* policy
  mean, before the clip (the Gaussian's mean, the command evaluation steps
  with before SB3 clips it).  Answers "which joints does this policy pin?"
  This is not the ``diagnostics/raw_action_saturation`` quantity, which
  counts the *stochastic* training samples (mean plus exploration noise); the
  output labels it so.  A policy whose raw mean cannot be read falls back to
  the clipped ``predict`` output, and says so.
* ``--model`` omitted: probes a Gaussian of configurable ``--std``, which is
  what an *untrained* policy looks like at initialisation.  Answers "would a
  start-of-training check have caught this?"

  It would, immediately.  SB3's default ``log_std_init = 0`` gives std 1.0, and
  this script at ``--std 1.0`` measures **32.0% of components outside the
  bound** -- matching the 0.3218 that run ``20260727_130726`` logged to the
  same scalar (named ``diagnostics/action_saturation`` at the time) at step
  8,192, its very first diagnostic write.  Nothing has to be learned for the condition to appear: it follows
  from pairing an unbounded Gaussian with a ``Box(-1, 1)`` action space, so a
  startup probe is enough to catch it.

The rollout mirrors SB3: the raw action is recorded for the statistics, and
``clip(action, -1, 1)`` is what steps the environment.

The stage is named as the model's stage manifest names it (``hold``,
``locomote``, ``recover``, ``follow_direction``, ...) or by its legacy
number (1 hold, 2 locomote).

Usage::

    python environments/shared/scripts/action_bound_report.py --species tyrannosaurus_rex --embodiment anatomical hold \\
        --model /path/to/run/stage1/models/robust_best_model.zip

    python environments/shared/scripts/action_bound_report.py --species tyrannosaurus_rex --embodiment anatomical 1 \\
        --std 1.0
"""

import argparse
import sys
from pathlib import Path

import numpy as np

if (_repo_root := str(Path(__file__).resolve().parents[3])) not in sys.path:
    sys.path.insert(0, _repo_root)

from environments.shared.config import build_env
from environments.shared.constants import PUBLICATION_SEED_START
from environments.shared.gait.constants import SATURATION_ABS
from environments.shared.plant_contract import PlantCompatibilityError, current_plant_identity
from environments.shared.policy_loading import UNNORMALIZED_BANNER, PolicyLoadError, load_sb3_checkpoint
from environments.shared.reporting.diagnostic_identity import diagnostic_identity
from environments.shared.species_names import add_model_arguments, parsed_model_id
from environments.shared.stage_manifest import StageManifestError, resolve_stage_key

# The gate's command-saturation threshold, which DiagnosticsCallback's
# action_saturation_threshold also defaults to, so the figures here are
# directly comparable to diagnostics/raw_action_saturation.
SATURATION_THRESHOLD = SATURATION_ABS


def actuator_names(env, n_actuators: int) -> list[str]:
    """Actuator names from the compiled model, falling back to indices."""
    import mujoco

    names = [mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(n_actuators)]
    return [name or f"actuator[{i}]" for i, name in enumerate(names)]


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_arguments(parser)
    parser.add_argument(
        "stage",
        help="the stage, as the model's stage manifest names it (hold, locomote, recover, follow_direction, ...), "
        "or its legacy number (1 hold, 2 locomote)",
    )
    parser.add_argument("--model", default=None, help="SB3 .zip policy; omit to probe an untrained Gaussian")
    parser.add_argument("--vecnorm", default=None, help="VecNormalize .pkl (default: alongside the model)")
    parser.add_argument(
        "--allow-unnormalized",
        action="store_true",
        help="proceed without a VecNormalize sidecar (the report then scores a different policy)",
    )
    parser.add_argument("--std", type=float, default=1.0, help="Gaussian std when --model is omitted")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=PUBLICATION_SEED_START)
    args = parser.parse_args(argv)
    model_id = parsed_model_id(parser, args)
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    try:
        stage = resolve_stage_key(model_id, args.stage).id
    except StageManifestError as exc:
        parser.error(str(exc))

    from environments.shared.stance_diagnostics import policy_raw_mean

    env = build_env(model_id, stage)
    n_actuators = int(env.action_space.shape[0])
    names = actuator_names(env, n_actuators)

    model = None
    normalizer = None
    try:
        if args.model:
            try:
                model, normalizer, normalization_path = load_sb3_checkpoint(
                    args.model,
                    args.vecnorm,
                    lambda: build_env(model_id, stage),
                    plant_identity=current_plant_identity(model_id),
                    allow_unnormalized=args.allow_unnormalized,
                )
            except (PolicyLoadError, PlantCompatibilityError) as exc:
                # The CLI boundary is where a loading failure becomes an exit status.
                raise SystemExit(str(exc)) from exc

            print(diagnostic_identity(model_id, stage, model, args.model, normalization_path))
            print(f"Reset seeds {args.seed}..{args.seed + args.episodes - 1}")

        rng = np.random.default_rng(args.seed)
        returns: list[float] = []
        all_actions: list[np.ndarray] = []
        clipped_fallback = 0

        for index in range(args.episodes):
            obs, _ = env.reset(seed=args.seed + index)
            total = 0.0
            while True:
                if model is None:
                    raw_action = rng.normal(0.0, args.std, size=n_actuators)
                    step_action = np.clip(raw_action, -1.0, 1.0)
                else:
                    obs_input = normalizer.normalize_obs(obs) if normalizer is not None else obs
                    predicted, _ = model.predict(obs_input, deterministic=True)
                    step_action = np.asarray(predicted, dtype=np.float64).reshape(-1)
                    raw_mean = policy_raw_mean(model, obs_input)
                    if raw_mean is not None and raw_mean.shape == (n_actuators,):
                        raw_action = raw_mean
                    else:
                        raw_action = step_action
                        clipped_fallback += 1
                action = np.asarray(raw_action, dtype=np.float64).reshape(-1)
                all_actions.append(action)
                obs, reward, terminated, truncated, _ = env.step(step_action)
                total += float(reward)
                if terminated or truncated:
                    break
            returns.append(total)
    finally:
        env.close()
        if normalizer is not None and hasattr(normalizer, "close"):
            normalizer.close()

    acts = np.stack(all_actions)
    flat = acts.reshape(-1)
    source = f"policy {Path(args.model).name}" if args.model else f"untrained Gaussian, std={args.std}"

    print(f"\n{model_id} stage {stage}: {source}")
    if model is not None and normalizer is None:
        print(UNNORMALIZED_BANNER)
    print(f"{len(all_actions)} steps over {args.episodes} episodes, {n_actuators} actuators")
    print(f"mean return {np.mean(returns):.2f} +/- {np.std(returns):.2f}\n")

    if model is None:
        # The untrained probe samples a Gaussian exactly as training does, so its statistics are the scalars'.
        print("Raw (pre-clip) action statistics, against an action space of Box(-1, 1):")
        tags = ("(diagnostics/action_mean)", "(diagnostics/action_std)", "(diagnostics/action_abs_max)")
        saturation_tag = "(diagnostics/raw_action_saturation)"
    else:
        what = "deterministic policy mean, before the clip"
        if clipped_fallback:
            what += f" (the clipped predict() output on {clipped_fallback} steps whose raw mean could not be read)"
        print(f"Policy command statistics ({what}), against an action space of Box(-1, 1):")
        # The diagnostics/ scalars count stochastic training samples (mean plus exploration noise): not this.
        tags = ("", "", "")
        saturation_tag = "(not diagnostics/raw_action_saturation: that counts stochastic training samples)"
    print(f"  mean                {flat.mean():+.4f}     {tags[0]}")
    print(f"  std                 {flat.std():.4f}      {tags[1]}")
    print(f"  abs max             {np.abs(flat).max():.4f}      {tags[2]}")
    print(f"  E[a^2]              {np.mean(flat**2):.4f}      (<= 1.0 if the bound held)")
    print(f"  |a| > 1             {np.mean(np.abs(flat) > 1.0) * 100:.1f}% of components")
    print(
        f"  |a| >= {SATURATION_THRESHOLD}          {np.mean(np.abs(flat) >= SATURATION_THRESHOLD) * 100:.1f}%"
        f"       {saturation_tag}\n"
    )

    per_actuator = np.mean(np.abs(acts) >= SATURATION_THRESHOLD, axis=0) * 100.0
    width = max(len(name) for name in names)
    print(f"Per-actuator saturation (share of steps with |a| >= {SATURATION_THRESHOLD}):")
    print(f"  {'actuator':<{width}}  {'saturated':>9}  {'abs max':>8}")
    for i in np.argsort(-per_actuator):
        print(f"  {names[i]:<{width}}  {per_actuator[i]:>8.1f}%  {np.abs(acts[:, i]).max():>8.2f}")

    print("\nThe reward is not affected by any of this: SB3 clips")
    print("before env.step, so reward_energy and reward_action_smoothness are")
    print("computed on in-bound actions.  What saturation costs is control")
    print("resolution, not reward -- a saturated component's gradient moves the")
    print("policy mean without moving the plant.")
    print("\nSeparately, base_env.step passes the unclipped action to the reward")
    print("(_reward_with_command_tracking) while _scale_action clips it for ctrl.  Harmless under SB3,")
    print("but a direct caller that skips the clip is charged energy and")
    print("smoothness for magnitude the plant never sees.  This script clips.")


if __name__ == "__main__":
    main(sys.argv[1:])

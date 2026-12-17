#!/usr/bin/env python3
"""Report the joint envelope a trained policy actually uses.

``compare_run_diagnostics.py`` reports RMS action change per joint per step,
which says how *fast* the commands move but not how *far* they range.  Sizing
an action-space change needs the second number: if a balance policy never
leaves +/-15 degrees of knee travel, the other 35 degrees of commanded range
are dead weight that only amplifies jitter.

Reports, per actuated joint, the commanded envelope (from ``data.ctrl``) and
the achieved envelope (from ``data.qpos``), both in degrees, alongside the
per-step command delta.  Deterministic rollouts, matching the eval videos.

Note the analytic floor: a policy whose RMS action change per joint is ``r``
must sweep a commanded envelope of at least ``r`` in normalised units, since it
cannot move further per step than the range it visits.  A measured envelope at
that floor means tight oscillation; well above it means genuine repositioning.

Usage::

    python environments/shared/scripts/joint_excursion_report.py \\
        --species tyrannosaurus_rex --embodiment anatomical 1 /path/to/run/stage1/models/robust_best_model.zip

    # The VecNormalize sidecar is found automatically under either naming
    # convention (curated ``<stem>_vecnorm.pkl`` or SB3's periodic
    # ``<prefix>_vecnormalize_<steps>_steps.pkl``); pass --vecnorm to
    # override.  A checkpoint with no sidecar is fatal unless
    # --allow-unnormalized is given.
"""

import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np

if (_repo_root := str(Path(__file__).resolve().parents[3])) not in sys.path:
    sys.path.insert(0, _repo_root)

from environments.shared.config import build_env
from environments.shared.constants import PUBLICATION_SEED_START
from environments.shared.plant_contract import PlantCompatibilityError, current_plant_identity
from environments.shared.policy_loading import UNNORMALIZED_BANNER, PolicyLoadError, load_sb3_checkpoint
from environments.shared.species_names import add_model_arguments, parsed_model_id


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    # Legacy stage numbers: 1 hold, 2 locomote.  3 (the hunt) resolves to no stage since decision D-D59.
    parser.add_argument("stage", type=int, choices=(1, 2))
    parser.add_argument("model", help="path to the SB3 .zip policy")
    parser.add_argument("--vecnorm", default=None, help="VecNormalize .pkl (default: alongside the model)")
    parser.add_argument(
        "--allow-unnormalized",
        action="store_true",
        help="proceed without a VecNormalize sidecar (the report then scores a different policy)",
    )
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=PUBLICATION_SEED_START)
    args = parser.parse_args(argv)
    model_id = parsed_model_id(parser, args)

    try:
        model, normalizer, _ = load_sb3_checkpoint(
            args.model,
            args.vecnorm,
            lambda: build_env(model_id, args.stage),
            plant_identity=current_plant_identity(model_id),
            allow_unnormalized=args.allow_unnormalized,
        )
    except (PolicyLoadError, PlantCompatibilityError) as exc:
        # The CLI boundary is where a loading failure becomes an exit status.
        raise SystemExit(str(exc)) from exc

    try:
        with build_env(model_id, args.stage) as env:
            mj = env.model
            ctrl_log: list[np.ndarray] = []
            qpos_log: list[np.ndarray] = []

            for i in range(args.episodes):
                obs, _ = env.reset(seed=args.seed + i)
                while True:
                    obs_input = normalizer.normalize_obs(obs) if normalizer is not None else obs
                    action, _ = model.predict(obs_input, deterministic=True)
                    obs, _, terminated, truncated, _ = env.step(action)
                    ctrl_log.append(env.data.ctrl.copy())
                    qpos_log.append(env.data.qpos.copy())
                    if terminated or truncated:
                        break

            ctrl = np.asarray(ctrl_log)
            qpos = np.asarray(qpos_log)
            print(f"\n{model_id} stage {args.stage}: {len(ctrl)} steps over {args.episodes} episodes")
            if normalizer is None:
                print(f"  {UNNORMALIZED_BANNER}")
            print(
                f"  {'joint':<18}{'cmd p5-p95':>14}{'cmd full':>11}{'achieved':>11}"
                f"{'ctrl span':>11}{'used':>7}{'delta/step':>12}"
            )

            for a in range(mj.nu):
                name = mujoco.mj_id2name(mj, mujoco.mjtObj.mjOBJ_ACTUATOR, a)
                jid = int(mj.actuator_trnid[a, 0])
                qadr = mj.jnt_qposadr[jid]
                lo, hi = mj.actuator_ctrlrange[a]
                span = np.degrees(hi - lo)

                c = np.degrees(ctrl[:, a])
                q = np.degrees(qpos[:, qadr])
                band = np.percentile(c, 95) - np.percentile(c, 5)
                full = c.max() - c.min()
                achieved = q.max() - q.min()
                delta = float(np.sqrt(np.mean(np.diff(c, axis=0) ** 2)))
                print(
                    f"  {name:<18}{band:11.1f} deg{full:8.1f} deg{achieved:8.1f} deg"
                    f"{span:8.0f} deg{100 * full / span:6.0f}%{delta:9.1f} deg"
                )
    finally:
        if normalizer is not None:
            normalizer.close()


if __name__ == "__main__":
    main(sys.argv[1:])

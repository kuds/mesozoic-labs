"""Small paired PPO screen of initial exploration and mirror KL, separate from advancement.

Compare along one axis at a time. Each cell starts fresh and scores its
final policy on the same noisy Hold starts with its own frozen statistics.

Since physics r3 the hold commits the lower start (``hold.toml``
``policy_kwargs``). The "lower" cells train it as committed, and the
"stock" cells raise only its log std to SB3's 0 (std 1.0), so every cell
keeps the committed network.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from environments.shared.config import build_env, load_all_stages
from environments.shared.model_id import ModelId
from environments.shared.plant_contract import current_plant_identity
from environments.shared.policy_loading import load_sb3_checkpoint
from environments.shared.species_registry import get_species_config
from environments.shared.symmetry import MirrorMap
from environments.shared.train_base import train

MODEL = ModelId("allosaurus_fragilis", "anatomical")
# Ten outputs at 5% of sigma RMS disagreement give KL = 0.0125.
# Budget 0.002 loss there. main() floors sigma at a tenth of the smaller
# starting std.
MIRROR = dict(symmetry="mirror_kl", symmetry_kappa=0.16, symmetry_mirror_critic=True)


def score(path, seeds, mapping):
    policy, stats, _ = load_sb3_checkpoint(
        str(path), None, lambda: build_env(MODEL, "hold"), plant_identity=current_plant_identity(MODEL)
    )
    rows = []
    try:
        with build_env(MODEL, "hold") as env:
            for seed in seeds:
                obs, _ = env.reset(seed=seed)
                total = 0.0
                for step in range(1, env.max_episode_steps + 1):
                    if step == 1:
                        # Mirror BEFORE normalizing, including for asymmetric statistics.
                        pair = stats.normalize_obs(np.stack([obs, mapping.obs.apply(obs)]))
                        a, b = policy.predict(pair, deterministic=True)[0]
                        error = float(np.max(np.abs(mapping.action.apply(a) - b)))
                    action = policy.predict(stats.normalize_obs(obs), deterministic=True)[0]
                    obs, reward, terminated, truncated, _ = env.step(action)
                    total += reward
                    if terminated or truncated:
                        rows.append(
                            dict(seed=seed, steps=step, reward=total, fell=terminated, reset_mirror_error=error)
                        )
                        break
        std = policy.policy.log_std.detach().cpu().numpy()
        return dict(
            max_log_std_gap=float(np.max(np.abs(std - std[mapping.action.perm]))),
            symmetry=getattr(policy, "mesozoic_symmetry", None),
            episodes=rows,
        )
    finally:
        stats.close()


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 87])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    mapping = MirrorMap.load(MODEL, current_plant_identity(MODEL))
    committed = load_all_stages(MODEL)[1]["ppo_kwargs"].get("policy_kwargs", {})
    # The smaller of the committed start and SB3's std 1.0.
    sigma_floor = round(0.1 * min(1.0, float(np.exp(committed.get("log_std_init", 0.0)))), 4)
    for seed in args.seeds:
        for label, quiet, mirror in (
            ("stock", False, False),
            ("mirror", False, True),
            ("lower", True, False),
            ("lower_mirror", True, True),
        ):
            stages = load_all_stages(MODEL)
            ppo = stages[1]["ppo_kwargs"]
            if not quiet:
                ppo["policy_kwargs"] = {**ppo.get("policy_kwargs", {}), "log_std_init": 0.0}
            if mirror:
                ppo.update(MIRROR, symmetry_sigma_floor=sigma_floor)
            directory = args.output / f"{seed}_{label}"
            train(
                get_species_config(MODEL),
                stages,
                1,
                algorithm="ppo",
                output_dir=str(directory),
                total_timesteps=4096,
                seed=seed,
                n_envs=1,
                save_freq=100_000,
                eval_freq=100_000,
                post_eval_episodes=0,
                report_metrics=False,
                use_tensorboard=False,
                verbose=0,
            )
            (final,) = (directory / "models").glob("*_final.zip")
            result = score(final, range(71000, 71040), mapping)
            (directory / "score.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

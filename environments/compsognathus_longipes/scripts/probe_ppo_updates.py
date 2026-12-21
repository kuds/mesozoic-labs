"""Compare early PPO updates; this is not convergence or hold-gate evidence.

python -m environments.compsognathus_longipes.scripts.probe_ppo_updates --output /tmp/compsognathus_longipes-probe

Uses the current implementation for both arms. Only the original hold TOMLs
come from the pinned baseline commit. Each arm preserves the production rollout,
network, episode horizon, normalization, and complete learning-rate/entropy
schedules, then stops on a rollout boundary. No checkpoints are written. The one
departure: it runs without production's CommandIdentityCallback (decision
D-D60), so the command slice's statistics are not held at mean 0 / variance 1.
That is inert on the hold files it probes, whose command is always zero.

Both arms read each model's hold file at its decision D-D33 path,
``configs/<species>/<embodiment>/hold.toml`` (``stance.toml`` before decision
D-D82 renamed the stage: a baseline ref older than that rename is read at the
old name, :func:`_baseline_config_bytes`), so the baseline ref must hold the
D-D33 layout; the recorded probe (``data/ppo_recipe_probe_v1.json``, baseline
``21dfa452``) predates it and is re-run from a checkout of ``f40c11d3``.
A baseline hold file must also build with the current environment: every
ref before ``3d3ba61`` sets the prey and target arguments and
``reset_height_noise_scale``, which went with the prey (decision D-D59), so
such a ref is refused before any arm trains (:func:`require_a_runnable_baseline`)
and is probed from a checkout of ``LAST_RUNNABLE_COMMIT`` or earlier.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import inspect
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import sync_envs_normalization

from environments.shared.config import load_stage_config
from environments.shared.model_id import ModelId
from environments.shared.paths import REPOSITORY_ROOT as REPO_ROOT
from environments.shared.species_registry import get_species_config
from environments.shared.train_base import (
    _maybe_ent_coef_decay_callback,
    _prepare_alg_kwargs,
    create_vec_env,
)

BASELINE_REF = "e8612182e38312b4c23b8aa03374b307d71d216e"
#: The last commit whose environment takes every ``[env]`` key a hold file before ``3d3ba61`` sets.
LAST_RUNNABLE_COMMIT = "e3cccca"
N_ENVS = 4
N_EVAL_EPISODES = 10
#: The probed models, in order: both Compsognathus embodiments.
MODEL_IDS = (ModelId("compsognathus_longipes", "anatomical"), ModelId("compsognathus_longipes", "robot"))


def _positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def _seed(value: str) -> int:
    number = int(value)
    if not 0 <= number <= 2**32 - 3001:
        raise argparse.ArgumentTypeError("must leave room for the held-out seed offset of 3000")
    return number


class BoundedProbePPO(PPO):
    """Stop before the next rollout without changing the full learning horizon."""

    def __init__(self, *args, probe_timesteps: int, **kwargs):
        super().__init__(*args, **kwargs)
        self.probe_timesteps = probe_timesteps
        self.update_records: list[dict] = []

    def collect_rollouts(self, *args, **kwargs):
        if self.num_timesteps >= self.probe_timesteps:
            return False
        return super().collect_rollouts(*args, **kwargs)

    def train(self):
        before = self._n_updates
        super().train()
        metrics = {
            key.removeprefix("train/"): value.item() if isinstance(value, np.generic) else value
            for key, value in self.logger.name_to_value.items()
            if key.startswith("train/")
        }
        metrics.update(
            timesteps=self.num_timesteps,
            effective_learning_rate=float(self.policy.optimizer.param_groups[0]["lr"]),
            effective_ent_coef=float(self.ent_coef),
            # SB3 counts an attempted epoch even if a minibatch triggers KL
            # stopping. This is not a count of fully completed epochs.
            epochs_counted=self._n_updates - before,
            policy_parameters_finite=all(bool(torch.isfinite(p).all()) for p in self.policy.parameters()),
        )
        self.update_records.append(metrics)


#: The hold file's name before decision D-D82 renamed the stage (``hold.toml`` from then on): a baseline ref older
#: than the rename holds the file only under this name.
PRE_D_D82_STAGE_FILE = "stance.toml"


def _baseline_config_bytes(model_id: ModelId, baseline_ref: str) -> bytes:
    """The hold file at *baseline_ref*: ``hold.toml``, else ``stance.toml`` for a ref before decision D-D82.

    Only the ``[env]``, ``[ppo]`` and budget of the file are read; the probe judges no gate, so a pre-rename file's
    ``gate_kind`` (``stance_quality*``) is carried in the snapshot as recorded and never read.
    """
    model_dir = model_id.path(Path("configs"))
    current = (model_dir / "hold.toml").as_posix()
    try:
        return subprocess.check_output(
            ["git", "show", f"{baseline_ref}:{current}"], cwd=REPO_ROOT, stderr=subprocess.DEVNULL
        )
    except subprocess.CalledProcessError:
        previous = (model_dir / PRE_D_D82_STAGE_FILE).as_posix()
        return subprocess.check_output(["git", "show", f"{baseline_ref}:{previous}"], cwd=REPO_ROOT)


def _load_arm_config(model_id: ModelId, arm: str, output: Path, baseline_ref: str) -> tuple[bytes, dict[str, Any]]:
    """The arm's hold file (the baseline's from *baseline_ref*) and its loaded config, snapshotted under *output*."""
    if arm == "baseline":
        config_bytes = _baseline_config_bytes(model_id, baseline_ref)
    else:
        config_bytes = (REPO_ROOT / model_id.path(Path("configs")) / "hold.toml").read_bytes()
    config_path = output / f"{model_id.species}_{model_id.embodiment}_{arm}.toml"
    config_path.write_bytes(config_bytes)
    return config_bytes, load_stage_config(model_id, "hold", config_path=str(config_path))


def require_a_runnable_baseline(output: Path, baseline_ref: str, models: tuple[ModelId, ...] = MODEL_IDS) -> None:
    """Refuse, before any arm trains, a baseline whose hold ``[env]`` the current environment does not take."""
    refused: dict[str, list[str]] = {}
    for model_id in models:
        _, config = _load_arm_config(model_id, "baseline", output, baseline_ref)
        accepted = inspect.signature(get_species_config(model_id).env_class).parameters
        names = sorted(set(config["env_kwargs"]) - set(accepted))
        if names:
            refused[str(model_id)] = names
    if refused:
        raise RuntimeError(
            f"probe_ppo_updates cannot probe baseline {baseline_ref} on this checkout: its hold files set "
            f"{refused}, which this environment refuses (the prey and target arguments and "
            "reset_height_noise_scale went with the prey, decision D-D59). The environment last took them at "
            f"commit {LAST_RUNNABLE_COMMIT}; run the probe in a checkout of {LAST_RUNNABLE_COMMIT} or earlier "
            f"(for example `git worktree add ../ppo-probe {LAST_RUNNABLE_COMMIT}`), or pass a --baseline-ref "
            "at 3d3ba61 or later."
        )


def _run_arm(model_id: ModelId, arm: str, output: Path, baseline_ref: str, updates: int, seed: int) -> dict:
    config_bytes, config = _load_arm_config(model_id, arm, output, baseline_ref)
    configs: dict[int | str, dict[str, Any]] = {"hold": config}
    horizon = config["curriculum_kwargs"]["timesteps"]
    budget = updates * N_ENVS * config["ppo_kwargs"]["n_steps"]
    if budget > horizon:
        raise ValueError(f"Probe budget {budget} exceeds {model_id} {arm} stage budget {horizon}")
    species_cfg = get_species_config(model_id)
    env = create_vec_env(
        species_cfg, configs, "hold", N_ENVS, seed, algorithm="ppo", gamma=config["ppo_kwargs"]["gamma"]
    )
    eval_env = None
    try:
        model_kwargs, _, _ = _prepare_alg_kwargs(config, "ppo", 0, output, False)
        model = BoundedProbePPO("MlpPolicy", env, probe_timesteps=budget, seed=seed, device="cpu", **model_kwargs)
        model.set_logger(configure(format_strings=[]))
        callback = _maybe_ent_coef_decay_callback(config, "ppo", horizon)
        print(f"START {model_id} {arm} horizon={horizon} diagnostic_steps={budget}", flush=True)
        start = time.perf_counter()
        model.learn(total_timesteps=horizon, callback=callback)
        training_seconds = time.perf_counter() - start
        assert model.num_timesteps == budget
        assert len(model.update_records) == updates
        assert all(record["policy_parameters_finite"] for record in model.update_records)
        eval_env = create_vec_env(
            species_cfg, configs, "hold", 1, seed + 3000, algorithm="ppo", gamma=config["ppo_kwargs"]["gamma"]
        )
        sync_envs_normalization(env, eval_env)
        eval_env.training = False
        eval_env.norm_reward = False
        eval_start = time.perf_counter()
        rewards, lengths = evaluate_policy(
            model, eval_env, n_eval_episodes=N_EVAL_EPISODES, deterministic=True, return_episode_rewards=True
        )
        evaluation_seconds = time.perf_counter() - eval_start
        assert np.all(np.isfinite(rewards))
        # Evaluate both recipes over the same physical interval. The original
        # 50 Hz arm deliberately uses its own interface and frozen statistics.
        endurance: list[dict[str, Any]] = []
        if model_id.embodiment == "anatomical":
            from environments.shared.reporting.formatting import json_safe_metrics
            from environments.shared.reporting.hold_endurance import endurance_rows

            def predict(obs: np.ndarray) -> np.ndarray:
                return np.asarray(model.predict(eval_env.normalize_obs(obs), deterministic=True)[0])

            endurance = json_safe_metrics(
                endurance_rows(model_id, config, predict, seed=seed + 3000, episodes=2, headings=(0.0,))
            )
    finally:
        if eval_env is not None:
            eval_env.close()
        env.close()
    return {
        **model_id.record(),
        "arm": arm,
        "toml_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "config": config,
        "intended_stage_budget": horizon,
        "training_seconds": training_seconds,
        "evaluation_seconds": evaluation_seconds,
        "updates": model.update_records,
        "paired_endurance": endurance,
        "evaluation": {
            "rewards": rewards,
            "lengths": lengths,
            "mean_reward": float(np.mean(rewards)),
            "mean_length": float(np.mean(lengths)),
            "full_horizon_fraction": float(np.mean(np.asarray(lengths) == config["env_kwargs"]["max_episode_steps"])),
            "certification_evaluation": False,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, required=True, help="Directory for configuration snapshots and results.json"
    )
    parser.add_argument(
        "--baseline-ref", default=BASELINE_REF, help="Git revision supplying only the baseline hold TOMLs"
    )
    parser.add_argument("--updates", type=_positive_int, default=8, help="Completed rollout/update cycles per arm")
    parser.add_argument(
        "--seed", type=_seed, default=42, help="Training seed; deterministic evaluation uses seed + 3000"
    )
    parser.add_argument("--embodiment", choices=("anatomical", "robot"), help="Limit the comparison to one model")
    args = parser.parse_args()
    models = tuple(m for m in MODEL_IDS if args.embodiment in (None, m.embodiment))
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    results = {
        "schema_version": 3,
        "purpose": "Early optimizer-update diagnostic, not a learning qualification or gate evaluation",
        "baseline_ref": args.baseline_ref,
        "working_tree_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip(),
        "working_tree_dirty": bool(
            subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True).strip()
        ),
        "python": sys.version,
        "versions": {
            package: importlib.metadata.version(package)
            for package in ("stable-baselines3", "torch", "numpy", "mujoco", "gymnasium")
        },
        "training_seed": args.seed,
        "evaluation_seed": args.seed + 3000,
        "n_envs": N_ENVS,
        "rollout_update_cycles_per_arm": args.updates,
        "deterministic_evaluation_episodes": N_EVAL_EPISODES,
        "evaluation_norm_reward": False,
        "evaluation_training": False,
        "notes": [
            "Every arm uses the current implementation, its own matched VecNormalize statistics, and its named production TOML configuration.",
            "Only the baseline TOML is fetched from baseline_ref; no historical library reconstruction is attempted.",
            "Production network, rollout size, minibatches, maximum epochs, initial action noise, and episode horizon are retained.",
            "Learning-rate progress uses the full configured stage budget; entropy uses the shared EntCoefDecayCallback.",
            "approx_kl and clip_fraction are the SB3 train logger values: approx_kl covers the last attempted epoch, not a strict trust-region bound.",
            "target_kl can stop an epoch after observing a large KL; it does not guarantee KL stays below the target.",
            "epochs_counted measures attempted epochs, not fully completed epochs; these logs cannot rule out a late minibatch KL stop.",
            "This short, single-seed probe diagnoses initial optimizer behavior; ten evaluation episodes are illustrative, not the hold certification panel.",
            "Anatomical arms also replay a paired 20 s endurance diagnostic on two resets at 0 degrees. Compare drift and survival across arms, and raw returns only within an arm.",
            "No checkpoints or production configuration files are written.",
        ],
        "arms": [],
    }
    require_a_runnable_baseline(output, args.baseline_ref, models)
    for model_id in models:
        for arm in ("baseline", "candidate"):
            record = _run_arm(model_id, arm, output, args.baseline_ref, args.updates, args.seed)
            results["arms"].append(record)
            (output / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
            print(
                json.dumps(
                    {
                        **model_id.record(),
                        "arm": arm,
                        "training_seconds": record["training_seconds"],
                        "KL": [update["approx_kl"] for update in record["updates"]],
                        "clip_fraction": [update["clip_fraction"] for update in record["updates"]],
                        "evaluation": record["evaluation"],
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()

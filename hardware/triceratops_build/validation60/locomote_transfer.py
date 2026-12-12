"""Start a new locomote stage from a trusted local neutral-hold run.

The 57th input was speed in m/s, identically zero during hold. Its random
weights and near-zero variance would amplify a live speed. Treat it and the
three new command channels as a block with initially zero influence.
"""

import hashlib
import random
import zipfile
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from environments.shared.command_frame import pad_running_stats
from environments.shared.policy_loading import load_sb3_model
from hardware.triceratops_build.rl import evaluate
from hardware.triceratops_build.rl.hold import hold_env
from hardware.triceratops_build.rl.trike_checkpoints import params_finite

from .hold_eval import validate_run

FIRST_LAYERS = ("mlp_extractor.policy_net.0.weight", "mlp_extractor.value_net.0.weight")


def identity_commands(vec):
    """Restore raw speed and scaled command channels after each step and before saving."""
    rms = vec.obs_rms
    if rms.mean.shape != (60,) or rms.var.shape != (60,):
        raise ValueError("Locomote requires exactly 60 observation channels")
    rms.mean[56:] = 0.0
    rms.var[56:] = 1.0


def _load_hold(folder):
    with hold_env(residuals=True) as env:
        validate_run(folder, env)
        args = evaluate.parse_args(["--run-dir", str(folder)])
        weights, stats, steps, _ = evaluate.resolve_checkpoint(args)
        source = VecNormalize.load(str(stats), DummyVecEnv([lambda: env]))
        # SB3 seeds all three global generators when loading the hold. The
        # new stage should draw its own exploration and minibatch shuffles.
        rng, numpy_rng = random.getstate(), np.random.get_state()
        try:
            with torch.random.fork_rng():
                parent = load_sb3_model(weights, algorithm="ppo", device="cpu")
        finally:
            random.setstate(rng)
            np.random.set_state(numpy_rng)
    if parent.observation_space.shape != (57,) or parent.action_space.shape != (12,):
        raise ValueError("Hold must use 57 inputs and 12 leg actions")
    if parent.num_timesteps != steps or not params_finite(parent, source):
        raise ValueError("Invalid hold checkpoint step count or non-finite policy or statistics")
    rms = source.obs_rms
    if rms.mean.shape != (57,) or rms.mean[56] != 0 or np.any(rms.var < 0) or not 0 < rms.count < np.inf:
        raise ValueError("Expected valid hold statistics with zero mean speed")
    with zipfile.ZipFile(weights) as archive:
        digest = hashlib.sha256(archive.read("policy.pth")).hexdigest()
    return (
        parent,
        source,
        {
            "source_run": Path(folder).name,
            "source_steps": steps,
            "source_policy_sha256": digest,
            "source_vecnormalize_sha256": hashlib.sha256(stats.read_bytes()).hexdigest(),
        },
    )


def warm_start(hold_dir, model, vec):
    """Copy only the policy, value network and sensor statistics into a fresh PPO."""
    if type(model) is not PPO or model.num_timesteps or model.policy.optimizer.state or hasattr(model, "hold_loss"):
        raise ValueError("Locomote warm start requires a fresh stock PPO")
    if (
        model.get_vec_normalize_env() is not vec
        or model.observation_space.shape != (60,)
        or model.action_space.shape != (12,)
    ):
        raise ValueError("Locomote requires its own VecNormalize, 60 inputs and 12 leg actions")
    parent, source, manifest = _load_hold(hold_dir)
    if not source.norm_obs or not vec.norm_obs or (source.clip_obs, source.epsilon) != (vec.clip_obs, vec.epsilon):
        raise ValueError("Observation normalization settings must match the hold")
    for policy in (parent.policy, model.policy):
        if policy.activation_fn is not torch.nn.ELU:
            raise ValueError("Both policies must use ELU")
    state = parent.policy.state_dict()
    for key in FIRST_LAYERS:
        state[key] = torch.nn.functional.pad(state[key][:, :56], (0, 4))
    target = model.policy.state_dict()
    if state.keys() != target.keys() or any(state[k].shape != target[k].shape for k in state):
        raise ValueError("Hold and locomote must use matching actor and critic networks")
    model.policy.load_state_dict(state)
    vec.obs_rms = pad_running_stats(source.obs_rms)
    identity_commands(vec)
    return {
        **manifest,
        "transformations": [
            "Copy actor, critic and Gaussian log_std. Widen first layers from 57 to 60 inputs.",
            "Zero weights on columns 56:60 and normalize them at mean 0, variance 1.",
            "Carry the first 56 observation statistics and count.",
            "Start fresh Adam, reward statistics and step budget. Drop hold-only PPO penalties.",
        ],
    }

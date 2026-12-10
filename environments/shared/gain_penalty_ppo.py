"""The actor's gain penalty and home pull for SB3 PPO (``[ppo] gain_penalty_coef`` / ``home_pull_coef``); see
:mod:`environments.shared.gain_penalty` for the keys, the setting and its record.

Per PPO minibatch, with ``s`` the normalised observations exactly as the policy receives them from the rollout
buffer::

    mu(s)  = action_net(mlp_extractor.forward_actor(pi_features_extractor(s)))   (the actor's mean action, pre-clip)
    J(s)   = d mu / d s
    P      = mean_i |J(s_i)^T w_i|^2,   w_i ~ N(0, I) drawn fresh per sample and minibatch
    H      = mean over the minibatch and the action dimensions of mu(s)^2       (the same mu P is computed from)
    loss   = stock PPO loss + coef * P + home_coef * H

``E_w[P] = mean_i |J(s_i)|_F^2`` (Hutchinson).  ``J^T w`` is one vector-Jacobian product with ``create_graph``, so
the gradients of P and H reach the actor's network only (the policy MLP and the action head; H also the head's
bias, ``mu = W h(s) + b``): not the value network (the policy has separate pi and vf networks; the features
extractor must be parameter-free, and one with parameters is refused) and not ``log_std`` (mu does not depend on
it).  The home pull draws ``mu`` toward 0, the home keyframe's command (``home-keyframe-residual/v1``), without
touching ``log_std``.  Everything else in the update is stock: the rollout, GAE, the clipped surrogate, the value
and entropy terms, the gradient clip at ``max_grad_norm`` over the whole update, Adam.  Through that shared
gradient-norm clip the two terms also rescale the critic's and ``log_std``'s gradients whenever the clip binds,
re-weighting their Adam steps from minibatch to minibatch.

The probe vectors come from a dedicated ``torch.Generator`` on the model's device, seeded with the run seed plus
:data:`~environments.shared.gain_penalty.NOISE_SEED_OFFSET`, so the penalty draws nothing from the global torch
stream that samples the rollout actions.  With ``gain_penalty_coef`` 0 nothing is drawn at all.  The generator is
not saved, so each process, a same-stage resume included, reseeds it at the run seed + 7,340,033 and repeats the
probe vectors of the run's first updates (P stays an unbiased estimate; SB3's resume likewise reseeds its streams).

:meth:`GainPenaltyPPO.train` is SB3 2.9.0's ``PPO.train`` (pinned by the digests
:mod:`~environments.shared.mirror_kl_ppo` already pins, :func:`~environments.shared.mirror_kl_ppo.check_sb3_pin`)
with three added lines, each marked ``# [gain]`` (:func:`train_source_diff`); the two terms live in
:meth:`GainPenaltyPPO._gain_loss` and its neighbours.  With both coefficients 0 the added code returns the loss
unchanged (the very tensor), so the update is stock PPO's bit for bit.

:func:`enable_gain_penalty` turns a constructed or loaded stock ``PPO`` into a :class:`GainPenaltyPPO` in place
(``train_base`` does, when a stage's ``[ppo]`` table declares a key), writes ``gain_penalty.json`` beside
``stage_config.json``, prints and logs the setting, and records it in the checkpoint attribute
``mesozoic_gain_penalty``.  A checkpoint is still a stock ``MlpPolicy`` zip that stock PPO loads.  Telemetry:
``train/gain_penalty_coef`` and ``train/home_pull_coef`` every update; ``train/gain_penalty_P`` and
``train/home_pull_H`` whenever mu is computed (either coefficient above 0; P only when ``gain_penalty_coef`` is).
The first update of a process prints (to stdout,
so a notebook that configures no logging shows it) and logs one line, ``Gain penalty: first PPO update done at
<steps> steps: coef ..., home_pull_coef ..., mean P ..., mean H ... over <n> minibatches``, as the enable step does
its ``Gain penalty / home pull: ...`` line.

The setting was selected on the Triceratops robot's hold stage in exploratory simulation (gain penalty 8.0, home pull
80.0; ``docs/TRICERATOPS_ROBOT_PORT_2026_11.md``).
"""

from __future__ import annotations

import difflib
import inspect
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import stable_baselines3
import torch as th
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.distributions import DiagGaussianDistribution
from stable_baselines3.common.policies import BasePolicy
from stable_baselines3.common.utils import explained_variance
from torch.nn import functional as F

from .file_io import atomic_write_json
from .gain_penalty import (
    CHECKPOINT_ATTRIBUTE,
    NOISE_SEED_OFFSET,
    SIDECAR_FILENAME,
    GainPenaltyConfig,
    GainPenaltyError,
)
from .mirror_kl_ppo import SB3_SOURCE_SHA256, SB3_VERSION, check_sb3_pin, stock_source_sha256
from .symmetry import SymmetryError

logger = logging.getLogger(__name__)

#: Every line :meth:`GainPenaltyPPO.train` adds to the stock source carries this marker.
GAIN_MARKER = "# [gain]"


def actor_parameters(policy: Any) -> list[th.nn.Parameter]:
    """The actor's network parameters: the policy MLP and the action head (not the value network, not log_std).

    Refused when the actor's features extractor has parameters: shared with the critic, the penalty would reach it.
    """
    extractor = [p for p in policy.pi_features_extractor.parameters()]
    if extractor:
        raise GainPenaltyError(
            f"the actor's features extractor {type(policy.pi_features_extractor).__name__} has parameters "
            f"(share_features_extractor={policy.share_features_extractor}); the gain penalty assumes a "
            "parameter-free one"
        )
    return [*policy.mlp_extractor.policy_net.parameters(), *policy.action_net.parameters()]


def actor_mean(policy: Any, obs: th.Tensor) -> th.Tensor:
    """mu(s), pre-clip: ``ActorCriticPolicy.get_distribution``'s path up to the Gaussian's mean."""
    features = BasePolicy.extract_features(policy, obs, policy.pi_features_extractor)
    return cast(th.Tensor, policy.action_net(policy.mlp_extractor.forward_actor(features)))


def actor_mean_and_gain(
    policy: Any, observations: th.Tensor, generator: th.Generator, *, with_gain: bool
) -> tuple[th.Tensor, th.Tensor | None]:
    """mu(s) and, when *with_gain*, ``P = mean_i |J(s_i)^T w_i|^2`` from that same mu (else ``None``).

    With *with_gain* the observations are a grad-enabled copy and w is drawn from *generator*; without it nothing is
    drawn and the copy needs no gradient (mu's values are the same).
    """
    obs = observations.detach().clone().requires_grad_(with_gain)
    mu = actor_mean(policy, obs)
    if not with_gain:
        return mu, None
    w = th.randn(mu.shape, generator=generator, dtype=mu.dtype, device=mu.device)
    (vjp,) = th.autograd.grad(mu, obs, grad_outputs=w, create_graph=True)
    return mu, (vjp**2).sum(dim=1).mean()


def gain_penalty(policy: Any, observations: th.Tensor, generator: th.Generator) -> th.Tensor:
    """``P = mean_i |J(s_i)^T w_i|^2`` with ``w_i ~ N(0, I)`` from *generator*, differentiable (create_graph)."""
    return cast(th.Tensor, actor_mean_and_gain(policy, observations, generator, with_gain=True)[1])


def home_pull(mu: th.Tensor) -> th.Tensor:
    """``H`` = the mean of ``mu**2`` over the minibatch and the action dimensions, differentiable."""
    return (mu**2).mean()


@dataclass
class _GainState:
    """What a :class:`GainPenaltyPPO` holds beyond a stock PPO (never saved)."""

    config: GainPenaltyConfig
    noise_seed: int
    generator: th.Generator
    updates: int = 0


class GainPenaltyPPO(PPO):
    """Stock PPO plus ``coef * P + home_coef * H`` in each minibatch loss (see the module docstring).

    Made only by :func:`enable_gain_penalty` from a constructed or loaded stock PPO.
    """

    _gain: _GainState | None = None

    def _excluded_save_params(self) -> list[str]:
        return [*super()._excluded_save_params(), "_gain"]

    def _gain_state(self) -> _GainState:
        if self._gain is None:
            raise GainPenaltyError("a GainPenaltyPPO is made by enable_gain_penalty")
        return self._gain

    # ------------------------------------------------------------------ the three steps train() adds
    def _gain_begin_update(self) -> dict[str, Any]:
        self._gain_state()
        return {"P": [], "H": []}

    def _gain_loss(
        self, update: dict[str, Any], rollout_data: Any, policy_loss: th.Tensor, loss: th.Tensor
    ) -> th.Tensor:
        """``loss + coef * P + home_coef * H`` (each term only when its coefficient is above 0); with both 0, *loss*
        itself.  *policy_loss* (the clipped surrogate) is passed for the record of the call, and not used."""
        state = self._gain_state()
        coef = state.config.coef
        home = state.config.home_coef
        if coef == 0.0 and home == 0.0:
            return loss
        mu, penalty = actor_mean_and_gain(self.policy, rollout_data.observations, state.generator, with_gain=coef > 0.0)
        pull = home_pull(mu)
        update["H"].append(pull.item())  # telemetry, also when home == 0
        if penalty is not None:  # computed exactly when coef > 0
            update["P"].append(penalty.item())
            loss = loss + coef * penalty
        return loss + home * pull if home > 0.0 else loss

    def _gain_end_update(self, update: dict[str, Any]) -> None:
        state = self._gain_state()
        state.updates += 1
        self.logger.record("train/gain_penalty_coef", state.config.coef)
        self.logger.record("train/home_pull_coef", state.config.home_coef)
        if update["P"]:
            self.logger.record("train/gain_penalty_P", float(np.mean(update["P"])))
        if update["H"]:
            self.logger.record("train/home_pull_H", float(np.mean(update["H"])))
        if state.updates == 1:
            mean_p = float(np.mean(update["P"])) if update["P"] else float("nan")
            mean_h = float(np.mean(update["H"])) if update["H"] else float("nan")
            # Printed as well as logged (train_base's precedent): a notebook that configures no logging shows it.
            line = (
                "Gain penalty: first PPO update done at %d steps: coef %r, home_pull_coef %r, mean P %.6g, "
                "mean H %.6g over %d minibatches"
                % (self.num_timesteps, state.config.coef, state.config.home_coef, mean_p, mean_h, len(update["H"]))
            )
            print(line, flush=True)
            logger.info("%s", line)

    # ------------------------------------------------------------------ SB3 2.9.0 PPO.train, three lines added
    def train(self) -> None:
        """
        Update policy using the currently gathered rollout buffer.
        """
        # Switch to train mode (this affects batch norm / dropout)
        self.policy.set_training_mode(True)
        # Update optimizer learning rate
        self._update_learning_rate(self.policy.optimizer)
        # Compute current clip range
        clip_range = self.clip_range(self._current_progress_remaining)  # type: ignore[operator]
        # Optional: clip range for the value function
        if self.clip_range_vf is not None:
            clip_range_vf = self.clip_range_vf(self._current_progress_remaining)  # type: ignore[operator]
        gain = self._gain_begin_update()  # [gain] this update's telemetry

        entropy_losses = []
        pg_losses, value_losses = [], []
        clip_fractions = []

        continue_training = True
        # train for n_epochs epochs
        for epoch in range(self.n_epochs):
            approx_kl_divs = []
            # Do a complete pass on the rollout buffer
            for rollout_data in self.rollout_buffer.get(self.batch_size):
                actions = rollout_data.actions
                if isinstance(self.action_space, spaces.Discrete):
                    # Convert discrete action from float to long
                    actions = rollout_data.actions.long().flatten()

                values, log_prob, entropy = self.policy.evaluate_actions(rollout_data.observations, actions)
                values = values.flatten()
                # Normalize advantage
                advantages = rollout_data.advantages
                # Normalization does not make sense if mini batchsize == 1, see GH issue #325
                if self.normalize_advantage and len(advantages) > 1:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                # ratio between old and new policy, should be one at the first iteration
                ratio = th.exp(log_prob - rollout_data.old_log_prob)

                # clipped surrogate loss
                policy_loss_1 = advantages * ratio
                policy_loss_2 = advantages * th.clamp(ratio, 1 - clip_range, 1 + clip_range)
                policy_loss = -th.min(policy_loss_1, policy_loss_2).mean()

                # Logging
                pg_losses.append(policy_loss.item())
                clip_fraction = th.mean((th.abs(ratio - 1) > clip_range).float()).item()
                clip_fractions.append(clip_fraction)

                if self.clip_range_vf is None:
                    # No clipping
                    values_pred = values
                else:
                    # Clip the difference between old and new value
                    # NOTE: this depends on the reward scaling
                    values_pred = rollout_data.old_values + th.clamp(
                        values - rollout_data.old_values, -clip_range_vf, clip_range_vf
                    )
                # Value loss using the TD(gae_lambda) target
                value_loss = F.mse_loss(rollout_data.returns, values_pred)
                value_losses.append(value_loss.item())

                # Entropy loss favor exploration
                if entropy is None:
                    # Approximate entropy when no analytical form
                    entropy_loss = -th.mean(-log_prob)
                else:
                    entropy_loss = -th.mean(entropy)

                entropy_losses.append(entropy_loss.item())

                loss = policy_loss + self.ent_coef * entropy_loss + self.vf_coef * value_loss
                loss = self._gain_loss(gain, rollout_data, policy_loss, loss)  # [gain] + coef * P + home_coef * H

                # Calculate approximate form of reverse KL Divergence for early stopping
                # see issue #417: https://github.com/DLR-RM/stable-baselines3/issues/417
                # and discussion in PR #419: https://github.com/DLR-RM/stable-baselines3/pull/419
                # and Schulman blog: http://joschu.net/blog/kl-approx.html
                with th.no_grad():
                    log_ratio = log_prob - rollout_data.old_log_prob
                    approx_kl_div = th.mean((th.exp(log_ratio) - 1) - log_ratio).cpu().numpy()
                    approx_kl_divs.append(approx_kl_div)

                if self.target_kl is not None and approx_kl_div > 1.5 * self.target_kl:
                    continue_training = False
                    if self.verbose >= 1:
                        print(f"Early stopping at step {epoch} due to reaching max kl: {approx_kl_div:.2f}")
                    break

                # Optimization step
                self.policy.optimizer.zero_grad()
                loss.backward()
                # Clip grad norm
                th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()

            self._n_updates += 1
            if not continue_training:
                break

        explained_var = explained_variance(self.rollout_buffer.values.flatten(), self.rollout_buffer.returns.flatten())

        # Logs
        self.logger.record("train/entropy_loss", np.mean(entropy_losses))
        self.logger.record("train/policy_gradient_loss", np.mean(pg_losses))
        self.logger.record("train/value_loss", np.mean(value_losses))
        self.logger.record("train/approx_kl", np.mean(approx_kl_divs))
        self.logger.record("train/clip_fraction", np.mean(clip_fractions))
        self.logger.record("train/loss", loss.item())
        self.logger.record("train/explained_variance", explained_var)
        if hasattr(self.policy, "log_std"):
            self.logger.record("train/std", th.exp(self.policy.log_std).mean().item())

        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/clip_range", clip_range)
        if self.clip_range_vf is not None:
            self.logger.record("train/clip_range_vf", clip_range_vf)
        self._gain_end_update(gain)  # [gain] train/gain_penalty_* and train/home_pull_* telemetry


def train_source_diff() -> dict[str, list[str]]:
    """The lines :meth:`GainPenaltyPPO.train` adds to, and removes from, the stock ``PPO.train`` source (dedented)."""

    def lines(function: Any) -> list[str]:
        source = inspect.getsource(function).splitlines()
        indent = len(source[0]) - len(source[0].lstrip())
        return [line[indent:] for line in source]

    added, removed = [], []
    for line in difflib.ndiff(lines(PPO.train), lines(GainPenaltyPPO.train)):
        if line.startswith("+ "):
            added.append(line[2:])
        elif line.startswith("- "):
            removed.append(line[2:])
    return {"added": added, "removed": removed}


def check_gain_penalty_sb3_pin() -> None:
    """Refuse an SB3 whose pinned sources are not those :meth:`GainPenaltyPPO.train` was copied from.

    The digests are :mod:`~environments.shared.mirror_kl_ppo`'s
    (:func:`~environments.shared.mirror_kl_ppo.check_sb3_pin`); a refusal is a
    :class:`~environments.shared.gain_penalty.GainPenaltyError` naming :class:`GainPenaltyPPO`, not the
    ``SymmetryError`` naming ``MirrorKLPPO`` that check raises.  ``train_base.train`` calls this before anything is
    written, and :func:`enable_gain_penalty` again.
    """
    try:
        check_sb3_pin()
    except SymmetryError as exc:
        installed = stock_source_sha256()
        details = "; ".join(
            f"{name}: copied sha256 {digest}, installed sha256 {installed.get(name)}"
            for name, digest in SB3_SOURCE_SHA256.items()
            if installed.get(name) != digest
        )
        raise GainPenaltyError(
            f"GainPenaltyPPO was copied from stable-baselines3 {SB3_VERSION}'s PPO.train; the installed "
            f"stable-baselines3 {stable_baselines3.__version__} changed the source it depends on ({details}). "
            f"Install stable-baselines3=={SB3_VERSION}, or re-copy PPO.train after reviewing the change"
        ) from exc


def enable_gain_penalty(
    model: Any, config: GainPenaltyConfig, *, seed: int, output_dir: str | os.PathLike[str] | None
) -> GainPenaltyPPO:
    """Turn a constructed or loaded stock ``PPO`` into a :class:`GainPenaltyPPO` in place, and return it.

    Construction and loading stay SB3's own: nothing here draws from a random stream or changes a parameter.  Writes
    ``gain_penalty.json`` into *output_dir* (when given), prints and logs the setting, and records it in the checkpoint
    attribute ``mesozoic_gain_penalty`` (:meth:`~environments.shared.gain_penalty.GainPenaltyConfig.record`).  The
    generator is built afresh on every call, a resume's included (see the module docstring).
    """
    check_gain_penalty_sb3_pin()
    if type(model) not in (PPO, GainPenaltyPPO):
        raise GainPenaltyError(f"the gain penalty needs a stock PPO model, got {type(model).__name__}")
    if not isinstance(model.observation_space, spaces.Box) or not isinstance(model.action_space, spaces.Box):
        raise GainPenaltyError("the gain penalty needs Box observation and action spaces")
    if type(model.policy.action_dist) is not DiagGaussianDistribution:
        raise GainPenaltyError(
            f"the gain penalty needs the state-independent Gaussian policy, got {type(model.policy.action_dist).__name__}"
        )
    params = actor_parameters(model.policy)
    names = {id(p): name for name, p in model.policy.named_parameters()}
    model.__class__ = GainPenaltyPPO
    penalised = cast(GainPenaltyPPO, model)
    noise_seed = int(seed) + NOISE_SEED_OFFSET
    generator = th.Generator(device=penalised.device)
    generator.manual_seed(noise_seed)
    penalised._gain = _GainState(config=config, noise_seed=noise_seed, generator=generator)
    record = config.record(noise_seed=noise_seed)
    setattr(penalised, CHECKPOINT_ATTRIBUTE, record)
    parameter_names = [names[id(p)] for p in params]
    if output_dir is not None:
        atomic_write_json(
            Path(output_dir) / SIDECAR_FILENAME,
            {
                **record,
                "penalised_parameters": parameter_names,
                # H reaches the same actor tensors.
                "home_pull_parameters": parameter_names,
                "share_features_extractor": bool(model.policy.share_features_extractor),
                "features_extractor": type(model.policy.pi_features_extractor).__name__,
            },
            sort_keys=True,
        )
    line = f"Gain penalty / home pull: {record}; penalised: {parameter_names}"
    print(line, flush=True)
    logger.info("%s", line)
    return penalised

"""Optional leg-policy regularization for stationary Triceratops trials only.

Adapted from the simulation experiment in mesozoic-labs PR 728 (b69c4c04).
Both terms use the actor's pre-clip mean on normalized observations. Home pull
encourages zero residual leg commands. The gain penalty estimates the squared
Frobenius norm of the mean's Jacobian with one Gaussian probe per observation.
Neither term has a direct gradient to the critic or log_std, though PPO's shared
gradient clipping can rescale their updates. The environment reward is unchanged.

HoldPPO.train adapts Stable-Baselines3 2.9.2 PPO.train (see the marked line).
The MIT License

Copyright (c) 2019 Antonin Raffin

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
"""

import numpy as np
import torch as th
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.utils import explained_variance
from torch.nn import functional as F

PROBE_OFFSET = 7_340_033


def actor_penalties(policy, observations, generator, *, with_gain):
    """Return P = mean ||J.T @ w||² and H = mean μ² for pre-clip leg means μ."""
    obs = observations.detach().requires_grad_(with_gain)
    mu = policy.get_distribution(obs).distribution.mean
    gain = None
    if with_gain:
        w = th.randn(mu.shape, dtype=mu.dtype, device=mu.device, generator=generator)
        (vjp,) = th.autograd.grad(mu, obs, grad_outputs=w, create_graph=True)
        gain = vjp.square().sum(dim=1).mean()
    return gain, mu.square().mean()


def enable_hold_loss(model, coefficients, seed):
    """Keep stock MlpPolicy archives loadable by the shared loader for evaluation.

    An independent probe generator is initialized from the current session seed
    on every start, including a resume, just like the rollout's episode streams.
    """
    if type(model) is not PPO or model.action_space.shape != (12,):
        raise ValueError("Hold training requires the build's 12-leg-action PPO")
    if any(True for _ in model.policy.pi_features_extractor.parameters()):
        raise ValueError("Hold training requires a parameter-free observation extractor")
    # The shared checkpoint loader always constructs a stock PPO. Change only its
    # update method, so both new and resumed runs take the same training path.
    model.__class__ = HoldPPO
    model.hold_loss = {**coefficients, "probe_seed": seed + PROBE_OFFSET}
    model._hold_probes = th.Generator(device=model.device).manual_seed(model.hold_loss["probe_seed"])


class HoldPPO(PPO):
    def _excluded_save_params(self):
        return [*super()._excluded_save_params(), "_hold_probes"]

    def _hold_cost(self, observations):
        gain_coef = self.hold_loss["gain_penalty_coef"]
        gain, home = actor_penalties(self.policy, observations, self._hold_probes, with_gain=gain_coef > 0)
        self.logger.record_mean("train/home_pull_H", home.item())
        cost = self.hold_loss["home_pull_coef"] * home
        if gain is not None:
            self.logger.record_mean("train/gain_penalty_P", gain.item())
            cost = cost + gain_coef * gain
        return cost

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
                loss = loss + self._hold_cost(rollout_data.observations)  # [hold]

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

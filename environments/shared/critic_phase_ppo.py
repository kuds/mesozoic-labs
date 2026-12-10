"""The critic's episode phase for SB3 PPO (``[ppo] critic_phase = true``): the five pieces, see
:mod:`environments.shared.critic_phase` for what the phase is and why.

1. :class:`CriticPhaseVecNormalize`, the TRAINING env's ``VecNormalize``: stock normalisation of the env's
   observation, then the phase of each env's own step counter appended as three raw columns, on ``reset()``, on
   ``step()`` and on the ``terminal_observation`` of every finished episode (the counter of its last step, so a
   time-limit truncation bootstraps on ``phase(max_episode_steps)``; a finished env's next observation is its reset
   observation, ``k = 0``).  Its ``observation_space`` stays the env's: the policy interface.  ``save()`` writes a
   stock ``VecNormalize`` pickle (the env's observation width, the env's statistics), so a checkpoint's sidecar is
   the sidecar every loader, evaluation and judge already reads.
2. :class:`CriticPhaseRolloutBuffer`: PPO's rollout buffer, 3 columns wider, so ``train()`` (and MirrorKLPPO's
   mirrored critic) see the phase of every stored row.
3. :class:`CriticPhaseActorCriticPolicy`: SB3's ``MlpPolicy`` whose actor's first layer reads the observation's
   columns alone (the same shapes, and on an observation-wide input the same tensor, as the stock actor) and whose
   critic's first layer reads the observation and the phase.  Every actor path -- ``forward`` in the rollout,
   ``evaluate_actions`` and ``get_distribution`` in ``train()``, MirrorKLPPO's mirrored KL term, ``predict()`` in
   evaluation, the probe and the judge -- goes through ``mlp_extractor.forward_actor``, which slices
   the observation's columns off before the first layer: the actor is exactly independent of the phase, and gets no
   gradient through it.  ``predict()`` takes the env's own observation (the deploy interface) as well as the
   training one; a value asked of the critic without the phase is refused, never guessed.  A fresh model is a
   stock ``MlpPolicy`` of the same seed, bitwise, plus three zero columns in the critic's first layer: the critic
   starts out reading no phase and learns to from its first update (the screen's zero-column start).
4. MirrorKLPPO maps the phase columns to themselves with sign +1 (``mirror_kl_ppo``): a function of the step
   counter is its own mirror image.  The observation statistics stay the env's width, symmetrised as before.
5. :func:`drop_critic_phase`, the warm start into a stage without the option: the loaded critic's phase columns
   (and their Adam moments) are cut off and the model becomes stock PPO, the exact reverse of the zero-column start;
   the actor is untouched.
6. :func:`rephase_critic`, the warm start into a stage with the option from a parent whose critic reads another
   phase or none: the parent's phase columns (if any) are dropped as in 5, then the critic gains the stage's, exactly
   zero (:func:`add_critic_phase`, the zero-column start of 3 on a loaded model); the actor is untouched.

Checkpoints: ``model.save`` records the policy class and its two keyword arguments (``policy_kwargs``), the buffer
class, and the JSON attribute :data:`~environments.shared.critic_phase.CHECKPOINT_ATTRIBUTE`; ``train_base``
refuses any load whose phase (or its absence) differs from the stage's, both ways (:func:`critic_phase_mismatch`),
with two exceptions, both at a warm start across a node's edge: into a stage that declares no phase the critic's
phase columns are dropped (:func:`drop_critic_phase`), and into a stage that declares one the critic is re-phased to
it (:func:`rephase_critic`); the actor is untouched either way.  A parent whose critic already reads the stage's phase
loads as it is (the phase continues).  A same-stage resume, and a load that crosses no edge, keep the refusal.
"""

from __future__ import annotations

import pickle
from typing import Any

import numpy as np
import torch as th
from gymnasium import spaces
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import FlattenExtractor, MlpExtractor
from stable_baselines3.common.utils import obs_as_tensor
from stable_baselines3.common.vec_env import VecNormalize
from torch import nn

from .critic_phase import (
    CHECKPOINT_ATTRIBUTE,
    DEFAULT_SETTLE_STEPS,
    PHASE_WIDTH,
    POLICY_KWARGS,
    SETTLE_ATTRIBUTE,
    CriticPhaseError,
    CriticPhaseSpec,
)

#: The attributes :class:`CriticPhaseVecNormalize` adds to a stock ``VecNormalize`` (left out of its sidecar).
_OWN_ATTRIBUTES = ("critic_phase", "critic_observation_space")


def _has_env_attribute(env: Any, name: str) -> bool:
    """Whether one env of a vec env, through its wrappers (Gymnasium's ``get_wrapper_attr``), has *name*."""
    try:
        env.get_wrapper_attr(name) if hasattr(env, "get_wrapper_attr") else getattr(env, name)
    except AttributeError:
        return False
    return True


def critic_input_space(observation_space: spaces.Space, width: int = PHASE_WIDTH) -> spaces.Box:
    """The critic's input: the flat Box observation followed by *width* phase columns."""
    if not isinstance(observation_space, spaces.Box) or len(observation_space.shape) != 1:
        raise CriticPhaseError(f"the critic phase needs a flat Box observation, got {observation_space}")
    return spaces.Box(-np.inf, np.inf, (int(observation_space.shape[0]) + int(width),), np.float32)


# ---------------------------------------------------------------------------------------------------- 1. the env
class CriticPhaseVecNormalize(VecNormalize):
    """The training ``VecNormalize`` that appends the critic's phase (module docstring, 1).

    ``critic_phase_gamma`` is the stage's PPO discount; the settle step is read from every env instance
    (``stance_width_settle_steps``) and must agree.  Envs that have none (every model but the T. rex and the
    anatomical Compsognathus) get :data:`~environments.shared.critic_phase.DEFAULT_SETTLE_STEPS`.  A mix of envs
    with and without one is refused on an in-process vec env, whose envs are asked one by one; a SubprocVecEnv
    answers only for all of them, so a mix there would read the default (``create_vec_env`` builds every rank from
    one class and one set of kwargs, so it never builds one).  Every other keyword is ``VecNormalize``'s.
    """

    def __init__(self, venv: Any, *, critic_phase_gamma: float, **kwargs: Any) -> None:
        super().__init__(venv, **kwargs)
        # has_attr is True only when every env has it (a SubprocVecEnv's workers answer it without raising).
        if venv.has_attr(SETTLE_ATTRIBUTE):
            settles = venv.get_attr(SETTLE_ATTRIBUTE)
        else:
            # None of them, or a mix: an in-process vec env's envs are asked one by one, and a mix is refused.
            present = [_has_env_attribute(env, SETTLE_ATTRIBUTE) for env in getattr(venv, "envs", ())]
            if any(present):
                raise CriticPhaseError(f"the envs disagree on {SETTLE_ATTRIBUTE}: only some have one ({present!r})")
            settles = [DEFAULT_SETTLE_STEPS] * venv.num_envs
        if len({repr(value) for value in settles}) != 1:
            raise CriticPhaseError(f"the envs disagree on {SETTLE_ATTRIBUTE}: {settles!r}")
        self.critic_phase = CriticPhaseSpec(settle_steps=settles[0], gamma=critic_phase_gamma)
        self.critic_observation_space = critic_input_space(self.observation_space)

    def _with_phase(self, observations: np.ndarray, counters: np.ndarray) -> np.ndarray:
        phase = self.critic_phase.matrix(counters).astype(observations.dtype)
        return np.concatenate([observations, phase], axis=-1)

    def reset(self) -> np.ndarray:  # type: ignore[override]
        observations = super().reset()
        assert isinstance(observations, np.ndarray)
        # Every env was just reset: its _step_count is 0.
        return self._with_phase(observations, np.zeros(self.num_envs, dtype=np.int64))

    def step_wait(self) -> Any:
        observations, rewards, dones, infos = super().step_wait()
        assert isinstance(observations, np.ndarray)
        counters = np.zeros(self.num_envs, dtype=np.int64)
        for index, info in enumerate(infos):
            step = info.get("step")
            if step is None:
                raise CriticPhaseError(
                    f"env {index} returned no info['step'] (BaseDinoEnv.step's _step_count): no phase to give the critic"
                )
            if dones[index]:
                # The env was reset by the VecEnv: the returned observation is its reset observation (k = 0); the
                # finished episode's last observation, which a time-limit truncation bootstraps on, has k = step.
                terminal = info.get("terminal_observation")
                if terminal is not None:
                    info["terminal_observation"] = self._with_phase(
                        np.asarray(terminal)[None], np.array([step], dtype=np.int64)
                    )[0]
            else:
                counters[index] = int(step)
        return self._with_phase(observations, counters), rewards, dones, infos

    def save(self, save_path: Any) -> None:
        """Write a stock ``VecNormalize`` pickle: the env's observation width and statistics, no phase."""
        stock = VecNormalize.__new__(VecNormalize)
        stock.__dict__.update({key: value for key, value in self.__dict__.items() if key not in _OWN_ATTRIBUTES})
        with open(save_path, "wb") as handle:
            pickle.dump(stock, handle)


# ---------------------------------------------------------------------------------------------------- 2. the buffer
class CriticPhaseRolloutBuffer(RolloutBuffer):
    """PPO's rollout buffer for the training env's observations with the phase (``critic_phase_width`` wider)."""

    def __init__(
        self,
        buffer_size: int,
        observation_space: spaces.Space,
        action_space: spaces.Space,
        device: Any = "auto",
        gae_lambda: float = 1,
        gamma: float = 0.99,
        n_envs: int = 1,
        critic_phase_width: int = PHASE_WIDTH,
    ) -> None:
        if int(critic_phase_width) != PHASE_WIDTH:
            raise CriticPhaseError(f"the phase is {PHASE_WIDTH} columns wide, not {critic_phase_width}")
        self.critic_phase_width = int(critic_phase_width)
        super().__init__(
            buffer_size,
            critic_input_space(observation_space, critic_phase_width),
            action_space,
            device=device,
            gae_lambda=gae_lambda,
            gamma=gamma,
            n_envs=n_envs,
        )


# ---------------------------------------------------------------------------------------------------- 3. the policy
class CriticPhaseMlpExtractor(MlpExtractor):
    """``MlpExtractor`` whose actor reads the first ``actor_input_dim`` features and whose critic, once
    :meth:`widen_critic` has run, reads ``critic_phase_width`` more.

    Built as SB3 builds a stock one (the same layers, the same random draws); the policy widens the critic's first
    layer after SB3's own initialisation (:meth:`CriticPhaseActorCriticPolicy._build`).
    """

    def __init__(
        self,
        feature_dim: int,
        net_arch: Any,
        activation_fn: type[nn.Module],
        device: Any = "auto",
        *,
        critic_phase_width: int = PHASE_WIDTH,
    ) -> None:
        super().__init__(feature_dim, net_arch, activation_fn, device)
        first = self.value_net[0] if len(self.value_net) else None
        if not isinstance(first, nn.Linear) or first.in_features != feature_dim:
            raise CriticPhaseError("the critic phase needs a critic with at least one hidden layer (net_arch)")
        self.actor_input_dim = int(feature_dim)
        self.critic_phase_width = int(critic_phase_width)
        self.critic_input_dim = int(feature_dim)  # until widen_critic()

    def widen_critic(self) -> None:
        """Give the critic's first layer the phase columns: its observation columns are the layer as it is, its
        phase columns exactly zero (the critic starts out reading no phase and learns to), with no random draw --
        so a fresh model's every other parameter is the stock model's of the same seed (the widen tool's rule for
        a new input: zero columns)."""
        first = self.value_net[0]
        if first.in_features != self.actor_input_dim:
            raise CriticPhaseError(f"the critic's first layer already reads {first.in_features} inputs")
        wide = th.nn.utils.skip_init(
            nn.Linear,
            self.actor_input_dim + self.critic_phase_width,
            first.out_features,
            device=first.weight.device,
            dtype=first.weight.dtype,
        )
        with th.no_grad():
            wide.weight[:, : self.actor_input_dim] = first.weight
            wide.weight[:, self.actor_input_dim :] = 0.0
            wide.bias.copy_(first.bias)
        self.value_net[0] = wide
        self.critic_input_dim = self.actor_input_dim + self.critic_phase_width

    def forward(self, features: th.Tensor) -> tuple[th.Tensor, th.Tensor]:
        return self.forward_actor(features), self.forward_critic(features)

    def forward_actor(self, features: th.Tensor) -> th.Tensor:
        # The observation's columns alone, as one contiguous tensor: an observation-wide input passes as it is, a
        # wider one as the copy of its observation columns -- the same tensor in both cases, so the actor computes
        # the same numbers whatever the phase (and whether one is attached), and nothing of the phase reaches it.
        latent: th.Tensor = self.policy_net(features[..., : self.actor_input_dim].contiguous())
        return latent

    def forward_critic(self, features: th.Tensor) -> th.Tensor:
        if features.shape[-1] != self.critic_input_dim:
            raise CriticPhaseError(
                f"the critic reads {self.critic_input_dim} inputs (the {self.actor_input_dim}-value observation and "
                f"the {self.critic_input_dim - self.actor_input_dim}-value phase), got {features.shape[-1]}: append "
                "the phase of each observation's step counter (critic_phase.CriticPhaseSpec.matrix)"
            )
        latent: th.Tensor = self.value_net(features)
        return latent


class CriticPhaseActorCriticPolicy(ActorCriticPolicy):
    """SB3's ``MlpPolicy`` with the critic's phase input (module docstring, 3).

    ``observation_space`` is the env's observation (the actor's input); the critic's input is
    :func:`critic_input_space` of it.  ``critic_phase_settle_steps`` / ``critic_phase_gamma`` are the
    :class:`~environments.shared.critic_phase.CriticPhaseSpec` the training env appends, kept here so a loaded
    checkpoint says what its critic reads.
    """

    #: Read by MirrorKLPPO (``getattr``, 0 on a stock policy): the phase columns map to themselves.
    critic_phase_width = PHASE_WIDTH
    mlp_extractor: CriticPhaseMlpExtractor

    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Space,
        lr_schedule: Any,
        *args: Any,
        critic_phase_settle_steps: int,
        critic_phase_gamma: float,
        **kwargs: Any,
    ) -> None:
        spec = CriticPhaseSpec(settle_steps=critic_phase_settle_steps, gamma=critic_phase_gamma)
        critic_input_space(observation_space)
        if kwargs.get("features_extractor_class", FlattenExtractor) is not FlattenExtractor:
            raise CriticPhaseError("the critic phase needs SB3's FlattenExtractor (feature i is observation i)")
        super().__init__(observation_space, action_space, lr_schedule, *args, **kwargs)
        self.critic_phase = spec

    def _build_mlp_extractor(self) -> None:
        self.mlp_extractor = CriticPhaseMlpExtractor(
            self.features_dim,
            net_arch=self.net_arch,
            activation_fn=self.activation_fn,
            device=self.device,
            critic_phase_width=PHASE_WIDTH,
        )

    def _build(self, lr_schedule: Any) -> None:
        # SB3's build and orthogonal initialisation, exactly a stock MlpPolicy's (the same draws), then the critic's
        # phase columns (zero) and the optimizer over the widened parameters (Adam draws nothing).
        super()._build(lr_schedule)
        self.mlp_extractor.widen_critic()
        self.optimizer = self.optimizer_class(  # type: ignore[call-arg]
            self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs
        )

    def _get_constructor_parameters(self) -> dict[str, Any]:
        data: dict[str, Any] = super()._get_constructor_parameters()
        data.update(self.critic_phase.policy_kwargs())
        return data

    def obs_to_tensor(self, observation: Any) -> tuple[Any, bool]:
        """SB3's, plus the training observation with the phase (the time-limit bootstrap's terminal observation)."""
        if not isinstance(observation, dict):
            array = np.array(observation)
            width = self.mlp_extractor.critic_input_dim
            if array.ndim in (1, 2) and array.shape[-1] == width:
                return obs_as_tensor(array.reshape((-1, width)), self.device), array.ndim == 2
        stock: tuple[Any, bool] = super().obs_to_tensor(observation)
        return stock


# ---------------------------------------------------------------------------------------------------- checks
def model_critic_phase(model: Any) -> CriticPhaseSpec | None:
    """The phase a loaded or built model's critic reads (``None``: a stock critic)."""
    return getattr(getattr(model, "policy", None), "critic_phase", None)


def critic_phase_mismatch(model: Any, wanted: CriticPhaseSpec | None) -> str | None:
    """Why *model* cannot train under a stage whose phase is *wanted* (``None``: the stage has none), else ``None``."""
    loaded = model_critic_phase(model)
    recorded = getattr(model, CHECKPOINT_ATTRIBUTE, None)
    if wanted is None:
        if loaded is not None or recorded is not None:
            return (
                f"the checkpoint's critic reads the episode phase ({recorded!r}) and the stage declares no "
                "[ppo] critic_phase"
            )
        return None
    if loaded is None:
        return "the stage declares [ppo] critic_phase = true and the checkpoint's critic reads no phase"
    if not isinstance(model.policy, CriticPhaseActorCriticPolicy):
        return f"the checkpoint's policy is {type(model.policy).__name__}, not CriticPhaseActorCriticPolicy"
    if loaded != wanted:
        return f"the checkpoint's critic reads {loaded.record()!r}, the stage's {wanted.record()!r}"
    if recorded is not None and dict(recorded) != wanted.record():
        return f"the checkpoint records {recorded!r}, the stage {wanted.record()!r}"
    buffer = getattr(model, "rollout_buffer", None)
    if not isinstance(buffer, CriticPhaseRolloutBuffer):
        return f"the model's rollout buffer is {type(buffer).__name__}, not CriticPhaseRolloutBuffer"
    width = int(model.observation_space.shape[0]) + PHASE_WIDTH
    if tuple(buffer.obs_shape) != (width,) or model.policy.mlp_extractor.critic_input_dim != width:
        return f"the buffer ({buffer.obs_shape}) or the critic does not read {width} inputs"
    return None


def new_model_kwargs(spec: CriticPhaseSpec, policy_kwargs: dict[str, Any] | None) -> dict[str, Any]:
    """The PPO constructor arguments that build a model whose critic reads *spec*'s phase."""
    return {
        "policy": CriticPhaseActorCriticPolicy,
        "policy_kwargs": {**dict(policy_kwargs or {}), **spec.policy_kwargs()},
        "rollout_buffer_class": CriticPhaseRolloutBuffer,
        "rollout_buffer_kwargs": {"critic_phase_width": PHASE_WIDTH},
    }


# ---------------------------------------------------------------------------------------------------- 5. the drop
#: The schema of the report :func:`drop_critic_phase` returns (``mesozoic_task_lineage["dropped_critic_phase"]``).
DROP_SCHEMA = "mesozoic.critic-phase-drop/v1"
#: The one tensor the drop changes: the critic's first layer, (hidden, observation + phase) -> (hidden, observation).
DROP_PARAMETER = "mlp_extractor.value_net.0.weight"
#: The Adam state of that tensor, cut alike; its step count is kept.
DROP_MOMENTS = ("exp_avg", "exp_avg_sq")
#: The actor's parameters (and the state-independent log-std): proven bitwise unchanged by the drop.
_ACTOR_PREFIXES = ("mlp_extractor.policy_net.", "action_net.", "log_std")


def _actor_mode(policy: Any, probe: th.Tensor) -> th.Tensor:
    """The deterministic action on *probe*, leaving the policy's action distribution as it was."""
    stored = dict(vars(policy.action_dist))
    try:
        with th.no_grad():
            mode: th.Tensor = policy.get_distribution(probe).mode().clone()
    finally:
        vars(policy.action_dist).clear()
        vars(policy.action_dist).update(stored)
    return mode


def drop_critic_phase(model: Any) -> dict[str, Any]:
    """The warm-start drop: remove the critic's phase inputs from a loaded phase checkpoint, in memory.

    The exact reverse of the zero-column start (:meth:`CriticPhaseMlpExtractor.widen_critic`): the critic's first
    layer loses its last :data:`PHASE_WIDTH` columns (its other columns, its bias and every deeper layer are kept),
    the same columns of that tensor's Adam ``exp_avg`` / ``exp_avg_sq`` go (the step count is kept), and the model
    becomes stock PPO -- SB3's ``ActorCriticPolicy`` and ``RolloutBuffer``, ``policy_kwargs`` without the phase keys,
    no :data:`~environments.shared.critic_phase.CHECKPOINT_ATTRIBUTE` -- so every checkpoint it saves is a stock
    archive.  The actor, every other parameter and optimizer state, the step counters and every other attribute are
    untouched, and no random number is drawn from the global generators: the stock policy is built under
    ``torch.random.fork_rng`` as SB3's own load builds one (``_setup_model``), then given the loaded state.  The
    dropped critic computes the phase-reading critic's value at phase (0, 0, 0); the stage that warm-starts from it
    re-fits it.  The last observations (``_last_obs``, ``_last_original_obs``, phase-wide) are cleared: a warm start
    resets the env before its first rollout.

    Refused (:class:`~environments.shared.critic_phase.CriticPhaseError`), before anything changes, for a model whose
    record is absent or malformed, whose policy, buffer or record disagree (:func:`critic_phase_mismatch`), whose
    critic or actor does not read the widths the record implies, or whose optimizer state for that tensor holds any
    moment but Adam's two.

    Returns the JSON report ``train_base`` records in the child's task lineage under ``dropped_critic_phase``.
    """
    source_record: Any = getattr(model, "__dict__", {}).get(CHECKPOINT_ATTRIBUTE)
    source = CriticPhaseSpec.from_record(source_record)  # a Mapping from here on, or refused
    mismatch = critic_phase_mismatch(model, source)
    if mismatch:
        raise CriticPhaseError(f"cannot drop the critic phase: {mismatch}")
    old = model.policy
    obs_dim = int(model.observation_space.shape[0])
    wide = old.mlp_extractor.value_net[0]
    actor_first = old.mlp_extractor.policy_net[0] if len(old.mlp_extractor.policy_net) else None
    if not isinstance(wide, nn.Linear) or wide.in_features != obs_dim + PHASE_WIDTH:
        raise CriticPhaseError(f"the critic's first layer does not read {obs_dim + PHASE_WIDTH} inputs")
    if not isinstance(actor_first, nn.Linear) or actor_first.in_features != obs_dim:
        raise CriticPhaseError(f"the actor's first layer does not read the {obs_dim}-value observation")
    names = [name for name, _ in old.named_parameters()]
    if DROP_PARAMETER not in names or dict(old.named_parameters())[DROP_PARAMETER] is not wide.weight:
        raise CriticPhaseError(f"{DROP_PARAMETER} is not the critic's first layer")
    moments = old.optimizer.state.get(wide.weight, {})
    other = sorted(
        str(key)
        for key, value in moments.items()
        if th.is_tensor(value) and value.dim() > 0 and key not in DROP_MOMENTS
    )
    if other or any(tuple(moments[key].shape) != tuple(wide.weight.shape) for key in DROP_MOMENTS if key in moments):
        raise CriticPhaseError(
            f"the optimizer state of {DROP_PARAMETER} holds {sorted(map(str, moments))}; only Adam's "
            f"{list(DROP_MOMENTS)} can be cut"
        )

    stock_kwargs = {key: value for key, value in dict(model.policy_kwargs).items() if key not in POLICY_KWARGS}
    with th.random.fork_rng(devices=[]):
        new = ActorCriticPolicy(
            model.observation_space, model.action_space, model.lr_schedule, use_sde=model.use_sde, **stock_kwargs
        )
    new = new.to(model.device)
    if [name for name, _ in new.named_parameters()] != names:
        raise CriticPhaseError("the stock policy's parameters are not the loaded policy's, in order")

    state = old.state_dict()
    phase_columns = state[DROP_PARAMETER][:, obs_dim:].detach().double().cpu()
    state[DROP_PARAMETER] = state[DROP_PARAMETER][:, :obs_dim].clone()
    new.load_state_dict(state, strict=True)
    optimizer_state = old.optimizer.state_dict()
    index = names.index(DROP_PARAMETER)
    groups = optimizer_state["param_groups"]
    if len(groups) != 1 or list(groups[0]["params"]) != list(range(len(names))):
        raise CriticPhaseError("the optimizer does not hold the policy's parameters in one group, in order")
    for key in DROP_MOMENTS:
        if key in optimizer_state["state"].get(index, {}):
            optimizer_state["state"][index][key] = optimizer_state["state"][index][key][:, :obs_dim].clone()
    new.optimizer.load_state_dict(optimizer_state)
    new.set_training_mode(old.training)

    # Self-check before the swap: the actor, bitwise, and its deterministic action on a fixed probe batch (a local
    # generator: the global ones are never drawn from).
    new_state = new.state_dict()
    changed = [
        name
        for name, value in old.state_dict().items()
        if name.startswith(_ACTOR_PREFIXES) and not th.equal(value, new_state[name])
    ]
    probe = th.as_tensor(np.random.default_rng(0).normal(size=(16, obs_dim)), dtype=th.float32, device=model.device)
    if changed or not th.equal(_actor_mode(old, probe), _actor_mode(new, probe)):
        raise CriticPhaseError(f"the drop would change the actor ({changed or 'its deterministic action'})")

    model.policy = new
    model.policy_class = ActorCriticPolicy
    model.policy_kwargs = stock_kwargs
    model.rollout_buffer_class = RolloutBuffer
    model.rollout_buffer_kwargs = {}
    model.rollout_buffer = RolloutBuffer(
        model.n_steps,
        model.observation_space,
        model.action_space,
        device=model.device,
        gamma=model.gamma,
        gae_lambda=model.gae_lambda,
        n_envs=model.n_envs,
    )
    del model.__dict__[CHECKPOINT_ATTRIBUTE]
    model._last_obs = None
    model._last_original_obs = None
    return {
        "schema": DROP_SCHEMA,
        "source": dict(source_record),
        "parameter": DROP_PARAMETER,
        "columns": list(range(obs_dim, obs_dim + PHASE_WIDTH)),
        "column_l2": [float(value) for value in th.linalg.vector_norm(phase_columns, dim=0)],
        "column_max_abs": [float(value) for value in phase_columns.abs().amax(dim=0)],
        "optimizer_moments": [key for key in DROP_MOMENTS if key in moments],
    }


# ---------------------------------------------------------------------------------------------------- 6. the re-phase
#: The schema of the report :func:`rephase_critic` returns (``run.critic_phase_rephased`` and
#: ``mesozoic_task_lineage["rephased_critic_phase"]``).
REPHASE_SCHEMA = "mesozoic.critic-phase-rephase/v1"


def add_critic_phase(model: Any, spec: CriticPhaseSpec) -> None:
    """The zero-column start on a loaded stock PPO model, in memory: its critic also reads *spec*'s phase.

    The warm start into a stage that declares ``[ppo] critic_phase`` from a parent whose critic reads no phase.  The
    exact counterpart of a fresh model's start (:meth:`CriticPhaseMlpExtractor.widen_critic`) and the reverse of
    :func:`drop_critic_phase`: the critic's first layer gains :data:`PHASE_WIDTH` columns of exactly zero (its other
    columns, its bias and every deeper layer are kept), the same columns of that tensor's Adam ``exp_avg`` /
    ``exp_avg_sq`` are zero (the step count is kept), and the model becomes the phase model -- policy, rollout buffer
    and ``policy_kwargs`` -- so every checkpoint it saves records *spec*.  The actor, every other parameter and
    optimizer state and every other attribute are untouched, and no random number is drawn from the global
    generators (the phase policy is built under ``torch.random.fork_rng``, then given the loaded state).  The
    widened critic computes the stock critic's value whatever the phase: it starts out reading no phase and learns
    to.  The last observations are cleared: a warm start resets the env before its first rollout.

    Refused (:class:`~environments.shared.critic_phase.CriticPhaseError`), before anything changes, for a model whose
    policy is not SB3's stock ``ActorCriticPolicy`` (or that records a phase), whose actor or critic does not read the
    observation, or whose optimizer state for that tensor holds any moment but Adam's two.
    """
    old = model.policy
    if type(old) is not ActorCriticPolicy or getattr(model, "__dict__", {}).get(CHECKPOINT_ATTRIBUTE) is not None:
        raise CriticPhaseError(
            f"cannot give the critic the phase: the model's policy is {type(old).__name__} (a stock ActorCriticPolicy "
            "without a phase record is required)"
        )
    obs_dim = int(model.observation_space.shape[0])
    narrow = old.mlp_extractor.value_net[0] if len(old.mlp_extractor.value_net) else None
    actor_first = old.mlp_extractor.policy_net[0] if len(old.mlp_extractor.policy_net) else None
    if not isinstance(narrow, nn.Linear) or narrow.in_features != obs_dim:
        raise CriticPhaseError(f"the critic's first layer does not read the {obs_dim}-value observation")
    if not isinstance(actor_first, nn.Linear) or actor_first.in_features != obs_dim:
        raise CriticPhaseError(f"the actor's first layer does not read the {obs_dim}-value observation")
    names = [name for name, _ in old.named_parameters()]
    if DROP_PARAMETER not in names or dict(old.named_parameters())[DROP_PARAMETER] is not narrow.weight:
        raise CriticPhaseError(f"{DROP_PARAMETER} is not the critic's first layer")
    moments = old.optimizer.state.get(narrow.weight, {})
    other = sorted(
        str(key)
        for key, value in moments.items()
        if th.is_tensor(value) and value.dim() > 0 and key not in DROP_MOMENTS
    )
    if other or any(tuple(moments[key].shape) != tuple(narrow.weight.shape) for key in DROP_MOMENTS if key in moments):
        raise CriticPhaseError(
            f"the optimizer state of {DROP_PARAMETER} holds {sorted(map(str, moments))}; only Adam's "
            f"{list(DROP_MOMENTS)} can be widened"
        )

    phase_kwargs = {**dict(model.policy_kwargs), **spec.policy_kwargs()}
    with th.random.fork_rng(devices=[]):
        new = CriticPhaseActorCriticPolicy(
            model.observation_space, model.action_space, model.lr_schedule, use_sde=model.use_sde, **phase_kwargs
        )
    new = new.to(model.device)
    if [name for name, _ in new.named_parameters()] != names:
        raise CriticPhaseError("the phase policy's parameters are not the loaded policy's, in order")

    state = old.state_dict()
    weight = state[DROP_PARAMETER]
    state[DROP_PARAMETER] = th.cat(
        [weight, th.zeros(weight.shape[0], PHASE_WIDTH, dtype=weight.dtype, device=weight.device)], dim=1
    )
    new.load_state_dict(state, strict=True)
    optimizer_state = old.optimizer.state_dict()
    index = names.index(DROP_PARAMETER)
    groups = optimizer_state["param_groups"]
    if len(groups) != 1 or list(groups[0]["params"]) != list(range(len(names))):
        raise CriticPhaseError("the optimizer does not hold the policy's parameters in one group, in order")
    for key in DROP_MOMENTS:
        if key in optimizer_state["state"].get(index, {}):
            moment = optimizer_state["state"][index][key]
            optimizer_state["state"][index][key] = th.cat(
                [moment, th.zeros(moment.shape[0], PHASE_WIDTH, dtype=moment.dtype, device=moment.device)], dim=1
            )
    new.optimizer.load_state_dict(optimizer_state)
    new.set_training_mode(old.training)

    # Self-check before the swap: the actor, bitwise, and its deterministic action on a fixed probe batch; the critic's
    # value on that batch at two phases equals the stock critic's (the phase columns are exactly zero).  A local
    # generator: the global ones are never drawn from.
    new_state = new.state_dict()
    changed = [
        name
        for name, value in old.state_dict().items()
        if name.startswith(_ACTOR_PREFIXES) and not th.equal(value, new_state[name])
    ]
    probe = th.as_tensor(np.random.default_rng(0).normal(size=(16, obs_dim)), dtype=th.float32, device=model.device)
    if changed or not th.equal(_actor_mode(old, probe), _actor_mode(new, probe)):
        raise CriticPhaseError(
            f"the zero-column start would change the actor ({changed or 'its deterministic action'})"
        )
    with th.no_grad():
        stock_value = old.predict_values(probe)
        for k in (0, spec.settle_steps):
            phase = th.as_tensor(spec.matrix(np.full(len(probe), k)), dtype=probe.dtype, device=model.device)
            wide_value = new.predict_values(th.cat([probe, phase], dim=1))
            if not th.allclose(wide_value, stock_value, rtol=0.0, atol=1e-5):
                raise CriticPhaseError("the zero-column start would change the critic's value")

    model.policy = new
    model.policy_class = CriticPhaseActorCriticPolicy
    model.policy_kwargs = phase_kwargs
    model.rollout_buffer_class = CriticPhaseRolloutBuffer
    model.rollout_buffer_kwargs = {"critic_phase_width": PHASE_WIDTH}
    model.rollout_buffer = CriticPhaseRolloutBuffer(
        model.n_steps,
        model.observation_space,
        model.action_space,
        device=model.device,
        gamma=model.gamma,
        gae_lambda=model.gae_lambda,
        n_envs=model.n_envs,
        critic_phase_width=PHASE_WIDTH,
    )
    setattr(model, CHECKPOINT_ATTRIBUTE, spec.record())
    model._last_obs = None
    model._last_original_obs = None


def rephase_critic(model: Any, spec: CriticPhaseSpec) -> dict[str, Any]:
    """The warm start into a stage that declares *spec*'s phase from a checkpoint whose critic reads another or none.

    A parent whose critic reads another phase (another settle step or discount: the T. rex hold's (200, 0.98) into its
    locomote stage's (200, 0.995) or recover stage's (140, 0.98)) loses its phase columns (:func:`drop_critic_phase`);
    then the critic gains *spec*'s, exactly zero (:func:`add_critic_phase`).  Either way the child's critic starts
    out reading no phase, as a fresh model's does, and the actor is bitwise unchanged.  A parent whose critic already
    reads *spec*'s phase is not re-phased: ``train_base`` loads it as it is, and the phase continues.

    Returns the JSON report ``train_base`` records as ``run.critic_phase_rephased`` and in the child's task lineage
    under ``rephased_critic_phase``: the schema, the parent's phase record (``None`` for a stock parent), the
    :func:`drop_critic_phase` report (``None`` when nothing was dropped), the stage's record, the widened parameter
    and the new columns.
    """
    recorded = getattr(model, "__dict__", {}).get(CHECKPOINT_ATTRIBUTE)
    source = dict(recorded) if recorded is not None else None
    if source is not None and model_critic_phase(model) == spec and dict(source) == spec.record():
        raise CriticPhaseError(f"the checkpoint's critic already reads {spec.record()!r}: nothing to re-phase")
    dropped = drop_critic_phase(model) if source is not None else None
    add_critic_phase(model, spec)
    obs_dim = int(model.observation_space.shape[0])
    return {
        "schema": REPHASE_SCHEMA,
        "source": source,
        "dropped": dropped,
        "phase": spec.record(),
        "parameter": DROP_PARAMETER,
        "columns": list(range(obs_dim, obs_dim + PHASE_WIDTH)),
    }

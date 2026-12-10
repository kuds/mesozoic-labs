"""The gain penalty and home pull (environments/shared/gain_penalty.py, gain_penalty_ppo.py): the copied PPO.train,
bitwise equality with stock PPO when both coefficients are 0, the minibatch loss term by term, what the two terms
reach, the dedicated probe-vector generator and its device, the printed lines, stock checkpoints with the record, the
[ppo] keys and their refusals, and the train_base wiring (fresh, resumed and warm-started models, refusals before
anything is written, the off path).  Needs stable-baselines3 (the SB3 job)."""

from __future__ import annotations

import json
import logging
import math
import os
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import gymnasium as gym
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("stable_baselines3")

from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.monitor import Monitor  # noqa: E402
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize  # noqa: E402

from environments.shared import gain_penalty as GP  # noqa: E402
from environments.shared import gain_penalty_ppo as GPP  # noqa: E402
from environments.shared import mirror_kl_ppo as MK  # noqa: E402

REPOSITORY = Path(__file__).resolve().parents[3]
OBS_DIM, ACT_DIM = 9, 4
#: The selected recipe of the Triceratops robot's hold stage (docs/TRICERATOPS_ROBOT_PORT_2026_11.md).
RECIPE = GP.GainPenaltyConfig(coef=8.0, home_coef=80.0)


class ToyEnv(gym.Env):
    """Random dynamics, Box spaces, 50-step episodes; the reward pays a state-dependent action."""

    observation_space = gym.spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)
    action_space = gym.spaces.Box(-1.0, 1.0, (ACT_DIM,), np.float32)

    def __init__(self):
        self.t = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return self.np_random.normal(0.3, 1.5, OBS_DIM).astype(np.float32), {}

    def step(self, action):
        self.t += 1
        obs = self.np_random.normal(0.3, 1.5, OBS_DIM).astype(np.float32)
        reward = float(-np.sum(np.square(action)) + obs[3] * action[1] - 0.1 * obs[7])
        return obs, reward, False, self.t >= 50, {}


class DiscreteToyEnv(ToyEnv):
    action_space: Any = gym.spaces.Discrete(3)

    def step(self, action):
        return super().step(np.zeros(ACT_DIM, dtype=np.float32))


def _venv(seed: int, env_class: type = ToyEnv) -> VecNormalize:
    venv = VecNormalize(DummyVecEnv([lambda: Monitor(env_class()) for _ in range(2)]), gamma=0.98)
    venv.seed(seed)
    return venv


_PPO_KWARGS: dict[str, Any] = {
    "n_steps": 64,
    "batch_size": 32,
    "n_epochs": 2,
    "learning_rate": 3e-4,
    "target_kl": None,
    "policy_kwargs": {"net_arch": [32, 32], "log_std_init": -1.6},
    "device": "cpu",
}


def _make(seed: int = 3, **overrides: Any) -> PPO:
    return PPO("MlpPolicy", _venv(seed), seed=seed, **{**_PPO_KWARGS, **overrides})


def _parameters(model) -> dict[str, np.ndarray]:
    return {key: value.detach().cpu().numpy().copy() for key, value in model.policy.state_dict().items()}


def _adam(model) -> dict:
    state = model.policy.optimizer.state_dict()["state"]
    return {
        key: {
            name: np.asarray(value[name].cpu() if torch.is_tensor(value[name]) else value[name]).copy()
            for name in value
        }
        for key, value in state.items()
    }


def _same(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(np.array_equal(a[key], b[key]) for key in a)


def _same_adam(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(_same(a[key], b[key]) for key in a)


# ---------------------------------------------------------------------------------------------------- the copy
def test_train_is_stock_ppo_train_plus_three_marked_lines():
    MK.check_sb3_pin()
    assert MK.stock_ppo_train_sha256() == MK.SB3_PPO_TRAIN_SHA256
    diff = GPP.train_source_diff()
    assert diff["removed"] == []
    assert len(diff["added"]) == 3 and all(GPP.GAIN_MARKER in line for line in diff["added"])
    assert [line.strip().split(" = ")[0].split("(")[0] for line in diff["added"]] == [
        "gain",
        "loss",
        "self._gain_end_update",
    ]


def test_with_both_coefficients_zero_it_trains_bitwise_as_stock_ppo():
    """Both coefficients 0: GainPenaltyPPO.train equals stock PPO.train in every parameter and Adam moment after
    eight updates, and leaves the global torch stream where stock PPO leaves it."""
    stock = _make(seed=13)  # each model is built (SB3 reseeds the global RNGs) right before it learns
    stock.learn(total_timesteps=512)
    stock_stream = torch.get_rng_state()
    off = GPP.enable_gain_penalty(_make(seed=13), GP.GainPenaltyConfig(), seed=13, output_dir=None)
    off.learn(total_timesteps=512)
    assert torch.equal(torch.get_rng_state(), stock_stream)
    assert _same(_parameters(stock), _parameters(off))
    assert _same_adam(_adam(stock), _adam(off))
    assert stock.num_timesteps == off.num_timesteps == 512
    assert off.logger.name_to_value["train/gain_penalty_coef"] == 0.0
    assert "train/gain_penalty_P" not in off.logger.name_to_value
    assert "train/home_pull_H" not in off.logger.name_to_value


@pytest.mark.parametrize(
    "config",
    [GP.GainPenaltyConfig(coef=8.0), GP.GainPenaltyConfig(home_coef=80.0), RECIPE],
    ids=["gain", "home", "both"],
)
def test_with_the_coefficients_on_it_differs_and_only_in_the_actor(config):
    """The comparison can fail: either coefficient on, the actor's parameters differ after one update.  One
    minibatch, one Adam step and no effective gradient clip (the clip over the whole update is the one channel through
    which the terms could reach the other parameters): log_std, the value head and the critic's MLP receive stock
    PPO's gradient exactly, so they stay bitwise equal to stock PPO's."""
    kwargs = {"n_epochs": 1, "batch_size": 128, "max_grad_norm": 1e9}
    stock = _make(seed=13, **kwargs)
    stock.learn(total_timesteps=128)
    on = GPP.enable_gain_penalty(_make(seed=13, **kwargs), config, seed=13, output_dir=None)
    on.learn(total_timesteps=128)
    a, b = _parameters(stock), _parameters(on)
    differing = sorted(key for key in a if not np.array_equal(a[key], b[key]))
    assert differing and all(key.startswith(("mlp_extractor.policy_net.", "action_net.")) for key in differing)
    if config.home_coef == 0.0:
        # P does not depend on the action head's bias (mu = W h(s) + b), so its Adam moment is stock's.
        assert "action_net.bias" not in differing


# ---------------------------------------------------------------------------------------------------- the terms
def _policy():
    return _make(seed=0).policy


def test_the_penalty_and_the_pull_reach_only_the_actor():
    policy = _policy()
    obs = torch.tensor(np.random.default_rng(2).normal(size=(64, OBS_DIM)), dtype=torch.float32)
    generator = torch.Generator().manual_seed(5)
    mu, penalty = GPP.actor_mean_and_gain(policy, obs, generator, with_gain=True)
    assert penalty is not None
    pull = GPP.home_pull(mu)
    names = [name for name, _ in policy.named_parameters()]
    params = [p for _, p in policy.named_parameters()]
    actor = {f"mlp_extractor.policy_net.{suffix}" for suffix in ("0.weight", "0.bias", "2.weight", "2.bias")}
    for term, reached in (
        (penalty, actor | {"action_net.weight"}),
        (pull, actor | {"action_net.weight", "action_net.bias"}),
    ):
        grads = torch.autograd.grad(term, params, retain_graph=True, allow_unused=True)
        nonzero = {name for name, grad in zip(names, grads) if grad is not None and bool(torch.any(grad != 0))}
        assert nonzero == reached
    assert set(names) >= {"log_std", "value_net.weight", "value_net.bias", "mlp_extractor.value_net.0.weight"}
    by_id = {id(p): name for name, p in policy.named_parameters()}
    assert {by_id[id(p)] for p in GPP.actor_parameters(policy)} == actor | {"action_net.weight", "action_net.bias"}


def test_the_hutchinson_estimate_matches_the_jacobian_norm():
    """E_w[P] is the mean squared Frobenius norm of d mu / d s (the exact Jacobian, by autograd)."""
    policy = _policy()
    obs = torch.tensor(np.random.default_rng(3).normal(size=(6, OBS_DIM)), dtype=torch.float32)
    exact = np.mean(
        [
            float(torch.autograd.functional.jacobian(lambda s: GPP.actor_mean(policy, s[None])[0], row).pow(2).sum())
            for row in obs
        ]
    )
    generator = torch.Generator().manual_seed(11)
    draws = [float(GPP.gain_penalty(policy, obs, generator).detach()) for _ in range(4000)]
    assert abs(np.mean(draws) - exact) < 4 * np.std(draws) / math.sqrt(len(draws))
    assert abs(np.mean(draws) - exact) / exact < 0.05


def test_the_probe_generator_leaves_the_global_torch_stream_alone():
    policy = _policy()
    obs = torch.tensor(np.random.default_rng(4).normal(size=(32, OBS_DIM)), dtype=torch.float32)
    torch.manual_seed(0)
    expected = torch.randn(7)
    torch.manual_seed(0)
    generator = torch.Generator().manual_seed(123)
    first = GPP.gain_penalty(policy, obs, generator)
    second = GPP.gain_penalty(policy, obs, generator)
    assert torch.equal(torch.randn(7), expected)
    # A reseeded generator repeats its first draw; the next draw is another.
    again = GPP.gain_penalty(policy, obs, torch.Generator().manual_seed(123))
    assert torch.equal(first, again) and not torch.equal(first, second)
    model = GPP.enable_gain_penalty(_make(), RECIPE, seed=42, output_dir=None)
    assert model._gain_state().generator.initial_seed() == 42 + GP.NOISE_SEED_OFFSET == 7_340_075
    assert model._gain_state().noise_seed == 7_340_075


# ---------------------------------------------------------------------------------------------------- the model
def test_a_checkpoint_is_a_stock_zip_with_the_record(tmp_path):
    from environments.shared.policy_loading import load_sb3_model

    model = GPP.enable_gain_penalty(_make(), RECIPE, seed=3, output_dir=tmp_path / "stage")
    assert type(model) is GPP.GainPenaltyPPO
    model.learn(total_timesteps=128)
    model.save(tmp_path / "gain.zip")
    _make().save(tmp_path / "stock.zip")
    data = json.loads(zipfile.ZipFile(tmp_path / "gain.zip").read("data"))
    stock_keys = set(json.loads(zipfile.ZipFile(tmp_path / "stock.zip").read("data")))
    assert set(data) == stock_keys | {GP.CHECKPOINT_ATTRIBUTE}
    record = RECIPE.record(noise_seed=3 + GP.NOISE_SEED_OFFSET)
    assert data[GP.CHECKPOINT_ATTRIBUTE] == record
    assert record["schema"] == "mesozoic.gain-penalty/v1" and (record["coef"], record["home_pull_coef"]) == (8.0, 80.0)
    obs = np.random.default_rng(5).normal(size=(8, OBS_DIM)).astype(np.float32)
    for loaded in (PPO.load(tmp_path / "gain.zip", device="cpu"), load_sb3_model(tmp_path / "gain.zip", device="cpu")):
        assert type(loaded) is PPO and "_gain" not in vars(loaded)
        assert getattr(loaded, GP.CHECKPOINT_ATTRIBUTE) == record
        np.testing.assert_array_equal(
            loaded.predict(obs, deterministic=True)[0], model.predict(obs, deterministic=True)[0]
        )
    sidecar_text = (tmp_path / "stage" / GP.SIDECAR_FILENAME).read_text()
    sidecar = json.loads(sidecar_text)
    assert {key: sidecar[key] for key in record} == record
    assert sidecar["penalised_parameters"] == sidecar["home_pull_parameters"]
    assert sidecar["penalised_parameters"][-2:] == ["action_net.weight", "action_net.bias"]
    assert sidecar["features_extractor"] == "FlattenExtractor"
    assert "sandbox" not in sidecar_text.lower() and "probe_updates" not in sidecar_text
    assert not [path.name for path in (tmp_path / "stage").iterdir() if path.name.endswith(".tmp")]


def test_the_ppo_keys_parse_and_refuse():
    assert GP.declared_gain_penalty(None) is None and GP.declared_gain_penalty({}) is None
    table: dict[str, Any] = {"learning_rate": 3e-4}
    assert GP.pop_gain_penalty_config(table) is None and table == {"learning_rate": 3e-4}
    table = {"learning_rate": 3e-4, "gain_penalty_coef": 8.0, "home_pull_coef": 80.0}
    assert GP.declared_gain_penalty(table) == RECIPE and set(table) == {"learning_rate", *GP.GAIN_PENALTY_KEYS}
    assert GP.pop_gain_penalty_config(table) == RECIPE and table == {"learning_rate": 3e-4}
    # Either key engages it, the other defaulting to 0; an int is accepted and stored as a float.
    alone = {"home_pull_coef": 80}
    config = GP.pop_gain_penalty_config(alone)
    assert config == GP.GainPenaltyConfig(coef=0.0, home_coef=80.0) and alone == {}
    assert type(config.home_coef) is float and type(config.coef) is float
    assert GP.declared_gain_penalty({"gain_penalty_coef": 0}) == GP.GainPenaltyConfig()
    for key in GP.GAIN_PENALTY_KEYS:
        for bad in (True, False, -1.0, -1e-12, float("nan"), float("inf"), float("-inf"), "8.0", None, [8.0]):
            with pytest.raises(GP.GainPenaltyError, match=f"{key} must be a finite number >= 0"):
                GP.declared_gain_penalty({key: bad})
            refused = {key: bad, "learning_rate": 1e-3}
            with pytest.raises(GP.GainPenaltyError):
                GP.pop_gain_penalty_config(refused)
    with pytest.raises(GP.GainPenaltyError):
        GP.GainPenaltyConfig(coef=-1.0)


def test_the_mismatch_compares_the_two_coefficients_both_ways():
    record = RECIPE.record(noise_seed=7_340_075)
    assert GP.gain_penalty_mismatch(None, None) is None
    assert GP.gain_penalty_mismatch(record, RECIPE) is None
    assert GP.gain_penalty_mismatch({**record, "noise_seed": 1, "schema": "x"}, RECIPE) is None
    assert "declares no" in str(GP.gain_penalty_mismatch(record, None))
    assert "records none" in str(GP.gain_penalty_mismatch(None, RECIPE))
    assert "80.0" in str(GP.gain_penalty_mismatch(record, GP.GainPenaltyConfig(coef=8.0, home_coef=40.0)))
    assert GP.gain_penalty_mismatch({**record, "coef": True}, RECIPE) is not None
    assert GP.gain_penalty_mismatch({**record, "coef": "8.0"}, RECIPE) is not None
    assert GP.gain_penalty_mismatch("not a record", RECIPE) is not None


class _LinearExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space: gym.spaces.Box):
        super().__init__(observation_space, features_dim=8)
        self.linear = torch.nn.Linear(int(observation_space.shape[0]), 8)

    def forward(self, observations):
        return self.linear(observations)


def test_enable_refuses_what_it_cannot_penalise(monkeypatch):
    from stable_baselines3 import A2C

    with pytest.raises(GP.GainPenaltyError, match="stock PPO"):
        GPP.enable_gain_penalty(A2C("MlpPolicy", _venv(0), device="cpu"), RECIPE, seed=0, output_dir=None)
    with pytest.raises(GP.GainPenaltyError, match="Gaussian"):
        GPP.enable_gain_penalty(PPO("MlpPolicy", _venv(0), use_sde=True, device="cpu"), RECIPE, seed=0, output_dir=None)
    with pytest.raises(GP.GainPenaltyError, match="Box"):
        GPP.enable_gain_penalty(
            PPO("MlpPolicy", _venv(0, DiscreteToyEnv), device="cpu"), RECIPE, seed=0, output_dir=None
        )
    shared = PPO("MlpPolicy", _venv(0), device="cpu", policy_kwargs={"features_extractor_class": _LinearExtractor})
    with pytest.raises(GP.GainPenaltyError, match="features extractor _LinearExtractor has parameters"):
        GPP.enable_gain_penalty(shared, RECIPE, seed=0, output_dir=None)
    assert type(shared) is PPO  # a refused model is left as it was
    monkeypatch.setattr(MK, "stock_ppo_train_sha256", lambda: "0" * 64)
    with pytest.raises(GP.GainPenaltyError, match="GainPenaltyPPO was copied from stable-baselines3 2.9.0") as raised:
        GPP.enable_gain_penalty(_make(), RECIPE, seed=0, output_dir=None)
    assert "MirrorKLPPO" not in str(raised.value) and "PPO.train" in str(raised.value)


def test_a_gain_penalty_ppo_is_made_by_enable_only():
    model = _make()
    model.__class__ = GPP.GainPenaltyPPO
    with pytest.raises(GP.GainPenaltyError, match="enable_gain_penalty"):
        model.learn(total_timesteps=64)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device (the path Colab runs)"),
        ),
    ],
)
def test_one_update_on_the_models_device(device):
    """One update with both terms on, on an explicit device: the generator, the probe vectors and every tensor of
    the two terms follow ``model.device``."""
    model = GPP.enable_gain_penalty(_make(device=device), RECIPE, seed=9, output_dir=None)
    state = model._gain_state()
    assert state.generator.device.type == model.device.type == torch.device(device).type
    model.learn(total_timesteps=128)  # 2 envs x 64 steps: one update
    logged = model.logger.name_to_value
    assert model._n_updates == 2 and state.updates == 1
    assert np.isfinite(logged["train/gain_penalty_P"]) and logged["train/gain_penalty_P"] > 0.0
    assert np.isfinite(logged["train/home_pull_H"]) and logged["train/home_pull_H"] > 0.0
    assert all(np.all(np.isfinite(value)) for value in _parameters(model).values())


def test_the_telemetry_keys_are_recorded(caplog):
    model = GPP.enable_gain_penalty(_make(), RECIPE, seed=9, output_dir=None)
    with caplog.at_level(logging.INFO, logger=GPP.__name__):
        model.learn(total_timesteps=256)
    logged = model.logger.name_to_value
    assert {"train/gain_penalty_coef", "train/home_pull_coef", "train/gain_penalty_P", "train/home_pull_H"} <= set(
        logged
    )
    assert (logged["train/gain_penalty_coef"], logged["train/home_pull_coef"]) == (8.0, 80.0)
    first = [record.getMessage() for record in caplog.records if "first PPO update" in record.getMessage()]
    assert len(first) == 1
    assert first[0].startswith(
        "Gain penalty: first PPO update done at 128 steps: coef 8.0, home_pull_coef 80.0, mean P "
    )
    # Two epochs of four 32-sample minibatches.
    assert ", mean H " in first[0] and first[0].endswith(" over 8 minibatches")
    # The home pull alone computes no P (nothing drawn), and records H.
    home = GPP.enable_gain_penalty(_make(), GP.GainPenaltyConfig(home_coef=80.0), seed=9, output_dir=None)
    home.learn(total_timesteps=128)
    assert "train/gain_penalty_P" not in home.logger.name_to_value
    assert home.logger.name_to_value["train/home_pull_H"] > 0.0
    assert torch.equal(
        home._gain_state().generator.get_state(), torch.Generator().manual_seed(9 + GP.NOISE_SEED_OFFSET).get_state()
    )


@pytest.mark.parametrize(
    "config",
    [RECIPE, GP.GainPenaltyConfig(coef=8.0), GP.GainPenaltyConfig(home_coef=80.0)],
    ids=["both", "gain", "home"],
)
def test_the_minibatch_loss_is_the_stock_loss_plus_coef_p_plus_home_coef_h(config):
    """_gain_loss on a fixed minibatch, its generator seeded s: exactly ``loss + coef * P + home_coef * H``, with P
    from gain_penalty() on a generator seeded s alike and H = mean(mu**2) computed here, independently of the module,
    from SB3's own distribution mean.  Pins the formula of each term and the size of each coefficient."""
    model = GPP.enable_gain_penalty(_make(seed=0), config, seed=0, output_dir=None)
    obs = torch.tensor(np.random.default_rng(6).normal(0.3, 1.5, size=(32, OBS_DIM)), dtype=torch.float32)
    loss = torch.tensor(0.25)
    seed = 1234
    model._gain_state().generator.manual_seed(seed)
    update = model._gain_begin_update()
    got = model._gain_loss(update, SimpleNamespace(observations=obs), torch.tensor(0.0), loss)

    with torch.no_grad():
        mean = model.policy.get_distribution(obs).distribution.mean
    h = (mean**2).mean()
    p = GPP.gain_penalty(model.policy, obs, torch.Generator(device=model.device).manual_seed(seed))
    expected = loss
    if config.coef > 0.0:
        expected = expected + config.coef * p
    if config.home_coef > 0.0:
        expected = expected + config.home_coef * h
    # Each term is large enough against the tolerance that a wrong formula or coefficient cannot hide in it.
    assert float(config.home_coef * h) > 1e-4 or config.home_coef == 0.0
    assert float(config.coef * p.detach()) > 1e-4 or config.coef == 0.0
    torch.testing.assert_close(got.detach(), expected.detach(), rtol=1e-6, atol=1e-9)
    assert update["H"] == [pytest.approx(float(h), rel=1e-6)]
    assert update["P"] == ([pytest.approx(float(p.detach()), rel=1e-6)] if config.coef > 0.0 else [])
    # The terms are differentiable (they train the actor).
    assert got.requires_grad


def test_the_probe_generator_is_built_on_the_models_device(monkeypatch):
    """enable_gain_penalty asks torch.Generator for ``model.device`` and gets a generator on it.  Checked on a CPU
    model and on one that reports CUDA (only the generator reads ``model.device`` there): where this torch has no CUDA
    the constructor refuses the device, which is what it should do, and the spy hands back a CPU stand-in so enabling
    goes on; a constructor that ignored the device would return a CPU generator for CUDA and fail here."""
    models = {"cpu": _make(), "cuda": _make()}
    build = GPP.th.Generator
    asked: list[tuple[Any, Any]] = []

    def spy(*args: Any, **kwargs: Any) -> Any:
        requested = kwargs.get("device", args[0] if args else None)
        try:
            generator = build(*args, **kwargs)
        except RuntimeError:  # this torch build has no such device
            asked.append((requested, None))
            return build(device="cpu")
        asked.append((requested, generator.device))
        return generator

    monkeypatch.setattr(GPP.th, "Generator", spy)
    for device, model in models.items():
        model.device = torch.device(device)
        GPP.enable_gain_penalty(model, RECIPE, seed=9, output_dir=None)
        requested, built = asked[-1]
        assert requested == model.device
        assert built is None or built == model.device
        if device == "cpu":
            assert built == torch.device("cpu") and model._gain_state().generator.device == model.device
        assert model._gain_state().generator.initial_seed() == 9 + GP.NOISE_SEED_OFFSET
    assert len(asked) == 2


def test_the_enable_and_first_update_lines_are_printed(capsys):
    """Both lines reach stdout, not only the log: a notebook that configures no logging drops INFO records."""
    model = GPP.enable_gain_penalty(_make(), RECIPE, seed=9, output_dir=None)
    enabled = [line for line in capsys.readouterr().out.splitlines() if line.startswith("Gain penalty")]
    assert len(enabled) == 1
    assert enabled[0].startswith("Gain penalty / home pull: {")
    assert "'coef': 8.0" in enabled[0] and "'home_pull_coef': 80.0" in enabled[0]
    assert enabled[0].endswith("'action_net.weight', 'action_net.bias']")
    model.learn(total_timesteps=256)  # two updates: the line is printed once
    printed = [line for line in capsys.readouterr().out.splitlines() if line.startswith("Gain penalty")]
    assert len(printed) == 1
    assert printed[0].startswith(
        "Gain penalty: first PPO update done at 128 steps: coef 8.0, home_pull_coef 80.0, mean P "
    )
    assert ", mean H " in printed[0] and printed[0].endswith(" over 8 minibatches")


# ---------------------------------------------------------------------------------------------------- train_base
def _create(load_path=None, gain=None, mode="resume_same_stage", seed=3):
    from environments.shared.policy_loading import _ensure_sb3
    from environments.shared.train_base import _create_or_load_model

    return _create_or_load_model(
        _ensure_sb3(), "ppo", dict(_PPO_KWARGS), _venv(seed), load_path, task_load_mode=mode, gain_penalty=gain
    )


def test_the_trainer_enables_it_on_fresh_and_resumed_models_and_drops_it_on_a_warm_start(tmp_path):
    from environments.shared.train_base import _enable_gain_penalty

    stock = _create()
    assert type(stock) is PPO and GP.CHECKPOINT_ATTRIBUTE not in vars(stock)
    assert _enable_gain_penalty(stock, None, seed=3, log_path=tmp_path / "off") is stock
    assert not (tmp_path / "off").exists()
    fresh = _enable_gain_penalty(_create(gain=RECIPE), RECIPE, seed=3, log_path=tmp_path / "fresh")
    assert type(fresh) is GPP.GainPenaltyPPO
    assert getattr(fresh, GP.CHECKPOINT_ATTRIBUTE) == RECIPE.record(noise_seed=3 + GP.NOISE_SEED_OFFSET)
    assert (tmp_path / "fresh" / GP.SIDECAR_FILENAME).is_file()
    fresh.learn(total_timesteps=128)
    fresh.save(tmp_path / "gain.zip")
    stock.save(tmp_path / "stock.zip")
    # A same-stage resume loads stock PPO with the record, and the trainer re-enables it.
    loaded = _create(str(tmp_path / "gain.zip"), gain=RECIPE)
    assert type(loaded) is PPO and getattr(loaded, GP.CHECKPOINT_ATTRIBUTE)["coef"] == 8.0
    resumed = _enable_gain_penalty(loaded, RECIPE, seed=3, log_path=tmp_path / "resumed")
    assert type(resumed) is GPP.GainPenaltyPPO and resumed._gain_state().updates == 0
    resumed.learn(total_timesteps=128, reset_num_timesteps=False)
    assert resumed._gain_state().updates == 1
    # A warm start into a stage that declares no key: stock PPO, the parent's record dropped.
    child = _create(str(tmp_path / "gain.zip"), mode="initialize_next_stage")
    assert type(child) is PPO and GP.CHECKPOINT_ATTRIBUTE not in vars(child)
    child.save(tmp_path / "child.zip")
    assert GP.CHECKPOINT_ATTRIBUTE not in json.loads(zipfile.ZipFile(tmp_path / "child.zip").read("data"))
    # A warm start into a stage that declares other coefficients takes the stage's.
    other = GP.GainPenaltyConfig(coef=1.0)
    warm = _enable_gain_penalty(
        _create(str(tmp_path / "gain.zip"), gain=other, mode="initialize_next_stage"), other, seed=4, log_path=tmp_path
    )
    assert getattr(warm, GP.CHECKPOINT_ATTRIBUTE) == other.record(noise_seed=4 + GP.NOISE_SEED_OFFSET)


def test_a_same_stage_resume_refuses_a_checkpoint_whose_coefficients_differ(tmp_path):
    GPP.enable_gain_penalty(_make(), RECIPE, seed=3, output_dir=None).save(tmp_path / "gain.zip")
    _make().save(tmp_path / "stock.zip")
    with pytest.raises(GP.GainPenaltyError, match="refusing to resume .*declares no"):
        _create(str(tmp_path / "gain.zip"))
    with pytest.raises(GP.GainPenaltyError, match="refusing to resume .*records none"):
        _create(str(tmp_path / "stock.zip"), gain=RECIPE)
    with pytest.raises(GP.GainPenaltyError, match="home_pull_coef 40.0"):
        _create(str(tmp_path / "gain.zip"), gain=GP.GainPenaltyConfig(coef=8.0, home_coef=40.0))
    with pytest.raises(GP.GainPenaltyError, match="gain_penalty_coef 4.0"):
        _create(str(tmp_path / "gain.zip"), gain=GP.GainPenaltyConfig(coef=4.0, home_coef=80.0))
    assert type(_create(str(tmp_path / "gain.zip"), gain=RECIPE)) is PPO
    assert type(_create(str(tmp_path / "stock.zip"))) is PPO


# ---------------------------------------------------------------------------------------------------- train()
ROBOT_SPECIES, ROBOT_EMBODIMENT = "triceratops_horridus", "robot"


def _robot_configs(**ppo: Any) -> dict:
    """The robot's committed stages with a tiny hold [ppo] (64-step updates, one epoch, a small net) plus *ppo*."""
    from environments.shared.config import load_all_stages
    from environments.shared.species_names import require_model_id

    configs = load_all_stages(require_model_id(ROBOT_SPECIES, ROBOT_EMBODIMENT))
    table = configs[1]["ppo_kwargs"]
    for key in GP.GAIN_PENALTY_KEYS:
        table.pop(key, None)
    table.update(n_steps=64, batch_size=64, n_epochs=1, policy_kwargs={"net_arch": [16, 16], "log_std_init": -1.6})
    table.update(ppo)
    return configs


def _robot_train(configs: dict, output_dir: Path, timesteps: int, **kwargs: Any):
    from environments.shared import train_base
    from environments.shared.species_names import require_model_id
    from environments.shared.species_registry import get_species_config

    torch.set_num_threads(1)
    return train_base.train(
        get_species_config(require_model_id(ROBOT_SPECIES, ROBOT_EMBODIMENT)),
        configs,
        kwargs.pop("stage", 1),
        timesteps,
        n_envs=1,
        seed=kwargs.pop("seed", 7),
        eval_freq=10**9,
        save_freq=64,
        verbose=0,
        algorithm="ppo",
        output_dir=str(output_dir),
        report_metrics=False,
        save_on_interrupt=False,
        use_tensorboard=False,
        **kwargs,
    )


def _listing(root: Path) -> list[tuple[str, int, int]]:
    return sorted((str(p.relative_to(root)), p.stat().st_size, p.stat().st_mtime_ns) for p in root.rglob("*"))


def test_train_enables_it_resumes_it_and_refuses_a_resume_that_changes_it(tmp_path, caplog):
    """Through train() and _train_stage_body on the robot's hold stage: a fresh stage with the keys trains a
    GainPenaltyPPO and records the keys, the sidecar and the checkpoint attribute; a same-stage resume of its
    periodic pair re-enables it; a resume whose table drops or changes a coefficient is refused writing nothing."""
    from environments.shared.config import ResumeRefusedError
    from environments.shared.curriculum import newest_intact_periodic_pair

    stage_dir = tmp_path / "01_hold"
    keys = {"gain_penalty_coef": 8.0, "home_pull_coef": 80.0}
    with caplog.at_level(logging.INFO, logger=GPP.__name__):
        model = _robot_train(_robot_configs(**keys), stage_dir, 128)
    assert type(model) is GPP.GainPenaltyPPO
    recorded = json.loads((stage_dir / "stage_config.json").read_text())
    assert {key: recorded["hyperparameters"][key] for key in keys} == keys
    record = RECIPE.record(noise_seed=7 + GP.NOISE_SEED_OFFSET)
    assert json.loads((stage_dir / GP.SIDECAR_FILENAME).read_text())["noise_seed"] == record["noise_seed"]
    final = json.loads(zipfile.ZipFile(stage_dir / "models" / "stage1_final.zip").read("data"))
    assert final[GP.CHECKPOINT_ATTRIBUTE] == record
    assert any(
        "first PPO update done at 64 steps: coef 8.0, home_pull_coef 80.0" in r.getMessage() for r in caplog.records
    )

    models = stage_dir / "models"
    for name in ("stage1_final.zip", "stage1_final_vecnorm.pkl", "stage1_128_steps.zip"):
        (models / name).unlink()
    (models / "stage1_vecnormalize_128_steps.pkl").unlink()
    (models / "handoff_choice.json").unlink(missing_ok=True)
    (steps, checkpoint, vecnorm), _ = newest_intact_periodic_pair(models, "stage1")
    assert steps == 64
    resume = {"load_path": str(checkpoint), "vecnorm_path": str(vecnorm), "task_load_mode": "resume_same_stage"}
    before = _listing(stage_dir)
    for changed in ({}, {"gain_penalty_coef": 8.0, "home_pull_coef": 40.0}):
        with pytest.raises(ResumeRefusedError):
            _robot_train(_robot_configs(**changed), stage_dir, 64, **resume)
        assert _listing(stage_dir) == before
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=GPP.__name__):
        resumed = _robot_train(_robot_configs(**keys), stage_dir, 64, **resume)
    assert type(resumed) is GPP.GainPenaltyPPO and resumed.num_timesteps == 128
    assert any("first PPO update done at 128 steps: coef 8.0" in r.getMessage() for r in caplog.records)
    final = json.loads(zipfile.ZipFile(models / "stage1_final.zip").read("data"))
    assert final[GP.CHECKPOINT_ATTRIBUTE] == record
    assert len(json.loads((stage_dir / "stage_config.json").read_text())["run"]["resume_sessions"]) == 1


@pytest.mark.parametrize(
    "ppo",
    [
        {"gain_penalty_coef": 8.0, "symmetry": "none"},
        {"home_pull_coef": 80.0, "symmetry": "mirror_kl", "symmetry_kappa": 0.3},
        {"gain_penalty_coef": 8.0, "home_pull_coef": 80.0, "critic_phase": True},
        {"gain_penalty_coef": -8.0},
        {"home_pull_coef": float("nan")},
        {"gain_penalty_coef": "8.0"},
        {"home_pull_coef": True},
    ],
    ids=["symmetry-none", "symmetry", "critic-phase", "negative", "nan", "string", "bool"],
)
def test_invalid_keys_or_combinations_are_refused_before_anything_is_written(ppo, tmp_path):
    from environments.shared.species_names import require_model_id
    from environments.shared.species_registry import get_species_config
    from environments.shared.train_base import train_curriculum

    with pytest.raises(GP.GainPenaltyError):
        _robot_train(_robot_configs(**ppo), tmp_path / "run" / "01_hold", 64)
    assert not (tmp_path / "run").exists()
    with pytest.raises(GP.GainPenaltyError):
        train_curriculum(
            get_species_config(require_model_id(ROBOT_SPECIES, ROBOT_EMBODIMENT)),
            _robot_configs(**ppo),
            n_envs=1,
            output_dir=str(tmp_path / "curriculum"),
            target="hold",
        )
    assert not (tmp_path / "curriculum").exists()


def test_a_changed_sb3_is_refused_naming_gain_penalty_ppo_before_anything_is_written(monkeypatch, tmp_path):
    """train() checks the SB3 source pin before the stage directory or stage_config.json exists, and the refusal
    names GainPenaltyPPO (not MirrorKLPPO, whose digests it shares)."""
    monkeypatch.setattr(MK, "stock_ppo_train_sha256", lambda: "0" * 64)
    with pytest.raises(GP.GainPenaltyError, match="stage 1: GainPenaltyPPO was copied from") as raised:
        _robot_train(_robot_configs(gain_penalty_coef=8.0, home_pull_coef=80.0), tmp_path / "run" / "01_hold", 64)
    assert "MirrorKLPPO" not in str(raised.value) and "Nothing was written" in str(raised.value)
    assert not (tmp_path / "run").exists()
    # Without the keys the pin is not the gain penalty's to check: under the same changed SB3 the pre-write check
    # passes a stage that declares none.
    from environments.shared import train_base

    stock = _robot_configs()[1]
    assert GP.declared_gain_penalty(stock["ppo_kwargs"]) is None
    train_base._refuse_gain_penalty_before_writing(
        stock, stage=1, algorithm="ppo", load_path=None, task_load_mode="resume_same_stage"
    )


def test_the_curriculum_refuses_a_changed_sb3_before_anything_is_written(monkeypatch, tmp_path):
    """train_curriculum checks the SB3 source pin in its preflight, for every chain node that declares a key, before
    the run directory exists, as train() does for its one node."""
    from environments.shared.species_names import require_model_id
    from environments.shared.species_registry import get_species_config
    from environments.shared.train_base import train_curriculum

    monkeypatch.setattr(MK, "stock_ppo_train_sha256", lambda: "0" * 64)
    with pytest.raises(GP.GainPenaltyError, match="GainPenaltyPPO was copied from") as raised:
        train_curriculum(
            get_species_config(require_model_id(ROBOT_SPECIES, ROBOT_EMBODIMENT)),
            _robot_configs(gain_penalty_coef=8.0, home_pull_coef=80.0),
            n_envs=1,
            output_dir=str(tmp_path / "curriculum"),
            target="hold",
        )
    assert "MirrorKLPPO" not in str(raised.value) and "Nothing was written" in str(raised.value)
    assert not (tmp_path / "curriculum").exists()


def _without_record(source: Path, target: Path) -> None:
    """A copy of the checkpoint *source* whose archive records no gain penalty (a stock run's)."""
    with zipfile.ZipFile(source) as archive, zipfile.ZipFile(target, "w") as copy:
        for item in archive.infolist():
            payload = archive.read(item.filename)
            if item.filename == "data":
                data = json.loads(payload)
                del data[GP.CHECKPOINT_ATTRIBUTE]
                payload = json.dumps(data).encode()
            copy.writestr(item, payload)


def test_train_refuses_a_mismatched_resume_into_a_fresh_directory_writing_nothing(tmp_path):
    """A same-stage resume into a fresh output directory has no stage record for the recipe digest to compare:
    train() reads the checkpoint's mesozoic_gain_penalty and refuses a mismatch with the declared keys, both ways,
    before the directory exists."""
    from environments.shared.curriculum import newest_intact_periodic_pair

    keys = {"gain_penalty_coef": 8.0, "home_pull_coef": 80.0}
    source = tmp_path / "source" / "01_hold"
    _robot_train(_robot_configs(**keys), source, 64)
    (steps, checkpoint, vecnorm), _ = newest_intact_periodic_pair(source / "models", "stage1")
    assert steps == 64
    stock = tmp_path / "stock_64_steps.zip"
    _without_record(checkpoint, stock)
    before = _listing(source)
    cases = [
        (checkpoint, {"gain_penalty_coef": 4.0, "home_pull_coef": 80.0}, "records gain_penalty_coef 8.0"),
        (checkpoint, {}, "declares no"),
        (stock, keys, "records none"),
    ]
    for number, (load, declared, reason) in enumerate(cases):
        fresh = tmp_path / f"fresh{number}"
        with pytest.raises(GP.GainPenaltyError, match=f"stage 1: refusing to resume .*{reason}.*Nothing was written"):
            _robot_train(
                _robot_configs(**declared),
                fresh / "01_hold",
                64,
                load_path=str(load),
                vecnorm_path=str(vecnorm),
                task_load_mode="resume_same_stage",
            )
        assert not fresh.exists()
    assert _listing(source) == before


def test_the_early_refusal_reads_the_ppo_table_under_ppo_only():
    from environments.shared.train_base import _refuse_invalid_gain_penalty

    ok = {"ppo_kwargs": {"gain_penalty_coef": 8.0, "home_pull_coef": 80.0, "critic_phase": False}}
    _refuse_invalid_gain_penalty(ok, stage="hold", algorithm="ppo")
    _refuse_invalid_gain_penalty({"ppo_kwargs": {"gain_penalty_coef": -1.0}}, stage="hold", algorithm="sac")
    _refuse_invalid_gain_penalty({}, stage="hold", algorithm="ppo")
    with pytest.raises(GP.GainPenaltyError, match="stage hold: .*critic_phase"):
        _refuse_invalid_gain_penalty(
            {"ppo_kwargs": {"home_pull_coef": 1.0, "critic_phase": True}}, stage="hold", algorithm="ppo"
        )


#: The hold's committed PPO recipe digest (configs/triceratops_horridus/robot/hold.toml, with the two keys).
HOLD_PPO_RECIPE_SHA256 = "sha256:5f6951b8c8d728290899327ba83cfdb857226a3eff299f75b845615002ff38a2"


def test_one_update_of_the_committed_hold_trains_the_recipe_it_records(tmp_path):
    """train() on the robot's committed hold [ppo] table, unmodified (8.0 and 80.0, n_steps 1024, the full net), for
    one PPO update at the notebook's 4 environments: the model is a GainPenaltyPPO, stage_config.json records the
    recipe digest the digest snapshot pins, and the sidecar and the checkpoint record the committed coefficients."""
    from environments.shared import train_base
    from environments.shared.config import load_all_stages
    from environments.shared.species_names import require_model_id
    from environments.shared.species_registry import get_species_config

    model_id = require_model_id(ROBOT_SPECIES, ROBOT_EMBODIMENT)
    configs = load_all_stages(model_id)
    assert GP.declared_gain_penalty(configs[1]["ppo_kwargs"]) == RECIPE
    torch.set_num_threads(1)
    stage_dir = tmp_path / "01_hold"
    model = train_base.train(
        get_species_config(model_id),
        configs,
        1,
        configs[1]["ppo_kwargs"]["n_steps"] * 4,
        n_envs=4,
        seed=45,
        eval_freq=10**9,
        save_freq=10**9,
        verbose=0,
        algorithm="ppo",
        output_dir=str(stage_dir),
        report_metrics=False,
        save_on_interrupt=False,
        use_tensorboard=False,
    )
    assert type(model) is GPP.GainPenaltyPPO
    recorded = json.loads((stage_dir / "stage_config.json").read_text(encoding="utf-8"))
    assert recorded["run"]["hyperparameters_sha256"] == HOLD_PPO_RECIPE_SHA256
    sidecar = json.loads((stage_dir / "gain_penalty.json").read_text(encoding="utf-8"))
    assert (sidecar["schema"], sidecar["coef"], sidecar["home_pull_coef"]) == ("mesozoic.gain-penalty/v1", 8.0, 80.0)
    data = json.loads(zipfile.ZipFile(stage_dir / "models" / "stage1_final.zip").read("data"))
    assert (data[GP.CHECKPOINT_ATTRIBUTE]["coef"], data[GP.CHECKPOINT_ATTRIBUTE]["home_pull_coef"]) == (8.0, 80.0)


#: Run in a fresh interpreter: the robot's committed hold stage, its [ppo] keys removed, trained 128 steps through
#: train(); reports whether the gain-penalty SB3 module was ever imported and what the stage recorded.
OFF_PATH_SCRIPT = r"""
import json, sys, zipfile
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import torch
torch.set_num_threads(1)
from environments.shared import train_base
from environments.shared.config import load_all_stages
from environments.shared.species_names import require_model_id
from environments.shared.species_registry import get_species_config
model_id = require_model_id("triceratops_horridus", "robot")
configs = load_all_stages(model_id)
table = configs[1]["ppo_kwargs"]
for key in ("gain_penalty_coef", "home_pull_coef"):
    table.pop(key, None)
table.update(n_steps=64, batch_size=64, n_epochs=1, policy_kwargs={"net_arch": [16, 16], "log_std_init": -1.6})
out = Path(sys.argv[2])
model = train_base.train(get_species_config(model_id), configs, 1, 128, n_envs=1, seed=7, eval_freq=10**9,
    save_freq=64, verbose=0, algorithm="ppo", output_dir=str(out), report_metrics=False, save_on_interrupt=False,
    use_tensorboard=False)
recorded = json.loads((out / "stage_config.json").read_text())
data = json.loads(zipfile.ZipFile(out / "models" / "stage1_final.zip").read("data"))
print(json.dumps({
    "imported": sorted(name for name in sys.modules if "gain_penalty" in name),
    "model": type(model).__module__ + "." + type(model).__qualname__,
    "hyperparameters": sorted(recorded["hyperparameters"]),
    "files": sorted(p.name for p in out.iterdir()),
    "archive": sorted(data),
}))
"""


def test_the_off_path_never_imports_the_module_and_builds_stock_ppo(tmp_path):
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    completed = subprocess.run(
        [sys.executable, "-I", "-B", "-c", OFF_PATH_SCRIPT, str(REPOSITORY), str(tmp_path / "01_hold")],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout[-4000:] + completed.stderr[-4000:]
    result = json.loads(completed.stdout.strip().splitlines()[-1])
    # train_base imports the torch-free spec module, never the SB3 one.
    assert result["imported"] == ["environments.shared.gain_penalty"]
    assert result["model"] == "stable_baselines3.ppo.ppo.PPO"
    assert not set(GP.GAIN_PENALTY_KEYS) & set(result["hyperparameters"])
    assert GP.SIDECAR_FILENAME not in result["files"] and "stage_config.json" in result["files"]
    assert GP.CHECKPOINT_ATTRIBUTE not in result["archive"]

"""VecNormalize sidecar resolution in the offline diagnostic report scripts.

All three scripts guessed the sidecar as ``<stem>_vecnorm.pkl``, which can
never match ``CheckpointCallback(save_vecnormalize=True)``'s
``<prefix>_vecnormalize_<steps>_steps.pkl``, so every periodic checkpoint was
silently evaluated on raw observations (review OP7).  ``stance_gate_report``
treats a missing sidecar as fatal; these pin the same posture on its siblings,
behind one explicit ``--allow-unnormalized`` escape hatch.

The resolution and the checkpoint load now live once, in
:mod:`environments.shared.policy_loading`; the wiring tests pin that each
script still calls the loader fail-closed and turns its refusal into a clean
exit rather than a traceback.
"""

from __future__ import annotations

import inspect
import json
import zipfile

import pytest

from environments.shared import policy_loading
from environments.shared.plant_contract import attach_plant_identity
from environments.shared.policy_loading import PolicyLoadError, load_sb3_checkpoint, resolve_vecnorm_path
from environments.shared.scripts import (
    action_bound_report,
    joint_excursion_report,
    observation_ablation_report,
)

from .reporting_helpers import make_plant_identity, stub_report_policy

SCRIPTS = pytest.mark.parametrize(
    "script",
    [joint_excursion_report, action_bound_report, observation_ablation_report],
    ids=lambda module: module.__name__.rsplit(".", 1)[-1],
)


@pytest.mark.parametrize(
    "metadata,expected",
    [({"clip_range": 0.2, "n_epochs": 1}, "PPO"), ({"target_entropy": -12, "replay_buffer_class": {}}, "SAC")],
)
def test_report_loader_identifies_the_saved_algorithm(metadata, expected, tmp_path):
    sb3 = pytest.importorskip("stable_baselines3")
    path = tmp_path / "robust_best_model.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("data", json.dumps(metadata))
    assert policy_loading._checkpoint_algorithm(str(path)) is getattr(sb3, expected)
    assert policy_loading._checkpoint_algorithm(str(path.with_suffix(""))) is getattr(sb3, expected)


@pytest.mark.parametrize(
    "metadata", [{}, {"clip_range": 0.2, "n_epochs": 1, "target_entropy": -12, "replay_buffer_class": {}}]
)
def test_report_loader_rejects_unknown_or_ambiguous_algorithm(metadata, tmp_path):
    path = tmp_path / "checkpoint.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("data", json.dumps(metadata))
    with pytest.raises(PolicyLoadError, match="exactly one supported algorithm"):
        policy_loading._checkpoint_algorithm(str(path))


def test_periodic_checkpoint_resolves_to_the_vecnormalize_sidecar(tmp_path):
    sidecar = tmp_path / "stage1_vecnormalize_500000_steps.pkl"
    sidecar.touch()
    model = tmp_path / "stage1_500000_steps.zip"
    assert resolve_vecnorm_path(str(model), None, False) == str(sidecar)


def test_curated_checkpoint_still_resolves(tmp_path):
    sidecar = tmp_path / "robust_best_model_vecnorm.pkl"
    sidecar.touch()
    model = tmp_path / "robust_best_model.zip"
    assert resolve_vecnorm_path(str(model), None, False) == str(sidecar)


def test_an_explicit_vecnorm_argument_wins(tmp_path):
    (tmp_path / "stage1_vecnormalize_500000_steps.pkl").touch()
    model = tmp_path / "stage1_500000_steps.zip"
    assert resolve_vecnorm_path(str(model), "/elsewhere/stats.pkl", False) == "/elsewhere/stats.pkl"


def test_missing_sidecar_is_fatal_and_names_the_escape_hatch(tmp_path):
    model = tmp_path / "stage1_500000_steps.zip"
    with pytest.raises(PolicyLoadError) as excinfo:
        resolve_vecnorm_path(str(model), None, False)
    message = str(excinfo.value)
    assert str(model) in message
    assert "--allow-unnormalized" in message
    assert "different policy" in message


def test_allow_unnormalized_returns_none(tmp_path):
    model = tmp_path / "stage1_500000_steps.zip"
    assert resolve_vecnorm_path(str(model), None, True) is None


PLANT = make_plant_identity()


@pytest.fixture
def stub_ppo(monkeypatch):
    return stub_report_policy(monkeypatch, PLANT)


def test_the_loader_is_fail_closed_by_default(stub_ppo, tmp_path):
    model = tmp_path / "stage1_500000_steps.zip"
    with pytest.raises(PolicyLoadError):
        load_sb3_checkpoint(str(model), None, lambda: None, plant_identity=PLANT)
    with pytest.raises(PolicyLoadError):
        load_sb3_checkpoint(str(model), None, lambda: None, plant_identity=PLANT, guess_sidecar=False)


def test_the_loader_runs_unnormalised_only_when_allowed(stub_ppo, tmp_path):
    model = tmp_path / "stage1_500000_steps.zip"
    loaded, normalizer, resolved = load_sb3_checkpoint(
        str(model), None, lambda: None, plant_identity=PLANT, allow_unnormalized=True
    )
    assert isinstance(loaded, stub_ppo)
    assert normalizer is None
    assert resolved is None


def test_the_loader_freezes_the_statistics_it_finds(stub_ppo, monkeypatch, tmp_path):
    from stable_baselines3.common import vec_env as vec_env_module

    class _Normalizer:
        training = True
        norm_reward = True

    sidecar = tmp_path / "stage1_vecnormalize_500000_steps.pkl"
    sidecar.touch()
    attach_plant_identity(_Normalizer, PLANT)
    monkeypatch.setattr(vec_env_module.VecNormalize, "load", staticmethod(lambda path, venv: _Normalizer()))
    monkeypatch.setattr(vec_env_module, "DummyVecEnv", lambda fns: None)

    _, normalizer, resolved = load_sb3_checkpoint(
        str(tmp_path / "stage1_500000_steps.zip"), None, lambda: None, plant_identity=PLANT
    )
    assert resolved == str(sidecar)
    assert normalizer.training is False
    assert normalizer.norm_reward is False


@SCRIPTS
def test_diagnostic_rejects_an_untagged_policy_even_when_unnormalized(script, monkeypatch):
    stub_report_policy(monkeypatch, None)
    argv = ["--species", "tyrannosaurus_rex", "--embodiment", "anatomical", "1"]
    if script is not joint_excursion_report:
        argv.append("--model")
    with pytest.raises(SystemExit, match="has no plant identity"):
        script.main([*argv, "untagged.zip", "--allow-unnormalized"])


@SCRIPTS
def test_the_flag_and_banner_are_wired_into_main(script):
    """The loader is only protection if main() calls it fail-closed and prints the banner."""
    source = inspect.getsource(script.main)
    assert "--allow-unnormalized" in source
    assert "load_sb3_checkpoint(" in source
    assert "allow_unnormalized=args.allow_unnormalized" in source
    # A refusal is a message and an exit status at the CLI, not a traceback.
    assert "except (PolicyLoadError, PlantCompatibilityError)" in source
    assert "raise SystemExit(str(exc))" in source
    assert "UNNORMALIZED_BANNER" in source
    assert script.UNNORMALIZED_BANNER is policy_loading.UNNORMALIZED_BANNER
    assert "UNNORMALIZED EVAL" in script.UNNORMALIZED_BANNER


def test_load_sb3_checkpoint_closes_vec_env_when_vecnorm_load_fails(stub_ppo, monkeypatch, tmp_path):
    from stable_baselines3.common import vec_env as vec_env_module

    closed = {"count": 0}

    class _TrackedVecEnv:
        def close(self):
            closed["count"] += 1

    sidecar = tmp_path / "stage1_vecnormalize_500000_steps.pkl"
    sidecar.touch()
    monkeypatch.setattr(vec_env_module, "DummyVecEnv", lambda fns: _TrackedVecEnv())
    monkeypatch.setattr(
        vec_env_module.VecNormalize,
        "load",
        staticmethod(lambda path, venv: (_ for _ in ()).throw(RuntimeError("corrupt pickle"))),
    )

    with pytest.raises(RuntimeError, match="corrupt pickle"):
        load_sb3_checkpoint(str(tmp_path / "stage1_500000_steps.zip"), None, lambda: None, plant_identity=PLANT)
    assert closed["count"] == 1


def test_action_bound_report_measures_pre_clip_policy_mean_while_stepping_clipped(monkeypatch, capsys):
    """Regression (B17): --model must compute Raw (pre-clip) stats from policy_raw_mean, not clipped predict()."""
    import numpy as np

    from environments.shared import stance_diagnostics

    stepped_actions: list[np.ndarray] = []
    closed = {"env": 0, "norm": 0}

    class _FakeActionSpace:
        shape = (2,)
        low = np.array([-1.0, -1.0], dtype=np.float32)
        high = np.array([1.0, 1.0], dtype=np.float32)

    class _FakeEnv:
        action_space = _FakeActionSpace()

        def reset(self, seed=None):
            return np.zeros(4, dtype=np.float32), {}

        def step(self, action):
            stepped_actions.append(np.asarray(action, dtype=np.float64))
            return np.zeros(4, dtype=np.float32), 0.0, False, True, {}

        def close(self):
            closed["env"] += 1

    class _FakeModel:
        def predict(self, obs, deterministic=True):
            # SB3 clips deterministic predict() output to [-1, 1].
            return np.array([1.0, -1.0], dtype=np.float32), None

    class _FakeNorm:
        def normalize_obs(self, obs):
            return obs

        def close(self):
            closed["norm"] += 1

    monkeypatch.setattr(action_bound_report, "build_env", lambda _model_id, _stage: _FakeEnv())
    monkeypatch.setattr(action_bound_report, "actuator_names", lambda _env, n: [f"act_{i}" for i in range(n)])
    monkeypatch.setattr(
        action_bound_report,
        "load_sb3_checkpoint",
        lambda *_a, **_k: (_FakeModel(), _FakeNorm(), "/fake/vecnorm.pkl"),
    )
    monkeypatch.setattr(
        stance_diagnostics,
        "policy_raw_mean",
        lambda _model, _obs: np.array([2.5, -3.0], dtype=np.float64),
    )

    action_bound_report.main(
        [
            "--species",
            "tyrannosaurus_rex",
            "--embodiment",
            "anatomical",
            "1",
            "--model",
            "/fake/model.zip",
            "--episodes",
            "1",
        ]
    )
    out = capsys.readouterr().out
    # The deterministic mean is labelled as such, never as the stochastic-sample diagnostics/ scalars (#B17 follow-up).
    assert "Policy command statistics (deterministic policy mean, before the clip)" in out
    assert "Raw (pre-clip) action statistics" not in out
    assert "(diagnostics/raw_action_saturation)" not in out
    assert "not diagnostics/raw_action_saturation: that counts stochastic training samples" in out
    assert "stage hold:" in out
    assert "|a| > 1             100.0% of components" in out
    assert "abs max             3.0000" in out
    assert all(np.all(np.abs(a) <= 1.0) for a in stepped_actions)
    assert closed == {"env": 1, "norm": 1}


@pytest.mark.parametrize("stage", ["follow_direction", "recover", "2"])
def test_action_bound_report_accepts_the_stage_manifest_names(monkeypatch, capsys, stage):
    """Stages are named as the manifest names them (or by legacy number), not only 1-2."""
    import numpy as np

    built: list[object] = []

    class _FakeActionSpace:
        shape = (1,)

    class _FakeEnv:
        action_space = _FakeActionSpace()

        def reset(self, seed=None):
            return np.zeros(2, dtype=np.float32), {}

        def step(self, action):
            return np.zeros(2, dtype=np.float32), 0.0, False, True, {}

        def close(self):
            pass

    def _build(_model_id, resolved):
        built.append(resolved)
        return _FakeEnv()

    monkeypatch.setattr(action_bound_report, "build_env", _build)
    monkeypatch.setattr(action_bound_report, "actuator_names", lambda _env, n: [f"act_{i}" for i in range(n)])
    action_bound_report.main(["--species", "tyrannosaurus_rex", "--embodiment", "anatomical", stage, "--episodes", "1"])
    expected = "locomote" if stage == "2" else stage
    assert built == [expected]
    assert f"stage {expected}: untrained Gaussian" in capsys.readouterr().out


def test_action_bound_report_rejects_an_unknown_stage(capsys):
    with pytest.raises(SystemExit):
        action_bound_report.main(["--species", "tyrannosaurus_rex", "--embodiment", "anatomical", "hunt"])
    assert "has no stage" in capsys.readouterr().err

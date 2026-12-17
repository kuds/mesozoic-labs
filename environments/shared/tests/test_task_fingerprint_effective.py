"""Current fingerprints cover the effective environment, including constructor defaults."""

from __future__ import annotations

import inspect

import pytest

from environments.shared.model_id import ModelId
from environments.shared.task_fingerprint import (
    NON_TASK_ENV_PARAMS,
    TASK_FINGERPRINT_SCHEMA,
    TaskFingerprintError,
    compute_task_fingerprint,
    inert_opt_in_env_kwargs,
    validate_recorded_task,
)

_PLANT = {
    "physics_sha256": "sha256:aaaa",
    "policy_interface_sha256": "sha256:bbbb",
    "model_path": "environments/tyrannosaurus_rex/anatomical/assets/tyrannosaurus_rex_anatomical.xml",
}
_ENV = {"alive_bonus": 1.0, "healthy_z_range": (0.70, 1.30), "max_episode_steps": 1000}


def _fingerprint(**overrides):
    kwargs = dict(
        model_id=ModelId("tyrannosaurus_rex", "anatomical"),
        stage=1,
        backend="stable-baselines3",
        env_kwargs=_ENV,
        plant_identity=_PLANT,
        perturbation_manifest=None,
    )
    kwargs.update(overrides)
    return compute_task_fingerprint(**kwargs)


def _retune_constructor_default(monkeypatch, env_class, name, value):
    """Rebind one constructor default in place, as a retuning commit would."""
    init = env_class.__init__
    kwdefaults = dict(init.__kwdefaults__ or {})
    if name in kwdefaults:
        kwdefaults[name] = value
        monkeypatch.setattr(init, "__kwdefaults__", kwdefaults)
        return
    names = [
        p.name
        for p in inspect.signature(init).parameters.values()
        if p.default is not inspect.Parameter.empty and p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    ]
    defaults = list(init.__defaults__)
    assert len(names) == len(defaults) and name in names
    defaults[names.index(name)] = value
    monkeypatch.setattr(init, "__defaults__", tuple(defaults))


class TestEffectiveEnvSection:
    def test_schema_is_v3(self):
        """Re-pinned from /v2: the fingerprint names the embodiment (decision D-D33)."""
        payload = _fingerprint()
        assert payload["schema"] == TASK_FINGERPRINT_SCHEMA
        assert payload["schema"].endswith("/v3")

    def test_constructor_defaults_enter_the_env_section(self):
        env = _fingerprint()["env"]
        # TOML-present kwargs win over defaults; absent params come from
        # the TyrannosaurusRexAnatomicalEnv constructor.
        assert env["alive_bonus"] == 1.0
        assert env["healthy_z_range"] == [0.70, 1.30]
        assert env["fall_penalty"] == -100.0
        assert env["nosedive_termination_threshold"] == 0.62

    def test_render_mode_is_not_task_identity(self):
        base = _fingerprint()
        with_render = _fingerprint(env_kwargs={**_ENV, "render_mode": "human"})
        assert with_render["task_sha256"] == base["task_sha256"]
        assert not NON_TASK_ENV_PARAMS & set(base["env"])

    def test_retuned_constructor_default_moves_the_hash(self, monkeypatch):
        """The F6 gap: a termination default is task identity, TOML or not."""
        from environments.tyrannosaurus_rex.anatomical.env import TyrannosaurusRexAnatomicalEnv

        base = _fingerprint()
        _retune_constructor_default(monkeypatch, TyrannosaurusRexAnatomicalEnv, "nosedive_termination_threshold", 0.55)
        retuned = _fingerprint()
        assert retuned["env"]["nosedive_termination_threshold"] == 0.55
        assert retuned["task_sha256"] != base["task_sha256"]

    def test_unknown_model_fails_closed(self):
        with pytest.raises(TaskFingerprintError, match="Unknown species 'stegosaurus_stenops'"):
            _fingerprint(model_id=ModelId("stegosaurus_stenops", "anatomical"))


@pytest.mark.parametrize("mode", ["resume_same_stage", "initialize_next_stage"])
@pytest.mark.parametrize("schema", [None, "mesozoic.task-fingerprint/v1", "mesozoic.task-fingerprint/v2", "unknown"])
def test_unsupported_schema_is_refused_even_with_matching_digest(schema, mode):
    current = _fingerprint()
    recorded = {**current, "schema": schema}
    with pytest.raises(TaskFingerprintError, match="unsupported task fingerprint schema"):
        validate_recorded_task(recorded, current, mode=mode)


def test_current_schema_fingerprints_compare_exactly():
    recorded = _fingerprint(env_kwargs={**_ENV, "alive_bonus": 0.5})
    with pytest.raises(TaskFingerprintError, match="different task"):
        validate_recorded_task(recorded, _fingerprint(), mode="resume_same_stage")


class TestOptInTaskKwargsDeclaration:
    """``OPT_IN_TASK_KWARGS`` carves an off option's kwargs out; a misdeclared entry fails closed."""

    @staticmethod
    def _env_class(declared):
        class ToyEnv:
            OPT_IN_TASK_KWARGS = declared

            def __init__(self, render_mode=None, lean_weight=0.0, lean_tolerance=0.015):
                pass

        return ToyEnv

    def test_an_off_switch_carves_out_its_kwargs_and_an_on_switch_none(self):
        env_class = self._env_class((("lean_weight", 0.0, ("lean_weight", "lean_tolerance")),))
        assert inert_opt_in_env_kwargs(env_class, {"lean_weight": 0.0}) == ["lean_weight", "lean_tolerance"]
        assert inert_opt_in_env_kwargs(env_class, {}) == ["lean_weight", "lean_tolerance"]
        assert inert_opt_in_env_kwargs(env_class, {"lean_weight": 0.25}) == []

    def test_a_class_without_a_declaration_carves_out_nothing(self):
        class PlainEnv:
            def __init__(self, alive_bonus=1.0):
                pass

        assert inert_opt_in_env_kwargs(PlainEnv, {"alive_bonus": 1.0}) == []

    @pytest.mark.parametrize(
        "declared, unknown",
        [
            ((("lean_wieght", 0.0, ("lean_weight", "lean_tolerance")),), "lean_wieght"),
            ((("lean_weight", 0.0, ("lean_weight", "lean_tolerence")),), "lean_tolerence"),
        ],
    )
    def test_a_name_that_is_not_a_constructor_parameter_is_refused(self, declared, unknown):
        # Read as always off, a misspelt switch would drop a live option's kwargs from the fingerprint.
        with pytest.raises(TaskFingerprintError, match=unknown):
            inert_opt_in_env_kwargs(self._env_class(declared), {"lean_weight": 0.25})

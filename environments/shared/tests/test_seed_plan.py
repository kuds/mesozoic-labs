"""The managed and standalone curricula check the same seeds as publication."""

import json
from types import SimpleNamespace

import pytest

from environments.shared.config import load_all_stages
from environments.shared.model_id import ModelId
from environments.shared.result_bundle import ResultBundleError, initialize_result_bundle
from environments.shared.result_bundle.evidence import validate_evaluation_evidence
from environments.shared.result_schema import ResultSchemaError, validate_result_summary
from environments.shared.seed_plan import curriculum_seed_roles, seed_role_collisions, validate_curriculum_seeds
from notebook_support.sb3.session import TrainingConfig, TrainingSession

from .result_bundle_helpers import _canonical_summary, _complete_bundle

MODEL = ModelId("tyrannosaurus_rex", "anatomical")


@pytest.mark.parametrize(
    ("seed", "n_envs", "role", "collision"),
    [
        (2042, 1, "checkpoint_selection_evaluation", 3042),
        (2081, 1, "checkpoint_selection_evaluation", 3081),
        (3042, 1, "training", 3042),
        (3039, 4, "training", 3042),
        (3081, 1, "training", 3081),
        # The walk planner skips seeds and reaches beyond the registered 40-seed block.
        (3112, 1, "training", 3112),
        (2112, 1, "checkpoint_selection_evaluation", 3112),
    ],
)
def test_both_curricula_refuse_overlap_before_creating_a_run(tmp_path, monkeypatch, seed, n_envs, role, collision):
    from environments.shared import train_base

    expected = f"certification_panel reuses the {role} seed {collision}"
    session = TrainingSession(tmp_path)
    with pytest.raises(ValueError, match=expected):
        session.configure(
            TrainingConfig(
                species=MODEL.species, embodiment=MODEL.embodiment, behavior="locomote", seed=seed, n_envs=n_envs
            )
        )
    assert session.config is None
    monkeypatch.setattr("environments.shared.policy_loading._ensure_sb3", lambda: {})
    monkeypatch.setattr(train_base, "current_plant_identity", lambda model_id: None)
    with pytest.raises(ValueError, match=expected):
        train_base.train_curriculum(
            SimpleNamespace(model_id=MODEL),
            load_all_stages(MODEL),
            target="locomote",
            seed=seed,
            n_envs=n_envs,
            output_dir=str(tmp_path / "run"),
        )
    assert not list(tmp_path.iterdir())


def test_only_actual_seeded_resets_are_reserved():
    stages = load_all_stages(MODEL)
    for seed in (42, 2041, 2083, 3083, 3111):
        validate_curriculum_seeds(seed, 1, [stages[1], stages[2]])
    # A handoff selection panel can use nonconsecutive seeds just like a command certificate.
    assert seed_role_collisions(curriculum_seed_roles(42), selection_seeds=[3042])
    assert seed_role_collisions(curriculum_seed_roles(42), selection_seeds=[2042]) == []


@pytest.mark.parametrize("seed", [2082, 3082])
def test_recovery_reserves_the_declared_panel_and_any_longer_freeze(tmp_path, stable_provenance, monkeypatch, seed):
    from environments.shared.harnesses import freeze_recovery_gate as freeze

    recovery = load_all_stages(MODEL)["recover"]
    validate_curriculum_seeds(seed, 1, [recovery])
    longer = {**recovery["curriculum_kwargs"], "min_eval_episodes": 41}
    with pytest.raises(ValueError, match=f"training seed {seed}"):
        validate_curriculum_seeds(seed, 1, [{"curriculum_kwargs": longer}])

    run = tmp_path / "run"
    initialize_result_bundle(run, model_id=MODEL, algorithm="PPO", seed=seed, parallel_envs=1, evaluation_seeds=[101])
    stage = run / "stages" / "recover"
    with pytest.raises(freeze.GateResolutionError, match=f"training seed {seed}"):
        freeze.freeze_recovery_gate(stage, model_id=MODEL, episodes=41)
    monkeypatch.setattr(freeze, "load_stage_config", lambda *_: {"curriculum_kwargs": longer})
    with pytest.raises(freeze.GateResolutionError, match=f"training seed {seed}"):
        freeze.freeze_recovery_gate(stage, model_id=MODEL)


def test_no_training_rank_can_start_on_checkpoint_or_handoff_selection_seeds():
    stages = load_all_stages(MODEL)
    with pytest.raises(ValueError, match="handoff_selection reuses the training seed 2042"):
        validate_curriculum_seeds(2041, 2, [stages[1]])
    with pytest.raises(ValueError, match="checkpoint_selection_evaluation reuses the training seed 1042"):
        validate_curriculum_seeds(42, 1001, [stages[1]])


@pytest.mark.parametrize("kind", ["screen", "quick_test"])
def test_diagnostics_are_allowed_in_their_own_tree(kind, tmp_path, stable_provenance):
    session = TrainingSession(tmp_path)
    session.configure(TrainingConfig(species=MODEL.species, embodiment=MODEL.embodiment, run_kind=kind, seed=2042))
    path = initialize_result_bundle(
        tmp_path / f"ppo_{kind}" / "run",
        model_id=MODEL,
        algorithm="PPO",
        seed=2042,
        evaluation_seeds=[3042, 5042],
        seed_roles=curriculum_seed_roles(2042),
    )
    assert path.is_file()


@pytest.mark.parametrize(("seed", "n_envs"), [(2042, 1), (3039, 4), (3081, 1)])
def test_provenance_checks_all_training_ranks_and_the_implicit_ranking_seed(seed, n_envs, tmp_path, stable_provenance):
    with pytest.raises(ResultBundleError, match="certification_panel reuses"):
        initialize_result_bundle(
            tmp_path / "run", model_id=MODEL, algorithm="PPO", seed=seed, parallel_envs=n_envs, evaluation_seeds=[101]
        )
    assert not (tmp_path / "run").exists()
    summary = _canonical_summary()
    provenance = summary["provenance"]
    summary["seed"] = provenance["seed_roles"]["training"] = provenance["training_seed"] = seed
    summary["parallel_envs"] = provenance["parallel_envs"] = n_envs
    provenance["seed_roles"]["certification_panel"] = 3042
    with pytest.raises(ResultSchemaError, match="reuses the"):
        validate_result_summary(summary, canonical_provenance=True)


def test_certification_checks_recorded_stage_seeds_and_rank_count_against_provenance(tmp_path, stable_provenance):
    run = tmp_path / "run"
    paths, _, _ = _complete_bundle(run, algorithm="PPO", backend="stable-baselines3")
    summary = json.loads(paths["summary"].read_text())
    provenance = summary["provenance"]
    path = run / "stage1" / "stage_config.json"
    config = json.loads(path.read_text())
    record = {"seed": 42, "n_envs": 4, "evaluation_seed": 1042}
    for reset in (None, 1042):
        config["run"] = {**record, "evaluation_seed": reset}
        path.write_text(json.dumps(config))
        validate_evaluation_evidence(run, summary, provenance)

    for field, value in (("seed", 43), ("n_envs", 8), ("evaluation_seed", 101), ("evaluation_seed", 1042.0)):
        config["run"] = {**record, field: value}
        path.write_text(json.dumps(config))
        with pytest.raises(ResultBundleError, match=rf"stage 1 run.{field}=.*disagrees with provenance"):
            validate_evaluation_evidence(run, summary, provenance)

    config["run"] = record
    path.write_text(json.dumps(config))
    provenance["seed_roles"]["checkpoint_selection_evaluation"] = 1043
    with pytest.raises(ResultBundleError, match=r"run.evaluation_seed=1042 disagrees with provenance"):
        validate_evaluation_evidence(run, summary, provenance)
    validate_evaluation_evidence(run, summary, {**provenance, "run_kind": "screen"})


@pytest.mark.parametrize("seed", [6042, 12061, 6041, 11042])
def test_recovery_reference_is_independent_of_training_ranks_and_ranking(seed):
    stages = load_all_stages(MODEL)
    validate_curriculum_seeds(seed, 2, [stages[1]])
    with pytest.raises(ValueError, match="recovery reference"):
        validate_curriculum_seeds(seed, 2, [stages[1], stages["recover"]])


@pytest.mark.parametrize("seed", [6041, 12042])
def test_standalone_freeze_cannot_use_its_quiet_or_brace_starts(tmp_path, seed):
    from environments.shared.harnesses import freeze_recovery_gate as freeze

    with pytest.raises(freeze.GateResolutionError, match="recovery reference"):
        freeze.freeze_recovery_gate(tmp_path / "recover", model_id=MODEL, episodes=2, seed=seed)

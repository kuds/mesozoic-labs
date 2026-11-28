"""Real CPU training, checkpoint, evaluation and notebook integration smoke tests.

Tiny budgets exercise gradient updates and artifact contracts; they are not
learning-performance tests. Production curriculum thresholds remain intact.
"""

import ast
import csv
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sb3 = pytest.importorskip("stable_baselines3")

from environments.shared.config import load_all_stages  # noqa: E402
from environments.shared.curriculum import load_vecnorm_stats  # noqa: E402
from environments.shared.evaluation import eval_policy  # noqa: E402
from environments.shared.model_id import ModelId  # noqa: E402
from environments.shared.plant_contract import (  # noqa: E402
    PlantCompatibilityError,
    current_plant_identity,
    validate_model_plant,
)
from environments.shared.reporting import generate_stage_artifacts  # noqa: E402
from environments.shared.result_bundle import sha256_file  # noqa: E402
from environments.shared.species_registry import get_species_config  # noqa: E402
from environments.shared.task_fingerprint import (  # noqa: E402
    MODEL_TASK_ATTRIBUTE,
    MODEL_TASK_LINEAGE_ATTRIBUTE,
)
from environments.shared.train_base import create_vec_env, train  # noqa: E402

from .notebook_cells import exec_top_level_def, first_code_cell  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
MODEL_IDS = (ModelId("compsognathus_longipes", "anatomical"), ModelId("compsognathus_longipes", "robot"))


def _selection_code(source, model_id):
    """The notebook's selection cell with ``SPECIES`` and ``EMBODIMENT`` set to *model_id*'s IDs through the AST.

    A text replace of the default selection would silently train the default model under another ID once the
    default changed; the assignment is found and replaced, or the test fails.
    """
    tree = ast.parse(source)
    values = {"SPECIES": model_id.species, "EMBODIMENT": model_id.embodiment}
    assigned = set()
    for statement in tree.body:
        if (
            isinstance(statement, ast.Assign)
            and isinstance(statement.targets[0], ast.Name)
            and statement.targets[0].id in values
            and statement.targets[0].id not in assigned
        ):
            statement.value = ast.Constant(values[statement.targets[0].id])
            assigned.add(statement.targets[0].id)
    assert assigned == set(values), f"the selection cell assigns {sorted(assigned)}, not SPECIES and EMBODIMENT"
    return compile(ast.fix_missing_locations(tree), "sb3_selection", "exec")


@pytest.fixture(autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def ppo_updates(monkeypatch):
    """Observe the settings consumed by real gradient updates, not just TOML."""
    updates = []
    original_train = sb3.PPO.train

    def record_update(model):
        settings = {
            "step": model.num_timesteps,
            "ent_coef": model.ent_coef,
            "clip_range": model.clip_range(model._current_progress_remaining),
        }
        original_train(model)
        updates.append(settings)

    monkeypatch.setattr(sb3.PPO, "train", record_update)
    return updates


def smoke_configs(model_id):
    configs = deepcopy(load_all_stages(model_id))
    for config in configs.values():
        if config["curriculum_kwargs"].get("gate_kind") == "stance_quality/v1":
            # Compress the settling prefix with the tiny test horizon while
            # retaining the production support, survival, and panel-size gates.
            config["curriculum_kwargs"]["settle_steps"] = round(
                config["curriculum_kwargs"]["settle_steps"] * 32 / config["env_kwargs"]["max_episode_steps"]
            )
        config["env_kwargs"].update(max_episode_steps=32)
        if config["env_kwargs"].get("perturbation_capture_velocity_multiple", 0.0) > 0:
            # Put real, non-overlapping pushes inside the tiny test horizon.
            # Preserve the dimensionless impulse and production gate thresholds.
            config["env_kwargs"].update(perturbation_interval=0.2, perturbation_jitter=0.0, perturbation_duration=0.02)
        config["ppo_kwargs"].update(n_steps=32, batch_size=32, n_epochs=1)
        config["ppo_kwargs"]["policy_kwargs"] = {"net_arch": [16, 16], "log_std_init": -2}
        config["sac_kwargs"].update(learning_starts=16, batch_size=16, buffer_size=256, train_freq=1)
        config["sac_kwargs"]["policy_kwargs"] = {"net_arch": [16, 16]}
        # Exercise one PPO update inside the stage-entry warm-up and one
        # after release. Keep the production clip/entropy settings and the
        # absolute entropy-decay anchor; only compress the warm-up duration.
        # Reward ramping is unrelated to this test; advancement stays intact.
        config["curriculum_kwargs"].update(warmup_timesteps=40, ramp_timesteps=0)
        if config["curriculum_kwargs"].get("gate_kind") == "stance_quality_heading/v1":
            # One seed per heading for the end-of-training handoff choice's selection grid (decision D-D80): a
            # diagnostic key, in no gate or recipe digest.
            config["curriculum_kwargs"]["stance_report_episodes"] = 1
    return configs


def assert_optimizer_recipe(model, algorithm, config):
    """Check live and deserialized algorithms receive the executable recipe."""
    if algorithm == "ppo":
        ppo = config["ppo_kwargs"]
        assert callable(model.learning_rate)
        assert model.lr_schedule(1.0) == pytest.approx(ppo["learning_rate"])
        assert model.lr_schedule(0.0) == pytest.approx(ppo["learning_rate_end"])
        assert model.lr_schedule(0.5) == pytest.approx((ppo["learning_rate"] + ppo["learning_rate_end"]) / 2)
        assert model.target_kl == ppo["target_kl"]
        progress = min(1.0, model.num_timesteps / ppo["ent_coef_decay_timesteps"])
        expected_entropy = ppo["ent_coef"] + progress * (ppo["ent_coef_end"] - ppo["ent_coef"])
        # Evaluation checkpoints are saved before the current step's entropy
        # callback. Allow exactly that one-step lag, not a missing callback.
        entropy_step = abs(ppo["ent_coef_end"] - ppo["ent_coef"]) / ppo["ent_coef_decay_timesteps"]
        assert model.ent_coef == pytest.approx(expected_entropy, abs=entropy_step * 1.01, rel=0)
        assert model.ent_coef < ppo["ent_coef"]
        optimizers = [model.policy.optimizer]
    else:
        sac = config["sac_kwargs"]
        assert model.learning_rate == sac["learning_rate"]
        assert model.lr_schedule(1.0) == model.lr_schedule(0.0) == sac["learning_rate"]
        assert model.ent_coef == sac["ent_coef"] == "auto"
        assert torch.isfinite(model.log_ent_coef).all()
        optimizers = [model.actor.optimizer, model.critic.optimizer, model.ent_coef_optimizer]
    expected_lr = model.lr_schedule(model._current_progress_remaining)
    for optimizer in optimizers:
        assert all(group["lr"] == pytest.approx(expected_lr) for group in optimizer.param_groups)


def assert_checkpoint_round_trip(model_id, algorithm, configs, stage, checkpoint, stats):
    identity = current_plant_identity(model_id)
    model = getattr(sb3, algorithm.upper()).load(checkpoint, device="cpu")
    validate_model_plant(model, identity)
    assert getattr(model, MODEL_TASK_ATTRIBUTE)
    assert model._n_updates > 0
    assert all(torch.isfinite(parameter).all() for parameter in model.policy.parameters())
    assert_optimizer_recipe(model, algorithm, configs[stage])
    other = MODEL_IDS[1] if model_id == MODEL_IDS[0] else MODEL_IDS[0]
    with pytest.raises(PlantCompatibilityError):
        validate_model_plant(model, current_plant_identity(other))
    eval_env = create_vec_env(
        get_species_config(model_id),
        configs,
        stage,
        1,
        1234,
        algorithm=algorithm,
        plant_identity=identity,
    )
    try:
        assert load_vecnorm_stats(stats, eval_env, current_plant=identity, command_mode="none")
        eval_env.training = False
        eval_env.norm_reward = False
        obs = eval_env.reset()
        expected = model.predict(obs, deterministic=True)[0]
        reloaded = getattr(sb3, algorithm.upper()).load(checkpoint, device="cpu")
        np.testing.assert_array_equal(expected, reloaded.predict(obs, deterministic=True)[0])
        # The Compsognathus declares no success key since the target-free revision: the success panel is empty
        # and every other panel holds one finite value per episode.
        success_keys = get_species_config(model_id).success_keys
        assert success_keys == []
        rewards, lengths, fwd_vels, successes, distances = eval_policy(model, eval_env, success_keys, n_episodes=2)
        assert successes == []
        assert all(len(panel) == 2 and np.all(np.isfinite(panel)) for panel in (rewards, lengths, fwd_vels, distances))
        assert all(0 < length <= 32 for length in lengths)
    finally:
        eval_env.close()


@pytest.mark.parametrize("model_id", MODEL_IDS, ids=lambda m: f"{m.species}-{m.embodiment}")
@pytest.mark.parametrize("algorithm", ["ppo", "sac"])
def test_shared_trainer_all_stages_and_checkpoint_handoffs(model_id, algorithm, tmp_path, ppo_updates):
    config = get_species_config(model_id)
    stages = smoke_configs(model_id)
    previous = None
    # Every advancing stage: stance then locomotion (the third, the target-reach hunt, left with decision D-D59).
    for stage in (1, 2):
        directory = tmp_path / f"stage{stage}"
        ppo_updates.clear()
        model = train(
            config,
            stages,
            stage,
            total_timesteps=64,
            n_envs=1,
            seed=42,
            load_path=previous,
            task_load_mode="initialize_next_stage" if previous else "resume_same_stage",
            eval_freq=64,
            save_freq=64,
            log_dir=str(directory),
            verbose=0,
            algorithm=algorithm,
            use_tensorboard=False,
            post_eval_episodes=2,
        )
        assert model.num_timesteps >= 64
        assert_optimizer_recipe(model, algorithm, stages[stage])
        if algorithm == "ppo":
            ppo = stages[stage]["ppo_kwargs"]
            assert [update["step"] for update in ppo_updates] == [32, 64]
            if stage > 1:
                curriculum = stages[stage]["curriculum_kwargs"]
                assert ppo_updates[0]["clip_range"] == curriculum["warmup_clip_range"]
                assert ppo_updates[0]["ent_coef"] == curriculum["warmup_ent_coef"]
                assert ppo_updates[0]["ent_coef"] <= ppo["ent_coef"]
            assert ppo_updates[-1]["clip_range"] == ppo["clip_range"]
            assert ppo_updates[-1]["ent_coef"] == model.ent_coef
        previous = str(directory / "models" / f"stage{stage}_final.zip")
        stats = str(directory / "models" / f"stage{stage}_final_vecnorm.pkl")
        assert_checkpoint_round_trip(model_id, algorithm, stages, stage, previous, stats)
        metadata = json.loads((directory / "stage_config.json").read_text())
        assert model_id.matches(metadata["plant_identity"])
        assert (directory / "metrics.json").is_file()


@pytest.mark.parametrize("model_id", MODEL_IDS, ids=lambda m: f"{m.species}-{m.embodiment}")
@pytest.mark.parametrize("algorithm", ["ppo", "sac"])
def test_recovery_warm_start_updates_and_checkpoint_handoff(model_id, algorithm, tmp_path, ppo_updates):
    species_config = get_species_config(model_id)
    stages = smoke_configs(model_id)
    stance_dir = tmp_path / "stance"
    common = {
        "total_timesteps": 64,
        "n_envs": 1,
        "seed": 42,
        "eval_freq": 64,
        "save_freq": 64,
        "verbose": 0,
        "algorithm": algorithm,
        "use_tensorboard": False,
        "post_eval_episodes": 2,
    }
    parent = train(species_config, stages, 1, log_dir=str(stance_dir), **common)
    parent_parameters = [parameter.detach().clone() for parameter in parent.policy.parameters()]
    parent_fingerprint = getattr(parent, MODEL_TASK_ATTRIBUTE)
    stance_checkpoint = stance_dir / "models/stage1_final.zip"
    recovery_dir = tmp_path / "recovery"
    ppo_updates.clear()
    child = train(
        species_config,
        stages,
        "recovery",
        load_path=str(stance_checkpoint),
        task_load_mode="initialize_next_stage",
        log_dir=str(recovery_dir),
        **common,
    )
    child_fingerprint = getattr(child, MODEL_TASK_ATTRIBUTE)
    lineage = getattr(child, MODEL_TASK_LINEAGE_ATTRIBUTE)
    assert lineage["mode"] == "initialize_next_stage"
    assert lineage["parent_task_sha256"] == parent_fingerprint["task_sha256"]
    assert lineage["child_task_sha256"] == child_fingerprint["task_sha256"]
    assert lineage["parent_task_sha256"] != lineage["child_task_sha256"]
    assert child.num_timesteps == 64
    assert child._n_updates > parent._n_updates
    assert any(not torch.equal(before, after) for before, after in zip(parent_parameters, child.policy.parameters()))
    if algorithm == "ppo":
        assert [update["step"] for update in ppo_updates] == [32, 64]
        curriculum = stages["recovery"]["curriculum_kwargs"]
        assert ppo_updates[0]["clip_range"] == curriculum["warmup_clip_range"]
        assert ppo_updates[0]["ent_coef"] == curriculum["warmup_ent_coef"]
        assert ppo_updates[-1]["clip_range"] == stages["recovery"]["ppo_kwargs"]["clip_range"]
    checkpoint = str(recovery_dir / "models/recovery_final.zip")
    stats = str(recovery_dir / "models/recovery_final_vecnorm.pkl")
    assert_checkpoint_round_trip(model_id, algorithm, stages, "recovery", checkpoint, stats)
    restored = getattr(sb3, algorithm.upper()).load(checkpoint, device="cpu")
    assert getattr(restored, MODEL_TASK_LINEAGE_ATTRIBUTE) == lineage
    metadata = json.loads((recovery_dir / "stage_config.json").read_text())
    assert model_id.matches(metadata["plant_identity"])
    assert metadata["reward_weights"]["perturbation_capture_velocity_multiple"] > 0


@pytest.mark.parametrize("model_id", MODEL_IDS, ids=lambda m: f"{m.species}-{m.embodiment}")
@pytest.mark.parametrize("algorithm", ["ppo", "sac"])
def test_profile_backed_recovery_freeze_rehearsal_cannot_certify(model_id, algorithm, tmp_path):
    """Roll the committed physical task and judge without weakening its gate."""
    from environments.shared.curriculum.gate_resolver import GateResolutionError, require_gate_resolution
    from environments.shared.harnesses.freeze_recovery_gate import (
        freeze_recovery_gate,
        roll_policy_panel,
        stage_task_fingerprint,
    )
    from environments.shared.plant_contract import attach_plant_identity
    from environments.shared.recovery_calibration import load_recovery_calibration
    from environments.shared.task_fingerprint import attach_task_fingerprint

    calibration = load_recovery_calibration(model_id)
    identity = current_plant_identity(model_id)
    env = create_vec_env(
        get_species_config(model_id), load_all_stages(model_id), 1, 1, 42, algorithm=algorithm, plant_identity=identity
    )
    try:
        env.reset()
        kwargs = {"n_steps": 32, "batch_size": 32, "n_epochs": 1} if algorithm == "ppo" else {"buffer_size": 64}
        model = getattr(sb3, algorithm.upper())(
            "MlpPolicy", env, policy_kwargs={"net_arch": [16, 16]}, device="cpu", **kwargs
        )
        # A real SB3 checkpoint that deterministically commands the home pose:
        # validates the source contract and quiet brace without claiming that
        # this synthetic zero controller has learned stance or recovery.
        with torch.no_grad():
            for parameter in model.policy.parameters():
                parameter.zero_()
        attach_plant_identity(model, identity)
        attach_task_fingerprint(model, stage_task_fingerprint(model_id, 1))
        checkpoint = tmp_path / "stance.zip"
        stats = tmp_path / "stance_vecnorm.pkl"
        model.save(checkpoint)
        env.save(stats)
    finally:
        env.close()
    frozen = freeze_recovery_gate(
        tmp_path, model_id=model_id, episodes=1, policy_zip=checkpoint, vecnorm=stats, algorithm=algorithm
    )
    assert set(frozen.null_evidence) == {"zero_action", "brace"}
    evidence = frozen.null_evidence["zero_action"]
    assert len(evidence.episodes) == 1
    assert evidence.shoves
    assert all(np.isfinite(shove.force_n) and shove.force_n > 0 for shove in evidence.shoves)
    assert evidence.safe_set == calibration.safe_set
    loaded = require_gate_resolution(tmp_path, current_task_sha256=frozen.task_fingerprint["task_sha256"])
    assert loaded["evaluation_spec"] == calibration.evaluation_spec()
    assert loaded["capability_spec"] == calibration.profile["capability_spec"]
    assert loaded["capability_spec"]["min_eval_episodes"] == 40
    assert loaded["null_provenance"]["brace"]["algorithm"] == algorithm
    assert evidence.successes_by_seed() == frozen.null_evidence["brace"].successes_by_seed()
    # The real policy-panel path refuses before checkpoint loading: this is
    # plumbing evidence, never qualification from one lucky episode.
    with pytest.raises(GateResolutionError, match="rehearsal freeze"):
        roll_policy_panel(tmp_path, "unused_policy.zip", "unused_vecnorm.pkl", model_id=model_id)


def test_notebook_recovery_refuses_invalid_existing_resolution_before_training(tmp_path):
    """An existing but invalid recovery resolution refuses before any training budget is spent.

    Re-pinned for the behavior-chain loop (Phase A WS5): the opt-in recovery
    cell became the loop's frozen-null branch, so the loop is executed over a
    chain of just the recovery node with a stance handoff already certified in
    NODE_HANDOFF — the state a ``BEHAVIOR = "recover"`` run is in when it reaches
    recovery.
    """
    from environments.shared.curriculum.gate_resolver import GateResolutionError
    from environments.shared.stage_manifest import load_stage_manifest, stage_dirname, stage_label

    source = first_code_cell(ROOT / "notebooks/sb3_training.ipynb", "# ===== BEHAVIOR CHAIN LOOP =====")
    directory = tmp_path / stage_dirname(ModelId("compsognathus_longipes", "anatomical"), "recovery")
    directory.mkdir()
    (directory / "gate_resolution.json").write_text("{}")

    def forbidden(**kwargs):
        pytest.fail("an existing but invalid recovery resolution must refuse before training")

    manifest = load_stage_manifest(ModelId("compsognathus_longipes", "anatomical"))
    recovery = manifest.resolve("recovery")
    namespace = {
        "Path": Path,
        "RUN_DIR": tmp_path,
        "SPECIES": "compsognathus_longipes",
        "EMBODIMENT": "anatomical",
        "MODEL_ID": ModelId("compsognathus_longipes", "anatomical"),
        "SPECIES_CFG": get_species_config(ModelId("compsognathus_longipes", "anatomical")),
        "STAGE_CONFIGS": load_all_stages(ModelId("compsognathus_longipes", "anatomical")),
        "PLANT_IDENTITY": current_plant_identity(ModelId("compsognathus_longipes", "anatomical")),
        "QUICK_TEST": False,
        "ALGORITHM": "ppo",
        "SEED": 42,
        "BEHAVIOR": "recover",
        "MANIFEST": manifest,
        "TARGET_NODE": recovery,
        "CHAIN": (recovery,),
        "RETRAIN_FROM": "",
        "RETRAIN_NODE": None,
        "TRUNK_DIR": None,
        "RUN_LABEL": "",
        "stage_dirname": stage_dirname,
        "stage_label": stage_label,
        "NODE_RESULTS": {},
        "completed_stages": [],
        "NODE_HANDOFF": {
            "stance": {
                "model": "unused_stance",
                "vecnorm": "unused_vecnorm.pkl",
                "stage_dir": tmp_path / stage_dirname(ModelId("compsognathus_longipes", "anatomical"), 1),
                "run_dir": tmp_path,
                "run_id": None,
                "model_sha256": "sha256:" + "0" * 64,
                "reused": False,
            }
        },
        "train_stage": forbidden,
        "evaluate_stage_checkpoints": forbidden,
    }
    # The loop reads each node's budget through the infrastructure cell's node_budget (the real def, not a stub).
    infrastructure = first_code_cell(ROOT / "notebooks/sb3_training.ipynb", "def train_stage(")
    exec_top_level_def(infrastructure, "node_budget", namespace)
    with pytest.raises(GateResolutionError):
        exec(compile(source, "sb3_recovery_invalid_resolution", "exec"), namespace)


@pytest.mark.parametrize("model_id", MODEL_IDS, ids=lambda m: f"{m.species}-{m.embodiment}")
@pytest.mark.parametrize("algorithm", ["ppo", "sac"])
def test_actual_notebook_training_stance_and_recovery_reports(model_id, algorithm, tmp_path, monkeypatch):
    def cell(marker):
        return first_code_cell(ROOT / "notebooks/sb3_training.ipynb", marker)

    namespace = {"IN_COLAB": False}
    exec(compile(cell("# Add repo root to path"), "sb3_setup", "exec"), namespace)
    exec(_selection_code(cell("# ===== SPECIES SELECTION ====="), model_id), namespace)
    exec(compile(cell("EnvClass = SPECIES_CFG.env_class"), "sb3_environment", "exec"), namespace)
    namespace.update(
        STAGE_CONFIGS=smoke_configs(model_id),
        ALGORITHM=algorithm,
        N_ENVS=1,
        PLANT_IDENTITY=current_plant_identity(model_id),
        EVALUATION_SEED=3042,
        RUNS_ON_DRIVE=False,
        AUTO_DISCONNECT=False,
    )
    exec(compile(cell("def train_stage("), "sb3_training_infrastructure", "exec"), namespace)
    # The load mode is declared, never inferred (Phase A WS5): a root that
    # loads nothing passes "resume_same_stage", exactly as the chain loop does.
    model, selected, final, directory, stats, results = namespace["train_stage"](
        1, 64, run_dir=tmp_path, task_load_mode="resume_same_stage", eval_freq=64, save_freq=64
    )
    assert model._n_updates > 0
    assert_optimizer_recipe(model, algorithm, namespace["STAGE_CONFIGS"][1])
    assert_checkpoint_round_trip(model_id, algorithm, namespace["STAGE_CONFIGS"], 1, selected + ".zip", stats)
    results = generate_stage_artifacts(
        namespace["SPECIES_CFG"],
        namespace["STAGE_CONFIGS"][1],
        1,
        algorithm,
        directory,
        seed=42,
        stage_results=results,
        timesteps=64,
        record_videos=False,
        generate_graphs=False,
    )
    # A tiny run must not certify the production stance recipe from reward alone.
    assert not results["publication_gate_passed"]
    if namespace["STAGE_CONFIGS"][1]["curriculum_kwargs"]["gate_kind"] == "stance_quality_heading/v1":
        # The anatomical stance (D-D26) certifies clean floor-truth episodes
        # at six headings (D-D32), from its certificate alone: no yaw-zero
        # report is written beside it.  The 32-step smoke horizon ends inside
        # the production 200-step settle, so no episode has a scored window,
        # none is clean at any heading, and the certificate's counts say so.
        assert not (directory / "stance_gate_report.json").exists()
        report = json.loads((directory / "stance_heading_report.json").read_text())
        assert [heading["yaw_deg"] for heading in report["headings"]] == [-90.0, -45.0, 0.0, 45.0, 90.0, 180.0]
        assert all(heading["metrics"]["n_clean"] == 0 for heading in report["headings"])
        assert report["result"]["n_clean_seeds"] == 0
        assert report["result"]["clean_seed_lcb"] == 0.0
    else:
        report = json.loads((directory / "stance_gate_report.json").read_text())
        # A 64-step policy may fall before the horizon in every panel episode;
        # the unsupported duty is measured on full-horizon episodes only, so the
        # panel then records an infinite duty, which the report serialises as
        # None (``_json_safe``).  Either outcome is the report doing its job; the
        # pin is that the metric agrees with the duty-episode count it cites.
        duty = report["metrics"]["mean_unsupported_duty"]
        if report["metrics"]["n_duty_episodes"]:
            assert np.isfinite(duty)
        else:
            assert duty is None
    assert results["gate_failures"]

    # Execute the real chain loop over the recovery node and the real trainer
    # (Phase A WS5: the opt-in recovery cell became the loop's frozen-null
    # branch, run here as a `BEHAVIOR = "recover"` chain whose stance is already
    # certified). Replace only the expensive registered panels: below, one
    # genuine pushed episode checks artifact persistence; the separate profile
    # test exercises the real freeze path.
    from environments.shared.harnesses import freeze_recovery_gate as freeze
    from environments.shared.recovery_evaluation import roll_recovery_panel

    events = []
    trained = {}
    panels = {}
    original_train_stage = namespace["train_stage"]

    def record_freeze(stage_dir, **kwargs):
        assert kwargs["model_id"] == model_id
        assert kwargs["algorithm"] == algorithm
        assert kwargs["policy_zip"] == selected + ".zip"
        assert kwargs["vecnorm"] == stats
        events.append("freeze")

    def record_training(**kwargs):
        assert kwargs["load_path"] == selected
        assert kwargs["vecnorm_path"] == stats
        assert events == ["freeze", "validate"]
        events.append("train")
        trained["result"] = original_train_stage(**kwargs, eval_freq=64, save_freq=64)
        return trained["result"]

    def record_validation(stage_dir, **kwargs):
        # `stage=` is passed since the loop is generic over FROZEN_NULL_GATE_KINDS.
        assert kwargs == {
            "model_id": model_id,
            "stage": "recovery",
            "policy_zip": selected + ".zip",
            "vecnorm": stats,
            "algorithm": algorithm,
        }
        assert events == ["freeze"]
        events.append("validate")

    def one_episode_panel(stage_dir, policy_zip, vecnorm_pkl, **kwargs):
        assert kwargs == {"model_id": model_id, "stage": "recovery", "algorithm": algorithm}
        assert events == ["freeze", "validate", "train"]
        events.append("panel")
        recovery_model, recovery_selected, _, _, recovery_stats, _ = trained["result"]
        assert policy_zip == recovery_selected + ".zip"
        assert vecnorm_pkl == recovery_stats
        assert_optimizer_recipe(recovery_model, algorithm, namespace["STAGE_CONFIGS"]["recovery"])
        # The controller loads the actual selected policy and its matching
        # normalization sidecar, including the SAC inference path.
        env = namespace["EnvClass"](**namespace["STAGE_CONFIGS"]["recovery"]["env_kwargs"])
        try:
            # This artifact smoke test must deliver a shove even if the
            # barely trained policy falls before the normal first window.
            # Keep the seeded directions, force, duration, and spacing;
            # move only this panel's first pulse to its first control step.
            original_reset = env.reset

            def reset_with_immediate_push(*args, **kwargs):
                result = original_reset(*args, **kwargs)
                env._push_schedule_starts -= env._push_schedule_starts[0]
                return result

            monkeypatch.setattr(env, "reset", reset_with_immediate_push)
            predict = freeze.policy_controller(
                policy_zip, vecnorm_pkl, action_space=env.action_space, algorithm=algorithm, inference="sb3"
            )
            evidence = roll_recovery_panel(
                env, predict, controller_id="policy", episodes=1, seed=3042, t_recover_steps=4, dwell_steps=2
            )
        finally:
            env.close()
        assert evidence.shoves, "the short notebook panel must actually encounter a shove"
        assert evidence.shoves[0].start_step == 0
        assert np.isfinite(evidence.shoves[0].force_n) and evidence.shoves[0].force_n > 0
        panels["evidence"] = evidence
        return evidence

    def recovery_report(**kwargs):
        assert events == ["freeze", "validate", "train", "panel"]
        events.append("report")
        evidence = panels["evidence"]
        assert kwargs["recovery_successes_by_seed"] == evidence.successes_by_seed()
        for kind, expected in (("episodes", evidence.episodes), ("shoves", evidence.shoves)):
            with (kwargs["stage_dir"] / f"recovery_{kind}_policy.csv").open(newline="") as source:
                rows = list(csv.DictReader(source))
            assert len(rows) == len(expected)
            assert {int(row["panel_seed"]) for row in rows} == {3042}
        # No synthetic gate resolution is made for the shortened task. The
        # real report must refuse certification from this rehearsal evidence.
        return generate_stage_artifacts(**kwargs, record_videos=False, generate_graphs=False)

    monkeypatch.setattr(freeze, "freeze_recovery_gate", record_freeze)
    monkeypatch.setattr(freeze, "validate_recovery_resolution", record_validation)
    monkeypatch.setattr(freeze, "roll_policy_panel", one_episode_panel)
    namespace["STAGE_CONFIGS"]["recovery"]["curriculum_kwargs"]["timesteps"] = 64
    from environments.shared.stage_manifest import stage_dirname

    recovery = namespace["MANIFEST"].resolve("recovery")
    namespace.update(
        RUN_DIR=tmp_path,
        QUICK_TEST=False,
        SEED=42,
        BEHAVIOR="recover",
        TARGET_NODE=recovery,
        CHAIN=(recovery,),
        RETRAIN_FROM="",
        RETRAIN_NODE=None,
        TRUNK_DIR=None,
        RUN_LABEL="",
        NODE_RESULTS={"stance": results},
        NODE_HANDOFF={
            "stance": {
                "model": selected,
                "vecnorm": stats,
                "stage_dir": directory,
                "run_dir": tmp_path,
                "run_id": None,
                "model_sha256": sha256_file(selected + ".zip"),
                "normalization_sha256": sha256_file(stats),
                "reused": False,
            }
        },
        completed_stages=[],
        train_stage=record_training,
        generate_stage_artifacts=recovery_report,
        plot_training_curves=lambda *_args, **_kwargs: None,
        plot_diagnostics_graphs=lambda *_args, **_kwargs: None,
        write_training_summary=lambda *_args: None,
        save_run_bundle=lambda *_args, **_kwargs: [],
    )
    # The verdict is ENFORCED by the chain (D-A11): the rehearsal panel fails
    # the frozen gate, so the loop writes the bundle, releases the runtime
    # (a no-op outside Colab) and raises — after recording the node.
    with pytest.raises(RuntimeError, match="recovery failed its curriculum gate"):
        exec(compile(cell("# ===== BEHAVIOR CHAIN LOOP ====="), "sb3_chain", "exec"), namespace)
    assert events == ["freeze", "validate", "train", "panel", "report"]
    recovery_results = namespace["NODE_RESULTS"]["recovery"]
    assert not recovery_results["publication_gate_passed"]
    assert recovery_results["gate_failures"]
    assert namespace["completed_stages"] == [("recovery", tmp_path / stage_dirname(model_id, "recovery"))]
    assert "recovery" not in namespace["NODE_HANDOFF"]  # a failed node never feeds the chain
    assert namespace["NODE_HANDOFF"]["stance"]["model"] == selected  # the chain still starts from stance

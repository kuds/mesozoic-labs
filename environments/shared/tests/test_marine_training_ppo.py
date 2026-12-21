"""The documented PPO entry point for the marine tasks, end to end on its smallest run."""

import csv
import json

import pytest

pytest.importorskip("stable_baselines3")
torch = pytest.importorskip("torch")

from examples.shared import train_marine  # noqa: E402


@pytest.fixture(autouse=True)
def _restore_torch_threads():
    # main() pins PyTorch to one thread for the rest of the process; later tests get their own setting back.
    previous = torch.get_num_threads()
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def tiny_ppo(monkeypatch):
    """Real PPO updates and dynamics on four-decision rollouts."""
    import stable_baselines3 as sb3

    class TinyRollout(sb3.PPO):
        def __init__(self, *args, **kwargs):
            if kwargs.get("_init_setup_model", True):
                kwargs.update(n_steps=4, batch_size=4, n_epochs=1)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(sb3, "PPO", TinyRollout)


@pytest.mark.parametrize("species", train_marine.SPECIES)
@pytest.mark.parametrize("behavior", train_marine.BEHAVIORS)
def test_marine_training_and_paired_evaluation(tmp_path, monkeypatch, capsys, species, behavior):
    """Use real PPO updates and dynamics. Inject a warning to stop each trial after two decisions."""
    import stable_baselines3 as sb3

    from examples.nanaimoteuthis_haggarti import evaluate_hold, report_plot
    from examples.shared import swim_report

    class TinyRollout(sb3.PPO):
        def __init__(self, *args, **kwargs):
            if kwargs.get("_init_setup_model", True):
                kwargs.update(n_steps=4, batch_size=4, n_epochs=1)
            super().__init__(*args, **kwargs)

    task = train_marine.Task(species, behavior)
    env_type = train_marine.FinHoldEnv if task.fin_hold else train_marine.SwimmingEnv
    original_step = env_type.step

    def early_fault(env, action):
        if env.steps == 1:
            env.data.warning.number[0] = 1
        return original_step(env, action)

    monkeypatch.setattr(sb3, "PPO", TinyRollout)
    monkeypatch.setattr(env_type, "step", early_fault)
    monkeypatch.setattr(evaluate_hold, "plot_motion", lambda *args: None)
    monkeypatch.setattr(report_plot, "plot_report", lambda *args: None)
    for plot in ("_overview", "_motion", "plot_learning"):
        monkeypatch.setattr(swim_report, plot, lambda *args, **kwargs: None)
    train_marine.main(
        [
            species,
            "--behavior",
            behavior,
            "--timesteps",
            "8",
            "--checkpoint-every",
            "4",
            "--eval-seeds",
            "9001",
            "--output",
            str(tmp_path),
            "--record-forces",
        ]
    )
    result = json.loads(capsys.readouterr().out)
    assert result["species"] == species and result["behavior"] == behavior
    # The run's own checkpoints and screens agree on the plant.
    plant = json.loads((tmp_path / "settings.json").read_text())["plant"]
    assert result["plant"]["sha256"] == plant["sha256"] == result["checkpoint_plant_sha256"]
    assert result["policy"]["passed_both"] == 0 and result["total_decisions"] == 8
    assert (tmp_path / f"{behavior}.zip").is_file()
    assert (tmp_path / "checkpoints" / f"{behavior}-4.zip").is_file()
    assert (tmp_path / "reports" / "summary.md").is_file()
    assert json.loads((tmp_path / "reports/summary.json").read_text())["selected"] is None
    assert all(f"{name}_std" in (tmp_path / "learning.csv").read_text() for name in task.actions)
    with (tmp_path / "training.csv").open() as f:
        first = next(csv.DictReader(f))
    assert first["decisions"] == "1"  # the interrupted second decision has no closing sample
    assert all(f"{name}_saturated_count" in first for name in task.actions)
    if species == "keuppia_levante":
        assert first["jet_clipped_share"] in {"0.0", "1.0"}
    if behavior == "follow_direction":
        # This archive has the same widths as the old planar task. Only the
        # versioned model may continue training or be judged as a 3D swimmer.
        assert result["command_schema"] == train_marine.FOLLOW_COMMAND_SCHEMA
        assert json.loads((tmp_path / "settings.json").read_text())["command_schema"] == result["command_schema"]
        headers = (tmp_path / "episodes.monitor.csv").read_text().splitlines()[1].split(",")
        assert {"target_elevation_deg", "target_vertical_speed_m_s", "peak_vertical_error_m"} <= set(headers)
        source = tmp_path / "follow_direction.zip"
        resumed = tmp_path / "resumed"
        resumed.mkdir()
        path = train_marine.train(resumed, 4, 43, source, task=task)
        model = train_marine._load_policy(path.read_bytes(), task)
        assert model.num_timesteps == 12
        del model.marine_command_schema
        legacy = tmp_path / "planar.zip"
        model.save(legacy)
        with pytest.raises(ValueError, match="3D follow_direction"):
            train_marine._load_policy(legacy.read_bytes(), task)
        with task.factory() as follow, pytest.raises(ValueError, match="3D follow_direction"):
            train_marine._load_policy(legacy.read_bytes(), task, env=follow)
    for kind in ("policy", "zero"):
        for ms in (1, 2):
            row = result[kind]["pairs"][0][f"{ms}ms"]
            assert row["physics_failure"] and not row["is_success"]
            trace = json.loads((tmp_path / f"evaluation/{kind}-9001-{ms}ms.json").read_text())
            assert "water_vertical_N" in trace["samples"][1]
    if behavior == "hold":
        # Hold initializes a new behavior for the same species, without changing the source.
        source = tmp_path / "hold.zip"
        target = train_marine.Task(species, "locomote")
        with pytest.raises(ValueError, match="Checkpoint"):
            train_marine._load_policy(source.read_bytes(), target)
        other = next(s for s in train_marine.SPECIES if s != species)
        with pytest.raises(ValueError, match="Checkpoint"):
            train_marine._load_policy(source.read_bytes(), train_marine.Task(other))
        fresh = tmp_path / "locomote"
        fresh.mkdir()
        path = train_marine.train(fresh, 4, 43, source, task=target)
        assert train_marine._load_policy(path.read_bytes(), target).num_timesteps == 12

        hold = train_marine._load_policy(source.read_bytes(), task).policy
        for behavior in ("locomote", "follow_direction"):
            # Both moving tasks read live commands. Hold's command weights never received a gradient.
            moving = train_marine.Task(species, behavior)
            with moving.factory() as swimmer:
                policy = train_marine._load_policy(source.read_bytes(), moving, env=swimmer).policy
            for branch in ("policy_net", "value_net"):
                name = f"mlp_extractor.{branch}.0"
                weight = policy.get_submodule(name).weight
                torch.testing.assert_close(weight[:, :-3], hold.get_submodule(name).weight[:, :-3])
                assert not torch.count_nonzero(weight[:, -3:])
                for moment in ("exp_avg", "exp_avg_sq"):
                    assert not torch.count_nonzero(policy.optimizer.state[weight][moment][:, -3:])
            # Activation of the new commands is a training operation only.
            with pytest.raises(ValueError, match="Checkpoint"):
                train_marine._load_policy(source.read_bytes(), moving)


def test_hold_cli_saves_and_reloads_a_policy_for_paired_screening(tmp_path, monkeypatch, capsys):
    from stable_baselines3 import PPO

    from examples.nanaimoteuthis_haggarti import evaluate_hold
    from examples.nanaimoteuthis_haggarti.hold import FinHoldEnv

    # Exercise one real PPO rollout. End only the held-out evaluation trials early.
    original = FinHoldEnv.step

    def short_screen(env, action):
        if env.seed_used == 9001 and env.steps == 2:
            env.data.warning.number[0] = 1
        return original(env, action)

    monkeypatch.setattr(FinHoldEnv, "step", short_screen)
    monkeypatch.setattr(evaluate_hold, "plot_motion", lambda traces, path: None)
    train_marine.main(
        [train_marine.FIN, "--output", str(tmp_path), "--timesteps", "1", "--eval-seeds", "9001", "--no-record-forces"]
    )
    screen = json.loads(capsys.readouterr().out)
    assert screen["screen_only"] and screen["policy"]["passed_both"] == 0
    assert screen["record_forces"] is False
    training = json.loads((tmp_path / "training.json").read_text())
    assert training["requested_decisions"] == 1
    policy = PPO.load(tmp_path / "hold.zip", device="cpu")
    assert policy.num_timesteps == training["trained_decisions"] == train_marine.PPO_KWARGS["n_steps"]
    assert all(torch.isfinite(p).all() for p in policy.policy.parameters())
    for ms in (2, 1):
        result = screen["policy"]["pairs"][0][f"{ms}ms"]
        assert result["physics_failure"] and result["decisions"] == 3
        trace = json.loads((tmp_path / "evaluation" / f"policy-9001-{ms}ms.json").read_text())
        with FinHoldEnv(timestep_s=ms / 1000) as env:
            obs, _ = env.reset(seed=9001)
            assert policy.predict(obs, deterministic=True)[0].tolist() == trace["actions"][0]


def test_hold_intermediate_screen_and_rebuild_without_training(tmp_path, monkeypatch, capsys):

    import stable_baselines3 as sb3

    from examples.nanaimoteuthis_haggarti import evaluate_hold, report_plot
    from examples.nanaimoteuthis_haggarti.hold import FinHoldEnv

    class TinyRollout(sb3.PPO):
        def __init__(self, *args, **kwargs):
            if kwargs.get("_init_setup_model", True):
                kwargs.update(n_steps=8, batch_size=4, n_epochs=1)
            super().__init__(*args, **kwargs)

    # Keep real updates, checkpointing, optimizer state and reporting. Limit physics to short prefixes.
    original = FinHoldEnv.step

    def short(env, action):
        if env.steps == 1:
            env.data.warning.number[0] = 1
        return original(env, action)

    monkeypatch.setattr(sb3, "PPO", TinyRollout)
    monkeypatch.setattr(FinHoldEnv, "step", short)
    monkeypatch.setattr(evaluate_hold, "plot_motion", lambda *args: None)
    monkeypatch.setattr(report_plot, "plot_report", lambda *args: None)
    first = tmp_path / "first"
    train_marine.main(
        [
            train_marine.FIN,
            "--behavior",
            "hold",
            "--timesteps",
            "16",
            "--checkpoint-every",
            "8",
            "--output",
            str(first),
            "--eval-seeds",
            "9001",
            "--record-forces",
        ]
    )
    final = json.loads(capsys.readouterr().out)
    progress = json.loads((first / "progress.json").read_text())
    settings = json.loads((first / "settings.json").read_text())
    assert settings["ppo"]["n_steps"] == 8 and settings["seed"] == 42
    assert settings["decision_s"] == 0.01 and settings["timestep_s"] == 0.002
    assert progress["state"] == "complete" and progress["total_decisions"] == 16
    assert progress["completed_episodes"] == 8 and progress["selected"] is None
    assert final["total_decisions"] == 16 and final["record_forces"]
    for filename, n in [
        ("training.csv", 8),
        ("learning.csv", 2),
        ("reports/checkpoints.csv", 2),
        ("reports/episodes.csv", 16),
        ("reports/strokes.csv", 8),
        ("reports/pairs.csv", 4),
    ]:
        with (first / filename).open() as f:
            assert len(list(csv.DictReader(f))) == n
    middle = first / "checkpoints/hold-8"
    assert json.loads((middle / "screen.json").read_text())["total_decisions"] == 8
    assert (first / "reports/summary.md").read_text().startswith("# Swimmer")
    with (first / "reports/episodes.csv").open() as handle:
        row = next(r for r in csv.DictReader(handle) if r["phase"] == "policy")
    assert row["positive_actuator_work_J"] and row["physics_failure"] == "True"
    assert float(row["return"]) == pytest.approx(sum(float(v) for k, v in row.items() if k.startswith("reward_")))
    train_marine.main(
        [
            train_marine.FIN,
            "--behavior",
            "hold",
            "--timesteps",
            "0",
            "--checkpoint",
            str(middle),
            "--output",
            str(tmp_path / "rescreen"),
            "--eval-seeds",
            "9001",
        ]
    )
    assert json.loads(capsys.readouterr().out)["total_decisions"] == 8
    # A fresh run can resume a periodic archive, with a distinct evaluation-only path above.
    resumed = tmp_path / "resume"
    resumed.mkdir()
    train_marine.train(resumed, 8, 43, middle.with_suffix(".zip"))
    metadata = json.loads((resumed / "settings.json").read_text())
    assert metadata["parent_checkpoint_sha256"] == json.loads((middle / "screen.json").read_text())["checkpoint_sha256"]
    assert metadata["initial_decisions"] == 8
    assert json.loads((resumed / "training.json").read_text())["total_decisions"] == 16


def test_notebook_ppo_defaults_match_installed_sb3(tmp_path, monkeypatch):
    from inspect import signature

    import stable_baselines3 as sb3

    from notebook_support.sb3 import marine_training
    from notebook_support.sb3.experiment import stage_settings
    from notebook_support.sb3.session import TrainingConfig, TrainingSession

    monkeypatch.setattr(marine_training, "preflight", lambda *args, **kwargs: {})
    session = TrainingSession(tmp_path)
    session.configure(TrainingConfig(species="keuppia_levante", embodiment="anatomical"))
    session.open_run()
    (stage,) = session.resolve()
    session.preflight()
    params = stage_settings(session, stage)["hyperparameters"]
    assert params["n_steps"] * train_marine.DECISION_S == pytest.approx(51.2)
    assert params["gamma"] ** 10 == pytest.approx(0.995)
    assert params["gae_lambda"] ** 10 == pytest.approx(0.95)
    for key in ("learning_rate", "n_epochs", "clip_range", "ent_coef"):
        assert params[key] == signature(sb3.PPO).parameters[key].default


def test_settings_record_the_net_weight_each_plant_applies(tmp_path, monkeypatch, tiny_ppo):
    """Keuppia has its own constant. Its settings must follow it even when the two species' values part."""
    from examples.keuppia_levante import swim
    from examples.nanaimoteuthis_haggarti import physics

    monkeypatch.setattr(swim, "NET_WEIGHT_FRACTION", 2 * physics.NET_WEIGHT_FRACTION)
    for species in train_marine.SPECIES:
        task = train_marine.Task(species)
        output = tmp_path / species
        output.mkdir()
        train_marine.train(output, 4, 43, task=task, checkpoint_every=0)
        recorded = json.loads((output / "settings.json").read_text())["net_weight_fraction"]
        with task.factory() as env:
            applied = 1 - env.model.body_gravcomp[1:]
        assert applied == pytest.approx(recorded, rel=1e-9, abs=0)


def test_checkpoints_and_screens_record_the_plant_and_refuse_another(tmp_path, monkeypatch, capsys, tiny_ppo):
    """Screens inside a run pass silently. A changed plant is refused by name unless allowed."""
    import warnings

    from stable_baselines3 import PPO

    from examples.nanaimoteuthis_haggarti import evaluate_hold, physics, report_plot
    from examples.nanaimoteuthis_haggarti.hold import FinHoldEnv
    from examples.shared import marine_plant

    original = FinHoldEnv.step

    def short(env, action):
        if env.steps == 1:
            env.data.warning.number[0] = 1
        return original(env, action)

    monkeypatch.setattr(FinHoldEnv, "step", short)
    monkeypatch.setattr(evaluate_hold, "plot_motion", lambda *args: None)
    monkeypatch.setattr(report_plot, "plot_report", lambda *args: None)
    fin = train_marine.FIN

    def run(name, *options):
        train_marine.main([fin, "--eval-seeds", "9001", "--output", str(tmp_path / name), *options])
        return json.loads(capsys.readouterr().out)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run("run", "--timesteps", "8", "--checkpoint-every", "4")
    assert not [w for w in caught if "plant" in str(w.message)]
    plant = marine_plant.current_plant(fin)
    root = tmp_path / "run"
    settings = json.loads((root / "settings.json").read_text())
    assert settings["plant"] == plant and settings["parent_plant_sha256"] is None
    for screen in (root / "checkpoints/hold-4/screen.json", root / "screen.json"):
        record = json.loads(screen.read_text())
        assert record["plant"] == plant and record["checkpoint_plant_sha256"] == plant["sha256"]
    source = root / "hold.zip"
    assert train_marine._load_policy(source.read_bytes(), train_marine.Task()).marine_plant == plant

    # Even the original 124-input, four-action policy requires explicit species and behavior tags.
    untagged = tmp_path / "untagged.zip"
    model = PPO.load(source, device="cpu")
    del model.marine_species, model.marine_behavior
    model.save(untagged)
    with pytest.raises(ValueError, match="marine_species and marine_behavior"):
        train_marine._load_policy(untagged.read_bytes(), train_marine.Task(), allow_plant_change=True)

    # No override can establish which plant trained an unmarked checkpoint.
    old = tmp_path / "old.zip"
    model = PPO.load(source, device="cpu")
    del model.marine_plant
    model.save(old)
    for budget in ("0", "4"):
        name = f"missing-plant-{budget}"
        with pytest.raises(marine_plant.PlantChangeError, match="no plant fingerprint"):
            run(name, "--checkpoint", str(old), "--timesteps", budget, "--allow-plant-change")
        assert not (tmp_path / name).exists()

    # Doubling a servo gain makes a different plant.
    marine_plant._current_plant.cache_clear()
    monkeypatch.setitem(physics.GAINS, "flap", (2 * physics.GAINS["flap"][0], physics.GAINS["flap"][1]))
    try:
        changed = marine_plant.current_plant(fin)
        assert marine_plant.plant_changes(plant, changed) == [
            "actuators.actuator_biasprm",
            "actuators.actuator_gainprm",
        ]
        # Neither a screen nor further training may use the old plant's policy.
        for budget in ("0", "4"):
            with pytest.raises(marine_plant.PlantChangeError, match="actuator_biasprm, actuators.actuator_gainprm"):
                run(f"refused-{budget}", "--checkpoint", str(source), "--timesteps", budget)
            assert not (tmp_path / f"refused-{budget}").exists()
        (tmp_path / "warm").mkdir()
        with pytest.raises(marine_plant.PlantChangeError, match="--allow-plant-change"):
            train_marine.train(tmp_path / "warm", 4, 43, source, task=train_marine.Task(fin, "locomote"))
        with pytest.warns(UserWarning, match="plant change is allowed"):
            screen = run("allowed", "--checkpoint", str(source), "--timesteps", "0", "--allow-plant-change")
        assert screen["plant"] == changed and screen["checkpoint_plant_sha256"] == plant["sha256"]
        with pytest.warns(UserWarning, match="plant change is allowed"):
            run("continued", "--checkpoint", str(source), "--timesteps", "4", "--allow-plant-change")
        settings = json.loads((tmp_path / "continued" / "settings.json").read_text())
        assert settings["parent_plant_sha256"] == plant["sha256"] and settings["plant"] == changed
        continued = (tmp_path / "continued" / "hold.zip").read_bytes()
        assert train_marine._load_policy(continued, train_marine.Task()).marine_plant == changed
    finally:
        marine_plant._current_plant.cache_clear()


def test_screens_reuse_the_neutral_pairs_of_their_run(tmp_path, monkeypatch, capsys, tiny_ppo):
    """Each start's zero-action pair is simulated once per run, then copied, and a continued run inherits it."""
    from examples.nanaimoteuthis_haggarti import evaluate_hold, report_plot
    from examples.nanaimoteuthis_haggarti.hold import FinHoldEnv

    original = FinHoldEnv.step

    def short(env, action):
        if env.steps == 1:
            env.data.warning.number[0] = 1
        return original(env, action)

    simulated = []
    evaluate = evaluate_hold.evaluate_pair

    def counted(kind, *args, **kwargs):
        simulated.append((kind, args[1]))
        return evaluate(kind, *args, **kwargs)

    monkeypatch.setattr(FinHoldEnv, "step", short)
    monkeypatch.setattr(evaluate_hold, "evaluate_pair", counted)
    monkeypatch.setattr(evaluate_hold, "plot_motion", lambda *args: None)
    monkeypatch.setattr(report_plot, "plot_report", lambda *args: None)

    def run(name, *options):
        root = tmp_path / name
        # Keep both evaluations in this process so the counter sees every neutral rollout.
        train_marine.main([train_marine.FIN, "--workers", "1", "--output", str(root), *options])
        capsys.readouterr()
        return root

    first = run("first", "--timesteps", "12", "--checkpoint-every", "4")
    assert json.loads((first / "screen.json").read_text())["record_forces"] is True
    assert simulated == [("zero", 9001), ("zero", 8006)]
    screens = [first / "checkpoints/hold-4", first / "checkpoints/hold-8", first]
    for seed in (9001, 8006):
        for ms in (2, 1):
            name = f"evaluation/zero-{seed}-{ms}ms.json"
            assert len({(screen / name).read_bytes() for screen in screens}) == 1
    assert len(list((first / "zero_cache").glob("*.json"))) == 2
    # The report reads every screen's traces, as before.
    assert len((first / "reports/checkpoints.csv").read_text().splitlines()) == 1 + len(screens)

    continued = run("continued", "--checkpoint", str(first / "checkpoints/hold-8.zip"), "--timesteps", "4")
    evaluated = run("evaluated", "--checkpoint", str(first / "hold.zip"), "--timesteps", "0")
    assert simulated == [("zero", 9001), ("zero", 8006)]
    for root in (continued, evaluated):
        assert {p.name for p in (root / "zero_cache").iterdir()} == {p.name for p in (first / "zero_cache").iterdir()}
        assert (root / "evaluation/zero-8006-1ms.json").read_bytes() == (first / name).read_bytes()


@pytest.mark.parametrize("species", train_marine.SPECIES)
def test_hold_endurance_replays_selected_bytes_after_ranking(tmp_path, species, monkeypatch, tiny_ppo, capsys):
    """A depth stop is a valid short trial. Exclude it from full-window statistics."""
    import runpy
    import sys

    from examples.nanaimoteuthis_haggarti import evaluate_hold, report_plot
    from examples.shared import swim_report
    from examples.shared.swim_endurance import ENDURANCE_STEM, publish_endurance

    task = train_marine.Task(species)
    env_type = train_marine.FinHoldEnv if task.fin_hold else train_marine.SwimmingEnv
    step = env_type.step

    def depth_stop(env, action):
        if env.steps == 2:
            env.data.qpos[2] += 3
        return step(env, action)

    monkeypatch.setattr(env_type, "step", depth_stop)
    monkeypatch.setattr(evaluate_hold, "plot_motion", lambda *args: None)
    monkeypatch.setattr(report_plot, "plot_report", lambda *args: None)
    for plot in ("_overview", "_motion", "plot_learning"):
        monkeypatch.setattr(swim_report, plot, lambda *args, **kwargs: None)
    # Exercise python -m, where the CLI's Task and an imported Task are distinct classes.
    monkeypatch.delitem(sys.modules, train_marine.__name__)
    monkeypatch.delattr("examples.shared.train_marine")
    monkeypatch.setattr(
        sys, "argv", ["train_marine", species, "--timesteps", "4", "--output", str(tmp_path), "--eval-seeds", "9001"]
    )
    runpy.run_module(train_marine.__name__, run_name="__main__", alter_sys=True)
    capsys.readouterr()
    reports = tmp_path / "reports"
    assert json.loads((tmp_path / "progress.json").read_text())["state"] == "complete"
    selected = json.loads((reports / "summary.json").read_text())["selected"]
    probe = json.loads((reports / f"{ENDURANCE_STEM}.json").read_text())
    assert probe["diagnostic_only"] and probe["training_seed"] == 42
    assert probe["checkpoint_sha256"] == selected["checkpoint_sha256"]
    assert probe["horizon"] == 2000 and probe["settle_steps"] == 400
    rows = probe["episodes"]
    assert {(r["role"], r["timestep_s"]) for r in rows} == {
        (role, dt) for role in ("zero_action", "policy") for dt in (0.002, 0.001)
    }
    assert all(r["seed"] == 9001 and r["length"] == 3 and not r["physics_failure"] for r in rows)
    assert all(r["window_displacement_m"] is None and r["action_alternating_rms"] is None for r in rows)
    assert "20 s Hold diagnostic" in (reports / "summary.md").read_text()
    with pytest.raises(ValueError, match="changed since screening"):
        publish_endurance(tmp_path, task, {**selected, "checkpoint_sha256": "0" * 64}, [9001], allow_plant_change=False)

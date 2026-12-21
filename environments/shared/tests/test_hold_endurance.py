"""Physical Hold windows, pairing, and publication isolation."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from environments.shared.config import load_stage_config
from environments.shared.constants import PUBLICATION_SEED_START
from environments.shared.curriculum.stance_heading_gate import HEADING_GRID_DEG
from environments.shared.hold_timing import ENDURANCE_SECONDS, HOLD_CONTROL_HZ, HOLD_SECONDS, SWIM_TIMESTEPS_S
from environments.shared.model_id import ModelId
from environments.shared.reporting import hold_endurance, stance_report
from environments.shared.result_bundle.inventory import classify
from environments.shared.run_layout import ARTIFACT_LAYOUT, ARTIFACT_LAYOUT_KEY, StageLayout
from environments.shared.species_names import model_ids
from environments.shared.species_registry import env_class
from environments.shared.swimmer_config import SPECIES as SWIMMERS
from examples.shared.train_marine import Task

MODEL = ModelId("compsognathus_longipes", "anatomical")


def _check_timing(env, dt, steps, seconds):
    """Advance real physics once to check the declared policy clock and horizon."""
    env.reset(seed=9001)
    start = env.data.time
    env.step(np.zeros(env.action_space.shape, dtype=env.action_space.dtype))
    assert env.data.time - start == pytest.approx(dt)
    assert dt == 1 / HOLD_CONTROL_HZ == 0.01
    assert steps * dt == seconds
    assert (HOLD_SECONDS, ENDURANCE_SECONDS) == (10, 20)


@pytest.mark.parametrize("model", [m for m in model_ids() if m.embodiment == "anatomical"], ids=str)
def test_land_hold_and_published_endurance_clocks(model, panels):
    cfg = load_stage_config(model, "hold")
    factory = env_class(model)
    with factory(**cfg["env_kwargs"]) as env:
        _check_timing(env, env.dt, env.max_episode_steps, HOLD_SECONDS)

    hold_endurance.endurance_rows(model, cfg, object(), seed=9001, episodes=1, headings=(0,))
    assert len(panels) == 2
    with factory(**panels[0]["env_kwargs"]) as env:
        _check_timing(env, env.dt, env.max_episode_steps, ENDURANCE_SECONDS)
        for panel in panels:
            assert panel["horizon"] == env.max_episode_steps
            assert panel["settle_steps"] * env.dt == 4


@pytest.mark.parametrize("species", SWIMMERS)
@pytest.mark.parametrize("timestep", SWIM_TIMESTEPS_S)
def test_swimmer_hold_and_endurance_clocks(species, timestep):
    assert SWIM_TIMESTEPS_S == (0.002, 0.001)
    factory = Task(species, "hold").factory
    kwargs = {} if timestep == 0.002 else {"timestep_s": timestep}
    for endurance, seconds in ((False, HOLD_SECONDS), (True, ENDURANCE_SECONDS)):
        with factory(**kwargs, endurance=endurance) as env:
            assert env.model.opt.timestep == timestep
            _check_timing(env, env.decision_dt, env.max_steps, seconds)


@pytest.fixture
def panels(monkeypatch):
    """Keep the real constructor and dt, substituting only the costly paired rollouts."""
    calls = []
    selected = object()
    monkeypatch.setattr(stance_report, "_load_policy", lambda *a, **kw: (selected, "selected"))

    def panel(model_id, **kw):
        calls.append(kw)
        episodes = []
        metrics = []
        for i in range(kw["episodes"]):
            policy = kw["predict"] is selected
            drift = (0.06 if i else float("nan")) if policy else 0.05
            metrics.append(
                SimpleNamespace(
                    length=(700 if i else 10) if policy else kw["horizon"],
                    reward=80.0,
                    all_feet_support=1.0,
                    window_displacement_m=drift,
                )
            )
            episodes.append(
                {
                    "seed": kw["seed"] + i,
                    "reached_horizon": not policy,
                    "biped_hold": {"action_alternating_rms": 0.1 if policy else 0.0},
                }
            )
        return {"episodes": episodes, "stance_metrics": metrics}

    monkeypatch.setattr(stance_report, "run_panel", panel)
    return calls


@pytest.mark.parametrize("skip,dt", [(10, 0.02), (5, 0.01)])
def test_matched_whole_scene_turns_use_physical_seconds(panels, skip, dt):
    cfg = load_stage_config(MODEL, "hold")
    cfg["env_kwargs"]["frame_skip"] = skip
    before = cfg["env_kwargs"].copy()
    rows = hold_endurance.endurance_rows(MODEL, cfg, object(), seed=81, episodes=2)
    assert cfg["env_kwargs"] == before
    assert len(rows) == 24
    assert [kw["spawn_yaw"].yaw_deg for kw in panels] == [yaw for yaw in HEADING_GRID_DEG for _ in range(2)]
    for kw in panels:
        assert kw["spawn_yaw"].whole_scene and kw["floor_truth"]
        assert kw["control_dt"] == dt and kw["settle_steps"] * dt == 4
        assert kw["env_kwargs"]["max_episode_steps"] == kw["horizon"] == 20 / dt
        assert (kw["seed"], kw["episodes"]) == (81, 2)


def test_endurance_stays_bound_to_publication_and_never_issues_a_verdict(tmp_path, panels):
    (tmp_path / "provenance.json").write_text(json.dumps({ARTIFACT_LAYOUT_KEY: ARTIFACT_LAYOUT}))
    stage = tmp_path / "stages" / "01_hold"
    models = StageLayout(stage).checkpoints
    models.mkdir(parents=True)
    weights, stats = models / "best_model.zip", models / "best_model_vecnorm.pkl"
    weights.write_bytes(b"selected")
    stats.write_bytes(b"stats")
    cfg = load_stage_config(MODEL, "hold")
    cfg["curriculum_kwargs"]["max_window_displacement_m"] = 0.05
    report = {"episodes": 40, "handoff": stance_report._panel_handoff(str(weights), str(stats), zero_action=False)}
    hold_endurance.publish_hold_endurance(MODEL, cfg, stage, models, report)
    target = stage / "evaluation" / "hold_gate_probe_endurance"
    probe = json.loads(target.with_suffix(".json").read_text())
    assert probe["diagnostic_only"] and "passed" not in probe
    assert probe["handoff"] == report["handoff"]
    assert all(kw["plant_identity"] is not None and kw["seed"] == PUBLICATION_SEED_START for kw in panels)
    assert classify(target.with_suffix(".json").relative_to(tmp_path).as_posix(), model_id=MODEL) == ("hold", "probe")
    first, partial, ref, _ = probe["episodes"][:4]
    assert first["window_displacement_m"] is None and first["over_drift_limit"] is None
    assert partial["over_drift_limit"] and not partial["reached_horizon"]
    assert partial["action_alternating_rms"] == 0.1
    assert ref["role"] == "zero_action" and ref["over_drift_limit"] is False
    summary = target.with_suffix(".txt").read_text()
    assert "6/6 over 50.00 mm" in summary and "Zero action 12/12 full" in summary
    assert all(f"{yaw:g}°" in summary for yaw in HEADING_GRID_DEG)
    # A replacement after judgement must not inherit the earlier probe.
    stats.write_bytes(b"changed")
    hold_endurance.publish_hold_endurance(MODEL, cfg, stage, models, report)
    assert not list(target.parent.glob("hold_gate_probe_endurance.*"))
    panels.clear()
    hold_endurance.publish_hold_endurance(MODEL, cfg, stage, models, {**report, "episodes": 1})
    assert not panels

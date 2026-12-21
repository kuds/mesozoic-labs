"""Exercise recorded Hold configs with synthetic episodes, independent of training."""

import json
from dataclasses import replace
from itertools import product

import pytest

from environments.shared.config import load_stage_config, save_stage_config
from environments.shared.curriculum.stance_heading_gate import HEADING_GRID_DEG
from environments.shared.hold_timing import SWIM_TIMESTEPS_S
from environments.shared.model_id import ModelId
from environments.shared.plant_contract import current_plant_identity
from environments.shared.reporting.hold_endurance import ENDURANCE_STEM
from environments.shared.run_layout import ARTIFACT_LAYOUT, ARTIFACT_LAYOUT_KEY, REPORT_LAYOUT, REPORT_LAYOUT_KEY
from environments.shared.scripts.compare_hold_endurance import compare_hold_endurance, main
from environments.shared.species_registry import env_class
from environments.shared.swimmer_config import SPECIES
from environments.shared.task_fingerprint import stage_task_fingerprint


def _run(root, seed, *, marine=False, digest="same", drift=0.01, **overrides):
    root.mkdir()
    if marine:
        identity = dict(species=SPECIES[0], behavior="hold")
        settings = dict(**identity, seed=seed or 42, requested_decisions=1000 if seed else 0, plant={"sha256": digest})
        (root / "settings.json").write_text(json.dumps(settings))
        folder = root / "reports"
        identity.update(training_seed=seed, plant_sha256=digest)
        condition, grid = "timestep_s", SWIM_TIMESTEPS_S
    else:
        model = ModelId("compsognathus_longipes", "anatomical")
        provenance = {ARTIFACT_LAYOUT_KEY: ARTIFACT_LAYOUT, REPORT_LAYOUT_KEY: REPORT_LAYOUT, "training_seed": seed}
        (root / "provenance.json").write_text(json.dumps(provenance))
        stage = root / "stages" / "01_hold"
        stage.mkdir(parents=True)
        cfg = load_stage_config(model, "hold")
        plant = current_plant_identity(model)
        if digest == "changed":
            plant = replace(plant, physics_sha256="sha256:" + "a" * 64)
        task = stage_task_fingerprint(model, 1, stage_config=cfg, plant_identity=plant)
        save_stage_config(
            stage,
            1,
            cfg,
            "PPO",
            extra={"seed": seed},
            env_class=env_class(model),
            model_id=model,
            plant_identity=plant,
            task_fingerprint=task,
        )
        identity = dict(**model.record(), training_seed=seed, task_sha256=task["task_sha256"])
        folder = stage / "evaluation"
        condition, grid = "yaw_deg", HEADING_GRID_DEG
    rows = [
        {
            condition: c,
            "seed": reset,
            "role": role,
            "control_dt": 0.01,
            "length": 2000,
            "reached_horizon": True,
            "window_displacement_m": drift if role == "policy" else 0.02,
            "action_alternating_rms": 0.3 if role == "policy" else 0.0,
        }
        for c, reset, role in product(grid, (9001, 9002), ("policy", "zero_action"))
    ]
    report = dict(
        **identity,
        schema="hold_endurance/v1",
        diagnostic_only=True,
        control_dt=0.01,
        horizon=2000,
        settle_steps=400,
        max_window_displacement_m=0.05,
        reset_seeds=[9001, 9002],
        episodes=rows,
    )
    report.update(overrides)
    folder.mkdir()
    path = folder / f"{ENDURANCE_STEM}.json"
    path.write_text(json.dumps(report))
    return path


def test_uses_training_seeds_equally_and_only_matched_full_measurements(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    path = _run(a, 42, drift=0.01)
    _run(b, 60, drift=0.05)
    report = json.loads(path.read_text())
    rows = report["episodes"]
    rows[0].update(length=800, reached_horizon=False, window_displacement_m=1.0)
    rows[2]["action_alternating_rms"] = None
    rows.pop()
    rows.reverse()
    path.write_text(json.dumps(report))
    (result,) = compare_hold_endurance([b, a])
    assert result["diagnostic_only"] and result["reset_seeds"] == [9001, 9002]
    assert result["training_seeds"] == [42, 60]
    assert result["policy_full"] == result["zero_action_full"] == 23
    assert result["expected_pairs"] == 24
    assert result["missing_pairs"] == 1
    assert result["incomplete_pairs"] == 1
    assert result["paired_full"] == 22
    drift = result["window_displacement_m"]
    assert drift["policy"] == pytest.approx(dict(median=0.03, min=0.01, max=0.05))
    assert drift["zero_action"]["median"] == 0.02
    assert drift["pairs"] == 22
    assert result["action_alternating_rms"]["pairs"] == 21
    assert result["action_alternating_rms"]["unmeasured_full_pairs"] == 1


def test_separates_water_clocks_and_excludes_screening_only_runs(tmp_path, capsys):
    roots = [tmp_path / name for name in ("land", "water", "screen")]
    _run(roots[0], 42)
    path = _run(roots[1], 42, marine=True)
    _run(roots[2], None, marine=True)
    (roots[2] / "settings.json").unlink()
    report = json.loads(path.read_text())
    for row in report["episodes"]:
        row["physics_failure"] = row["timestep_s"] == 0.002 and row["role"] == "policy"
    path.write_text(json.dumps(report))
    args = list(map(str, roots))
    main([*args, "--json"])
    land, fine, coarse = json.loads(capsys.readouterr().out)
    assert land["timestep_s"] is None
    assert fine["timestep_s"] == 0.001 and fine["paired_full"] == 2
    assert coarse["timestep_s"] == 0.002 and coarse["paired_full"] == 0
    assert coarse["window_displacement_m"]["policy"] is None
    assert fine["training_seeds"] == [42] and fine["unassigned"] == 1
    main(args)
    out = capsys.readouterr().out
    assert "six headings" in out and "1 ms" in out and "2 ms" in out
    assert "Drift (m)" in out and "normalized" in out and "n/a" in out


@pytest.mark.parametrize("marine", [True, False])
def test_rejects_changed_plant_clock_and_repeated_training_seed(tmp_path, marine):
    a, b, c = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    _run(a, 42, marine=marine)
    _run(b, 80, marine=marine, digest="changed")
    _run(c, 60, marine=marine, settle_steps=200)
    with pytest.raises(ValueError, match="Duplicate training seed"):
        compare_hold_endurance([a, a])
    with pytest.raises(ValueError, match="protocol"):
        compare_hold_endurance([a, b])
    with pytest.raises(ValueError, match="timing"):
        compare_hold_endurance([c])


def test_absent_resets_are_missing_and_mismatched_panels_are_refused(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    path = _run(a, 42, marine=True)
    _run(b, 60, marine=True, reset_seeds=[9001, 9002, 9003])
    report = json.loads(path.read_text())
    report["episodes"] = [row for row in report["episodes"] if row["seed"] == 9001]
    path.write_text(json.dumps(report))
    for result in compare_hold_endurance([a]):
        assert result["expected_pairs"] == 2 and result["missing_pairs"] == 1
    with pytest.raises(ValueError, match="protocol"):
        compare_hold_endurance([a, b])
    report["episodes"].append(report["episodes"][0])
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="duplicate trial"):
        compare_hold_endurance([a])


def test_rejects_stale_reports_from_other_tasks_or_checkpoints(tmp_path):
    land, water = tmp_path / "land", tmp_path / "water"
    _run(land, 42, task_sha256="other-task")
    path = _run(water, 42, marine=True, checkpoint_sha256="replaced")
    selected = {"checkpoint_sha256": "current", "plant_sha256": "same", "seeds": "9001 9002"}
    (path.parent / "summary.json").write_text(json.dumps({"selected": selected}))
    for root in (land, water):
        with pytest.raises(ValueError, match="identity"):
            compare_hold_endurance([root])

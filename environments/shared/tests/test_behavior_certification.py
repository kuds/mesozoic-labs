"""Skill gates and comparable seeded panels for command/terrain behaviors."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from environments.shared.behavior_certification import (
    _panel_env,
    judge_behavior_panel,
    load_certification_rules,
)
from environments.shared.model_id import ModelId

TYRANNOSAURUS_REX = ModelId("tyrannosaurus_rex", "anatomical")

ROOT = Path(__file__).resolve().parents[3]


def _identity():
    """The task fingerprint's sections the judge reads (consolidation PR-9)."""
    return {
        "species": "tyrannosaurus_rex",
        "embodiment": "anatomical",
        "command": {"config": {"stop_probability": 0.15, "turn_increment_max": 0.5}},
        "env": {
            "course_distance": 10.0,
            "terrain": {"apron_radius": 3.0, "blend_width": 1.5},
            "terrain_sampler": {"flat": 1, "bumps": 1, "mixed": 0, "sloped": 0, "depressions": 0},
        },
    }


def _report(families=("flat", "bumps"), per_family=20):
    episodes = []
    for i in range(per_family * len(families)):
        events = [
            {"eligible": True, "heading_active": True, "desired_heading": 0.0, "settled": True},
            {"eligible": True, "heading_active": True, "desired_heading": 0.3, "settled": True},
            {"eligible": True, "heading_active": False, "desired_heading": 0.3, "settled": True},
        ]
        family = families[i % len(families)]
        episodes.append(
            {
                "episode_seed": 820001 + i,
                "terrain_family": family,
                "terrain": {"family": "flat_plane"}
                if family == "flat"
                else {"config": {"mode": "gentle", "template": family}},
                "horizon_s": 25.0,
                "full_horizon": True,
                "fall": False,
                "tracking_fraction": 0.9,
                "max_course_progress_m": 10.0,
                "events": events,
            }
        )
    return {
        "protocol": {
            "episode_seeds": [e["episode_seed"] for e in episodes],
            "environment_run_seed": 810001,
            "terrain_selection": "balanced_round_robin",
            "terrain_family_order": list(families),
            "horizon_steps": 2500,
            "dt": 0.01,
        },
        "terrain_coverage": {
            "enabled_families": list(families),
            "evaluated_families": list(families),
            "missing_families": [],
            "complete": True,
        },
        "episodes": episodes,
        "model_sha256": "sha256:" + "a" * 64,
        "normalization_sha256": "sha256:" + "b" * 64,
    }


@pytest.mark.parametrize(
    "problem", ["run", "training", "seeds", "protocol", "order", "surface", "omitted", "extra", "rules"]
)
def test_only_the_registered_seed_and_terrain_plan_can_certify(problem):
    report = _report()
    rules = load_certification_rules()
    if problem == "run":
        report["protocol"]["environment_run_seed"] = 42
    elif problem == "training":
        report["training_lineage"] = {"seed": 820007}
    elif problem == "seeds":
        for index, episode in enumerate(report["episodes"]):
            episode["episode_seed"] = 42 + index
        report["protocol"]["episode_seeds"] = list(range(42, 82))
    elif problem == "protocol":
        report["protocol"]["episode_seeds"][0] += 1
    elif problem == "order":
        report = _report(families=("bumps", "flat"))
    elif problem == "surface":
        report["episodes"][1]["terrain"] = {"family": "flat_plane"}
    elif problem == "omitted":
        report = _report(families=("flat",))
    elif problem == "extra":
        report = _report(per_family=21)
    elif problem == "rules":
        rules["certification_run_seed"] = report["protocol"]["environment_run_seed"] = 42
    assert not judge_behavior_panel(report, _identity(), rules)["passed"]


def test_gate_requires_all_families_and_measured_commands():
    report = _report()
    result = judge_behavior_panel(report, _identity())
    assert result["passed"] and not result["failures"]
    assert result["families"]["bumps"]["survival_lcb"] > 0.8
    for episode in report["episodes"]:
        if episode["terrain_family"] == "bumps":
            episode["tracking_fraction"] = 0.2
    result = judge_behavior_panel(report, _identity())
    assert not result["passed"]
    assert any("bumps: skill-success" in failure for failure in result["failures"])
    assert result["families"]["flat"]["successful"] == 20


@pytest.mark.parametrize(
    "problem",
    ["short", "small_panel", "no_stops", "no_turns", "stationary", "falls", "nan", "duplicate_seed", "missing_family"],
)
def test_incomplete_or_bad_evidence_cannot_be_certified(problem):
    report = _report()
    if problem == "small_panel":
        report = _report(per_family=5)
    elif problem == "duplicate_seed":
        report["episodes"][1]["episode_seed"] = report["episodes"][0]["episode_seed"]
    elif problem == "missing_family":
        report["terrain_coverage"]["enabled_families"].append("depressions")
    else:
        for episode in report["episodes"]:
            if problem == "short":
                episode["horizon_s"] = 1
            elif problem == "no_stops":
                episode["events"] = episode["events"][:2]
            elif problem == "no_turns":
                for event in episode["events"]:
                    event["desired_heading"] = 0
            elif problem == "stationary":
                episode["max_course_progress_m"] = 0
            elif problem == "falls":
                episode.update(full_horizon=False, fall=True)
            elif problem == "nan":
                episode["tracking_fraction"] = float("nan")
    assert not judge_behavior_panel(report, _identity())["passed"]


def test_gate_rules_pin_the_documented_thresholds_and_hold_no_comparison_table():
    """The certificate rules are the documented gate; the paired-comparison table left with consolidation PR-5."""
    rules = load_certification_rules()
    assert rules["version"] == "direction-terrain-certification/v1"
    assert rules["episodes_per_family"] == 20
    assert rules["minimum_horizon_s"] == 20.0
    assert rules["minimum_survival_lcb"] == 0.80
    assert rules["minimum_success_lcb"] == 0.60
    assert "comparison" not in rules
    assert not any(key.startswith("comparison") for key in rules)
    assert "certification_seeds" not in rules
    assert judge_behavior_panel(_report(), _identity(), rules)["rules"] == rules


@pytest.mark.parametrize("behavior", ["follow_direction", "mixed_terrain", "terrain_contact", "difficult_terrain"])
def test_real_panel_env_preserves_identity_and_stratifies_actual_ground(behavior):
    pytest.importorskip("mujoco")
    from environments.shared.behavior_evaluation import terrain_family_from_reset
    from environments.shared.train_behaviors import create_behavior_env, read_recipe

    recipe = ROOT / "configs/tyrannosaurus_rex/anatomical/behaviors" / f"{behavior}.toml"
    _, commands, terrain, kwargs = read_recipe(recipe, TYRANNOSAURUS_REX)
    original = create_behavior_env(TYRANNOSAURUS_REX, commands=commands, terrain=terrain, run_seed=17, **kwargs)
    panel = _panel_env(TYRANNOSAURUS_REX, recipe, 910001)
    try:
        # Consolidation PR-8: the panel is the recipe's own env; its reset option stratifies the families.
        assert type(panel) is type(original)
        assert panel.run_seed == 910001
        assert panel.task_fingerprint == original.task_fingerprint
        expected = {
            "follow_direction": ("flat",),
            "mixed_terrain": ("flat", "mixed"),
            "terrain_contact": ("flat", "terrain_contact"),
        }
        assert panel.terrain_families == expected.get(behavior, ("flat", "sloped", "bumps", "depressions", "mixed"))
        hashes = {}
        for family in panel.terrain_families:
            observation, info = panel.reset(seed=920001, options={"terrain_family": family})
            assert terrain_family_from_reset(info) == family
            assert np.isfinite(observation).all()
            assert panel.task_fingerprint == original.task_fingerprint
            hashes[family] = None if panel.terrain is None else panel.terrain.normalized_heights.copy()
            _, info2 = panel.reset(seed=920001, options={"terrain_family": family})
            assert info == info2
            if hashes[family] is not None:
                np.testing.assert_array_equal(hashes[family], panel.terrain.normalized_heights)
    finally:
        panel.close()
        original.close()


def test_the_saved_panel_scores_a_checkpoint_only_on_its_own_task(monkeypatch, tmp_path):
    """The panel compares its env's task fingerprint with the saved one: the only guard that a checkpoint is scored
    on its own recipe's env (the loader compares the saved stamp with the handed fingerprint and reads the env for
    shapes only), so another recipe's env is refused before anything is loaded."""
    pytest.importorskip("mujoco")
    import sys
    from types import SimpleNamespace

    from environments.shared.behavior_certification import evaluate_saved_panel

    class Reached(Exception):
        """The loader or the evaluator was called: the panel accepted its env."""

    def reached(*args, **kwargs):
        raise Reached

    # Stand-ins for the SB3 modules the panel imports, so this runs without SB3 and loads nothing.
    for name, attribute in (
        ("behavior_checkpoint", "load_behavior_checkpoint"),
        ("behavior_evaluation", "evaluate_behavior"),
    ):
        monkeypatch.setitem(sys.modules, f"environments.shared.{name}", SimpleNamespace(**{attribute: reached}))
    recipes = ROOT / "configs/tyrannosaurus_rex/anatomical/behaviors"
    env = _panel_env(TYRANNOSAURUS_REX, recipes / "follow_direction.toml", 910001)
    try:
        saved = env.task_fingerprint
    finally:
        env.close()
    model, normalization = tmp_path / "model.zip", tmp_path / "vecnormalize.pkl"
    model.write_bytes(b"selected-model")
    normalization.write_bytes(b"paired-stats")
    panel = {
        "model_path": model,
        "normalization_path": normalization,
        "model_id": TYRANNOSAURUS_REX,
        "identity": saved,
        "output_dir": tmp_path,
        "run_seed": 910001,
        "seed_start": 920001,
        "episodes": 1,
    }
    with pytest.raises(ValueError, match="^Certification environment differs from the saved task fingerprint$"):
        evaluate_saved_panel(recipe_path=recipes / "sloped_terrain.toml", **panel)
    with pytest.raises(Reached):
        evaluate_saved_panel(recipe_path=recipes / "follow_direction.toml", **panel)


@pytest.mark.parametrize("command", ["stop", "turn"])
def test_unexposed_episodes_cannot_hide_command_specific_failures(command):
    report = _report()
    for family in ("flat", "bumps"):
        rows = [row for row in report["episodes"] if row["terrain_family"] == family]
        for index, episode in enumerate(rows):
            if index >= 5:
                if command == "stop":
                    episode["events"] = episode["events"][:2]
                else:
                    for event in episode["events"]:
                        event["desired_heading"] = 0.0
            elif index < 3:
                episode["events"][-1 if command == "stop" else 1]["settled"] = False
    result = judge_behavior_panel(report, _identity())
    assert not result["passed"]
    for family in ("flat", "bumps"):
        measured = result["families"][family]
        assert measured["successful"] == 17
        assert measured["success_lcb"] > 0.6
        assert measured["commands"][command] == {
            "exposed_episodes": 5,
            "successful_episodes": 2,
            "success_fraction": 0.4,
        }
        assert any(f"{family}: {command} success fraction" in failure for failure in result["failures"])


@pytest.mark.parametrize("distance", [0.2, 0.5, 0.75])
def test_small_species_must_leave_the_flat_apron_and_blend(distance):
    identity = _identity()
    identity["env"]["course_distance"] = 0.4
    identity["env"]["terrain"] = {"apron_radius": 0.5, "blend_width": 0.25}
    report = _report()
    for episode in report["episodes"]:
        episode["max_course_progress_m"] = distance
    result = judge_behavior_panel(report, identity)
    assert not result["passed"]
    assert result["families"]["flat"]["successful"] == 20
    assert result["families"]["bumps"]["successful"] == 0
    assert result["families"]["bumps"]["terrain_departure_episodes"] == 0
    assert result["families"]["bumps"]["terrain_departure_radius_m"] == 0.75
    for episode in report["episodes"]:
        episode["max_course_progress_m"] = 0.76
    assert judge_behavior_panel(report, identity)["passed"]


@pytest.mark.parametrize("terrain", [None, {}, {"apron_radius": 0.5, "blend_width": float("nan")}])
def test_nonflat_gate_refuses_missing_or_invalid_surface_dimensions(terrain):
    identity = _identity()
    identity["env"]["terrain"] = terrain
    result = judge_behavior_panel(_report(), identity)
    assert not result["passed"]
    assert any("apron and blend dimensions" in failure for failure in result["failures"])

"""The locomote stage's warm-start noise-tolerance scan (``scripts/warm_start_noise_scan.py``): report only.

The grid, the stand counts, the answer and the refusals before anything loads
are pure and run everywhere.  The rollouts use tiny real PPO hold parents
(:func:`tiny_parent`), saved as a run's hold stage directory holds its
handoff pair, stamped with the model's current plant identity and with the
command slice of their statistics at identity, as training saves a hold
(decision D-D60), so the selector, the loader's plant checks, the warm
start's policy preparation and the live locomote env run as on a real parent.
Every committed locomote stage is a live command stage (decision D-D62), and the scan
rolls it at the cruise ramp's start.  The smoke runs cover a T. rex, the
Compsognathus robot (a 0.01 s and a 0.02 s control step, two different
plants) and a critic-phase, mirror-KL T. rex parent (the kind of the T. rex's
certified hold) on two seeds, one noise stream and a short horizon.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple, cast

import numpy as np
import pytest

from environments.shared.model_id import ModelId
from environments.shared.scripts import warm_start_noise_scan as scan
from environments.shared.stage_manifest import StageManifest, load_stage_manifest, load_stage_manifest_file

TYRANNOSAURUS_REX = ModelId("tyrannosaurus_rex", "anatomical")
COMPSOGNATHUS_LONGIPES_ROBOT = ModelId("compsognathus_longipes", "robot")
ALL_MODELS = (
    TYRANNOSAURUS_REX,
    ModelId("velociraptor_mongoliensis", "anatomical"),
    ModelId("compsognathus_longipes", "anatomical"),
    COMPSOGNATHUS_LONGIPES_ROBOT,
    ModelId("brachiosaurus_altithorax", "anatomical"),
    ModelId("dibothrosuchus_elaphros", "anatomical"),
    ModelId("allosaurus_fragilis", "anatomical"),
    ModelId("triceratops_horridus", "anatomical"),
    ModelId("triceratops_horridus", "robot"),
)
#: Walking pilot 3's parent: its largest learned log_std (tail_1_yaw) and its smallest (a knee).
PILOT3_PARENT_LOG_STD = (-2.2006, -4.96, -4.37, -2.96)
SMOKE_SEEDS = "3042,3043"
SMOKE_HORIZON = 12
TYRANNOSAURUS_REX_ARGS = ["--species", "tyrannosaurus_rex", "--embodiment", "anatomical"]
#: A panel that keeps a refusal test short even if the refusal regressed.
SHORT = ["--seeds", "3042", "--streams", "1", "--horizon", "2", "--log-std", "-2"]


def _row(value: float, stood: int, episodes: int = 120) -> dict[str, Any]:
    return {"log_std": value, "std": float(np.exp(value)), "stood": stood, "episodes": episodes}


def _reference(stood: int, episodes: int) -> dict[str, Any]:
    return {"stood": stood, "episodes": episodes}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------------------------------- the grid


def test_the_default_grid_is_centred_on_the_parents_largest_learned_log_std_on_the_step_lattice():
    grid = scan.default_grid(PILOT3_PARENT_LOG_STD)
    # -2.2006 rounds to -2.25; the first pass runs -0.5 below it to +1.0 above it in 0.25 steps.
    assert scan.grid_reference(PILOT3_PARENT_LOG_STD) == pytest.approx(-2.2006)
    assert scan.grid_centre(PILOT3_PARENT_LOG_STD) == -2.25
    assert grid == tuple(-2.75 + 0.25 * index for index in range(7))
    # Pilot 3's own grid is the first pass's middle, its answer -2.0 included.
    assert {-2.5, -2.25, -2.0, -1.75, -1.5} <= set(grid)


def test_a_parent_on_the_lattice_is_its_own_centre_and_the_grid_moves_with_the_parent():
    assert scan.default_grid([-2.0, -3.0])[2] == -2.0
    assert scan.default_grid([-1.0])[0] == -1.5
    assert scan.default_grid([-1.0])[-1] == 0.0
    # The centre is on the 0.125 lattice, so a parent between two 0.25 steps keeps its own centre.
    assert scan.default_grid([-2.13])[2] == -2.125
    assert all(value / scan.REFINE_STEP == round(value / scan.REFINE_STEP) for value in scan.default_grid([-2.13]))
    with pytest.raises(scan.NoiseScanError, match="finite"):
        scan.default_grid([float("nan")])


def test_the_refinement_halves_the_gap_above_the_first_passs_answer():
    rows = [_row(-2.5, 120), _row(-2.25, 120), _row(-2.0, 120), _row(-1.75, 91), _row(-1.5, 9)]
    # Pilot 3's first pass: -2.0 stood and -1.75 fell, so the refinement is the -1.875 pilot 3 added.
    assert scan.refinement(rows) == -1.875
    # A value below the answer that fell does not move it: the refinement follows the literal answer.
    assert scan.refinement([_row(-2.5, 119), _row(-2.25, 120), _row(-2.0, 100)]) == -2.125


def test_there_is_no_refinement_when_the_edge_lies_outside_the_first_pass():
    # Nothing stood: the edge is below the grid.
    assert scan.refinement([_row(-2.5, 100), _row(-2.25, 50)]) is None
    # The largest value stood: the edge is above the grid.
    assert scan.refinement([_row(-2.5, 120), _row(-2.25, 120)]) is None
    # The next value up is already one refinement step away.
    assert scan.refinement([_row(-2.0, 120), _row(-1.875, 100)]) is None


def test_explicit_values_are_sorted_and_a_repeat_is_refused():
    assert scan.checked_grid([-1.5, -2.0, -1.75]) == (-2.0, -1.75, -1.5)
    with pytest.raises(scan.NoiseScanError, match="repeats"):
        scan.checked_grid([-2.0, -2.0])
    with pytest.raises(scan.NoiseScanError, match="finite"):
        scan.checked_grid([float("inf")])


# ---------------------------------------------------------------------------------------------------- the summary


def _episode(stream: int, seed: int, *, stood: bool, reason: str | None = None, lifts: int | None = 3) -> dict:
    return {
        "seed": seed,
        "stream": stream,
        "length": 10 if stood else 4,
        "stood": stood,
        "termination_reason": None if stood else reason,
        "return": 1.0,
        "lift_offs": lifts,
        "forward_displacement_m": -0.1 if stood else 0.5,
        "nonfinite": False,
        "clipped_fraction": 0.0,
    }


def test_the_stand_count_is_per_stream_and_the_readouts_read_the_standing_episodes_only():
    by_stream = [
        [_episode(0, 3042, stood=True), _episode(0, 3043, stood=False, reason="fallen")],
        [_episode(1, 3042, stood=True, lifts=0), _episode(1, 3043, stood=False, reason="head_contact")],
        [_episode(2, 3042, stood=False, reason="fallen"), _episode(2, 3043, stood=True)],
    ]
    row = scan.summarize_setting(-2.0, by_stream)
    assert (row["label"], row["kind"]) == ("-2", "grid")
    assert row["stood_per_stream"] == [1, 1, 1]
    assert (row["stood"], row["episodes"], row["stand_rate"]) == (3, 6, 0.5)
    assert row["ends"] == {"fallen": 2, "head_contact": 1}
    assert row["lift_offs_per_standing_episode"] == pytest.approx(2.0)
    assert row["standing_episodes_with_lift_off"] == 2
    assert row["forward_displacement_mean_m"] == pytest.approx(-0.1)
    assert row["mean_length"] == pytest.approx(7.0)
    assert row["std"] == pytest.approx(np.exp(-2.0)) and row["nonfinite_episodes"] == 0


def test_the_reference_rows_carry_their_std_the_mean_none_and_the_parents_own_its_range():
    by_stream = [[_episode(0, 3042, stood=True)]]
    mean = scan.summarize_setting(scan.MEAN, by_stream)
    assert (mean["label"], mean["kind"], mean["log_std"], mean["std"]) == ("mean", "mean", None, 0.0)
    own = scan.summarize_setting(scan.OWN, by_stream, parent_log_std=[-3.0, -2.0])
    assert (own["label"], own["kind"], own["log_std"], own["std"]) == ("own", "own", None, None)
    assert own["std_range"] == pytest.approx([np.exp(-3.0), np.exp(-2.0)])
    assert scan._std_text(own) == f"{np.exp(-3.0):.3f}-{np.exp(-2.0):.3f}"
    assert scan._std_text(mean) == "0.000"


def test_a_nonfinite_episode_is_counted_and_kept_out_of_the_means_and_the_json_writes_first(tmp_path):
    bad = {**_episode(0, 3043, stood=False, reason="nonfinite_state"), "return": None, "nonfinite": True}
    bad["forward_displacement_m"] = None
    row = scan.summarize_setting(-1.0, [[_episode(0, 3042, stood=True), bad]])
    assert row["nonfinite_episodes"] == 1 and row["mean_return"] == pytest.approx(1.0)
    json.dumps(row, allow_nan=False)
    # A record the JSON cannot hold leaves neither file: the JSON is written before the table.
    with pytest.raises(ValueError):
        scan.write_scan(tmp_path / "out", {"settings": [{"return": float("nan")}]}, "table\n")
    assert not (tmp_path / "out" / scan.SCAN_TEXT).exists()


def test_the_answer_is_the_largest_value_at_which_every_episode_stood():
    rows = [_row(-2.25, 120), _row(-2.0, 120), _row(-1.875, 116), _row(-1.75, 91)]
    answer = scan.largest_standing(rows[::-1])  # order does not matter
    assert answer["log_std"] == -2.0 and answer["below_first_failure_log_std"] == -2.0
    assert (answer["next_log_std"], answer["next_stood"]) == (-1.875, 116)
    assert (answer["first_failing_log_std"], answer["first_failing_stood"]) == (-1.875, 116)
    assert not answer["edge_above_grid"] and answer["failing_below"] == []
    line = scan.recommendation_line(
        answer,
        walk_config="configs/x/locomote.toml",
        references={scan.MEAN: _reference(40, 40), scan.OWN: _reference(120, 120)},
    )
    assert "-2 (std 0.135, 120/120)" in line and "-1.875, stood 116/120" in line
    assert "mean action, without noise, stood 40/40, and its own learned log_std 120/120" in line
    assert "maintainer's decision" in line and "sets nothing" in line
    assert "shortened" not in line


def test_a_value_standing_above_a_failure_is_the_answer_and_the_value_below_the_first_failure_is_named():
    # docs/NEXT_STEPS.md's "largest value at which 120/120 stand" is -1.75; -1.875 below it fell by one episode.
    answer = scan.largest_standing([_row(-2.0, 120), _row(-1.875, 119), _row(-1.75, 120), _row(-1.5, 60)])
    assert answer["log_std"] == -1.75 and (answer["next_log_std"], answer["next_stood"]) == (-1.5, 60)
    assert answer["below_first_failure_log_std"] == -2.0 and answer["failing_below"] == [-1.875]
    line = scan.recommendation_line(answer, walk_config="c")
    assert "is -1.75" in line and "-1.875 below it did not stand every episode" in line
    assert "the largest value with every smaller grid value standing too is -2" in line


def test_the_edges_no_value_standing_and_every_value_standing():
    none = scan.largest_standing([_row(-2.0, 100), _row(-1.5, 9)])
    assert none["log_std"] is None and none["first_failing_log_std"] == -2.0
    assert none["below_first_failure_log_std"] is None
    assert "no grid value stood every episode" in scan.recommendation_line(none, walk_config="c")
    every = scan.largest_standing([_row(-2.0, 120), _row(-1.5, 120)])
    assert every["log_std"] == -1.5 and every["edge_above_grid"] and every["next_log_std"] is None
    assert "edge lies above the grid" in scan.recommendation_line(every, walk_config="c")
    lowest = scan.largest_standing([_row(-2.0, 119), _row(-1.5, 120)])
    assert lowest["log_std"] == -1.5 and lowest["below_first_failure_log_std"] is None
    assert "no grid value stood every episode with every smaller value" in scan.recommendation_line(
        lowest, walk_config="c"
    )


def test_when_no_grid_value_stands_the_line_says_whether_the_mean_action_stood():
    none = scan.largest_standing([_row(-2.0, 0, 2), _row(-1.0, 0, 2)])
    stood = scan.recommendation_line(
        none, walk_config="c", references={scan.MEAN: _reference(2, 2), scan.OWN: _reference(1, 2)}
    )
    assert "the edge lies below the grid (scan lower values with --log-std)" in stood
    fell = scan.recommendation_line(
        none, walk_config="c", references={scan.MEAN: _reference(0, 2), scan.OWN: _reference(0, 2)}
    )
    assert "falls in this env without noise too" in fell and "scan lower values" not in fell


def test_a_shortened_panel_is_named_in_the_line():
    assert scan._protocol_note(seeds=scan.DEFAULT_SEEDS, streams=3, horizon=1000, episode_steps=1000) is None
    note = scan._protocol_note(seeds=(3042, 3043), streams=1, horizon=30, episode_steps=1000)
    assert note is not None and "2 seeds x 1 stream to 30 of the locomote stage's 1000 steps" in note
    every = scan.largest_standing([_row(-1.5, 2, 2)])
    assert note in scan.recommendation_line(every, walk_config="c", protocol=note)


def test_default_scan_cli_uses_calibration_seeds_and_can_replay_the_historical_panel():
    parser = scan._parser()
    argv = [*TYRANNOSAURUS_REX_ARGS, "--stage-dir", "01_hold"]
    assert scan._seeds(parser, parser.parse_args(argv)) == scan.DEFAULT_SEEDS == tuple(range(12042, 12082))
    replay = parser.parse_args([*argv, "--seed", "3042"])
    seeds = scan._seeds(parser, replay)
    assert seeds == tuple(range(3042, 3082))
    note = scan._protocol_note(seeds=seeds, streams=3, horizon=1000, episode_steps=1000)
    assert note == "the full panel with custom reset seeds 3042-3081"
    extended = scan._protocol_note(seeds=seeds, streams=4, horizon=1000, episode_steps=1000)
    assert extended and "a custom panel" in extended and "3042-3081" in extended


@pytest.mark.parametrize("model_id", ALL_MODELS, ids=str)
def test_default_noise_scan_is_independent_of_selection_and_certification(model_id):
    from environments.shared.command_tracking_panel import plan_command_panel, reset_command_family
    from environments.shared.config import load_stage_config
    from environments.shared.constants import HANDOFF_SELECTION_SEED_START, PUBLICATION_SEED_START
    from environments.shared.curriculum.command_tracking_gate import thresholds_from_curriculum

    config = load_stage_config(model_id, "locomote")
    command = config["env_kwargs"]["command_config"]
    thresholds = thresholds_from_curriculum(config["curriculum_kwargs"])
    calibration = set(scan.DEFAULT_SEEDS)
    reserved = calibration.copy()
    for start in (HANDOFF_SELECTION_SEED_START, PUBLICATION_SEED_START, 7042):
        # Hold uses contiguous seeds. Locomote can scan past the block to fill both command families.
        draws = set(range(start, start + 40))
        draws.update(plan_command_panel(thresholds, command, seed_start=start).seeds)
        assert reserved.isdisjoint(draws)
        reserved.update(draws)
    assert {reset_command_family(command, seed) for seed in calibration} == {"stand", "cruise"}


def test_seeds_print_as_a_range_only_when_consecutive():
    assert scan.seeds_text(range(3042, 3082)) == "3042-3081"
    assert scan.seeds_text([3042, 3050]) == "3042, 3050"
    assert scan.seeds_text([3042]) == "3042"


def test_lift_offs_are_debounced_edges_after_the_spawn_grace():
    # One foot: a lift-off at step 1 (inside a 3-step grace), a one-step lift at step 5, a lift-off at step 8.
    foot = np.array([1, 0, 0, 1, 1, 0, 1, 1, 0, 0, 0, 1], dtype=bool)
    down = np.stack([foot, np.ones_like(foot)], axis=1)
    assert scan.count_lift_offs(down, debounce_steps=1, grace_steps=0) == 3
    assert scan.count_lift_offs(down, debounce_steps=1, grace_steps=3) == 2
    # The 20 ms debounce at a 0.01 s step (2 steps) fills the one-step lift at step 5.
    assert scan.count_lift_offs(down, debounce_steps=2, grace_steps=3) == 1


def test_the_lift_off_definition_says_when_the_20_ms_debounce_is_one_step():
    assert "no debounce at all" in scan.lift_off_definition(debounce_steps=1, grace_steps=5, control_dt=0.02)
    two = scan.lift_off_definition(debounce_steps=2, grace_steps=10, control_dt=0.01)
    assert "2 control steps at 0.01 s" in two and "no debounce" not in two and "(10 steps)" in two


# ---------------------------------------------------------------------------------------------------- the stages


def _manifest(directory: Path, body: str) -> StageManifest:
    directory.mkdir(parents=True, exist_ok=True)
    for name in re.findall(r'^config = "([^"]+)"', body, flags=re.MULTILINE):
        (directory / name).write_text("", encoding="utf-8")
    (directory / "stages.toml").write_text(body, encoding="utf-8")
    return load_stage_manifest_file(directory / "stages.toml")


_HEAD = """schema = "mesozoic.stage-manifest/v2"
[[stages]]
id = "hold"
config = "hold.toml"
legacy_number = 1
recipe = "hold"
deliverable = true
[[stages]]
id = "recover"
config = "recover.toml"
warm_start_from = "hold"
recipe = "recover"
deliverable = true
"""
_NO_WALK = _HEAD
# Neither child has the id 'locomote': since decision D-D82 the label is that id too, and a label equal to a stage id
# must resolve to that one stage (decision D-D38), so a manifest giving it to a second child does not load.
_TWO_WALKS = (
    _HEAD
    + """[[stages]]
id = "cruise"
config = "cruise.toml"
warm_start_from = "hold"
recipe = "locomote"
deliverable = true
[[stages]]
id = "trot"
config = "trot.toml"
warm_start_from = "hold"
recipe = "locomote"
deliverable = true
"""
)
_UNLABELLED_LOCOMOTION = (
    _HEAD
    + """[[stages]]
id = "locomote"
config = "locomote.toml"
legacy_number = 2
warm_start_from = "hold"
deliverable = true
"""
)
_WALK_FROM_RECOVERY = (
    _HEAD
    + """[[stages]]
id = "locomote"
config = "locomote.toml"
legacy_number = 2
warm_start_from = "recover"
recipe = "locomote"
deliverable = true
"""
)


@pytest.mark.parametrize("model_id", ALL_MODELS, ids=str)
def test_every_model_walks_from_its_stance_into_locomotion(model_id):
    manifest = load_stage_manifest(model_id)
    assert scan.resolve_walk_stage(manifest, "hold").id == "locomote"
    parent, walk = scan.resolve_stages(manifest, parent=None, walk_stage=None)
    assert (parent.id, walk.id) == ("hold", "locomote")


def test_a_model_with_no_walk_stage_is_refused(tmp_path):
    manifest = _manifest(tmp_path / "no_walk", _NO_WALK)
    with pytest.raises(scan.NoiseScanError, match="declares no locomote stage that warm-starts from 'hold'"):
        scan.resolve_walk_stage(manifest, "hold")


def test_two_walk_children_are_refused_and_an_unlabelled_locomotion_child_is_the_walk(tmp_path):
    with pytest.raises(scan.NoiseScanError, match="more than one locomote stage"):
        scan.resolve_walk_stage(_manifest(tmp_path / "two", _TWO_WALKS), "hold")
    assert scan.resolve_walk_stage(_manifest(tmp_path / "bare", _UNLABELLED_LOCOMOTION), "hold").id == "locomote"


def test_a_named_stage_off_the_parents_edge_is_refused_with_the_way_to_scan_it(tmp_path):
    # Every committed node warm-starts from the hold, so the edge case is a manifest whose locomote stage follows
    # the recover stage.
    assert scan.resolve_walk_stage(load_stage_manifest(TYRANNOSAURUS_REX), "hold", "recover").id == "recover"
    manifest = _manifest(tmp_path / "from_recovery", _WALK_FROM_RECOVERY)
    with pytest.raises(scan.NoiseScanError, match="warm-starts from 'recover', not from 'hold'") as refused:
        scan.resolve_walk_stage(manifest, "hold", "locomote")
    assert "point --stage-dir at a 'recover' stage directory" in str(refused.value)
    assert str(refused.value).split("they are")[1].strip(" )") == "['recover']"


def test_a_model_pair_takes_its_parent_from_the_walk_stages_declared_edge(tmp_path):
    manifest = _manifest(tmp_path / "from_recovery", _WALK_FROM_RECOVERY)
    parent, walk = scan.resolve_stages(manifest, parent=None, walk_stage="locomote")
    assert (parent.id, walk.id) == ("recover", "locomote")
    # Without --walk-stage the parent is the hold, none of whose children is a locomote stage here.
    with pytest.raises(scan.NoiseScanError, match="declares no locomote stage"):
        scan.resolve_stages(manifest, parent=None, walk_stage=None)
    with pytest.raises(scan.NoiseScanError, match="'hold' is a root.*\\['recover', 'locomote'\\]"):
        scan.resolve_stages(manifest, parent=None, walk_stage="hold")


def test_the_command_line_refuses_a_model_with_no_walk_stage_before_loading_anything(tmp_path, monkeypatch):
    from environments.shared import stage_manifest

    configs = tmp_path / "configs"
    _manifest(TYRANNOSAURUS_REX.path(configs), _NO_WALK)
    monkeypatch.setattr(stage_manifest, "_CONFIGS_DIR", configs)
    with pytest.raises(SystemExit, match="declares no locomote stage"):
        scan.main(
            [
                *TYRANNOSAURUS_REX_ARGS,
                "--model", str(tmp_path / "missing.zip"), "--vecnorm", str(tmp_path / "missing.pkl"),
                "--out-dir", str(tmp_path / "out"),
            ]
        )  # fmt: skip
    assert not (tmp_path / "out").exists()


def test_an_out_dir_inside_a_run_or_the_parents_stage_directory_is_refused_before_loading(tmp_path):
    run = tmp_path / "run"
    models = run / "01_hold" / "models"
    models.mkdir(parents=True)
    pair = ["--model", str(models / "robust_best_model.zip")]
    pair += ["--vecnorm", str(models / "robust_best_model_vecnorm.pkl")]
    with pytest.raises(SystemExit, match="inside the stage directory"):
        scan.main([*TYRANNOSAURUS_REX_ARGS, *pair, "--out-dir", str(run / "01_hold" / "scan")])
    (run / "provenance.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="inside the run directory"):
        scan.main([*TYRANNOSAURUS_REX_ARGS, *pair, "--out-dir", str(run / "reports" / "scan")])
    assert not (run / "reports").exists() and not (run / "01_hold" / "scan").exists()


def test_an_out_dir_holding_an_earlier_scan_is_refused_before_loading(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / scan.SCAN_JSON).write_text("{}", encoding="utf-8")
    pair = ["--model", str(tmp_path / "missing.zip"), "--vecnorm", str(tmp_path / "missing.pkl")]
    with pytest.raises(SystemExit, match="already holds warm_start_noise_scan.json"):
        scan.main([*TYRANNOSAURUS_REX_ARGS, *pair, "--out-dir", str(out)])
    assert (out / scan.SCAN_JSON).read_text(encoding="utf-8") == "{}"


def test_a_stage_directory_without_a_handoff_pair_is_refused(tmp_path):
    (tmp_path / "01_hold" / "models").mkdir(parents=True)
    (tmp_path / "01_hold" / "models" / "robust_best_model.zip").write_bytes(b"")
    with pytest.raises(SystemExit, match="holds no complete handoff pair"):
        scan.main(
            [*TYRANNOSAURUS_REX_ARGS, "--stage-dir", str(tmp_path / "01_hold"), "--out-dir", str(tmp_path / "out")]
        )


def test_a_stage_directory_not_named_as_a_stage_is_refused_with_the_model_pair_alternative(tmp_path):
    models = tmp_path / "my_parent" / "models"
    models.mkdir(parents=True)
    (models / "robust_best_model.zip").write_bytes(b"")
    (models / "robust_best_model_vecnorm.pkl").write_bytes(b"")
    with pytest.raises(SystemExit, match="is not named as a stage directory") as refused:
        scan.main(
            [*TYRANNOSAURUS_REX_ARGS, "--stage-dir", str(tmp_path / "my_parent"), "--out-dir", str(tmp_path / "out")]
        )
    assert "--model and --vecnorm" in str(refused.value)


def test_a_missing_checkpoint_or_statistics_file_is_refused_by_name(tmp_path):
    present = tmp_path / "present_vecnorm.pkl"
    present.write_bytes(b"")
    out = ["--out-dir", str(tmp_path / "out")]
    with pytest.raises(SystemExit, match="no such file: .*nowhere.zip") as refused:
        scan.main(
            [*TYRANNOSAURUS_REX_ARGS, "--model", str(tmp_path / "nowhere"), "--vecnorm", str(present), *SHORT, *out]
        )
    assert "--stage-dir" in str(refused.value)
    model = tmp_path / "model.zip"
    model.write_bytes(b"")
    with pytest.raises(SystemExit, match="no such file: .*missing_vecnorm.pkl"):
        scan.main(
            [
                *TYRANNOSAURUS_REX_ARGS,
                "--model",
                str(model),
                "--vecnorm",
                str(tmp_path / "missing_vecnorm.pkl"),
                *SHORT,
                *out,
            ]
        )


def test_a_checkpoint_stem_resolves_to_its_zip(tmp_path):
    (tmp_path / "parent.zip").write_bytes(b"")
    (tmp_path / "parent_vecnorm.pkl").write_bytes(b"")
    assert scan.checkpoint_files(tmp_path / "parent", tmp_path / "parent_vecnorm.pkl") == (
        tmp_path / "parent.zip",
        tmp_path / "parent_vecnorm.pkl",
    )


def test_a_horizon_beyond_the_walks_episode_is_refused(tmp_path):
    pair = ["--model", str(tmp_path / "missing.zip"), "--vecnorm", str(tmp_path / "missing.pkl")]
    with pytest.raises(SystemExit, match="--horizon 1001 is longer than .*locomote.toml's episode \\(1000 steps\\)"):
        scan.main([*TYRANNOSAURUS_REX_ARGS, *pair, "--horizon", "1001", "--out-dir", str(tmp_path / "out")])


@pytest.mark.parametrize("model_id", ALL_MODELS, ids=str)
def test_every_committed_walk_starts_at_its_cruise_ramps_start_with_no_reward_ramp(model_id):
    """Training's step 0 of a fresh locomote run: the workers draw from the cruise ramp's start, and no reward weight
    ramps (a live stage builds no forward-velocity ramp; its [curriculum] refuses ramp_start_value)."""
    pytest.importorskip("stable_baselines3")
    from environments.shared.config import load_stage_config

    config = load_stage_config(model_id, "locomote")
    declared = config["env_kwargs"]["command_config"]
    command, record = scan.warm_start_command(config, load_path=None)
    assert command == declared.ramped(declared.cruise_ramp_start_fraction)
    assert record is not None and record["mode"] == config["env_kwargs"]["command_mode"] == "heading_and_speed"
    assert record["cruise_ramp"] == {
        "start_fraction": 0.25,
        "timesteps": 2_000_000,
        "ramp_step": 0,
        "fraction": 0.25,
    }
    assert record["cruise_speed_mps"] == pytest.approx(0.25 * declared.cruise_speed)
    assert record["speed_range_mps"] == pytest.approx([0.25 * speed for speed in declared.speed_range])
    assert record["declared_cruise_speed_mps"] == declared.cruise_speed
    assert record["stop_probability"] == declared.stop_probability
    assert scan.warm_start_reward_weights(config, parent_id="hold", load_path="parent.zip") == {}


def test_a_command_free_stage_draws_no_command_and_keeps_its_reward_ramps():
    """A stage without [commands] (one --walk-stage could name) runs command_mode "none", with each reward ramp's
    start weight, as training sets it."""
    pytest.importorskip("stable_baselines3")
    from environments.shared.config import load_stage_config

    recovery = load_stage_config(TYRANNOSAURUS_REX, "recover")
    assert scan.warm_start_command(recovery, load_path=None) == (None, None)
    walking = {**recovery, "env_kwargs": {**recovery["env_kwargs"], "forward_vel_weight": 2.0}}
    weights = scan.warm_start_reward_weights(walking, parent_id="hold", load_path="parent.zip")
    assert weights == {"forward_vel_weight": 0.1}


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--model", "m.zip"], "--model needs --vecnorm"),
        (["--stage-dir", "01_hold", "--vecnorm", "v.pkl"], "--vecnorm goes with --model"),
        (["--stage-dir", "01_hold", "--seeds", "3042,x"], "--seeds must be comma-separated whole numbers"),
        (["--stage-dir", "01_hold", "--seeds", ","], "--seeds names no seed"),
        (["--stage-dir", "01_hold", "--seeds", "3042,3042"], "--seeds repeats a seed"),
        (["--stage-dir", "01_hold", "--streams", "0"], "--streams must be at least 1"),
        (["--stage-dir", "01_hold", "--horizon", "0"], "--horizon must be at least 1"),
    ],
    ids=[
        "model-without-vecnorm",
        "stage-dir-with-vecnorm",
        "seeds-word",
        "seeds-empty",
        "seeds-repeat",
        "streams",
        "horizon",
    ],
)
def test_the_arguments_are_checked_before_anything_else(argv, message, capsys):
    with pytest.raises(SystemExit) as refused:
        scan.main([*TYRANNOSAURUS_REX_ARGS, *argv])
    assert refused.value.code == 2 and message in capsys.readouterr().err


def test_a_policy_without_a_state_independent_log_std_is_refused():
    torch = pytest.importorskip("torch")

    gsde = SimpleNamespace(policy=SimpleNamespace(log_std=torch.nn.Parameter(torch.zeros(3, 2)), use_sde=True))
    with pytest.raises(scan.NoiseScanError, match="has none \\(gSDE\\)"):
        scan.policy_log_std(cast(Any, gsde))
    sac = SimpleNamespace(policy=SimpleNamespace(actor=object()))
    with pytest.raises(scan.NoiseScanError, match="SimpleNamespace has none"):
        scan.policy_log_std(cast(Any, sac))


# ---------------------------------------------------------------------------------------------------- tiny parents


class TinyParent(NamedTuple):
    stage_dir: Path
    model: Path
    vecnorm: Path
    log_std: np.ndarray


def tiny_parent(
    run_dir: Path,
    model_id: ModelId,
    *,
    critic_phase_mirror_kl: bool = False,
    stamp: bool = True,
    command_identity: bool = True,
):
    """A tiny real PPO hold parent, its handoff pair in ``<run_dir>/01_hold/models``, plant-stamped.

    Its ``log_std`` differs per actuator (from -3.0 to -2.2), so the parent's own row and the grid's reference
    are not the uniform values the grid writes.  Its statistics hold the command slice at identity, as training
    saves a hold's (decision D-D60); ``command_identity=False`` leaves the slice where 20 command-free steps
    moved it (variance below 1: statistics saved before the rule).  *critic_phase_mirror_kl* builds it as the
    T. rex's certified hold was trained: a critic-phase policy and statistics (``CRITIC_PHASE = True``, with
    the checkpoint's phase record) under mirror-KL PPO, with mirror-symmetric ``log_std`` pairs.
    ``stamp=False`` leaves out the plant identity (a pre-contract parent).
    """
    pytest.importorskip("mujoco")
    pytest.importorskip("stable_baselines3")
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    from environments.shared.command_frame import hold_command_identity
    from environments.shared.config import load_all_stages, load_stage_config
    from environments.shared.plant_contract import attach_plant_identity, current_plant_identity
    from environments.shared.species_registry import env_class, get_species_config
    from environments.shared.task_fingerprint import attach_task_fingerprint, stage_task_fingerprint

    identity = current_plant_identity(model_id)
    kwargs: dict[str, Any] = {"n_steps": 16, "batch_size": 8, "seed": 7, "device": "cpu"}
    if critic_phase_mirror_kl:
        from environments.shared import critic_phase_ppo as CPP
        from environments.shared import mirror_kl_ppo as MK
        from environments.shared import symmetry as SY
        from environments.shared.critic_phase import CHECKPOINT_ATTRIBUTE as CRITIC_PHASE_ATTRIBUTE
        from environments.shared.train_base import create_vec_env

        species, configs = get_species_config(model_id), load_all_stages(model_id)
        normalizer = create_vec_env(
            species, configs, 1, 1, seed=3, algorithm="ppo", gamma=0.98, critic_phase_gamma=0.98
        )
        mirror_map = SY.MirrorMap.load(model_id, identity)
        model = PPO(env=normalizer, **CPP.new_model_kwargs(normalizer.critic_phase, {"net_arch": [16, 16]}), **kwargs)
        # As train_base records the phase on a model it builds with one.
        setattr(model, CRITIC_PHASE_ATTRIBUTE, normalizer.critic_phase.record())
        model = MK.enable_mirror_kl(model, SY.SymmetryConfig(), mirror_map)
    else:
        env_kwargs = load_stage_config(model_id, "hold")["env_kwargs"]
        cls = env_class(model_id)
        normalizer = VecNormalize(DummyVecEnv([lambda: cls(**env_kwargs)]))
        model = PPO("MlpPolicy", normalizer, policy_kwargs={"net_arch": [16, 16]}, **kwargs)
    models = run_dir / "01_hold" / "models"
    models.mkdir(parents=True)
    try:
        nu = int(cast(Any, model.action_space).shape[0])
        normalizer.reset()
        for _ in range(20):
            normalizer.step(np.zeros((1, nu), dtype=np.float32))
        log_std = np.linspace(-3.0, -2.2, nu)
        if critic_phase_mirror_kl:
            perm = mirror_map.action.perm
            log_std = (log_std + log_std[perm]) / 2.0
        with torch.no_grad():
            model.policy.log_std.copy_(torch.as_tensor(log_std, dtype=torch.float32))
        if command_identity:
            hold_command_identity(normalizer.obs_rms)
        if stamp:
            for artifact in (model, normalizer):
                attach_plant_identity(artifact, identity)
        attach_task_fingerprint(model, stage_task_fingerprint(model_id, 1, plant_identity=identity))
        model.save(models / "robust_best_model.zip")
        normalizer.save(str(models / "robust_best_model_vecnorm.pkl"))
    finally:
        normalizer.close()
    learned = np.asarray(np.float32(log_std), dtype=np.float64)
    return TinyParent(
        run_dir / "01_hold", models / "robust_best_model.zip", models / "robust_best_model_vecnorm.pkl", learned
    )


@pytest.fixture(scope="module")
def tyrannosaurus_rex_parent(tmp_path_factory):
    return tiny_parent(tmp_path_factory.mktemp("tyrannosaurus-rex-run"), TYRANNOSAURUS_REX)


@pytest.fixture(scope="module")
def compsognathus_longipes_robot_parent(tmp_path_factory):
    return tiny_parent(tmp_path_factory.mktemp("compsognathus-longipes-robot-run"), COMPSOGNATHUS_LONGIPES_ROBOT)


@pytest.fixture(scope="module")
def tyrannosaurus_rex_critic_phase_parent(tmp_path_factory):
    run = tmp_path_factory.mktemp("tyrannosaurus-rex-critic-phase-run")
    return tiny_parent(run, TYRANNOSAURUS_REX, critic_phase_mirror_kl=True)


def _spec(parent: TinyParent, model_id: ModelId, *, horizon: int, seeds=(3042,), **overrides: Any) -> Any:
    """The scan's spec for *parent* into the model's locomote stage, as ``_scan`` builds it; *overrides* replace
    fields."""
    from environments.shared.config import load_stage_config

    config = load_stage_config(model_id, "locomote")
    command_config, _record = scan.warm_start_command(config, load_path=str(parent.model))
    fields = {
        "model_id": model_id,
        "model_path": str(parent.model),
        "vecnorm_path": str(parent.vecnorm),
        "walk_stage": "locomote",
        "parent_id": "hold",
        "env_kwargs": config["env_kwargs"],
        "reward_weights": scan.warm_start_reward_weights(config, parent_id="hold", load_path=str(parent.model)),
        "horizon": horizon,
        "seeds": tuple(seeds),
        "command_config": command_config,
    }
    return scan.ScanSpec(**{**fields, **overrides})


# ---------------------------------------------------------------------------------------------------- the sampling


@pytest.mark.parametrize("setting", [-1.0, scan.OWN, scan.MEAN], ids=["grid value", "own", "mean"])
def test_actions_are_sampled_from_the_policys_distribution_at_the_set_log_std(
    tyrannosaurus_rex_parent, monkeypatch, setting
):
    import torch

    context = scan.open_context(_spec(tyrannosaurus_rex_parent, TYRANNOSAURUS_REX, horizon=6))
    try:
        log_std = scan.policy_log_std(context.policy.model)
        before = log_std.detach().clone()
        read: list[tuple[np.ndarray, np.ndarray]] = []
        sent: list[np.ndarray] = []
        real_distribution = scan.action_mean_and_std

        def spy_distribution(model: Any, observation: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            mean, std = real_distribution(model, observation)
            read.append((mean, std))
            return mean, std

        env = context.env
        real_step = env.step

        def spy_step(action: np.ndarray) -> Any:
            sent.append(np.asarray(action, dtype=np.float64).copy())
            return real_step(action)

        monkeypatch.setattr(scan, "action_mean_and_std", spy_distribution)
        monkeypatch.setattr(env, "step", spy_step)
        (episode,) = scan.roll_setting(context, setting, stream=1)
        learned = np.exp(tyrannosaurus_rex_parent.log_std)
        expected_std = learned if isinstance(setting, str) else np.exp(np.float32(setting))
        rng = scan.noise_rng(3042, 1)
        low, high = env.action_space.low, env.action_space.high
        assert len(sent) == len(read) == episode["length"]
        for (mean, std), action in zip(read, sent):
            assert std == pytest.approx(expected_std, rel=1e-6)
            noise = 0.0 if setting == scan.MEAN else std * rng.standard_normal(mean.shape[0])
            assert np.array_equal(action, np.clip(mean + noise, low, high))
        # The parameter is the loaded one again, bit for bit.
        assert torch.equal(log_std, before)
        assert np.allclose(before.double().numpy(), tyrannosaurus_rex_parent.log_std)
    finally:
        context.close()


def test_the_log_std_is_restored_when_an_episode_fails(tyrannosaurus_rex_parent, monkeypatch):
    import torch

    context = scan.open_context(_spec(tyrannosaurus_rex_parent, TYRANNOSAURUS_REX, horizon=6))
    try:
        before = scan.policy_log_std(context.policy.model).detach().clone()

        def failing_step(action: np.ndarray) -> Any:
            raise RuntimeError("simulated failure")

        monkeypatch.setattr(context.env, "step", failing_step)
        with pytest.raises(RuntimeError, match="simulated failure"):
            scan.roll_setting(context, -0.5, stream=0)
        assert torch.equal(scan.policy_log_std(context.policy.model), before)
    finally:
        context.close()


def test_a_nonfinite_reward_is_recorded_as_none_not_nan(tyrannosaurus_rex_parent, monkeypatch):
    context = scan.open_context(_spec(tyrannosaurus_rex_parent, TYRANNOSAURUS_REX, horizon=3))
    try:
        real_step = context.env.step

        def nan_step(action: np.ndarray) -> Any:
            obs, _reward, terminated, truncated, info = real_step(action)
            return obs, float("nan"), terminated, truncated, info

        monkeypatch.setattr(context.env, "step", nan_step)
        (episode,) = scan.roll_setting(context, -1.0, stream=0)
    finally:
        context.close()
    assert episode["return"] is None and episode["nonfinite"]
    json.dumps(episode, allow_nan=False)


def test_a_different_stream_draws_different_noise_and_the_same_stream_repeats():
    first = scan.noise_rng(3042, 0).standard_normal(4)
    assert np.array_equal(first, scan.noise_rng(3042, 0).standard_normal(4))
    assert not np.array_equal(first, scan.noise_rng(3042, 1).standard_normal(4))
    assert not np.array_equal(first, scan.noise_rng(3043, 0).standard_normal(4))


# ---------------------------------------------------------------------------------------------------- the warm start


def _first_seed_of(family: str, command_config: Any) -> int:
    from environments.shared.curriculum.command_evaluation import episode_command_family

    return next(seed for seed in range(3042, 3242) if episode_command_family(command_config, seed, 0) == family)


def test_the_warm_start_policy_is_the_parents_on_zero_commands_and_blind_to_the_walks_commands(
    tyrannosaurus_rex_parent,
):
    """As train_base prepares a never-live parent for a live child: the command columns of both first layers are
    zeroed and proven, so the locomote stage's commands, which the unprepared hold would read through untrained
    weights, move no action; on a zero command the actions are the parent's own."""
    from environments.shared.command_frame import command_slice
    from environments.shared.config import build_env
    from environments.shared.plant_contract import current_plant_identity
    from environments.shared.reporting.episode_trace import load_trace_policy

    parent = load_trace_policy(
        str(tyrannosaurus_rex_parent.model),
        str(tyrannosaurus_rex_parent.vecnorm),
        lambda: build_env(TYRANNOSAURUS_REX, "locomote"),
        plant_identity=current_plant_identity(TYRANNOSAURUS_REX),
    )
    context = scan.open_context(_spec(tyrannosaurus_rex_parent, TYRANNOSAURUS_REX, horizon=4))
    try:
        preparation = context.preparation
        assert "initial_action_bias" not in preparation
        zeroed = ["mlp_extractor.policy_net.0.weight", "mlp_extractor.value_net.0.weight"]
        assert preparation["dropped_critic_phase"] is None and preparation["zeroed_command_parameters"] == zeroed
        assert preparation["command_blind_probe"]["max_action_delta"] <= 1e-6
        model = context.policy.model
        columns = command_slice(int(model.observation_space.shape[0]))
        parameters = dict(model.policy.named_parameters())
        assert all(not parameters[name][:, columns].abs().sum() for name in zeroed)
        assert dict(context.parent_policy) == {"algorithm": "PPO", "policy_class": "ActorCriticPolicy"}
        obs, _ = context.env.reset(seed=3042)
        live = context.policy.observation(obs)
        assert np.any(live[columns] != 0.0), "seed 3042 draws a cruise command"
        zero = live.copy()
        zero[columns] = 0.0
        prepared_live = scan.action_mean_and_std(model, live)[0]
        assert np.allclose(prepared_live, scan.action_mean_and_std(model, zero)[0], atol=1e-6)
        assert np.allclose(prepared_live, scan.action_mean_and_std(parent.model, zero)[0], atol=1e-6)
        # Unprepared, the hold acts on the command: the scan would measure a policy the locomote stage never starts
        # from.
        assert not np.allclose(scan.action_mean_and_std(parent.model, live)[0], prepared_live, atol=1e-6)
    finally:
        context.close()


def test_triceratops_scan_and_training_apply_the_same_pitch_bias_once(tmp_path):
    from environments.shared.config import load_stage_config
    from environments.shared.train_base import initialize_ppo_action_bias

    robot = ModelId("triceratops_horridus", "robot")
    parent = tiny_parent(tmp_path / "hold", robot)
    checkpoint_hash = _sha256(parent.model)
    context = scan.open_context(_spec(parent, robot, horizon=2))
    try:
        offsets = np.tile(np.float32([0.0, 0.7, 0.0]), 4)
        assert context.preparation["initial_action_bias"] == offsets.tolist()
        assert "PPO output bias" in scan.preparation_text(context.preparation)
        assert context.preparation["command_blind_probe"]["max_action_delta"] <= 1e-6
        model = context.policy.model
        head = model.policy.action_net.bias
        # The tiny parent's head starts at zero. The scan adds exactly one offset.
        np.testing.assert_array_equal(head.detach().cpu().numpy(), offsets)
        np.testing.assert_array_equal(scan.policy_log_std(model).detach().cpu().numpy(), parent.log_std)
        env_class = type(context.env.unwrapped)
        kwargs = load_stage_config(robot, "locomote")["env_kwargs"]

        def initialize(mode, path, algo="ppo", config=kwargs):
            return initialize_ppo_action_bias(
                model, env_class, config, algorithm=algo, task_load_mode=mode, parent_id="hold", load_path=path
            )

        assert initialize("resume_same_stage", "stage2_4096_steps.zip") is None
        assert initialize("initialize_next_stage", str(parent.model), "sac") is None
        assert initialize("resume_same_stage", None, config=load_stage_config(robot, "hold")["env_kwargs"]) is None
        with pytest.raises(ValueError, match="one finite offset per action"):
            initialize("initialize_next_stage", str(parent.model), config={"reference_drive": np.nan})
        np.testing.assert_array_equal(head.detach().cpu().numpy(), offsets)
        # Start with a nonzero head and check the fresh-policy path preserves it.
        import torch

        with torch.no_grad():
            head.fill_(-0.125)
        assert initialize("resume_same_stage", None) == offsets.tolist()
        assert model.policy.action_net.bias is head
        np.testing.assert_array_equal(head.detach().cpu().numpy(), offsets - 0.125)
    finally:
        context.close()
    assert _sha256(parent.model) == checkpoint_hash


def test_the_walk_env_draws_each_seeds_command_at_the_cruise_ramps_start(tyrannosaurus_rex_parent):
    from environments.shared.config import load_stage_config
    from environments.shared.curriculum.command_tracking_gate import CRUISE_FAMILY, STAND_FAMILY

    declared = load_stage_config(TYRANNOSAURUS_REX, "locomote")["env_kwargs"]["command_config"]
    ramped = declared.ramped(declared.cruise_ramp_start_fraction)
    stand, cruise = _first_seed_of(STAND_FAMILY, ramped), _first_seed_of(CRUISE_FAMILY, ramped)
    context = scan.open_context(_spec(tyrannosaurus_rex_parent, TYRANNOSAURUS_REX, horizon=3, seeds=(cruise, stand)))
    try:
        base = context.env.unwrapped
        assert base.command_mode == "heading_and_speed" and base.command_config == ramped
        # The fingerprinted task is still the declared locomote stage's: only the training draw is ramped.
        assert (
            base.command_manifest()
            == type(base)(**load_stage_config(TYRANNOSAURUS_REX, "locomote")["env_kwargs"]).command_manifest()
        )
        first, second = scan.roll_setting(context, scan.MEAN, stream=0)
    finally:
        context.close()
    assert (first["seed"], first["command_family"]) == (cruise, CRUISE_FAMILY)
    low, high = ramped.speed_range
    assert low <= first["commanded_speed_mps"] <= high and high == pytest.approx(0.25 * declared.speed_range[1])
    assert (second["seed"], second["command_family"], second["commanded_speed_mps"]) == (stand, STAND_FAMILY, 0.0)
    row = scan.summarize_setting(scan.MEAN, [[first, second]])
    assert row["stood_by_command_family"] == {
        CRUISE_FAMILY: {"stood": int(first["stood"]), "episodes": 1},
        STAND_FAMILY: {"stood": int(second["stood"]), "episodes": 1},
    }


def test_a_critic_phase_parent_loses_its_critics_phase_and_keeps_its_actor(tyrannosaurus_rex_critic_phase_parent):
    """The locomote stage declares no [ppo] critic_phase, so the warm start drops the critic's phase inputs before
    the command columns are zeroed, as train_base does; the actor reads the same columns as before."""
    context = scan.open_context(_spec(tyrannosaurus_rex_critic_phase_parent, TYRANNOSAURUS_REX, horizon=2))
    try:
        dropped = context.preparation["dropped_critic_phase"]
        assert dropped is not None and dropped["schema"] == "mesozoic.critic-phase-drop/v1"
        assert context.parent_policy["policy_class"] == "CriticPhaseActorCriticPolicy"
        assert type(context.policy.model.policy).__name__ == "ActorCriticPolicy"
        assert context.preparation["zeroed_command_parameters"] == [
            "mlp_extractor.policy_net.0.weight",
            "mlp_extractor.value_net.0.weight",
        ]
    finally:
        context.close()


def test_a_critic_phase_parent_into_a_walk_that_kept_the_phase_opens_as_training_now_warm_starts_it(
    tyrannosaurus_rex_critic_phase_parent,
):
    """Training refused this warm start until decision D-D79 (3) (the command probe asked the phase critic for a
    value without the phase); it now re-phases the critic, which changes no action.  The scan keeps the parent's
    critic, prepares the command columns and proves the policy command-blind through it."""
    context = scan.open_context(
        _spec(tyrannosaurus_rex_critic_phase_parent, TYRANNOSAURUS_REX, horizon=2, walk_critic_phase=True)
    )
    try:
        preparation = context.preparation
        assert preparation["dropped_critic_phase"] is None
        assert preparation["zeroed_command_parameters"] == [
            "mlp_extractor.policy_net.0.weight",
            "mlp_extractor.value_net.0.weight",
        ]
        assert preparation["command_blind_probe"]["max_value_delta"] <= 1e-6
    finally:
        context.close()


def test_a_spec_without_the_walks_command_config_is_refused(tyrannosaurus_rex_parent):
    with pytest.raises(scan.NoiseScanError, match="builds command_mode 'heading_and_speed', but the scan was given no"):
        scan.open_context(_spec(tyrannosaurus_rex_parent, TYRANNOSAURUS_REX, horizon=2, command_config=None))


def test_statistics_whose_command_slice_is_off_identity_are_refused_as_training_refuses_them(tmp_path):
    parent = tiny_parent(tmp_path / "pre-rule-run", TYRANNOSAURUS_REX, command_identity=False)
    argv = [*TYRANNOSAURUS_REX_ARGS, "--stage-dir", str(parent.stage_dir), *SHORT, "--out-dir", str(tmp_path / "out")]
    with pytest.raises(SystemExit, match="the command slice of these observation statistics is not at identity"):
        scan.main(argv)
    assert not (tmp_path / "out").exists()


def test_a_parent_that_already_tracked_a_command_is_refused_before_anything_loads(
    tyrannosaurus_rex_parent, tmp_path, monkeypatch
):
    """Training refuses a cruise ramp on a stage whose parent tracked a command (its warm start continues the full
    cruise exactly), and so does the scan, before it loads the pair."""
    from environments.shared import task_fingerprint
    from environments.shared.config import load_all_stages

    walk = load_all_stages(TYRANNOSAURUS_REX)[2]
    recorded = task_fingerprint.stage_task_fingerprint(TYRANNOSAURUS_REX, 1, stage_config=walk)
    monkeypatch.setattr(task_fingerprint, "read_checkpoint_task_fingerprint", lambda path: recorded)
    monkeypatch.setattr(scan, "open_context", lambda spec: pytest.fail("the pair loaded"))
    argv = [*TYRANNOSAURUS_REX_ARGS, "--stage-dir", str(tyrannosaurus_rex_parent.stage_dir), *SHORT]
    with pytest.raises(SystemExit, match="already tracked a command"):
        scan.main([*argv, "--out-dir", str(tmp_path / "out")])
    assert not (tmp_path / "out").exists()


# ---------------------------------------------------------------------------------------------------- smoke runs


def _smoke(parent: TinyParent, model_id: ModelId, out_dir: Path, *extra: str) -> dict[str, Any]:
    before = (_sha256(parent.model), _sha256(parent.vecnorm))
    code = scan.main(
        [
            "--species", model_id.species, "--embodiment", model_id.embodiment,
            "--stage-dir", str(parent.stage_dir), "--seeds", SMOKE_SEEDS, "--streams", "1",
            "--horizon", str(SMOKE_HORIZON), "--log-std", "-2.0", "-1.0", "--out-dir", str(out_dir), *extra,
        ]
    )  # fmt: skip
    assert code == 0
    assert (_sha256(parent.model), _sha256(parent.vecnorm)) == before
    return cast(dict[str, Any], json.loads((out_dir / scan.SCAN_JSON).read_text(encoding="utf-8")))


@pytest.mark.parametrize(
    ("fixture", "model_id", "debounce_steps", "policy_class"),
    [
        ("tyrannosaurus_rex_parent", TYRANNOSAURUS_REX, 2, "ActorCriticPolicy"),
        ("compsognathus_longipes_robot_parent", COMPSOGNATHUS_LONGIPES_ROBOT, 1, "ActorCriticPolicy"),
        ("tyrannosaurus_rex_critic_phase_parent", TYRANNOSAURUS_REX, 2, "CriticPhaseActorCriticPolicy"),
    ],
    ids=["tyrannosaurus_rex-anatomical", "compsognathus_longipes-robot", "tyrannosaurus_rex-critic-phase-mirror-kl"],
)
def test_a_smoke_scan_writes_the_table_and_the_json(
    fixture, model_id, debounce_steps, policy_class, request, tmp_path, capsys
):
    from environments.shared.config import load_stage_config
    from environments.shared.curriculum.command_evaluation import episode_command_family

    parent = request.getfixturevalue(fixture)
    report = _smoke(parent, model_id, tmp_path / "out")
    printed = capsys.readouterr().out
    assert report["schema"] == scan.SCAN_SCHEMA
    assert (report["species"], report["embodiment"]) == (model_id.species, model_id.embodiment)
    assert (report["parent_stage"], report["walk_stage"], report["handoff"]) == (
        "hold",
        "locomote",
        "robust_best_model",
    )
    assert report["walk_config"] == f"configs/{model_id.species}/{model_id.embodiment}/locomote.toml"
    assert report["declared_warm_start_log_std"] is None
    assert report["checkpoint_plant_validated"] is True
    assert report["policy"]["policy_class"] == policy_class
    assert report["horizon"] == SMOKE_HORIZON and report["seeds"] == [3042, 3043] and report["streams"] == 1
    assert report["episode_steps"] == 1000 and report["full_protocol"] is False
    assert report["lift_off_debounce_steps"] == debounce_steps
    assert f"{debounce_steps} control step" in report["definitions"]["lift_offs"]
    assert report["parent"]["log_std"] == pytest.approx(parent.log_std.tolist())
    # A live locomote stage ramps no reward weight: its commanded speeds start at the cruise ramp's 0.25.
    assert report["reward_weights"] == {}
    declared = load_stage_config(model_id, "locomote")["env_kwargs"]["command_config"]
    command = report["command"]
    assert (command["mode"], command["cruise_ramp"]["ramp_step"], command["cruise_ramp"]["fraction"]) == (
        "heading_and_speed",
        0,
        0.25,
    )
    assert command["cruise_speed_mps"] == pytest.approx(0.25 * declared.cruise_speed)
    ramped = declared.ramped(0.25)
    families = {seed: episode_command_family(ramped, seed, 0) for seed in (3042, 3043)}
    assert command["stand_seeds"] == [seed for seed, family in families.items() if family == "stand"]
    preparation = report["warm_start_policy"]
    assert preparation["zeroed_command_parameters"] == [
        "mlp_extractor.policy_net.0.weight",
        "mlp_extractor.value_net.0.weight",
    ]
    assert (preparation["dropped_critic_phase"] is not None) == (policy_class == "CriticPhaseActorCriticPolicy")
    assert report["definitions"]["stands"] == scan.STANDS_DEFINITION
    assert [row["label"] for row in report["settings"]] == ["mean", "own", "-2", "-1"]
    assert [row["kind"] for row in report["settings"]] == ["mean", "own", "grid", "grid"]
    for row in report["settings"]:
        records = row["episode_records"]
        assert [record["seed"] for record in records] == [3042, 3043]
        assert [record["command_family"] for record in records] == [families[3042], families[3043]]
        assert row["stood"] == sum(record["stood"] for record in records) == row["stood_per_stream"][0]
        assert sum(entry["episodes"] for entry in row["stood_by_command_family"].values()) == len(records)
        for record in records:
            assert record["stood"] == (record["length"] == SMOKE_HORIZON and record["termination_reason"] is None)
    assert report["largest_all_standing"] == scan.largest_standing(report["settings"][2:])
    text = (tmp_path / "out" / scan.SCAN_TEXT).read_text(encoding="utf-8")
    assert text in printed and report["recommendation"] in text
    assert "maintainer's decision" in report["recommendation"]
    assert "a shortened panel: 2 seeds x 1 stream to 12 of the locomote stage's 1000 steps" in report["recommendation"]
    assert "mean action, without noise, stood" in report["recommendation"]
    assert (
        "commands: heading_and_speed at the cruise ramp's start (ramp step 0, 0.25 of the end state's speeds)" in text
    )
    assert "warm-start policy: " in text and "zeroed, proven unchanged on zero commands" in text


def test_a_model_pair_given_as_a_stem_with_its_walk_stage_scans_from_the_declared_parent(
    tyrannosaurus_rex_parent, tmp_path
):
    stem = str(tyrannosaurus_rex_parent.model)[: -len(".zip")]
    code = scan.main(
        [
            *TYRANNOSAURUS_REX_ARGS, "--model", stem, "--vecnorm", str(tyrannosaurus_rex_parent.vecnorm), "--walk-stage", "locomote",
            *SHORT, "--out-dir", str(tmp_path / "out"),
        ]
    )  # fmt: skip
    report = json.loads((tmp_path / "out" / scan.SCAN_JSON).read_text(encoding="utf-8"))
    assert code == 0 and (report["parent_stage"], report["walk_stage"], report["handoff"]) == (
        "hold",
        "locomote",
        None,
    )
    assert report["checkpoint"] == str(tyrannosaurus_rex_parent.model)


def test_the_scan_is_the_same_across_processes(tyrannosaurus_rex_parent, tmp_path):
    serial = _smoke(tyrannosaurus_rex_parent, TYRANNOSAURUS_REX, tmp_path / "serial")
    parallel = _smoke(tyrannosaurus_rex_parent, TYRANNOSAURUS_REX, tmp_path / "parallel", "--jobs", "2")
    assert parallel["settings"] == serial["settings"]
    # A finished scan leaves no progress file, in either mode.
    assert not (tmp_path / "serial" / scan.SCAN_PROGRESS).exists()
    assert not (tmp_path / "parallel" / scan.SCAN_PROGRESS).exists()


def _fake_rolls(monkeypatch, stands, *, interrupt_at: float | None = None, before: Any = None) -> list[Any]:
    """Replace the rollouts with records that stand when ``stands(setting)``; returns the settings rolled, per stream.
    *before*, if given, is called with each setting and stream before it rolls."""
    rolled: list[Any] = []

    def roll_setting(context, setting, stream):
        if before is not None:
            before(setting, stream)
        if interrupt_at is not None and setting == interrupt_at:
            raise KeyboardInterrupt
        rolled.append(setting)
        stood = bool(stands(setting))
        return [_episode(stream, seed, stood=stood, reason=None if stood else "fallen") for seed in context.seeds]

    monkeypatch.setattr(scan, "roll_setting", roll_setting)
    return rolled


def _default_grid_argv(parent: TinyParent, out_dir: Path) -> list[str]:
    return [
        *TYRANNOSAURUS_REX_ARGS, "--stage-dir", str(parent.stage_dir), "--seeds", SMOKE_SEEDS, "--streams", "1",
        "--horizon", "2", "--out-dir", str(out_dir),
    ]  # fmt: skip


def test_the_default_grid_rolls_a_first_pass_then_one_refinement_above_its_answer(
    tyrannosaurus_rex_parent, tmp_path, monkeypatch
):
    first = scan.default_grid(tyrannosaurus_rex_parent.log_std)
    assert -2.0 in first and -1.75 in first
    rolled = _fake_rolls(monkeypatch, lambda setting: isinstance(setting, str) or setting <= -2.0)
    out = tmp_path / "out"
    assert scan.main(_default_grid_argv(tyrannosaurus_rex_parent, out)) == 0
    report = json.loads((out / scan.SCAN_JSON).read_text(encoding="utf-8"))
    # Pilot 3's pattern: -2.0 stood and -1.75 fell, so the second pass rolls -1.875 alone.
    assert rolled == [scan.MEAN, scan.OWN, *first, -1.875]
    assert report["grid"] == sorted([*first, -1.875])
    assert [row["label"] for row in report["settings"]] == [
        "mean",
        "own",
        *[scan.setting_label(value) for value in sorted([*first, -1.875])],
    ]
    answer = report["largest_all_standing"]
    assert (answer["log_std"], answer["next_log_std"], answer["next_stood"]) == (-2.0, -1.875, 0)
    assert "then -1.875, 0.125 above -2, the largest of those at which every episode stood" in report["grid_rule"]
    assert report["complete"] is True and "pending" not in report
    assert not (out / scan.SCAN_PROGRESS).exists()


def test_the_default_grid_adds_no_refinement_when_the_edge_lies_above_it(
    tyrannosaurus_rex_parent, tmp_path, monkeypatch
):
    first = scan.default_grid(tyrannosaurus_rex_parent.log_std)
    rolled = _fake_rolls(monkeypatch, lambda setting: True)
    out = tmp_path / "out"
    assert scan.main(_default_grid_argv(tyrannosaurus_rex_parent, out)) == 0
    report = json.loads((out / scan.SCAN_JSON).read_text(encoding="utf-8"))
    assert rolled == [scan.MEAN, scan.OWN, *first] and report["grid"] == list(first)
    assert "no refinement: the largest value stood every episode" in report["grid_rule"]
    assert report["largest_all_standing"]["edge_above_grid"] is True


def test_an_explicit_grid_is_rolled_as_given_without_a_refinement(tyrannosaurus_rex_parent, tmp_path, monkeypatch):
    rolled = _fake_rolls(monkeypatch, lambda setting: isinstance(setting, str) or setting <= -2.0)
    argv = _default_grid_argv(tyrannosaurus_rex_parent, tmp_path / "out")
    assert scan.main([*argv, "--log-std", "-2.0", "-1.5"]) == 0
    assert rolled == [scan.MEAN, scan.OWN, -2.0, -1.5]


def test_an_interrupted_scan_keeps_the_settings_it_finished_and_its_out_dir_is_then_refused(
    tyrannosaurus_rex_parent, tmp_path, monkeypatch
):
    first = scan.default_grid(tyrannosaurus_rex_parent.log_std)
    _fake_rolls(monkeypatch, lambda setting: True, interrupt_at=first[2])
    out = tmp_path / "out"
    with pytest.raises(KeyboardInterrupt):
        scan.main(_default_grid_argv(tyrannosaurus_rex_parent, out))
    progress = json.loads((out / scan.SCAN_PROGRESS).read_text(encoding="utf-8"))
    assert progress["schema"] == scan.SCAN_SCHEMA and progress["complete"] is False
    assert [row["label"] for row in progress["settings"]] == [
        "mean",
        "own",
        *[scan.setting_label(value) for value in first[:2]],
    ]
    assert progress["pending"] == [scan.setting_label(value) for value in first[2:]]
    assert "largest_all_standing" not in progress
    assert not (out / scan.SCAN_JSON).exists() and not (out / scan.SCAN_TEXT).exists()
    # The interrupted rows are never replaced by a second scan into the same directory.
    with pytest.raises(SystemExit, match="the record of a scan that is still running or was interrupted"):
        scan.main(_default_grid_argv(tyrannosaurus_rex_parent, out))
    assert json.loads((out / scan.SCAN_PROGRESS).read_text(encoding="utf-8")) == progress


def test_an_interrupted_refinement_records_its_pass_and_what_is_pending(
    tyrannosaurus_rex_parent, tmp_path, monkeypatch
):
    """The progress file records the second pass (its grid, rule and pending value) before the pass rolls, so a scan
    interrupted during the refinement says so, not that its first pass finished with nothing pending."""
    first = scan.default_grid(tyrannosaurus_rex_parent.log_std)
    _fake_rolls(monkeypatch, lambda setting: isinstance(setting, str) or setting <= -2.0, interrupt_at=-1.875)
    out = tmp_path / "out"
    with pytest.raises(KeyboardInterrupt):
        scan.main(_default_grid_argv(tyrannosaurus_rex_parent, out))
    progress = json.loads((out / scan.SCAN_PROGRESS).read_text(encoding="utf-8"))
    assert progress["complete"] is False and progress["pending"] == ["-1.875"]
    assert progress["grid"] == sorted([*first, -1.875])
    assert "then -1.875, 0.125 above -2" in progress["grid_rule"]
    assert [row["label"] for row in progress["settings"]] == [
        "mean",
        "own",
        *[scan.setting_label(value) for value in first],
    ]


def test_the_jobs_path_rolls_both_passes_and_records_each_setting_once_in_order(
    tyrannosaurus_rex_parent, tmp_path, monkeypatch
):
    """``--jobs`` rolls the first pass and the refinement each in its own pool and records each setting once, after
    all of its streams, in order, as the serial path does.  The pool here runs its tasks in this process, in task
    order as ``ProcessPoolExecutor.map`` returns them, so the fake rollouts apply (the real pool is the smoke
    test's)."""
    import concurrent.futures

    pools: list[int] = []

    class InProcessPool:
        def __init__(self, *, max_workers: int, mp_context: Any, initializer: Any, initargs: Any) -> None:
            pools.append(max_workers)

        def __enter__(self) -> "InProcessPool":
            return self

        def __exit__(self, *exc: Any) -> None:
            return None

        def map(self, function: Any, tasks: Any) -> list[Any]:
            return [function(task) for task in tasks]

    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", InProcessPool)
    monkeypatch.setattr(scan, "_WORKER", SimpleNamespace(seeds=(3042, 3043)))
    snapshots: list[tuple[list[str], list[str]]] = []
    real_write_progress = scan.write_progress

    def spy(out_dir: Path, report: Any) -> Path:
        snapshots.append((list(report["pending"]), [row["label"] for row in report["settings"]]))
        return cast(Path, real_write_progress(out_dir, report))

    monkeypatch.setattr(scan, "write_progress", spy)
    _fake_rolls(monkeypatch, lambda setting: isinstance(setting, str) or setting <= -2.0)
    first_pass = [scan.MEAN, scan.OWN, *scan.default_grid(tyrannosaurus_rex_parent.log_std)]
    labels = [scan.setting_label(setting) for setting in first_pass]
    refined = [*labels[:2], *[scan.setting_label(value) for value in sorted([*first_pass[2:], -1.875])]]
    expected = [(labels[index + 1 :], labels[: index + 1]) for index in range(len(labels))]
    expected += [(["-1.875"], labels), ([], refined)]
    reports, recorded = {}, {}
    for mode, extra in (("serial", []), ("jobs", ["--jobs", "2"])):
        snapshots.clear()
        out = tmp_path / mode
        assert scan.main([*_default_grid_argv(tyrannosaurus_rex_parent, out), "--streams", "2", *extra]) == 0
        reports[mode] = json.loads((out / scan.SCAN_JSON).read_text(encoding="utf-8"))
        recorded[mode] = list(snapshots)
    assert pools == [2, 2], "one pool per pass"
    assert recorded["jobs"] == recorded["serial"] == expected
    for key in ("settings", "grid", "grid_rule", "largest_all_standing"):
        assert reports["jobs"][key] == reports["serial"][key], key
    assert [row["label"] for row in reports["jobs"]["settings"]] == refined


def test_a_scan_into_a_directory_another_scan_is_running_in_is_refused_before_it_rolls(
    tyrannosaurus_rex_parent, tmp_path, monkeypatch
):
    """Two scans of one model with no --out-dir share the default directory.  The second, started while the first
    rolls its first setting, is refused before it rolls anything, and the first's outputs are its own."""
    out = tmp_path / "out"
    second: list[Any] = []

    def start_another(setting: Any, stream: int) -> None:
        if second:
            return
        second.append("started")
        try:
            second.append(scan.main([*_default_grid_argv(tyrannosaurus_rex_parent, out), "--log-std", "-1.5"]))
        except SystemExit as refused:
            second.append(str(refused))

    rolled = _fake_rolls(monkeypatch, lambda setting: True, before=start_another)
    assert scan.main([*_default_grid_argv(tyrannosaurus_rex_parent, out), "--log-std", "-2.0"]) == 0
    assert "the record of a scan that is still running or was interrupted" in str(second[1])
    assert rolled == [scan.MEAN, scan.OWN, -2.0]
    report = json.loads((out / scan.SCAN_JSON).read_text(encoding="utf-8"))
    assert report["grid"] == [-2.0] and not (out / scan.SCAN_PROGRESS).exists()


def test_a_scan_that_another_scan_beat_to_the_directory_is_refused_and_leaves_its_record(
    tyrannosaurus_rex_parent, tmp_path, monkeypatch
):
    """Started at the same moment, both scans pass the check made before the pair loads; the one that creates the
    progress file second is refused before it rolls, and the other's record is untouched."""
    out = tmp_path / "out"
    theirs = '{"complete": false, "settings": []}\n'
    real_open_context = scan.open_context

    def open_while_another_claims(spec: Any) -> Any:
        context = real_open_context(spec)
        out.mkdir(parents=True, exist_ok=True)
        (out / scan.SCAN_PROGRESS).write_text(theirs, encoding="utf-8")
        return context

    monkeypatch.setattr(scan, "open_context", open_while_another_claims)
    rolled = _fake_rolls(monkeypatch, lambda setting: True)
    with pytest.raises(SystemExit, match="another scan into it started while this one loaded"):
        scan.main(_default_grid_argv(tyrannosaurus_rex_parent, out))
    assert rolled == [] and (out / scan.SCAN_PROGRESS).read_text(encoding="utf-8") == theirs
    assert sorted(path.name for path in out.iterdir()) == [scan.SCAN_PROGRESS]


def test_a_json_another_scan_wrote_meanwhile_is_never_replaced(tyrannosaurus_rex_parent, tmp_path, monkeypatch, capsys):
    """A scan whose progress file was removed by hand while it ran, and into whose directory another scan then wrote,
    prints its table and writes nothing over the other scan's outputs."""
    out = tmp_path / "out"

    def another_finishes(setting: Any, stream: int) -> None:
        if setting == scan.OWN:
            (out / scan.SCAN_JSON).write_text("{}", encoding="utf-8")

    _fake_rolls(monkeypatch, lambda setting: True, before=another_finishes)
    with pytest.raises(SystemExit, match="now holds warm_start_noise_scan.json, which another scan wrote"):
        scan.main([*_default_grid_argv(tyrannosaurus_rex_parent, out), "--log-std", "-2.0"])
    assert (out / scan.SCAN_JSON).read_text(encoding="utf-8") == "{}" and not (out / scan.SCAN_TEXT).exists()
    printed = capsys.readouterr().out
    assert "Warm-start noise scan: tyrannosaurus_rex/anatomical" in printed and "written:" not in printed


def test_a_failed_progress_rewrite_is_warned_about_and_the_scan_still_finishes(
    tyrannosaurus_rex_parent, tmp_path, monkeypatch, capsys
):
    """The progress file is bookkeeping: a rewrite that fails (a Drive mount that dropped) costs no measurement."""
    out = tmp_path / "out"
    calls: list[int] = []
    real_write_progress = scan.write_progress

    def flaky_write_progress(out_dir: Path, report: Any) -> Path:
        calls.append(len(calls))
        if len(calls) >= 3:
            raise OSError(107, "Transport endpoint is not connected")
        return cast(Path, real_write_progress(out_dir, report))

    monkeypatch.setattr(scan, "write_progress", flaky_write_progress)
    _fake_rolls(monkeypatch, lambda setting: True)
    assert scan.main(_default_grid_argv(tyrannosaurus_rex_parent, out)) == 0
    assert len(calls) > 3, "every later setting still tries to rewrite the file"
    report = json.loads((out / scan.SCAN_JSON).read_text(encoding="utf-8"))
    first = scan.default_grid(tyrannosaurus_rex_parent.log_std)
    assert report["complete"] is True and len(report["settings"]) == 2 + len(first)
    assert (out / scan.SCAN_TEXT).is_file() and not (out / scan.SCAN_PROGRESS).exists()
    warnings = [line for line in capsys.readouterr().err.splitlines() if line.startswith("warning: could not rewrite")]
    assert len(warnings) == 1 and "Transport endpoint is not connected" in warnings[0]


def test_a_parent_from_another_plant_is_refused(compsognathus_longipes_robot_parent, tmp_path):
    with pytest.raises(SystemExit, match="a checkpoint from another model cannot initialize this node"):
        scan.main(
            [
                "--species", "compsognathus_longipes", "--embodiment", "anatomical",
                "--stage-dir", str(compsognathus_longipes_robot_parent.stage_dir), *SHORT,
                "--out-dir", str(tmp_path / "out"),
            ]
        )  # fmt: skip
    assert not (tmp_path / "out").exists()


def test_a_pre_contract_parent_is_refused(tmp_path):
    parent = tiny_parent(tmp_path / "legacy-run", TYRANNOSAURUS_REX, stamp=False)
    argv = [*TYRANNOSAURUS_REX_ARGS, "--stage-dir", str(parent.stage_dir), *SHORT]
    with pytest.raises(SystemExit) as refused:
        scan.main([*argv, "--out-dir", str(tmp_path / "refused")])
    assert "plant" in str(refused.value).lower() and not (tmp_path / "refused").exists()


def test_a_parent_recording_another_stage_is_refused_as_training_refuses_it(
    tyrannosaurus_rex_parent, tmp_path, monkeypatch
):
    from environments.shared import task_fingerprint

    recorded = {**TYRANNOSAURUS_REX.record(), "stage": 2}
    monkeypatch.setattr(task_fingerprint, "read_checkpoint_task_fingerprint", lambda path: recorded)
    with pytest.raises(SystemExit, match="must come from the node's declared parent"):
        scan.main(
            [
                *TYRANNOSAURUS_REX_ARGS,
                "--stage-dir",
                str(tyrannosaurus_rex_parent.stage_dir),
                *SHORT,
                "--out-dir",
                str(tmp_path / "out"),
            ]
        )


def test_a_pair_that_changes_on_disk_during_the_scan_is_refused(tyrannosaurus_rex_parent, tmp_path, monkeypatch):
    run = tmp_path / "copied-run"
    shutil.copytree(tyrannosaurus_rex_parent.stage_dir, run / "01_hold")
    vecnorm = run / "01_hold" / "models" / "robust_best_model_vecnorm.pkl"
    real = scan.run_scan

    def touching_run_scan(*args: Any, **kwargs: Any) -> Any:
        results = real(*args, **kwargs)
        with vecnorm.open("ab") as handle:
            handle.write(b"\0")
        return results

    monkeypatch.setattr(scan, "run_scan", touching_run_scan)
    with pytest.raises(SystemExit, match="the checkpoint pair changed on disk during the scan"):
        scan.main(
            [*TYRANNOSAURUS_REX_ARGS, "--stage-dir", str(run / "01_hold"), *SHORT, "--out-dir", str(tmp_path / "out")]
        )
    # The progress file the scan wrote is removed with the refusal: those rows measure no one checkpoint.
    assert not any((tmp_path / "out").iterdir())

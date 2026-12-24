"""Every command-free stage reproduces its recorded rollouts.

The live locomote stage adds reward code that runs while the command is exactly
zero, and a command-free stage's command is exactly zero too. Each hold and
recover stage must therefore reproduce its captured behavior, starting with
the tree of decision D-D61 (``fixtures/none_stage_rollout_golden.json``).

* **Exactly**, in the numerics environment the fixture was captured in:
  every reward, flag, info key and value with its type, observation and
  reset, through the per-rollout, per-component and per-block digests, the
  episodes and the reward sums; elsewhere this skips, naming the difference.
* **Portably**, on any machine with the fixture's MuJoCo release and numpy
  major version: each rollout's first steps within the pilot golden's
  tolerance, and the task digest, command mode and info keys exactly.
* The golden covers every hold and recover stage the stage manifests declare,
  each of them ``command_mode = "none"``, and was captured on a committed
  tree.  A model added after decision D-D62 is pinned by a second fixture
  (``fixtures/none_stage_rollout_golden_added.json``) on the same rules, the
  coverage reading the union of all fixtures; it is captured on the tree of the
  change that last moved one of its stages on purpose (first the change that
  added the model, then revised its hold controller and hardware layout), so it names the parent commit and files the
  change adds or modifies. The adult Triceratops had its own fixture from its first training plant, which stays as
  a record. Both of its stages are replayed from a fixture of the plant built to its checked proportions
  (``fixtures/none_stage_rollout_golden_triceratops_horridus_anatomical.json``).
* A stage of the first fixture whose plant later moved on purpose keeps its D-D61 capture there, as the record of
  that tree, and is replayed from a fixture of its own captured on the second fixture's rules: the Allosaurus hold
  stage on its physics r3 plant (``fixtures/none_stage_rollout_golden_allosaurus_anatomical.json``).
* Revision 2 of the land diagnostics changed step info. The same simulation
  replays the old measurements against their original fixtures and hashes the
  complete current step info against a separate fixture. The two captures
  agree on every other component. Recover stages introduced after revision 2
  replay only their current measurements. The 100 Hz anatomical Compsognathus
  likewise has a current capture separate from its two historical 50 Hz fixtures,
  and so do the T. rex and the Velociraptor on their plants built to an adult's proportions.
* The digests name what moved and where: a one-ulp reward change and a
  changed info value type are each reported in their component and block.
"""

from __future__ import annotations

import functools
import math
from typing import Any

import numpy as np
import pytest

from environments.shared import config
from environments.shared.config import load_stage_config
from environments.shared.model_id import ModelId
from environments.shared.paths import REPOSITORY_ROOT
from environments.shared.species_names import model_ids
from environments.shared.stage_manifest import load_stage_manifest
from environments.shared.tests import none_stage_rollout_golden as golden

GOLDEN = golden.load_fixture()
DIAGNOSTICS = golden.load_fixture(golden.DIAGNOSTICS_PATH)
COMPSOGNATHUS_LONGIPES = golden.load_fixture(golden.COMPSOGNATHUS_LONGIPES_PATH)
TYRANNOSAURUS_REX = golden.load_fixture(golden.TYRANNOSAURUS_REX_PATH)
VELOCIRAPTOR_MONGOLIENSIS = golden.load_fixture(golden.VELOCIRAPTOR_MONGOLIENSIS_PATH)
RECOVER = golden.load_fixture(golden.RECOVER_PATH)
#: The second fixture, of the models added after decision D-D62.
ADDED = golden.load_fixture(golden.ADDED_FIXTURE_PATH)
#: The adult Triceratops hold stage on its first training plant. No test replays it since that plant was rebuilt.
TRICERATOPS = golden.load_fixture(golden.TRICERATOPS_FIXTURE_PATH)
TRICERATOPS_HORRIDUS = golden.load_fixture(golden.TRICERATOPS_HORRIDUS_PATH)
#: The Allosaurus hold stage on its physics r3 plant, which supersedes its D-D61 capture.
ALLOSAURUS = golden.load_fixture(golden.ALLOSAURUS_FIXTURE_PATH)
#: Each replayed capture with the fixture that holds it.
FIXTURE_OF = {
    **{spec: GOLDEN for spec in golden.REPLAYED_CAPTURE_SPECS},
    **{spec: ADDED for spec in golden.ADDED_CAPTURE_SPECS},
    **{spec: ALLOSAURUS for spec in golden.ALLOSAURUS_CAPTURE_SPECS},
}
CURRENT_FIXTURE_OF = {
    **{spec: DIAGNOSTICS for spec in golden.REPLAYED_DIAGNOSTICS_SPECS},
    **{spec: COMPSOGNATHUS_LONGIPES for spec in golden.COMPSOGNATHUS_LONGIPES_SPECS},
    **{spec: TYRANNOSAURUS_REX for spec in golden.TYRANNOSAURUS_REX_SPECS},
    **{spec: VELOCIRAPTOR_MONGOLIENSIS for spec in golden.VELOCIRAPTOR_MONGOLIENSIS_SPECS},
    **{spec: RECOVER for spec in golden.REPLAYED_RECOVER_SPECS},
    **{spec: TRICERATOPS_HORRIDUS for spec in golden.TRICERATOPS_HORRIDUS_SPECS},
}
REPLAYS = [
    pytest.param(spec, current, id=f"{label}-{golden.capture_id(*spec)}")
    for label, current, fixtures in (("historical", False, FIXTURE_OF), ("current", True, CURRENT_FIXTURE_OF))
    for spec in fixtures
]
#: A cheap stage to roll and the rollout the digest probe tampers with: its seed-42 random rollout falls
#: on steps 51, 74, 99 and 115, so the tampered step 130 below lies in an episode after four falls and resets.  (The
#: probe was the Allosaurus hold's statue until physics r3 stood it up.)
PROBE = (ModelId("compsognathus_longipes", "robot"), "hold")
PROBE_ACTION = "random"
#: The commit of decision D-D61 the fixture was captured on.
SOURCE_COMMIT = "857b6dd"
#: The parent of the change that stood the Allosaurus on position servos (physics r3, plant_versions note 28).
ALLOSAURUS_SOURCE_COMMIT = "3056c98"
#: Files the capture tool recorded on that change's tree (the fixture itself excepted).
ALLOSAURUS_SOURCE_MODIFIED_FILES: list[str] = [
    "CHANGELOG.md",
    "configs/allosaurus_fragilis/anatomical/hold.toml",
    "configs/allosaurus_fragilis/anatomical/locomote.toml",
    "configs/allosaurus_fragilis/anatomical/mirror_map.json",
    "configs/compsognathus_longipes/anatomical/locomote.toml",
    "configs/compsognathus_longipes/robot/locomote.toml",
    "configs/digest_snapshot.generated.txt",
    "configs/plant_manifest.generated.json",
    "configs/plant_versions.toml",
    "configs/tyrannosaurus_rex/anatomical/locomote.toml",
    "configs/velociraptor_mongoliensis/anatomical/locomote.toml",
    "docs/BEHAVIOR_RECIPES_PLAN.md",
    "docs/KNOWN_ISSUES.md",
    "docs/NEXT_STEPS.md",
    "docs/README.md",
    "docs/SPECIES_CATALOG.md",
    "docs/TRAINING_ARTIFACT_PRESENTATION.md",
    "docs/investigations/ALLOSAURUS_HOLD_SERVOS_2026_12.md",
    "docs/investigations/BIPED_HOLD_2026_12.md",
    "environments/allosaurus_fragilis/README.md",
    "environments/allosaurus_fragilis/anatomical/assets/allosaurus_fragilis_anatomical.xml",
    "environments/allosaurus_fragilis/anatomical/env.py",
    "environments/allosaurus_fragilis/base_env.py",
    "environments/allosaurus_fragilis/scripts/audit_hold.py",
    "environments/allosaurus_fragilis/scripts/build_anatomy.py",
    "environments/allosaurus_fragilis/scripts/compare_hold.py",
    "environments/allosaurus_fragilis/scripts/reference_walk.py",
    "environments/allosaurus_fragilis/tests/test_command_incentives.py",
    "environments/allosaurus_fragilis/tests/test_environment.py",
    "environments/allosaurus_fragilis/tests/test_hold_audit.py",
    "environments/allosaurus_fragilis/tests/test_hold_review.py",
    "environments/allosaurus_fragilis/tests/test_locomotion_walk.py",
    "environments/allosaurus_fragilis/tests/test_policy_probes.py",
    "environments/allosaurus_fragilis/tests/test_reward_accounting.py",
    "environments/allosaurus_fragilis/tests/test_walk_review.py",
    "environments/shared/curriculum/command_tracking_gate.py",
    "environments/shared/data/plant_manifest.generated.json",
    "environments/shared/reporting/stance_report.py",
    "environments/shared/scripts/zero_action_baseline.py",
    "environments/shared/tests/fixtures/phase_d_pilot_rollout_golden_allosaurus_anatomical.json",
    "environments/shared/tests/none_stage_rollout_golden.py",
    "environments/shared/tests/pilot_rollout_golden.py",
    "environments/shared/tests/test_curriculum_early_stopping.py",
    "environments/shared/tests/test_curriculum_policy_probe.py",
    "environments/shared/tests/test_episode_physics.py",
    "environments/shared/tests/test_eval_diagnostics.py",
    "environments/shared/tests/test_gait_pad_telemetry.py",
    "environments/shared/tests/test_gait_recorder.py",
    "environments/shared/tests/test_heading_free_observation.py",
    "environments/shared/tests/test_none_stage_rollout_golden.py",
    "environments/shared/tests/test_phase_d_command_plumbing.py",
    "environments/shared/tests/test_species_catalog.py",
    "environments/shared/tests/test_zero_action_baseline.py",
    "website/docs/models/allosaurus_fragilis/anatomical.mdx",
    "website/src/data/species.generated.json",
]
#: The registered robot now holds the 15.5 kg build at its new powered home pose.
#: The recorded diff identifies the source changes relative to main.
ADDED_SOURCE_COMMIT = "64e46da"
#: The construction path a rollout takes, unpatched (each tampered rollout below patches ``config.build_env`` anew).
BUILD_ENV = config.build_env


@functools.lru_cache(maxsize=None)
def _capture(model_id: ModelId, stage: str) -> golden.Captures:
    """One stage's capture on this tree, shared by the exact and the portable replay."""
    return golden.capture(model_id, stage, recorded_task=_stored(model_id, stage, current=True)["task_sha256"])


def _fixture(spec: tuple[ModelId, str], current: bool) -> dict[str, Any]:
    return (CURRENT_FIXTURE_OF if current else FIXTURE_OF)[spec]


def _stored(model_id: ModelId, stage: str, *, current: bool = False) -> dict[str, Any]:
    fixture = _fixture((model_id, stage), current)
    stored = golden.stored_capture(fixture, model_id, stage)
    assert stored is not None, f"the fixture has no capture of {model_id} {stage}"
    return stored


@pytest.mark.parametrize("stage", ["hold", "recover"])
def test_robot_ground_reward_keeps_the_captured_observations_and_motion(stage):
    """On reset 3042 the robot stands quietly, or stacks its feet under the seeded actions."""
    model_id = ModelId("compsognathus_longipes", "robot")
    captured = _capture(model_id, stage).current
    for kind in golden.ACTION_KINDS:
        old = captured["rollouts"][kind]["3042"]
        live = golden.rollout(model_id, stage, 3042, kind).current
        assert "floor_reward_unsupported_duty" in live["info_keys"]
        for component in ("reset", "observation", "flags"):
            assert live["component_sha256"][component] == old["component_sha256"][component]
        if kind == "zero":
            assert live["component_sha256"]["reward"] == old["component_sha256"]["reward"]
        elif not golden.numerics_mismatch(DIAGNOSTICS):
            assert live["reward_sum"] < old["reward_sum"]


@pytest.mark.parametrize("spec,current", REPLAYS)
def test_every_command_free_stage_reproduces_its_golden_rollouts_exactly(spec, current):
    """Byte for byte: the task digest, the info keys and every rollout's digests, episodes, reward sum and rows."""
    # The revision 2 capture environment also reproduced every historical digest.
    fixture = _fixture(spec, current)
    if (mismatch := golden.numerics_mismatch(fixture)) and (current or golden.numerics_mismatch(DIAGNOSTICS)):
        pytest.skip(f"the golden's numerics environment differs here in {mismatch}; its digests are exact only there")
    expected = _stored(*spec, current=current)
    actual = _capture(*spec).current if current else _capture(*spec).historical
    differences = golden.exact_differences(expected, actual)
    assert not differences, "\n".join(differences)
    assert golden.dumps(actual) == golden.dumps(expected)


@pytest.mark.parametrize("spec,current", REPLAYS)
def test_every_command_free_stage_reproduces_its_first_steps_on_any_machine(spec, current):
    """The portable companion: the first steps' rewards, flags, info key order and values within the tolerance."""
    if mismatch := golden.portable_mismatch(_fixture(spec, current)):
        pytest.skip(f"the golden's {mismatch} differ here; a step moves beyond the portable tolerance")
    actual = _capture(*spec).current if current else _capture(*spec).historical
    differences = golden.portable_differences(_stored(*spec, current=current), actual)
    assert not differences, "\n".join(differences[:20])


def test_the_golden_covers_every_command_free_stage():
    """Each model's hold stage and every recover stage the manifests declare, each committed with no [commands]
    table, covered exactly once by the current fixtures."""
    declared = {
        (model_id, entry.id)
        for model_id in model_ids()
        for entry in load_stage_manifest(model_id).stages
        if entry.id in {"hold", "recover"}
    }
    assert set(CURRENT_FIXTURE_OF) == declared
    assert len(declared) == sum(
        len(specs)
        for specs in (
            golden.REPLAYED_DIAGNOSTICS_SPECS,
            golden.COMPSOGNATHUS_LONGIPES_SPECS,
            golden.TYRANNOSAURUS_REX_SPECS,
            golden.VELOCIRAPTOR_MONGOLIENSIS_SPECS,
            golden.REPLAYED_RECOVER_SPECS,
            golden.TRICERATOPS_HORRIDUS_SPECS,
        )
    )
    for model_id, stage in CURRENT_FIXTURE_OF:
        env_kwargs = load_stage_config(model_id, stage)["env_kwargs"]
        assert env_kwargs.get("command_mode", "none") == "none", (model_id, stage)
        assert "command_config" not in env_kwargs, (model_id, stage)
        assert _stored(model_id, stage, current=True)["command_mode"] == "none"


def _assert_fixture_layout(
    fixture: dict[str, Any], specs: tuple[tuple[ModelId, str], ...], schema: str = golden.FIXTURE_SCHEMA
) -> None:
    """The fixture's schema, its rollout settings and its spec list are the module's."""
    assert fixture["schema"] == schema
    assert fixture["seeds"] == list(golden.SEEDS) and fixture["steps"] == golden.STEPS
    assert fixture["action_kinds"] == list(golden.ACTION_KINDS)
    assert (fixture["action_seed"], fixture["action_amplitude"]) == (golden.ACTION_SEED, golden.ACTION_AMPLITUDE)
    assert (fixture["block_steps"], fixture["portable_steps"]) == (golden.BLOCK_STEPS, golden.PORTABLE_STEPS)
    assert fixture["portable_prefix"] == list(golden.PORTABLE_PREFIX)
    assert fixture["components"] == list(golden.COMPONENTS)
    assert fixture["spec"] == [{**model_id.record(), "stage": stage} for model_id, stage in specs]


def test_new_recover_stages_were_captured_on_their_committed_tree():
    _assert_fixture_layout(RECOVER, golden.RECOVER_SPECS, golden.DIAGNOSTICS_SCHEMA)
    assert RECOVER["source_commit"] == "f048f6f"
    assert RECOVER["source_modified_files"] == []
    assert RECOVER["land_diagnostics_revision"] == golden.LAND_DIAGNOSTICS_REVISION


def test_compsognathus_longipes_100hz_capture_replaces_only_the_anatomical_stages():
    _assert_fixture_layout(COMPSOGNATHUS_LONGIPES, golden.COMPSOGNATHUS_LONGIPES_SPECS, golden.DIAGNOSTICS_SCHEMA)
    assert COMPSOGNATHUS_LONGIPES["source_commit"] == "e861218"
    assert COMPSOGNATHUS_LONGIPES["land_diagnostics_revision"] == golden.LAND_DIAGNOSTICS_REVISION
    for model_id, stage in golden.COMPSOGNATHUS_LONGIPES_SPECS:
        assert f"configs/{model_id.species}/anatomical/{stage}.toml" in COMPSOGNATHUS_LONGIPES["source_modified_files"]
        assert (model_id, stage) not in FIXTURE_OF
        old = golden.stored_capture(DIAGNOSTICS, model_id, stage)
        current = _stored(model_id, stage, current=True)
        assert old is not None and current["task_sha256"] != old["task_sha256"]
        for capture, dt in ((old, 0.02), (current, 0.01)):
            index = len(golden.PORTABLE_PREFIX) + capture["info_keys"].index("control_dt_s")
            assert capture["rollouts"]["zero"]["42"]["portable"][0][index] == dt


def test_the_tyrannosaurus_rex_golden_holds_the_plant_built_to_an_adults_proportions():
    _assert_fixture_layout(TYRANNOSAURUS_REX, golden.TYRANNOSAURUS_REX_SPECS, golden.DIAGNOSTICS_SCHEMA)
    assert TYRANNOSAURUS_REX["source_modified_files"] == []
    assert TYRANNOSAURUS_REX["land_diagnostics_revision"] == golden.LAND_DIAGNOSTICS_REVISION
    for model_id, stage in golden.TYRANNOSAURUS_REX_SPECS:
        assert (model_id, stage) not in FIXTURE_OF
        old = golden.stored_capture(DIAGNOSTICS, model_id, stage)
        current = _stored(model_id, stage, current=True)
        assert old is not None and current["task_sha256"] != old["task_sha256"]
        # The statue stands through every zero-action rollout.
        for record in current["rollouts"]["zero"].values():
            assert record["episodes"] == [{"start_step": 0, "length": golden.STEPS, "ended_by": "running"}]


def test_the_velociraptor_mongoliensis_golden_holds_the_plant_built_to_an_adults_proportions():
    _assert_fixture_layout(VELOCIRAPTOR_MONGOLIENSIS, golden.VELOCIRAPTOR_MONGOLIENSIS_SPECS, golden.DIAGNOSTICS_SCHEMA)
    assert VELOCIRAPTOR_MONGOLIENSIS["source_modified_files"] == []
    assert VELOCIRAPTOR_MONGOLIENSIS["land_diagnostics_revision"] == golden.LAND_DIAGNOSTICS_REVISION
    # Recover joined the manifest after diagnostics revision 2, so its earlier capture is in the other fixture.
    earlier = {"hold": DIAGNOSTICS, "recover": RECOVER}
    for model_id, stage in golden.VELOCIRAPTOR_MONGOLIENSIS_SPECS:
        assert (model_id, stage) not in FIXTURE_OF
        old = golden.stored_capture(earlier[stage], model_id, stage)
        current = _stored(model_id, stage, current=True)
        assert old is not None and current["task_sha256"] != old["task_sha256"]
        # The statue stands through every zero-action rollout.
        for record in current["rollouts"]["zero"].values():
            assert record["episodes"] == [{"start_step": 0, "length": golden.STEPS, "ended_by": "running"}]


def test_the_triceratops_horridus_golden_holds_the_plant_built_to_its_checked_proportions():
    _assert_fixture_layout(TRICERATOPS_HORRIDUS, golden.TRICERATOPS_HORRIDUS_SPECS, golden.DIAGNOSTICS_SCHEMA)
    assert TRICERATOPS_HORRIDUS["source_modified_files"] == []
    assert TRICERATOPS_HORRIDUS["land_diagnostics_revision"] == golden.LAND_DIAGNOSTICS_REVISION
    # Recover joined the manifest after diagnostics revision 2, so its earlier capture is in the other fixture.
    earlier = {"hold": DIAGNOSTICS, "recover": RECOVER}
    for model_id, stage in golden.TRICERATOPS_HORRIDUS_SPECS:
        assert (model_id, stage) not in FIXTURE_OF
        old = golden.stored_capture(earlier[stage], model_id, stage)
        current = _stored(model_id, stage, current=True)
        assert old is not None and current["task_sha256"] != old["task_sha256"]
        # The statue stands through every zero-action rollout.
        for record in current["rollouts"]["zero"].values():
            assert record["episodes"] == [{"start_step": 0, "length": golden.STEPS, "ended_by": "running"}]


def test_land_diagnostics_changed_only_step_info_on_the_same_inputs():
    _assert_fixture_layout(DIAGNOSTICS, golden.DIAGNOSTICS_SPECS, golden.DIAGNOSTICS_SCHEMA)
    assert DIAGNOSTICS["source_commit"] == "cb57125"
    assert DIAGNOSTICS["source_modified_files"] == []
    assert DIAGNOSTICS["land_diagnostics_revision"] == golden.LAND_DIAGNOSTICS_REVISION == 2
    # Nothing replays the adult Triceratops's first fixture any more, but it was taken on the same inputs too.
    earlier = {**FIXTURE_OF, **{spec: TRICERATOPS for spec in golden.TRICERATOPS_CAPTURE_SPECS}}
    for spec in golden.DIAGNOSTICS_SPECS:
        old = golden.stored_capture(earlier.get(spec, GOLDEN), *spec)
        new = golden.stored_capture(DIAGNOSTICS, *spec)
        assert old is not None and new is not None
        for name in ("species", "embodiment", "stage", "command_mode", "task_sha256"):
            assert new[name] == old[name], (spec, name)
        assert "contact_asymmetry" not in new["info_keys"]
        assert {"land_diagnostics_revision", "root_gyro_z_rad_s", "xy_displacement_m"} <= set(new["info_keys"])
        assert set(new["rollouts"]) == set(old["rollouts"]) == set(golden.ACTION_KINDS)
        for kind, by_seed in new["rollouts"].items():
            assert set(by_seed) == set(old["rollouts"][kind]) == {str(seed) for seed in golden.SEEDS}
            for seed, record in by_seed.items():
                previous = old["rollouts"][kind][seed]
                for name in ("seed", "action", "episodes", "reward_sum"):
                    assert record[name] == previous[name], (spec, kind, seed, name)
                changed = {
                    name
                    for name in golden.COMPONENTS
                    if record["component_sha256"][name] != previous["component_sha256"][name]
                }
                assert changed == {"info"}, (spec, kind, seed, changed)


#: Files recorded by the capture tool on the tree introducing the 15.5 kg robot.
ADDED_SOURCE_MODIFIED_FILES: list[str] = [
    "configs/digest_snapshot.generated.txt",
    "configs/plant_manifest.generated.json",
    "configs/plant_versions.toml",
    "configs/triceratops_horridus/robot/hold.toml",
    "configs/triceratops_horridus/robot/locomote.toml",
    "docs/SPECIES_CATALOG.md",
    "docs/hardware/README.md",
    "environments/shared/data/plant_manifest.generated.json",
    "environments/shared/tests/none_stage_rollout_golden.py",
    "environments/shared/tests/test_gait_morphology.py",
    "environments/shared/tests/test_mjcf_assets.py",
    "environments/shared/tests/test_none_stage_rollout_golden.py",
    "environments/shared/tests/test_species_catalog.py",
    "environments/triceratops_horridus/README.md",
    "environments/triceratops_horridus/ROBOT_PILOT.md",
    "environments/triceratops_horridus/data/robot_model_provenance.json",
    "environments/triceratops_horridus/robot/assets/triceratops_horridus_robot.xml",
    "environments/triceratops_horridus/robot/env.py",
    "environments/triceratops_horridus/robot/reference.py",
    "environments/triceratops_horridus/scripts/derive_robot_model.py",
    "environments/triceratops_horridus/tests/test_robot_env.py",
    "environments/triceratops_horridus/tests/test_robot_reference.py",
    "website/src/data/species.generated.json",
]


def test_the_added_golden_was_captured_on_the_tree_that_last_moved_its_models():
    """The second fixture names the parent of the change that last moved its capture on purpose (the robot hold
    stage's bounded corrections, previously its weights) and that change's files, among them the stage
    config the move is in; a later fix to anything the capture reads is recaptured on the same rule."""
    _assert_fixture_layout(ADDED, golden.ADDED_CAPTURE_SPECS)
    assert ADDED["source_commit"] == ADDED_SOURCE_COMMIT
    assert ADDED["source_modified_files"] == ADDED_SOURCE_MODIFIED_FILES
    # The first fixture is untouched, and the second is not in its own list (it is written after the capture).
    assert golden.FIXTURE_PATH.relative_to(REPOSITORY_ROOT).as_posix() not in ADDED["source_modified_files"]
    assert "configs/triceratops_horridus/robot/hold.toml" in ADDED["source_modified_files"]
    assert golden.ADDED_FIXTURE_PATH.relative_to(REPOSITORY_ROOT).as_posix() not in ADDED["source_modified_files"]
    for model_id, stage in golden.ADDED_CAPTURE_SPECS:
        stored = _stored(model_id, stage)
        assert set(stored["rollouts"]) == set(golden.ACTION_KINDS)
        assert stored["command_mode"] == "none"


def test_adult_triceratops_stance_was_captured_on_the_committed_training_plant():
    _assert_fixture_layout(TRICERATOPS, golden.TRICERATOPS_CAPTURE_SPECS)
    assert TRICERATOPS["source_commit"] == "1e8dd82"
    assert TRICERATOPS["source_modified_files"] == []


def test_the_golden_was_captured_on_the_committed_tree_of_decision_d_d61():
    _assert_fixture_layout(GOLDEN, golden.CAPTURE_SPECS)
    assert GOLDEN["source_commit"] == SOURCE_COMMIT and GOLDEN["source_modified_files"] == []
    blocks = math.ceil(golden.STEPS / golden.BLOCK_STEPS)
    for model_id, stage in golden.CAPTURE_SPECS:
        stored = golden.stored_capture(GOLDEN, model_id, stage)
        assert (stored["species"], stored["embodiment"], stored["stage"]) == (
            model_id.species,
            model_id.embodiment,
            stage,
        )
        assert set(stored["rollouts"]) == set(golden.ACTION_KINDS)
        for kind, by_seed in stored["rollouts"].items():
            assert set(by_seed) == {str(seed) for seed in golden.SEEDS}, (model_id, stage, kind)
            for seed, record in by_seed.items():
                assert (record["seed"], record["action"]) == (int(seed), kind)
                assert set(record["component_sha256"]) == set(golden.COMPONENTS)
                assert len(record["block_sha256"]) == blocks
                assert len(record["portable"]) == golden.PORTABLE_STEPS
                assert sum(episode["length"] for episode in record["episodes"]) == golden.STEPS
                assert {episode["ended_by"] for episode in record["episodes"][:-1]} <= {"terminated", "truncated"}
    episodes = [
        episode
        for model_id, stage in golden.REPLAYED_CAPTURE_SPECS
        for by_seed in _stored(model_id, stage)["rollouts"].values()
        for record in by_seed.values()
        for episode in record["episodes"]
    ]
    assert any(episode["ended_by"] == "terminated" for episode in episodes), "no rollout covers a fall and its reset"


def test_the_allosaurus_golden_was_captured_on_the_tree_that_moved_its_plant():
    """The Allosaurus hold stage's own fixture names the parent of the change that stood it on position servos
    (physics r3) and that change's files, among them the plant, its stage config and its version note; its D-D61
    capture stays in the first fixture, which no longer replays it."""
    _assert_fixture_layout(ALLOSAURUS, golden.ALLOSAURUS_CAPTURE_SPECS)
    assert ALLOSAURUS["source_commit"] == ALLOSAURUS_SOURCE_COMMIT
    assert ALLOSAURUS["source_modified_files"] == ALLOSAURUS_SOURCE_MODIFIED_FILES
    assert (
        golden.ALLOSAURUS_FIXTURE_PATH.relative_to(REPOSITORY_ROOT).as_posix() not in ALLOSAURUS_SOURCE_MODIFIED_FILES
    )
    for path in (
        "configs/plant_versions.toml",
        "configs/allosaurus_fragilis/anatomical/hold.toml",
        "environments/allosaurus_fragilis/anatomical/assets/allosaurus_fragilis_anatomical.xml",
    ):
        assert path in ALLOSAURUS_SOURCE_MODIFIED_FILES, path
    for spec in golden.ALLOSAURUS_CAPTURE_SPECS:
        assert spec in golden.CAPTURE_SPECS and spec not in golden.REPLAYED_CAPTURE_SPECS
        assert golden.stored_capture(GOLDEN, *spec) is not None, spec
        stored = _stored(*spec)
        assert set(stored["rollouts"]) == set(golden.ACTION_KINDS) and stored["command_mode"] == "none"


def _probe_rollout(monkeypatch: pytest.MonkeyPatch, tamper=None) -> dict[str, Any]:
    """The probe stage's seed-42 :data:`PROBE_ACTION` rollout, as a one-rollout capture, with *tamper* applied to each
    step."""

    def build(model_id: ModelId, stage: str, **overrides: Any) -> Any:
        env = BUILD_ENV(model_id, stage, **overrides)
        if tamper is not None:
            step, counter = env.step, iter(range(golden.STEPS))

            def tampered(action: Any) -> Any:
                return tamper(next(counter), *step(action))

            env.step = tampered
        return env

    monkeypatch.setattr(config, "build_env", build)
    record = golden.rollout(*PROBE, golden.SEEDS[0], PROBE_ACTION).current
    record.pop("info_keys")
    record.pop("command_mode")
    return {"rollouts": {PROBE_ACTION: {str(golden.SEEDS[0]): record}}}


def test_the_digests_name_what_moved_and_where(monkeypatch):
    """A one-ulp reward change at step 130 is a reward move in block 5; one info value's type flipped between Python's
    float and numpy's float64, its value unchanged, at step 3 is an info move in block 0 and nothing else; an unchanged
    re-roll is no difference."""
    baseline = _probe_rollout(monkeypatch)
    assert golden.exact_differences(baseline, _probe_rollout(monkeypatch)) == []

    def nudge_reward(index, observation, reward, terminated, truncated, info):
        if index == 130:
            reward = type(reward)(math.nextafter(reward, math.inf))
        return observation, reward, terminated, truncated, info

    moved = golden.exact_differences(baseline, _probe_rollout(monkeypatch, nudge_reward))
    assert moved[0].endswith("reward moved, first in block 5 (steps 125-149)"), moved
    assert not any("episodes" in line or "portable" in line for line in moved), moved

    def retype_info(index, observation, reward, terminated, truncated, info):
        if index == 3:
            key = "clipped_action_delta"
            value = info[key]
            info = {**info, key: np.float64(value) if type(value) is float else float(value)}
        return observation, reward, terminated, truncated, info

    moved = golden.exact_differences(baseline, _probe_rollout(monkeypatch, retype_info))
    assert moved == [f"{PROBE_ACTION} seed {golden.SEEDS[0]}: info moved, first in block 0 (steps 0-24)"], moved


def test_the_portable_comparison_tolerates_the_last_bits_and_nothing_more():
    """A last-bit float change passes; a relative 1e-7 change, a type change, a flipped flag and a moved info key
    order are each refused."""
    stored = _stored(*PROBE)
    row = stored["rollouts"]["zero"][str(golden.SEEDS[0])]["portable"][0]
    keys = stored["info_keys"]
    prefix = len(golden.PORTABLE_PREFIX)
    column = next(
        prefix + index for index, value in enumerate(row[prefix:]) if isinstance(value, float) and abs(value) > 1e-3
    )

    def changed(index: int, value: Any) -> list[Any]:
        return [value if position == index else item for position, item in enumerate(row)]

    assert golden.row_differences(row, list(row), keys) == []
    assert golden.row_differences(row, changed(column, math.nextafter(row[column], math.inf)), keys) == []
    (refused,) = golden.row_differences(row, changed(column, row[column] * (1 + 1e-7)), keys)
    assert refused.startswith(f"{keys[column - prefix]}:"), refused
    assert golden.row_differences(row, changed(column, str(row[column])), keys)
    assert golden.row_differences(row, changed(golden.PORTABLE_PREFIX.index("terminated"), True), keys)
    keys_column = golden.PORTABLE_PREFIX.index("info_keys_sha256")
    assert golden.row_differences(row, changed(keys_column, "0" * 16), keys) == [
        f"the info key order moved ({len(row)} columns, expected {len(row)})"
    ]

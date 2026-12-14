"""Tests for environments.shared.stage_manifest.

The manifest's first promise is no silent renumbering: an integer stage
reference means the legacy number forever, a new stage is reachable only
by its semantic ID, and a manifest that tries to rewrite history is
rejected at load.

Its second promise (manifest v2, BEHAVIOR_RECIPES_PLAN §8.1-8.2): a v1
manifest reads bit-identically under the v2 reader — same entries, same
advancing trio, edges derived as "the previous advancing entry", one
deliverable — and edges are DECLARED, never inferred from position, once a
file says v2.  A model with no stages.toml is refused (decision D-D33
deleted the manifest synthesized from stage file names).
"""

from __future__ import annotations

import ast
import json
import re
import tomllib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from environments.shared import stage_manifest
from environments.shared.model_id import ModelId
from environments.shared.species_names import model_ids
from environments.shared.stage_manifest import (
    _CONFIGS_DIR,
    LEGACY_STAGE_IDS,
    RESERVED_STAGE_IDS,
    RETIRED_RECIPE_LABELS,
    RETIRED_REMOVED,
    RETIRED_RENAMED,
    RETIRED_STAGE_IDS,
    STAGE_ID_PATTERN,
    STAGE_MANIFEST_SCHEMA_V1,
    STAGE_MANIFEST_SCHEMA_V2,
    STAGE_MANIFEST_SCHEMAS,
    StageEntry,
    StageManifestError,
    find_stage_dir,
    load_stage_manifest,
    retired_recipe_label_message,
    retired_stage_dir_message,
    retired_stage_dir_note,
    retired_stage_id_message,
    stage_ref_from_dirname,
)

from .notebook_cells import REPO_ROOT, code_cells, strip_magics

ALLOSAURUS_FRAGILIS = ModelId("allosaurus_fragilis", "anatomical")
TYRANNOSAURUS_REX = ModelId("tyrannosaurus_rex", "anatomical")
VELOCIRAPTOR_MONGOLIENSIS = ModelId("velociraptor_mongoliensis", "anatomical")
COMPSOGNATHUS_LONGIPES = ModelId("compsognathus_longipes", "anatomical")
COMPSOGNATHUS_LONGIPES_ROBOT = ModelId("compsognathus_longipes", "robot")
TRICERATOPS_HORRIDUS_ANATOMICAL = ModelId("triceratops_horridus", "anatomical")
TRICERATOPS_HORRIDUS_ROBOT = ModelId("triceratops_horridus", "robot")
#: Every manifest model; each has a committed stages.toml.
MODEL_IDS = model_ids()
INTEGER_MODELS = [
    VELOCIRAPTOR_MONGOLIENSIS,
    ModelId("brachiosaurus_altithorax", "anatomical"),
    ModelId("dibothrosuchus_elaphros", "anatomical"),
]
#: The models whose manifest declares a recover node, labelled "recover" (decisions D-D35 and D-D82).
RECOVERY_MODELS = [TYRANNOSAURUS_REX, COMPSOGNATHUS_LONGIPES, COMPSOGNATHUS_LONGIPES_ROBOT]
#: The pointer a retired "stand" is refused with: renamed "stance" (decision D-D38), itself renamed "hold"
#: (decision D-D82), so the pointer names the label in use with its history, in one hop (decision D-D82 (5)).
STAND_POINTER = "'stand' was renamed to 'stance' (decision D-D38) and 'stance' to 'hold' (decision D-D82); use 'hold'"
#: The pointer a retired "hunt" is refused with (decision D-D59: every hunt node removed), through "walk", the
#: behavior those nodes were trained from, renamed "locomote" (decision D-D82).
HUNT_POINTER = (
    "'hunt' was removed with every node it labelled (decision D-D59) and 'walk', the behavior those nodes were "
    "trained from, was renamed to 'locomote' (decision D-D82); use 'locomote'"
)
#: A made-up model for the synthetic manifests below (the reader needs no manifest entry, only its directory).
PROBE = ModelId("probe_species", "anatomical")

V1 = f'schema = "{STAGE_MANIFEST_SCHEMA_V1}"\n'
V2 = f'schema = "{STAGE_MANIFEST_SCHEMA_V2}"\n'

#: configs/tyrannosaurus_rex/anatomical/stages.toml exactly as committed before Phase A (2026-08-20
#: through 2026-09-05), a record: its stage ids are the ones decision D-D82 retired, so the loader refuses it
#: (no reader accepts both names, decision D-D82 (6)).
TYRANNOSAURUS_REX_V1_BODY = """# T-Rex stage manifest (mesozoic.stage-manifest/v1; STAGE1_SPLIT_PLAN §4,
# adopted 2026-08-15). The curriculum has FOUR stages ordered by position;
# a stage's identity is its semantic id, not its number. legacy_number is
# the integer the stage was known as before this manifest existed — old
# artifacts and integer stage references resolve through it, which is why
# locomotion stays "stage 2" to history even though its position here is 3.
# recovery has no legacy_number: it never had a numeric identity, and is
# addressed by id ("recovery") everywhere.
#
# Config files are named by stage id (decision of 2026-08-20, reversing
# the earlier keep-historical-names stance): the manifest is the only
# place order and numbering live, so filenames carry no stage{N} token
# that could collide with legacy numbers. All references resolve through
# the `config` fields below — integer refs included.

schema = "mesozoic.stage-manifest/v1"

[[stages]]
id = "stance"
config = "stance.toml"
legacy_number = 1

[[stages]]
id = "recovery"
config = "recovery.toml"

[[stages]]
id = "locomotion"
config = "locomotion.toml"
legacy_number = 2

[[stages]]
id = "behavior"
config = "behavior.toml"
legacy_number = 3
"""

#: :data:`TYRANNOSAURUS_REX_V1_BODY` with the ids and config files decision D-D82 renamed, as a v1 file
#: declares them now: the frozen v1 body the bit-identity pins read.
TYRANNOSAURUS_REX_V1_BODY_RENAMED = (
    V1 + '[[stages]]\nid = "hold"\nconfig = "hold.toml"\nlegacy_number = 1\n'
    '[[stages]]\nid = "recover"\nconfig = "recover.toml"\n'
    '[[stages]]\nid = "locomote"\nconfig = "locomote.toml"\nlegacy_number = 2\n'
    '[[stages]]\nid = "behavior"\nconfig = "behavior.toml"\nlegacy_number = 3\n'
)

#: A v2 manifest with two open ids off the legacy trunk — the plan's
#: "follow" recipe (§4.1) — used wherever a test needs an open id.
OPEN_ID_BODY = (
    V2 + '[[stages]]\nid = "hold"\nconfig = "hold.toml"\nlegacy_number = 1\nrecipe = "hold"\ndeliverable = true\n'
    '[[stages]]\nid = "locomote"\nconfig = "locomote.toml"\nlegacy_number = 2\nwarm_start_from = "hold"\n'
    'recipe = "locomote"\ndeliverable = true\n'
    '[[stages]]\nid = "follow_direction"\nconfig = "follow_direction.toml"\nwarm_start_from = "locomote"\n'
    'recipe = "follow"\ndeliverable = true\n'
    '[[stages]]\nid = "follow_direction_speed"\nconfig = "follow_direction_speed.toml"\n'
    'warm_start_from = "follow_direction"\nrecipe = "follow"\ndeliverable = true\n'
)

_STUB_CONFIGS = (
    "hold.toml",
    "recover.toml",
    "locomote.toml",
    "behavior.toml",
    "follow_direction.toml",
    "follow_direction_speed.toml",
)


def _tuples(manifest):
    return [(entry.id, entry.position, entry.config_file, entry.legacy_number) for entry in manifest.stages]


def _edges(manifest):
    return [(entry.id, entry.warm_start_from) for entry in manifest.stages]


def _write_manifest(tmp_path, model_id, body):
    """A configs root holding one model, ``<root>/<species>/<embodiment>/``, with *body* as its stages.toml."""
    model_dir = model_id.path(tmp_path)
    model_dir.mkdir(parents=True, exist_ok=True)
    for name in _STUB_CONFIGS:
        (model_dir / name).write_text("[stage]\nname = 'x'\n")
    (model_dir / "stages.toml").write_text(body)
    return tmp_path


class TestTyrannosaurusRexManifest:
    def test_four_stages_in_curriculum_order(self):
        """Recover is a sibling of locomote. Follow continues locomote."""
        manifest = load_stage_manifest(ModelId("tyrannosaurus_rex", "anatomical"))
        assert manifest.schema == STAGE_MANIFEST_SCHEMA_V2
        assert [entry.id for entry in manifest.stages] == ["hold", "recover", "locomote", "follow_direction"]
        assert [entry.position for entry in manifest.stages] == [1, 2, 3, 4]

    def test_integer_references_mean_legacy_numbers_not_positions(self):
        """THE no-silent-renumbering guarantee: 2 is locomote, forever, and 3, the removed hunt, is no stage."""
        manifest = load_stage_manifest(ModelId("tyrannosaurus_rex", "anatomical"))
        assert manifest.resolve(1).id == "hold"
        assert manifest.resolve(2).id == "locomote"
        assert manifest.resolve(2).position == 3
        with pytest.raises(StageManifestError, match="no stage with legacy number 3"):
            manifest.resolve(3)

    def test_recovery_is_reachable_only_by_id(self):
        manifest = load_stage_manifest(ModelId("tyrannosaurus_rex", "anatomical"))
        recovery = manifest.resolve("recover")
        assert recovery.position == 2
        assert recovery.legacy_number is None
        assert recovery.config_file == "recover.toml"
        with pytest.raises(StageManifestError, match="named by ID"):
            manifest.by_legacy_number(4)

    def test_unknown_references_are_fatal(self):
        manifest = load_stage_manifest(ModelId("tyrannosaurus_rex", "anatomical"))
        with pytest.raises(StageManifestError, match="no stage 'sprint'"):
            manifest.resolve("sprint")
        with pytest.raises(StageManifestError, match="invalid stage reference"):
            manifest.resolve(True)


class TestDeclaredLegacyPair:
    """The three integer models declare, in v2, the trio they used to synthesize less its hunt (decision D-D59)."""

    @pytest.mark.parametrize("model_id", INTEGER_MODELS, ids=lambda m: f"{m.species}-{m.embodiment}")
    def test_the_three_models_declare_the_first_two_legacy_stages(self, model_id):
        manifest = load_stage_manifest(model_id)
        assert manifest.schema == STAGE_MANIFEST_SCHEMA_V2
        assert [entry.id for entry in manifest.stages] == ["hold", "locomote", "follow_direction"]
        assert [entry.legacy_number for entry in manifest.stages] == [1, 2, None]
        # The new stage leaves the numbered stages in place.
        assert all(entry.position == entry.legacy_number for entry in manifest.advancing_stages)
        with pytest.raises(StageManifestError, match="no stage with legacy number 3"):
            manifest.resolve(3)


class TestSchemaVersions:
    def test_v1_and_v2_both_load_and_v3_is_fatal(self, tmp_path):
        assert STAGE_MANIFEST_SCHEMAS == (STAGE_MANIFEST_SCHEMA_V1, STAGE_MANIFEST_SCHEMA_V2)
        entry = '[[stages]]\nid = "hold"\nconfig = "hold.toml"\nlegacy_number = 1\n'
        root = _write_manifest(tmp_path / "v1", PROBE, V1 + entry)
        assert load_stage_manifest(PROBE, configs_dir=root).schema == STAGE_MANIFEST_SCHEMA_V1
        root = _write_manifest(tmp_path / "v2", PROBE, V2 + entry + "deliverable = true\n")
        assert load_stage_manifest(PROBE, configs_dir=root).schema == STAGE_MANIFEST_SCHEMA_V2
        root = _write_manifest(tmp_path / "v3", PROBE, 'schema = "mesozoic.stage-manifest/v3"\n' + entry)
        with pytest.raises(StageManifestError, match=re.escape(f"accepts one of {STAGE_MANIFEST_SCHEMAS}")):
            load_stage_manifest(PROBE, configs_dir=root)

    @pytest.mark.parametrize("key", ['warm_start_from = "hold"', "deliverable = true", 'recipe = "hold"'])
    def test_v1_body_with_v2_keys_is_fatal(self, tmp_path, key):
        """A v1 file cannot smuggle an edge past a reader that would derive one."""
        body = V1 + '[[stages]]\nid = "hold"\nconfig = "hold.toml"\nlegacy_number = 1\n' + key + "\n"
        root = _write_manifest(tmp_path, PROBE, body)
        with pytest.raises(StageManifestError, match="declare schema 'mesozoic.stage-manifest/v2'"):
            load_stage_manifest(PROBE, configs_dir=root)


class TestStageIdVocabulary:
    def test_reserved_ids_are_exactly_the_four_and_match_the_pattern(self):
        assert RESERVED_STAGE_IDS == ("hold", "recover", "locomote", "behavior")
        assert all(STAGE_ID_PATTERN.match(stage_id) for stage_id in RESERVED_STAGE_IDS)
        assert set(LEGACY_STAGE_IDS.values()) < set(RESERVED_STAGE_IDS)
        assert STAGE_ID_PATTERN.pattern == r"^[a-z][a-z0-9_]*$"

    @pytest.mark.parametrize("stage_id", ["stage4", "stage10"])
    def test_legacy_label_shape_is_refused_as_an_id(self, tmp_path, stage_id):
        body = V2 + f'[[stages]]\nid = "{stage_id}"\nconfig = "hold.toml"\ndeliverable = true\n'
        root = _write_manifest(tmp_path, PROBE, body)
        with pytest.raises(StageManifestError, match="label shape"):
            load_stage_manifest(PROBE, configs_dir=root)


class TestLegacyReadsAreBitIdentical:
    """Plan §8.1: the v2 reader on a v1 manifest changes nothing."""

    def test_v1_tyrannosaurus_rex_body_derives_previous_advancing_edges_and_one_deliverable(self, tmp_path):
        # The record itself names the ids decision D-D82 retired: refused at load, never read under the new ids.
        record = _write_manifest(tmp_path / "record", TYRANNOSAURUS_REX, TYRANNOSAURUS_REX_V1_BODY)
        with pytest.raises(StageManifestError) as excinfo:
            load_stage_manifest(TYRANNOSAURUS_REX, configs_dir=record)
        assert str(excinfo.value).endswith(
            "stages.toml stage 1: stage id 'stance' was renamed to 'hold' (decision D-D82); use 'hold'"
        )
        root = _write_manifest(tmp_path, TYRANNOSAURUS_REX, TYRANNOSAURUS_REX_V1_BODY_RENAMED)
        legacy = load_stage_manifest(ModelId("tyrannosaurus_rex", "anatomical"), configs_dir=root)
        committed = load_stage_manifest(ModelId("tyrannosaurus_rex", "anatomical"))
        assert legacy.schema == STAGE_MANIFEST_SCHEMA_V1
        # The common prefix of the v1 hunt and v2 follow manifests is unchanged
        # (under the ids and config files decision D-D82 renamed).
        assert _tuples(legacy)[:-1] == _tuples(committed)[:-1]
        assert _tuples(legacy)[-1] == ("behavior", 4, "behavior.toml", 3)
        assert [entry.reference for entry in legacy.stages] == [1, "recover", 2, 3]
        assert _edges(legacy) == [
            ("hold", None),
            ("recover", "hold"),
            ("locomote", "hold"),
            ("behavior", "locomote"),
        ]
        assert [entry.id for entry in legacy.deliverables] == ["behavior"]
        assert [entry.id for entry in legacy.advancing_stages] == ["hold", "locomote", "behavior"]
        assert legacy.recipe_labels == ()

    def test_committed_v2_files_are_the_only_place_stance_and_walk_become_deliverables(self, tmp_path):
        legacy_tyrannosaurus_rex = load_stage_manifest(
            ModelId("tyrannosaurus_rex", "anatomical"),
            configs_dir=_write_manifest(tmp_path / "t", TYRANNOSAURUS_REX, TYRANNOSAURUS_REX_V1_BODY_RENAMED),
        )
        assert [entry.id for entry in legacy_tyrannosaurus_rex.deliverables] == ["behavior"]
        assert [entry.id for entry in load_stage_manifest(ModelId("tyrannosaurus_rex", "anatomical")).deliverables] == [
            "hold",
            "recover",
            "locomote",
            "follow_direction",
        ]
        for model_id in INTEGER_MODELS:
            assert [entry.id for entry in load_stage_manifest(model_id).deliverables] == [
                "hold",
                "locomote",
                "follow_direction",
            ]

    def test_derived_edge_is_non_none_exactly_when_position_gt_1(self, tmp_path):
        """The entry-shaping bit-identity proof (plan §8.3): has_parent == position > 1."""
        legacy_tyrannosaurus_rex = load_stage_manifest(
            ModelId("tyrannosaurus_rex", "anatomical"),
            configs_dir=_write_manifest(tmp_path / "t", TYRANNOSAURUS_REX, TYRANNOSAURUS_REX_V1_BODY_RENAMED),
        )
        legacy_trio = load_stage_manifest(
            PROBE,
            configs_dir=_write_manifest(
                tmp_path / "v1",
                PROBE,
                V1 + '[[stages]]\nid = "hold"\nconfig = "hold.toml"\nlegacy_number = 1\n'
                '[[stages]]\nid = "locomote"\nconfig = "locomote.toml"\nlegacy_number = 2\n'
                '[[stages]]\nid = "behavior"\nconfig = "behavior.toml"\nlegacy_number = 3\n',
            ),
        )
        for manifest in (legacy_tyrannosaurus_rex, legacy_trio):
            assert [entry.has_parent for entry in manifest.stages] == [entry.position > 1 for entry in manifest.stages]


class TestFailClosedValidation:
    def test_wrong_schema_is_fatal(self, tmp_path):
        root = _write_manifest(tmp_path, TYRANNOSAURUS_REX, 'schema = "mesozoic.stage-manifest/v3"\n')
        with pytest.raises(StageManifestError, match=re.escape(f"accepts one of {STAGE_MANIFEST_SCHEMAS}")):
            load_stage_manifest(ModelId("tyrannosaurus_rex", "anatomical"), configs_dir=root)

    @pytest.mark.parametrize("stage_id", ["Sprint", "4x", "", "stage4", "hold-2"])
    def test_malformed_stage_ids_are_fatal(self, tmp_path, stage_id):
        body = V2 + f'[[stages]]\nid = "{stage_id}"\nconfig = "hold.toml"\ndeliverable = true\n'
        root = _write_manifest(tmp_path, TYRANNOSAURUS_REX, body)
        with pytest.raises(StageManifestError, match="must match|label shape"):
            load_stage_manifest(ModelId("tyrannosaurus_rex", "anatomical"), configs_dir=root)

    def test_missing_config_file_is_fatal(self, tmp_path):
        body = V1 + '[[stages]]\nid = "hold"\nconfig = "missing.toml"\n'
        root = _write_manifest(tmp_path, TYRANNOSAURUS_REX, body)
        with pytest.raises(StageManifestError, match="not found"):
            load_stage_manifest(ModelId("tyrannosaurus_rex", "anatomical"), configs_dir=root)

    def test_rewriting_history_is_fatal(self, tmp_path):
        """legacy_number 2 IS locomote; a manifest cannot reassign it."""
        body = V1 + '[[stages]]\nid = "behavior"\nconfig = "hold.toml"\nlegacy_number = 2\n'
        root = _write_manifest(tmp_path, TYRANNOSAURUS_REX, body)
        with pytest.raises(StageManifestError, match="must not rewrite history"):
            load_stage_manifest(ModelId("tyrannosaurus_rex", "anatomical"), configs_dir=root)

    def test_reordering_legacy_stages_is_fatal(self, tmp_path):
        body = (
            V1 + '[[stages]]\nid = "locomote"\nconfig = "hold.toml"\nlegacy_number = 2\n'
            '[[stages]]\nid = "hold"\nconfig = "recover.toml"\nlegacy_number = 1\n'
        )
        root = _write_manifest(tmp_path, TYRANNOSAURUS_REX, body)
        with pytest.raises(StageManifestError, match="historical order"):
            load_stage_manifest(ModelId("tyrannosaurus_rex", "anatomical"), configs_dir=root)

    def test_duplicate_ids_are_fatal(self, tmp_path):
        body = (
            V1 + '[[stages]]\nid = "hold"\nconfig = "hold.toml"\nlegacy_number = 1\n'
            '[[stages]]\nid = "hold"\nconfig = "recover.toml"\n'
        )
        root = _write_manifest(tmp_path, TYRANNOSAURUS_REX, body)
        with pytest.raises(StageManifestError, match="duplicate stage ids"):
            load_stage_manifest(ModelId("tyrannosaurus_rex", "anatomical"), configs_dir=root)

    def test_unknown_entry_keys_are_fatal(self, tmp_path):
        body = V1 + '[[stages]]\nid = "hold"\nconfig = "hold.toml"\nnumber = 1\n'
        root = _write_manifest(tmp_path, TYRANNOSAURUS_REX, body)
        with pytest.raises(StageManifestError, match="unknown keys"):
            load_stage_manifest(ModelId("tyrannosaurus_rex", "anatomical"), configs_dir=root)
        # The three v2 keys are accepted under v2 and fatal under v1.
        v2_entry = (
            '[[stages]]\nid = "hold"\nconfig = "hold.toml"\nlegacy_number = 1\ndeliverable = true\n'
            'recipe = "hold"\n'
            '[[stages]]\nid = "recover"\nconfig = "recover.toml"\nwarm_start_from = "hold"\n'
        )
        root = _write_manifest(tmp_path / "v2", TYRANNOSAURUS_REX, V2 + v2_entry)
        assert [
            entry.id
            for entry in load_stage_manifest(ModelId("tyrannosaurus_rex", "anatomical"), configs_dir=root).stages
        ] == ["hold", "recover"]
        root = _write_manifest(tmp_path / "v1", TYRANNOSAURUS_REX, V1 + v2_entry)
        with pytest.raises(StageManifestError, match="unknown keys.*declare schema"):
            load_stage_manifest(ModelId("tyrannosaurus_rex", "anatomical"), configs_dir=root)


class TestV2Validators:
    """Plan §8.2: edges name earlier entries; legacy rules unchanged."""

    def _load(self, tmp_path, body):
        return load_stage_manifest(PROBE, configs_dir=_write_manifest(tmp_path, PROBE, V2 + body))

    def test_warm_start_from_must_name_an_earlier_entry(self, tmp_path):
        body = (
            '[[stages]]\nid = "hold"\nconfig = "hold.toml"\nlegacy_number = 1\nwarm_start_from = "locomote"\n'
            '[[stages]]\nid = "locomote"\nconfig = "locomote.toml"\nlegacy_number = 2\ndeliverable = true\n'
        )
        with pytest.raises(StageManifestError, match="must name an EARLIER entry"):
            self._load(tmp_path, body)

    def test_self_reference_is_fatal(self, tmp_path):
        body = '[[stages]]\nid = "hold"\nconfig = "hold.toml"\nlegacy_number = 1\nwarm_start_from = "hold"\n'
        with pytest.raises(StageManifestError, match="warm-starts from itself"):
            self._load(tmp_path, body)

    def test_unknown_parent_is_fatal(self, tmp_path):
        body = (
            '[[stages]]\nid = "hold"\nconfig = "hold.toml"\nlegacy_number = 1\n'
            '[[stages]]\nid = "recover"\nconfig = "recover.toml"\nwarm_start_from = "balance"\ndeliverable = true\n'
        )
        with pytest.raises(StageManifestError, match="must name an EARLIER entry"):
            self._load(tmp_path, body)
        body = '[[stages]]\nid = "hold"\nconfig = "hold.toml"\nlegacy_number = 1\nwarm_start_from = 1\n'
        with pytest.raises(StageManifestError, match="warm_start_from must be a stage id"):
            self._load(tmp_path, body)

    def test_deliverable_must_be_a_boolean(self, tmp_path):
        # tomllib yields an int for `deliverable = 1`; a truthy int is refused.
        body = '[[stages]]\nid = "hold"\nconfig = "hold.toml"\nlegacy_number = 1\ndeliverable = 1\n'
        with pytest.raises(StageManifestError, match="deliverable must be a boolean"):
            self._load(tmp_path, body)

    def test_recipe_label_must_match_the_pattern_and_not_collide_with_an_id(self, tmp_path):
        body = (
            '[[stages]]\nid = "hold"\nconfig = "hold.toml"\nlegacy_number = 1\nrecipe = "Stand"\ndeliverable = true\n'
        )
        with pytest.raises(StageManifestError, match="recipe label 'Stand' must match"):
            self._load(tmp_path, body)
        body = (
            '[[stages]]\nid = "hold"\nconfig = "hold.toml"\nlegacy_number = 1\nrecipe = "locomote"\n'
            "deliverable = true\n"
            '[[stages]]\nid = "locomote"\nconfig = "locomote.toml"\nlegacy_number = 2\n'
        )
        with pytest.raises(StageManifestError, match=re.escape("recipe label collides with a stage id: ['locomote']")):
            self._load(tmp_path, body)

    def test_a_label_may_equal_a_stage_id_only_when_it_resolves_to_that_stage(self, tmp_path):
        """Decision D-D38: resolve_behavior reads a name as a label first, so a label equal to a stage id
        is accepted only when the deepest deliverable carrying it IS that stage; then the label and the id
        name one node."""
        stance = '[[stages]]\nid = "hold"\nconfig = "hold.toml"\nlegacy_number = 1\n'
        recovery = '[[stages]]\nid = "recover"\nconfig = "recover.toml"\nwarm_start_from = "hold"\n'
        # Its own id, on its own deliverable: accepted, and the label and the id resolve to one node.
        manifest = self._load(tmp_path / "own", stance + 'recipe = "hold"\ndeliverable = true\n')
        assert manifest.resolve_behavior("hold") is manifest.by_id("hold")
        assert manifest.recipe_labels == ("hold",)
        # A deeper deliverable sharing it would make the label mean the recover node and shadow the id: refused.
        body = stance + 'recipe = "hold"\ndeliverable = true\n' + recovery + 'recipe = "hold"\ndeliverable = true\n'
        with pytest.raises(StageManifestError, match=re.escape("recipe label collides with a stage id: ['hold']")):
            self._load(tmp_path / "deeper", body)
        # Only on a non-deliverable, the label resolves to nothing while the id names a stage: refused.
        body = stance + 'recipe = "hold"\n' + recovery + "deliverable = true\n"
        with pytest.raises(StageManifestError, match=re.escape("only when it resolves to that stage, decision D-D38")):
            self._load(tmp_path / "non_deliverable", body)
        # Another stage's id on this one is refused as before.
        body = stance + 'recipe = "recover"\ndeliverable = true\n' + recovery
        with pytest.raises(StageManifestError, match=re.escape("recipe label collides with a stage id: ['recover']")):
            self._load(tmp_path / "other", body)

    def test_a_retired_recipe_label_is_refused_at_load_naming_its_replacement(self, tmp_path):
        """Decision D-D38: ``stand`` was the label of the node now named ``hold`` (decision D-D82); a manifest
        declaring it is refused with the pointer, on any node, so a custom manifest cannot bring the old name back
        as an alias."""
        assert retired_recipe_label_message("stand") == STAND_POINTER
        body = (
            '[[stages]]\nid = "hold"\nconfig = "hold.toml"\nlegacy_number = 1\nrecipe = "stand"\ndeliverable = true\n'
        )
        with pytest.raises(StageManifestError) as excinfo:
            self._load(tmp_path / "hold", body)
        assert str(excinfo.value).endswith(f"stages.toml stage 'hold': recipe label {STAND_POINTER}")
        body = (
            '[[stages]]\nid = "hold"\nconfig = "hold.toml"\nlegacy_number = 1\ndeliverable = true\n'
            '[[stages]]\nid = "recover"\nconfig = "recover.toml"\nwarm_start_from = "hold"\n'
            'recipe = "stand"\ndeliverable = true\n'
        )
        with pytest.raises(StageManifestError, match=re.escape(f"stage 'recover': recipe label {STAND_POINTER}")):
            self._load(tmp_path / "recover", body)

    def test_legacy_rules_are_unchanged_under_v2(self, tmp_path):
        cases = {
            "must not rewrite history": (
                '[[stages]]\nid = "behavior"\nconfig = "behavior.toml"\nlegacy_number = 2\ndeliverable = true\n'
            ),
            "historical order": (
                '[[stages]]\nid = "locomote"\nconfig = "locomote.toml"\nlegacy_number = 2\ndeliverable = true\n'
                '[[stages]]\nid = "hold"\nconfig = "hold.toml"\nlegacy_number = 1\n'
            ),
            "duplicate stage ids": (
                '[[stages]]\nid = "hold"\nconfig = "hold.toml"\nlegacy_number = 1\ndeliverable = true\n'
                '[[stages]]\nid = "hold"\nconfig = "recover.toml"\n'
            ),
            "duplicate legacy numbers": (
                '[[stages]]\nid = "hold"\nconfig = "hold.toml"\nlegacy_number = 1\ndeliverable = true\n'
                '[[stages]]\nid = "recover"\nconfig = "recover.toml"\nlegacy_number = 1\n'
            ),
        }
        for index, (message, body) in enumerate(cases.items()):
            with pytest.raises(StageManifestError, match=message):
                self._load(tmp_path / str(index), body)

    def test_numbered_reserved_id_must_carry_its_legacy_number(self, tmp_path):
        """Decision D-A4: species-free readers map these ids through LEGACY_STAGE_IDS regardless."""
        body = (
            '[[stages]]\nid = "hold"\nconfig = "hold.toml"\nlegacy_number = 1\ndeliverable = true\n'
            '[[stages]]\nid = "locomote"\nconfig = "locomote.toml"\nwarm_start_from = "hold"\n'
        )
        with pytest.raises(
            StageManifestError, match="'locomote' is a numbered reserved id and must declare legacy_number = 2"
        ):
            self._load(tmp_path, body)
        # recover is reserved but never numbered, so it needs none.
        body = (
            '[[stages]]\nid = "hold"\nconfig = "hold.toml"\nlegacy_number = 1\ndeliverable = true\n'
            '[[stages]]\nid = "recover"\nconfig = "recover.toml"\nwarm_start_from = "hold"\n'
        )
        assert self._load(tmp_path / "ok", body).by_id("recover").legacy_number is None

    def test_a_v2_manifest_with_no_deliverable_is_fatal(self, tmp_path):
        """Decision D-A4: nothing could ever publish from it."""
        body = '[[stages]]\nid = "hold"\nconfig = "hold.toml"\nlegacy_number = 1\n'
        with pytest.raises(StageManifestError, match="declares no deliverable stage"):
            self._load(tmp_path, body)

    def test_absent_keys_under_v2_mean_root_and_not_deliverable(self, tmp_path):
        """No derivation once a file says v2: an undeclared edge is a root."""
        body = (
            '[[stages]]\nid = "hold"\nconfig = "hold.toml"\nlegacy_number = 1\n'
            '[[stages]]\nid = "locomote"\nconfig = "locomote.toml"\nlegacy_number = 2\n'
            '[[stages]]\nid = "behavior"\nconfig = "behavior.toml"\nlegacy_number = 3\ndeliverable = true\n'
        )
        manifest = self._load(tmp_path, body)
        assert _edges(manifest) == [("hold", None), ("locomote", None), ("behavior", None)]
        assert [entry.deliverable for entry in manifest.stages] == [False, False, True]
        assert [entry.recipe for entry in manifest.stages] == [None, None, None]
        assert manifest.chain_for("behavior") == (manifest.by_id("behavior"),)


class TestManifestV2Edges:
    def test_entry_fields_default_to_root_not_deliverable_no_label(self):
        entry = StageEntry("x", 1, "x.toml", None)
        assert entry.warm_start_from is None
        assert entry.deliverable is False
        assert entry.recipe is None
        assert entry.has_parent is False
        assert entry.reference == "x" and entry.key == "x"

    def test_tyrannosaurus_rex_parents_are_the_declared_edges(self):
        manifest = load_stage_manifest(ModelId("tyrannosaurus_rex", "anatomical"))
        assert manifest.parent_of("hold") is None
        assert manifest.parent_of("recover").id == "hold"
        assert manifest.parent_of("locomote").id == "hold"
        assert manifest.parent_of("follow_direction").id == "locomote"
        assert manifest.parent_of(2).id == "hold"
        assert [entry.has_parent for entry in manifest.stages] == [False, True, True, True]

    def test_ancestors_and_chain_are_root_first(self):
        manifest = load_stage_manifest(ModelId("tyrannosaurus_rex", "anatomical"))
        assert [entry.id for entry in manifest.chain_for("locomote")] == ["hold", "locomote"]
        assert [entry.id for entry in manifest.chain_for(2)] == ["hold", "locomote"]
        # A chain never visits a sibling branch.
        assert [entry.id for entry in manifest.chain_for("recover")] == ["hold", "recover"]
        assert [entry.id for entry in manifest.ancestors("locomote")] == ["hold"]
        assert [entry.id for entry in manifest.ancestors("recover")] == ["hold"]
        assert manifest.ancestors("hold") == ()
        assert manifest.chain_for("hold") == (manifest.by_id("hold"),)

    def test_deliverables_in_manifest_order_for_all_four_models(self):
        assert [entry.id for entry in load_stage_manifest(ModelId("tyrannosaurus_rex", "anatomical")).deliverables] == [
            "hold",
            "recover",
            "locomote",
            "follow_direction",
        ]
        for model_id in INTEGER_MODELS:
            assert [entry.id for entry in load_stage_manifest(model_id).deliverables] == [
                "hold",
                "locomote",
                "follow_direction",
            ]

    def test_recipe_labels_resolve_to_the_deepest_deliverable(self, tmp_path):
        tyrannosaurus_rex = load_stage_manifest(ModelId("tyrannosaurus_rex", "anatomical"))
        assert tyrannosaurus_rex.recipe_labels == ("hold", "recover", "locomote", "follow")
        assert tyrannosaurus_rex.resolve_behavior("hold").id == "hold"
        assert tyrannosaurus_rex.resolve_behavior("recover").id == "recover"
        assert tyrannosaurus_rex.resolve_behavior("locomote").id == "locomote"
        for model_id in INTEGER_MODELS:
            manifest = load_stage_manifest(model_id)
            assert manifest.resolve_behavior("hold").id == "hold"
            assert manifest.resolve_behavior("locomote").id == "locomote"
        # Every committed manifest has the same follow chain.
        for model_id in MODEL_IDS:
            manifest = load_stage_manifest(model_id)
            assert manifest.resolve_behavior("locomote").id == "locomote", model_id
            assert manifest.resolve_behavior("follow") == manifest.deliverables[-1], model_id
            assert manifest.deliverables[-1].id == "follow_direction", model_id
            assert [node.id for node in manifest.chain_for("follow_direction")] == [
                "hold",
                "locomote",
                "follow_direction",
            ]
            assert manifest.resolve_behavior("hold").id == "hold", model_id
            assert manifest.chain_for("locomote")[0].id == "hold", model_id
            with pytest.raises(StageManifestError):
                manifest.resolve_behavior("sprint")
        pilot = load_stage_manifest(PROBE, configs_dir=_write_manifest(tmp_path, PROBE, OPEN_ID_BODY))
        assert pilot.recipe_labels == ("hold", "locomote", "follow")
        follow = pilot.resolve_behavior("follow")
        assert follow.id == "follow_direction_speed"
        assert [entry.id for entry in pilot.chain_for(follow.id)] == [
            "hold",
            "locomote",
            "follow_direction",
            "follow_direction_speed",
        ]
        assert [entry.id for entry in pilot.advancing_stages] == ["hold", "locomote"]

    def test_resolve_behavior_accepts_a_deliverable_id_and_refuses_a_non_deliverable_or_unknown_one(self, tmp_path):
        pilot = load_stage_manifest(PROBE, configs_dir=_write_manifest(tmp_path, PROBE, OPEN_ID_BODY))
        assert pilot.resolve_behavior("follow_direction").id == "follow_direction"
        assert load_stage_manifest(ModelId("tyrannosaurus_rex", "anatomical")).resolve_behavior("hold").id == "hold"
        body = (
            V2 + '[[stages]]\nid = "hold"\nconfig = "hold.toml"\nlegacy_number = 1\n'
            '[[stages]]\nid = "recover"\nconfig = "recover.toml"\nwarm_start_from = "hold"\ndeliverable = true\n'
        )
        manifest = load_stage_manifest(PROBE, configs_dir=_write_manifest(tmp_path / "x", PROBE, body))
        with pytest.raises(StageManifestError, match="'hold' is not a deliverable.*manual single-node cell"):
            manifest.resolve_behavior("hold")
        with pytest.raises(StageManifestError, match=re.escape("recipe labels: [], deliverable ids: ['recover']")):
            manifest.resolve_behavior("sprint")

    def test_a_second_leaf_off_one_parent_is_expressible(self, tmp_path):
        body = (
            V2 + '[[stages]]\nid = "hold"\nconfig = "hold.toml"\nlegacy_number = 1\ndeliverable = true\n'
            '[[stages]]\nid = "locomote"\nconfig = "locomote.toml"\nlegacy_number = 2\nwarm_start_from = "hold"\n'
            "deliverable = true\n"
            '[[stages]]\nid = "behavior"\nconfig = "behavior.toml"\nlegacy_number = 3\nwarm_start_from = "locomote"\n'
            'recipe = "sprint"\ndeliverable = true\n'
            '[[stages]]\nid = "follow_direction"\nconfig = "follow_direction.toml"\nwarm_start_from = "locomote"\n'
            'recipe = "follow"\ndeliverable = true\n'
        )
        manifest = load_stage_manifest(PROBE, configs_dir=_write_manifest(tmp_path, PROBE, body))
        assert manifest.parent_of("behavior").id == manifest.parent_of("follow_direction").id == "locomote"
        assert [entry.id for entry in manifest.chain_for("follow_direction")] == [
            "hold",
            "locomote",
            "follow_direction",
        ]
        assert [entry.id for entry in manifest.chain_for("behavior")] == ["hold", "locomote", "behavior"]
        assert manifest.by_id("follow_direction").position == 4
        assert manifest.by_id("follow_direction").reference == "follow_direction"


class TestRecipeLabels:
    """The recipe labels on every committed manifest: ``hold``, ``recover`` (where a model has a recover node)
    and ``locomote``, each its node's own id since decision D-D82; ``stance`` and ``walk``, the labels before it,
    are refused naming ``hold`` and ``locomote``, and ``hunt``, removed with every hunt node (decision D-D59), is
    refused naming ``locomote``.

    Decision D-D35 (the maintainer, 2026-10-16) gave the recovery node its own label, ``recover``: before it
    the recovery node was labelled ``stand`` too, so ``stand`` resolved to recovery (stance -> recovery) on
    the three models that have one and to stance elsewhere. Decision D-D38 (2026-10-18) made the stance
    behavior's name ``stance`` everywhere: the stance node's label is its own id, so the label and the id
    name one node with one chain on every model, and ``stand`` is retired (no alias; decision D-D33's rule for
    retired identifiers). Decision D-D82 (2026-12-07) renamed the labels with the ids, so ``stand`` is refused
    naming ``hold`` in one hop. ``recover`` is hold -> recover where a model has a recover node and an unknown
    behavior elsewhere. A behavior's chain is ``chain_for`` of the node it resolves to, as the notebook's
    resolve cell and ``train_curriculum`` take it (``chain_for`` itself takes a stage reference, never a
    label).
    """

    @staticmethod
    def _chain(manifest, behavior):
        return manifest.chain_for(manifest.resolve_behavior(behavior).id)

    @pytest.mark.parametrize("model_id", MODEL_IDS, ids=lambda m: f"{m.species}-{m.embodiment}")
    def test_stance_is_the_stance_stage_on_every_model(self, model_id):
        manifest = load_stage_manifest(model_id)
        assert manifest.by_id("hold").recipe == "hold"
        assert manifest.resolve_behavior("hold") is manifest.by_id("hold")
        assert self._chain(manifest, "hold") == manifest.chain_for("hold") == (manifest.by_id("hold"),)

    @pytest.mark.parametrize("model_id", MODEL_IDS, ids=lambda m: f"{m.species}-{m.embodiment}")
    def test_stand_is_refused_naming_stance_on_every_model(self, model_id):
        """``stand``, the hold node's label until D-D38 (``stance`` until D-D82), does not resolve: the refusal
        names ``hold`` and both decisions, in one hop, in the "has no behavior" shape every caller wraps."""
        with pytest.raises(StageManifestError) as excinfo:
            load_stage_manifest(model_id).resolve_behavior("stand")
        assert str(excinfo.value) == f"{model_id} has no behavior 'stand': {STAND_POINTER}"

    @pytest.mark.parametrize("model_id", MODEL_IDS, ids=lambda m: f"{m.species}-{m.embodiment}")
    def test_hunt_is_refused_naming_walk_on_every_model(self, model_id):
        """Decision D-D59: ``hunt`` labelled the six hunt nodes, all removed; it does not resolve on any model,
        Allosaurus (which never had one) included, and the refusal names ``locomote`` (labelled ``walk`` until
        decision D-D82) and both decisions; D-D59's own table entry still records ``walk``."""
        manifest = load_stage_manifest(model_id)
        with pytest.raises(StageManifestError) as excinfo:
            manifest.resolve_behavior("hunt")
        assert str(excinfo.value) == f"{model_id} has no behavior 'hunt': {HUNT_POINTER}"
        assert retired_recipe_label_message("hunt") == HUNT_POINTER
        assert RETIRED_RECIPE_LABELS["hunt"][:2] == ("walk", "D-D59")
        assert "behavior" not in {entry.id for entry in manifest.stages}

    def test_hunt_is_refused_at_load_and_by_a_manifest_that_declares_the_node(self, tmp_path):
        """A manifest may not label a node ``hunt`` any more, and one that keeps a ``behavior`` node under
        another label still refuses ``hunt`` as a behavior; the node stays reachable by its id."""
        legacy = load_stage_manifest(
            ModelId("tyrannosaurus_rex", "anatomical"),
            configs_dir=_write_manifest(tmp_path / "v1", TYRANNOSAURUS_REX, TYRANNOSAURUS_REX_V1_BODY_RENAMED),
        )
        with pytest.raises(StageManifestError, match=re.escape(f"has no behavior 'hunt': {HUNT_POINTER}")):
            legacy.resolve_behavior("hunt")
        assert legacy.resolve_behavior("behavior").id == "behavior"
        labelled = (
            V2 + '[[stages]]\nid = "hold"\nconfig = "hold.toml"\nlegacy_number = 1\nrecipe = "hold"\n'
            'deliverable = true\n[[stages]]\nid = "locomote"\nconfig = "locomote.toml"\nlegacy_number = 2\n'
            'warm_start_from = "hold"\nrecipe = "locomote"\ndeliverable = true\n[[stages]]\nid = "behavior"\n'
            'config = "behavior.toml"\nlegacy_number = 3\nwarm_start_from = "locomote"\nrecipe = "hunt"\n'
            "deliverable = true\n"
        )
        root = _write_manifest(tmp_path / "v2", PROBE, labelled)
        with pytest.raises(StageManifestError, match=re.escape(f"recipe label {HUNT_POINTER}")):
            load_stage_manifest(PROBE, configs_dir=root)

    def test_stand_is_refused_even_by_a_manifest_that_could_not_declare_it(self, tmp_path):
        """The refusal is the vocabulary's, not the manifest's: a v1 manifest, which carries no labels at
        all, and a synthetic v2 one refuse ``stand`` with the same pointer."""
        v1 = load_stage_manifest(
            PROBE,
            configs_dir=_write_manifest(
                tmp_path / "v1", PROBE, V1 + '[[stages]]\nid = "hold"\nconfig = "hold.toml"\nlegacy_number = 1\n'
            ),
        )
        open_ids = load_stage_manifest(PROBE, configs_dir=_write_manifest(tmp_path / "v2", PROBE, OPEN_ID_BODY))
        for manifest in (v1, open_ids):
            with pytest.raises(StageManifestError, match=re.escape(f"has no behavior 'stand': {STAND_POINTER}")):
                manifest.resolve_behavior("stand")

    @pytest.mark.parametrize("model_id", RECOVERY_MODELS, ids=lambda m: f"{m.species}-{m.embodiment}")
    def test_recover_is_stance_then_recovery_on_the_three_recovery_models(self, model_id):
        manifest = load_stage_manifest(model_id)
        assert manifest.resolve_behavior("recover") is manifest.by_id("recover")
        assert [entry.id for entry in self._chain(manifest, "recover")] == ["hold", "recover"]
        assert self._chain(manifest, "recover") == manifest.chain_for("recover")
        # The node's id until decision D-D82 is no alias of its label: refused naming the id in use.
        with pytest.raises(StageManifestError) as excinfo:
            manifest.resolve_behavior("recovery")
        assert str(excinfo.value) == (
            f"{model_id} has no behavior 'recovery': 'recovery' was renamed to 'recover' (decision D-D82); "
            "use 'recover'"
        )

    @pytest.mark.parametrize("model_id", INTEGER_MODELS, ids=lambda m: f"{m.species}-{m.embodiment}")
    def test_recover_is_not_a_behavior_of_a_model_without_recovery(self, model_id):
        with pytest.raises(StageManifestError, match=re.escape("has no behavior 'recover'; recipe labels: ['hold', ")):
            load_stage_manifest(model_id).resolve_behavior("recover")

    def test_recipe_labels_per_model(self):
        expected = {model_id: ("hold", "locomote", "follow") for model_id in INTEGER_MODELS}
        expected.update({model_id: ("hold", "recover", "locomote", "follow") for model_id in RECOVERY_MODELS})
        expected[ALLOSAURUS_FRAGILIS] = ("hold", "locomote", "follow")
        expected[TRICERATOPS_HORRIDUS_ANATOMICAL] = ("hold", "locomote", "follow")
        expected[TRICERATOPS_HORRIDUS_ROBOT] = ("hold", "locomote", "follow")
        assert set(expected) == set(MODEL_IDS)
        assert {model_id: load_stage_manifest(model_id).recipe_labels for model_id in MODEL_IDS} == expected
        labelled = {
            model_id: {entry.id: entry.recipe for entry in load_stage_manifest(model_id).stages}
            for model_id in MODEL_IDS
        }
        for model_id, recipes in labelled.items():
            assert recipes["hold"] == "hold" and recipes["locomote"] == "locomote"
            assert recipes["follow_direction"] == "follow"
            assert "behavior" not in recipes, model_id
            assert recipes.get("recover", "recover") == "recover", model_id

    @pytest.mark.parametrize("model_id", MODEL_IDS, ids=lambda m: f"{m.species}-{m.embodiment}")
    def test_a_label_equal_to_a_stage_id_names_that_stage(self, model_id):
        """Only the historical labels coincide with ids. The follow label also resolves by full id."""
        manifest = load_stage_manifest(model_id)
        ids = {entry.id for entry in manifest.stages}
        expected = {"hold", "recover", "locomote"} if model_id in RECOVERY_MODELS else {"hold", "locomote"}
        assert set(manifest.recipe_labels) & ids == expected
        assert manifest.resolve_behavior("follow") is manifest.by_id("follow_direction")
        for label in expected:
            assert manifest.resolve_behavior(label) is manifest.by_id(label)
        assert set(manifest.recipe_labels) & set(RESERVED_STAGE_IDS) == expected
        assert not set(manifest.recipe_labels) & set(RETIRED_RECIPE_LABELS)
        assert not set(manifest.recipe_labels) & set(RETIRED_STAGE_IDS)


#: The real stage id decision D-D82 retired from the hold node, with its replacement and the decision. The one-hop
#: cases below read the real table: every committed id is now the target of a real rename and a rename is one to
#: one, so no synthetic id can be renamed to a committed one.
OLD_STANCE = ("stance", ("hold", "D-D82"))
#: The pointer :data:`OLD_STANCE` is refused with.
OLD_STANCE_POINTER = "'stance' was renamed to 'hold' (decision D-D82); use 'hold'"
#: The folder message for a folder named with :data:`OLD_STANCE`, with ``{name}`` for the folder.
OLD_STANCE_FOLDER = (
    "folder {name!r} predates the rename of its stage id, so it does not resolve: 'stance' was renamed to "
    "'hold' (decision D-D82); results saved under a retired stage id are not migrated"
)


def _retire_stage_ids(monkeypatch, entries):
    """Enter synthetic *entries* (old id -> (new id, decision)) in RETIRED_STAGE_IDS for one test."""
    for old, entry in entries.items():
        monkeypatch.setitem(RETIRED_STAGE_IDS, old, entry)


class TestRetiredStageIds:
    """Decision D-D82 (5): a retired stage id is refused naming its replacement wherever a stage id is taken,
    never aliased (decision D-D33's rule), and results saved under it stop resolving (D-D82 (6)).

    Decision D-D82 retired ``stance``, ``locomotion`` and ``recovery`` (renamed ``hold``, ``locomote`` and
    ``recover``), so these tests read the real entries. A synthetic entry is entered only where a chain of renames
    is the point, chained onto a real one: a synthetic id renamed to a committed id would make a rename two to one."""

    def test_no_stage_id_is_retired_before_the_rename(self):
        # Decision D-D82's second change entered stance, locomotion and recovery (renamed hold, locomote and recover).
        assert RETIRED_STAGE_IDS == {
            "stance": ("hold", "D-D82"),
            "locomotion": ("locomote", "D-D82"),
            "recovery": ("recover", "D-D82"),
        }
        assert RETIRED_STAGE_IDS[OLD_STANCE[0]] == OLD_STANCE[1]
        stage_manifest._check_retired_names()

    def test_by_id_refuses_a_retired_id_naming_its_replacement(self):
        """One model: the refusal has no model-specific branch.  Each wrapper is a documented way in."""
        from environments.shared.config import load_stage_config
        from environments.shared.stage_manifest import (
            resolve_stage_key,
            stage_dir_candidates,
            stage_dirname,
        )

        model_id = TYRANNOSAURUS_REX
        expected = f"{model_id} has no stage 'stance': {OLD_STANCE_POINTER}"
        manifest = load_stage_manifest(model_id)
        with pytest.raises(StageManifestError) as excinfo:
            manifest.by_id("stance")
        assert str(excinfo.value) == expected
        for reference in (
            lambda: manifest.resolve("stance"),
            lambda: manifest.chain_for("stance"),
            lambda: stage_dirname(model_id, "stance"),
            lambda: stage_dir_candidates(model_id, "stance"),
            lambda: resolve_stage_key(model_id, "stance"),
            lambda: load_stage_config(model_id, "stance"),
        ):
            with pytest.raises(StageManifestError) as excinfo:
                reference()
            assert expected in str(excinfo.value)
        with pytest.raises(
            StageManifestError,
            match=re.escape(
                "has no stage 'stnce'; declared stages: ['hold', 'recover', 'locomote', 'follow_direction']"
            ),
        ):
            manifest.by_id("stnce")

    def test_a_chain_of_renames_points_one_hop_to_the_id_in_use(self, monkeypatch):
        """The chain is the point, so it is synthetic, entered on top of the real ``stance`` -> ``hold``."""
        _retire_stage_ids(monkeypatch, {"older_stance": ("old_stance", "D-T1"), "old_stance": ("stance", "D-T2")})
        stage_manifest._check_retired_names()
        assert retired_stage_id_message("older_stance") == (
            "'older_stance' was renamed to 'old_stance' (decision D-T1) and 'old_stance' to 'stance' "
            "(decision D-T2) and 'stance' to 'hold' (decision D-D82); use 'hold'"
        )
        assert retired_stage_id_message("old_stance") == (
            "'old_stance' was renamed to 'stance' (decision D-T2) and 'stance' to 'hold' (decision D-D82); use 'hold'"
        )
        assert retired_stage_id_message("stance") == OLD_STANCE_POINTER

    def test_resolve_behavior_refuses_a_retired_id_whatever_the_manifest_declares(self, tmp_path):
        legacy = load_stage_manifest(
            TYRANNOSAURUS_REX,
            configs_dir=_write_manifest(tmp_path / "v1", TYRANNOSAURUS_REX, TYRANNOSAURUS_REX_V1_BODY_RENAMED),
        )
        open_ids = load_stage_manifest(PROBE, configs_dir=_write_manifest(tmp_path / "v2", PROBE, OPEN_ID_BODY))
        for manifest in (load_stage_manifest(TYRANNOSAURUS_REX), legacy, open_ids):
            with pytest.raises(StageManifestError) as excinfo:
                manifest.resolve_behavior("recovery")
            assert str(excinfo.value) == (
                f"{manifest.model_id} has no behavior 'recovery': 'recovery' was renamed to 'recover' "
                "(decision D-D82); use 'recover'"
            )
        # A name no table retires is an unknown behavior, listed as one ("hold", unknown before decision D-D82,
        # is the hold node's label now).
        with pytest.raises(StageManifestError) as excinfo:
            load_stage_manifest(TYRANNOSAURUS_REX).resolve_behavior("sprint")
        assert str(excinfo.value) == (
            f"{TYRANNOSAURUS_REX} has no behavior 'sprint'; recipe labels: ['hold', 'recover', 'locomote', 'follow'], "
            "deliverable ids: ['hold', 'recover', 'locomote', 'follow_direction']"
        )
        assert load_stage_manifest(TYRANNOSAURUS_REX).resolve_behavior("hold").id == "hold"

    def test_the_loader_refuses_a_retired_id_as_an_id_an_edge_or_a_label(self, tmp_path):
        stance = '[[stages]]\nid = "hold"\nconfig = "hold.toml"\nlegacy_number = 1\ndeliverable = true\n'
        cases = {
            "id": (
                V2 + '[[stages]]\nid = "stance"\nconfig = "hold.toml"\ndeliverable = true\n',
                f"stages.toml stage 1: stage id {OLD_STANCE_POINTER}",
            ),
            # The retired id is refused first: the legacy check never misreads it as rewriting history.
            "id with its legacy number": (
                V2 + '[[stages]]\nid = "stance"\nconfig = "hold.toml"\nlegacy_number = 1\ndeliverable = true\n',
                f"stages.toml stage 1: stage id {OLD_STANCE_POINTER}",
            ),
            "edge": (
                V2 + stance + '[[stages]]\nid = "locomote"\nconfig = "locomote.toml"\nlegacy_number = 2\n'
                'warm_start_from = "stance"\ndeliverable = true\n',
                f"stage 'locomote': warm_start_from {OLD_STANCE_POINTER}",
            ),
            # An id that was never a label: refused as a label all the same, naming the id in use.
            "label": (
                V2 + '[[stages]]\nid = "hold"\nconfig = "hold.toml"\nlegacy_number = 1\nrecipe = "recovery"\n'
                "deliverable = true\n",
                "stage 'hold': recipe label 'recovery' was renamed to 'recover' (decision D-D82); use 'recover'",
            ),
            # Retired as an id and as a label: one pointer.
            "label retired as both": (
                V2 + '[[stages]]\nid = "hold"\nconfig = "hold.toml"\nlegacy_number = 1\nrecipe = "stance"\n'
                "deliverable = true\n",
                f"stage 'hold': recipe label {OLD_STANCE_POINTER}",
            ),
        }
        for name, (body, ending) in cases.items():
            root = _write_manifest(tmp_path / name.replace(" ", "_"), PROBE, body)
            with pytest.raises(StageManifestError) as excinfo:
                load_stage_manifest(PROBE, configs_dir=root)
            assert str(excinfo.value).endswith(ending), name
            assert "must not rewrite history" not in str(excinfo.value)

    def test_the_legacy_check_names_the_id_a_legacy_number_had(self, tmp_path):
        """Decision D-D82 (2): legacy numbers stay with the stages, so after a rename the refusal names the id in
        use and the id it replaced; with no rename it reads as it always has."""

        def refusal(name, body):
            with pytest.raises(StageManifestError) as excinfo:
                load_stage_manifest(PROBE, configs_dir=_write_manifest(tmp_path / name, PROBE, body))
            return str(excinfo.value)

        claims_two = V1 + '[[stages]]\nid = "behavior"\nconfig = "hold.toml"\nlegacy_number = 2\n'
        claims_one = V1 + '[[stages]]\nid = "behavior"\nconfig = "hold.toml"\nlegacy_number = 1\n'
        claims_three = V1 + '[[stages]]\nid = "hold"\nconfig = "hold.toml"\nlegacy_number = 3\n'
        assert refusal("plain", claims_three).endswith(
            "stages.toml: legacy number 3 historically means 'behavior', not 'hold' — a legacy claim must not "
            "rewrite history"
        )
        assert refusal("renamed", claims_one).endswith(
            "stages.toml: legacy number 1 means 'hold' (named 'stance' before decision D-D82), not "
            "'behavior' — a legacy claim must not rewrite history"
        )
        assert refusal("renamed_two", claims_two).endswith(
            "stages.toml: legacy number 2 means 'locomote' (named 'locomotion' before decision D-D82), not "
            "'behavior' — a legacy claim must not rewrite history"
        )

    @pytest.mark.parametrize(
        ("entries", "message"),
        [
            pytest.param(
                {"RETIRED_STAGE_IDS": {"old_a": ("old_b", "D-T1"), "old_b": ("old_a", "D-T2")}},
                "retired names form a cycle through 'old_a'",
                id="cycle",
            ),
            pytest.param(
                {"RETIRED_STAGE_IDS": {"recover": ("rebound", "D-T1")}},
                re.escape("RETIRED_STAGE_IDS retires ['recover'], which RESERVED_STAGE_IDS or LEGACY_STAGE_IDS"),
                id="still-reserved",
            ),
            pytest.param(
                {"RETIRED_STAGE_IDS": {"behavior": ("bite", "D-T1")}},
                re.escape("RETIRED_STAGE_IDS retires ['behavior']"),
                id="behavior-still-reserved",
            ),
            pytest.param(
                {"RETIRED_STAGE_IDS": {"old_stance": ("stance", "D-T1"), "older_stance": ("stance", "D-T2")}},
                re.escape("RETIRED_STAGE_IDS renames ['old_stance', 'older_stance'] to one id; a rename is one to one"),
                id="not-one-to-one",
            ),
            pytest.param(
                {"RETIRED_STAGE_IDS": {"old_hold": ("hold", "D-T1")}},
                re.escape("RETIRED_STAGE_IDS renames ['old_hold', 'stance'] to one id; a rename is one to one"),
                id="not-one-to-one-with-the-real-rename",
            ),
            pytest.param(
                {
                    "RETIRED_STAGE_IDS": {"old_stance": ("stance", "D-T1")},
                    "RETIRED_RECIPE_LABELS": {"old_stance": ("stance", "D-T2", RETIRED_RENAMED)},
                },
                re.escape("'old_stance' is retired as a stage id and as a recipe label with different pointers"),
                id="two-pointers",
            ),
            pytest.param(
                {
                    "RETIRED_RECIPE_LABELS": {"old_walk": ("old_locomotion", "D-T1", RETIRED_RENAMED)},
                    "RETIRED_STAGE_IDS": {"old_locomotion": ("locomotion", "D-T2")},
                },
                re.escape(
                    "RETIRED_RECIPE_LABELS: 'old_walk' points to 'old_locomotion', which RETIRED_STAGE_IDS retires; "
                    "enter 'old_locomotion' in RETIRED_RECIPE_LABELS too"
                ),
                id="label-chain-ends-in-a-retired-id",
            ),
            pytest.param(
                {
                    "RETIRED_STAGE_IDS": {"old_x": ("old_y", "D-T1")},
                    "RETIRED_RECIPE_LABELS": {"old_y": ("stance", "D-T2", RETIRED_RENAMED)},
                },
                re.escape("RETIRED_STAGE_IDS: 'old_x' points to 'old_y', which RETIRED_RECIPE_LABELS retires"),
                id="id-chain-ends-in-a-retired-label",
            ),
            pytest.param(
                {"RETIRED_STAGE_IDS": {"Old-Stance": ("stance", "D-T1")}},
                re.escape("RETIRED_STAGE_IDS: 'Old-Stance' is not a valid stage id or recipe label"),
                id="malformed",
            ),
            pytest.param(
                {"RETIRED_STAGE_IDS": {"old_stance": ("Stance-X", "D-T1")}},
                re.escape("RETIRED_STAGE_IDS: 'Stance-X' is not a valid stage id or recipe label"),
                id="malformed-replacement",
            ),
        ],
    )
    def test_malformed_tables_are_refused(self, monkeypatch, entries, message):
        for table_name, table_entries in entries.items():
            for old, entry in table_entries.items():
                monkeypatch.setitem(getattr(stage_manifest, table_name), old, entry)
        with pytest.raises(RuntimeError, match=message):
            stage_manifest._check_retired_names()

    def test_every_retired_name_points_at_a_name_in_use(self):
        """Each chain ends in a name some committed manifest uses (``stand`` and ``stance`` -> ``hold``, ``hunt`` and
        ``walk`` -> ``locomote``; the ids ``stance``, ``locomotion`` and ``recovery`` -> ``hold``, ``locomote`` and
        ``recover``, decision D-D82), and no committed manifest declares a retired name; the import check cannot see
        the configs."""
        manifests = [load_stage_manifest(model_id) for model_id in MODEL_IDS]
        labels = {label for manifest in manifests for label in manifest.recipe_labels}
        ids = {entry.id for manifest in manifests for entry in manifest.stages}
        for label in RETIRED_RECIPE_LABELS:
            assert stage_manifest._retirement_hops(RETIRED_RECIPE_LABELS, label)[-1][1] in labels, label
        for stage_id in RETIRED_STAGE_IDS:
            assert stage_manifest._retirement_hops(RETIRED_STAGE_IDS, stage_id)[-1][1] in ids, stage_id
        assert not (labels | ids) & (set(RETIRED_RECIPE_LABELS) | set(RETIRED_STAGE_IDS))


class TestRetiredLabelChains:
    """Decision D-D82 (5): a retired label whose replacement is retired too points one hop to the name in use,
    with its history; since decision D-D82 renamed ``stance`` and ``walk``, ``stand`` and ``hunt`` point to
    ``hold`` and ``locomote``, and without a later rename they read exactly as before."""

    def test_without_a_later_rename_stand_and_hunt_read_as_before(self, monkeypatch):
        """Decision D-D82 entered ``stance`` and ``walk``, so ``stand`` and ``hunt`` read the one-hop texts now
        (:data:`STAND_POINTER`, :data:`HUNT_POINTER`); without those two later renames (the table less its D-D82
        labels, as before the rename) they read R1's one-clause texts, the removal's tail included."""
        assert RETIRED_RECIPE_LABELS["stance"] == ("hold", "D-D82", RETIRED_RENAMED)
        assert RETIRED_RECIPE_LABELS["walk"] == ("locomote", "D-D82", RETIRED_RENAMED)
        assert retired_recipe_label_message("stand") == STAND_POINTER
        assert retired_recipe_label_message("hunt") == HUNT_POINTER
        before = {label: entry for label, entry in RETIRED_RECIPE_LABELS.items() if entry[1] != "D-D82"}
        assert before == {"stand": ("stance", "D-D38", RETIRED_RENAMED), "hunt": ("walk", "D-D59", RETIRED_REMOVED)}
        monkeypatch.setattr(stage_manifest, "RETIRED_RECIPE_LABELS", before)
        assert retired_recipe_label_message("stand") == "'stand' was renamed to 'stance' (decision D-D38); use 'stance'"
        assert retired_recipe_label_message("hunt") == (
            "'hunt' was removed with every node it labelled (decision D-D59); use 'walk', the behavior those nodes "
            "were trained from"
        )

    def test_decision_d_d82_gives_stand_and_hunt_one_hop_with_their_history(self):
        """Decision D-D82's own texts, on its two label renames, read from the real table."""
        manifest = load_stage_manifest(TYRANNOSAURUS_REX)
        stand = "'stand' was renamed to 'stance' (decision D-D38) and 'stance' to 'hold' (decision D-D82); use 'hold'"
        assert retired_recipe_label_message("stand") == stand
        assert retired_recipe_label_message("hunt") == (
            "'hunt' was removed with every node it labelled (decision D-D59) and 'walk', the behavior those nodes "
            "were trained from, was renamed to 'locomote' (decision D-D82); use 'locomote'"
        )
        with pytest.raises(StageManifestError) as excinfo:
            manifest.resolve_behavior("stand")
        assert str(excinfo.value) == f"{TYRANNOSAURUS_REX} has no behavior 'stand': {stand}"

    def test_a_removal_after_a_rename_and_a_rename_after_a_removal_read_in_order(self, monkeypatch):
        for old, entry in {
            "old_a": ("old_b", "D-T1", RETIRED_RENAMED),
            "old_b": ("old_c", "D-T2", RETIRED_REMOVED),
            "old_x": ("old_y", "D-T3", RETIRED_REMOVED),
            "old_y": ("old_z", "D-T4", RETIRED_RENAMED),
            "old_z": ("old_w", "D-T5", RETIRED_RENAMED),
        }.items():
            monkeypatch.setitem(RETIRED_RECIPE_LABELS, old, entry)
        assert retired_recipe_label_message("old_a") == (
            "'old_a' was renamed to 'old_b' (decision D-T1) and 'old_b' was removed with every node it labelled "
            "(decision D-T2); use 'old_c', the behavior those nodes were trained from"
        )
        assert retired_recipe_label_message("old_x") == (
            "'old_x' was removed with every node it labelled (decision D-T3) and 'old_y', the behavior those nodes "
            "were trained from, was renamed to 'old_z' (decision D-T4) and 'old_z' to 'old_w' (decision D-T5); "
            "use 'old_w'"
        )


class TestRetiredStageDirs:
    """Decision D-D82 (5) and (6): a run folder named with a retired stage id still resolves to nothing (no
    reader accepts both names), and :func:`retired_stage_dir_message` says why."""

    @pytest.mark.parametrize("name", ["01_stance", "03_stance_20261201_120000", "stance"])
    def test_a_folder_named_with_a_retired_id_says_why_it_does_not_resolve(self, name):
        assert retired_stage_dir_message(name) == OLD_STANCE_FOLDER.format(name=name)

    @pytest.mark.parametrize("name", ["01_hold", "stage1", "models", "ancestors", "01_stance_x", "stance.zip"])
    def test_any_other_folder_has_no_message(self, name):
        assert retired_stage_dir_message(name) is None

    def test_the_lookups_keep_their_contracts_and_the_note_says_why(self, tmp_path):
        run = tmp_path / "run"
        (run / "01_stance").mkdir(parents=True)
        assert stage_ref_from_dirname("01_stance") is None
        assert stage_ref_from_dirname("01_stance", model_id=TYRANNOSAURUS_REX) is None
        # The historical name still comes back for a missing folder (decision D-D82 (6): nothing is migrated).
        assert find_stage_dir(run, "hold") == run / "hold"
        assert find_stage_dir(run, 1) == run / "stage1"
        message = OLD_STANCE_FOLDER.format(name="01_stance")
        assert retired_stage_dir_note(run, "hold") == retired_stage_dir_note(run, 1) == message
        assert retired_stage_dir_note(run, "locomote") is None

    def test_find_stage_dir_refuses_a_retired_id_instead_of_reading_its_folder(self, tmp_path):
        # Given the old id itself, the model-free lookup must not find the old folder (decision D-D82 (6)).
        run = tmp_path / "run"
        for name in ("01_stance", "stance"):
            (run / name).mkdir(parents=True)
        with pytest.raises(StageManifestError) as excinfo:
            find_stage_dir(run, "stance")
        assert str(excinfo.value) == f"run {str(run)!r} has no stage 'stance': {OLD_STANCE_POINTER}"

    def test_an_ancestor_record_named_with_a_retired_id_says_why(self, tmp_path):
        run = tmp_path / "run"
        (run / "ancestors" / "stance").mkdir(parents=True)
        (run / "ancestors" / "stance" / "ancestor.json").write_text("{}\n")
        assert retired_stage_dir_note(run, "hold") is None
        assert retired_stage_dir_note(run, "hold", within="ancestors") == OLD_STANCE_FOLDER.format(
            name="ancestors/stance"
        )


def _retired_names() -> set[str]:
    """Every name a table retires, read when a test runs, so a patched entry counts: decision D-D82's third change
    adds the hold report schema ids and stage file names it renamed, and each old file's stem (``stance_gate_report``),
    which a writer would join to an extension."""
    from environments.shared.curriculum.gate_schema import (
        RENAMED_ARTIFACT_NAMES,
        RENAMED_CURRICULUM_KEYS,
        RENAMED_GATE_KINDS,
        RENAMED_REPORT_SCHEMAS,
    )

    return (
        set(RETIRED_RECIPE_LABELS)
        | set(RETIRED_STAGE_IDS)
        | set(RENAMED_GATE_KINDS)
        | set(RENAMED_CURRICULUM_KEYS)
        | set(RENAMED_REPORT_SCHEMAS)
        | set(RENAMED_ARTIFACT_NAMES)
        | {name.rsplit(".", 1)[0] for name in RENAMED_ARTIFACT_NAMES}
    )


def _toml_values(value: Any, path: tuple[str, ...] = ()) -> Iterator[tuple[str, str]]:
    """Every string value of a parsed TOML document, at any depth, with its dotted key path (``[]`` for a list
    item: ``stages.[].id``, ``curriculum.profile``)."""
    if isinstance(value, str):
        yield ".".join(path), value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _toml_values(item, (*path, key))
    elif isinstance(value, list):
        for item in value:
            yield from _toml_values(item, (*path, "[]"))


def _toml_key_paths(value: Any, path: tuple[str, ...] = ()) -> Iterator[tuple[str, ...]]:
    """The key path of every key of a parsed TOML document, at any depth (``[]`` for a list item, as above)."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield (*path, key)
            yield from _toml_key_paths(item, (*path, key))
    elif isinstance(value, list):
        for item in value:
            yield from _toml_key_paths(item, (*path, "[]"))


#: Committed config values that equal a retired name in another sense, by (key path, value), with the reason.
_OTHER_SENSE_CONFIG_VALUES: dict[tuple[str, str], str] = {
    ("curriculum.profile", "walk"): (
        "a command_tracking/v1 gate profile names how a body is graded, not the behavior (decision D-D82 (3))"
    ),
}

#: The six retirement tables, whose own literals the library scan skips.
_RETIREMENT_TABLES = frozenset(
    {
        "RETIRED_RECIPE_LABELS",
        "RETIRED_STAGE_IDS",
        "RENAMED_GATE_KINDS",
        "RENAMED_CURRICULUM_KEYS",
        "RENAMED_REPORT_SCHEMAS",
        "RENAMED_ARTIFACT_NAMES",
    }
)


#: The roots whose Python modules the library scan reads (``tests/`` folders excluded): the library, and the
#: notebooks' code, which moved from their cells into ``notebook_support/``.
_LIBRARY_ROOTS = ("environments", "notebook_support")


def _library_string_constants(root: Path) -> Iterator[tuple[str, int, str]]:
    """(path relative to *root*'s parent, line, value) for every string constant of ``root/**/*.py``.

    Skips ``tests/``, docstrings (the first statement of a module, class or function) and the literals of an
    assignment to one of :data:`_RETIREMENT_TABLES`."""
    for path in sorted(root.rglob("*.py")):
        if "tests" in path.relative_to(root).parts:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        skipped: set[int] = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
                first = node.body[0]
                if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                    skipped.add(id(first.value))
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                if any(isinstance(target, ast.Name) and target.id in _RETIREMENT_TABLES for target in targets):
                    skipped.update(id(sub) for sub in ast.walk(node.value))
        relative = path.relative_to(root.parent).as_posix()
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in skipped:
                yield relative, node.lineno, node.value


#: Library string constants that equal a retired name in another sense, by (path, value), with the reason.
_OTHER_SENSE_CONSTANTS: dict[tuple[str, str], str] = {
    **{
        (path, "stand"): "the walk profile's stand command family (decision D-D62), not the retired label"
        for path in (
            "environments/shared/curriculum/command_tracking_gate.py",
            "environments/shared/train_base.py",
            "environments/shared/visualization.py",
        )
    },
    **{
        (f"environments/{species}/scripts/audit_motion.py", "stand"): "the reference controller's standing mode"
        for species in ("allosaurus_fragilis", "tyrannosaurus_rex", "velociraptor_mongoliensis")
    },
    **{
        (path, "walk"): "the command_tracking/v1 walk profile (decision D-D62), never renamed (decision D-D82 (7))"
        for path in (
            "environments/shared/curriculum/command_tracking_gate.py",
            "environments/shared/visualization.py",
        )
    },
    **{
        (f"environments/{species}/scripts/audit_motion.py", "walk"): "the reference controller's walking mode"
        for species in ("allosaurus_fragilis", "tyrannosaurus_rex", "velociraptor_mongoliensis")
    },
    ("environments/allosaurus_fragilis/scripts/audit_hold.py", "walk"): (
        "the reference controller's walking mode for the Hold audit's --controller option"
    ),
    ("environments/shared/scripts/walk_stop_walk.py", "walk"): (
        "the first phase of the continuous transition probe, alongside stop and restart"
    ),
    ("environments/dibothrosuchus_elaphros/scripts/review_trials.py", "stand"): (
        "the neutral standing trial's key in the committed record data/review_trials.json, not the retired label"
    ),
    ("environments/tyrannosaurus_rex/scripts/replay_walk.py", "locomotion"): (
        "the stage id a recorded r10 Pilot4 gate_verdict.json carries, read at LAST_RUNNABLE_COMMIT (a dated record)"
    ),
    ("environments/shared/harnesses/digest_snapshot.py", "recovery"): (
        "the section label of the recovery_calibration.json lines (the file family, not the stage id)"
    ),
    ("environments/shared/reporting/gates.py", "recovery"): (
        "the recovery-rail failure label of _recovery_reward_rail (the measured event; the function is R4's)"
    ),
}


class TestRetiredNamesAreNamedNowhere:
    """Decision D-D33's rule for retired identifiers, for every name a table retires: a recipe label
    (``RETIRED_RECIPE_LABELS``), a stage id (``RETIRED_STAGE_IDS``), a gate kind or a ``[curriculum]`` key
    (``gate_schema.RENAMED_GATE_KINDS`` and ``RENAMED_CURRICULUM_KEYS``), a hold report schema id or a stage file name,
    or that file's stem (``gate_schema.RENAMED_REPORT_SCHEMAS`` and ``RENAMED_ARTIFACT_NAMES``, decision D-D82's third
    change).  The loaders refuse them (above); here, no committed config value at any depth, no notebook constant or
    ``@param`` option and no string constant of the library or ``notebook_support/`` names one, so no shipped default,
    choice or code path leads to the
    refusal, except the allowlisted uses of a name in another sense, each listed with its reason (the gate profile
    ``walk`` and its ``stand`` command family, decision D-D82 (3); the audit modes; dated records and ``recovery`` as
    the measured event, decision D-D82 (7)).  A ``[curriculum]`` key, a TOML key rather than a value, is covered by
    ``test_curriculum_manager``'s loop over every committed stage and by the TOML key scan below, and no behavior recipe
    has a ``[curriculum]`` table.  Prose may still say the old names.  Passed before the rename, and fails on every use
    the change that enters a name leaves behind (decision D-D82 (9))."""

    def test_no_committed_config_value_names_a_retired_name(self):
        """A stage config's file stem is read too: ``config = "stance.toml"`` equals no name, but the file must be
        renamed with its stage."""
        names = _retired_names()
        hits = []
        for path in sorted(_CONFIGS_DIR.rglob("*.toml")):
            with path.open("rb") as handle:
                document = tomllib.load(handle)
            values = list(_toml_values(document))
            values += [(f"{key} (stem)", Path(value).stem) for key, value in values if key == "stages.[].config"]
            hits += [
                (str(path.relative_to(_CONFIGS_DIR)), key, value)
                for key, value in values
                if value in names and (key, value) not in _OTHER_SENSE_CONFIG_VALUES
            ]
        assert hits == []

    def test_no_committed_toml_sets_a_renamed_key(self):
        """No committed TOML under ``configs/`` or ``environments/`` sets a ``[curriculum]`` key decision D-D82
        renamed, as a key at any depth (the value scan above reads values only)."""
        from environments.shared.curriculum.gate_schema import RENAMED_CURRICULUM_KEYS

        paths = sorted(path for root in ("configs", "environments") for path in (REPO_ROOT / root).rglob("*.toml"))
        assert paths
        seen: set[str] = set()
        hits = []
        for path in paths:
            with path.open("rb") as handle:
                document = tomllib.load(handle)
            for key_path in _toml_key_paths(document):
                seen.update(key_path)
                if set(key_path) & set(RENAMED_CURRICULUM_KEYS):
                    hits.append((str(path.relative_to(REPO_ROOT)), ".".join(key_path)))
        assert hits == []
        # Not vacuous: the scan reads the keys at the depth the committed stages set the replacements.
        assert {replacement for replacement, _decision in RENAMED_CURRICULUM_KEYS.values()} & seen

    def test_no_notebook_code_cell_names_a_retired_name(self):
        names = _retired_names()
        notebooks = sorted((REPO_ROOT / "notebooks").glob("*.ipynb"))
        assert notebooks
        hits = []
        for notebook in notebooks:
            for index, source in code_cells(notebook):
                constants = [
                    node.value
                    for node in ast.walk(ast.parse(strip_magics(source)))
                    if isinstance(node, ast.Constant) and isinstance(node.value, str)
                ]
                options: list[Any] = []
                for line in source.splitlines():
                    if "# @param [" in line:
                        found, _ = json.JSONDecoder().raw_decode(line.split("# @param ", 1)[1])
                        options += found
                hits += [(notebook.name, index, value) for value in constants + options if value in names]
        assert hits == []

    def test_no_library_string_constant_names_a_retired_name(self):
        """Every root in :data:`_LIBRARY_ROOTS` is scanned: ``notebook_support/`` holds the notebooks' code since it
        moved out of their cells, and its modules call the refusals and read stage files as the library does."""
        names = _retired_names()
        constants = [hit for root in _LIBRARY_ROOTS for hit in _library_string_constants(REPO_ROOT / root)]
        # Not vacuous: each root is still there and holds code the scan reads.
        assert {path.split("/", 1)[0] for path, _, _ in constants} == set(_LIBRARY_ROOTS)
        uses = [(path, line, value) for path, line, value in constants if value in names]
        unexpected = [(path, line, value) for path, line, value in uses if (path, value) not in _OTHER_SENSE_CONSTANTS]
        assert unexpected == []
        # A moved label must not leave a retired name permitted at its old location.
        stale = _OTHER_SENSE_CONSTANTS.keys() - {(path, value) for path, _, value in uses}
        assert not stale, f"Remove unused retired-name exceptions: {sorted(stale)}"

    def test_the_library_scan_skips_docstrings_and_the_tables_only(self, tmp_path):
        package = tmp_path / "environments" / "probe"
        package.mkdir(parents=True)
        (package / "tests").mkdir()
        (package / "tests" / "test_probe.py").write_text('NAME = "old_stance"\n')
        (package / "module.py").write_text(
            '"""old_stance"""\n'
            'RETIRED_STAGE_IDS: "dict[str, tuple[str, str]]" = {"old_stance": ("stance", "D-T1")}\n'
            'RENAMED_GATE_KINDS = {"old_none/v1": ("none/v1", "D-T1")}\n'
            "def stage():\n"
            '    """old_stance"""\n'
            '    return "old_stance"\n'
            'KIND = "old_none/v1"\n'
        )
        names = {"old_stance", "old_none/v1"}
        assert sorted(hit for hit in _library_string_constants(tmp_path / "environments") if hit[2] in names) == [
            ("environments/probe/module.py", 6, "old_stance"),
            ("environments/probe/module.py", 7, "old_none/v1"),
        ]


class TestCommittedManifestsAreV2:
    @pytest.mark.parametrize("model_id", MODEL_IDS, ids=lambda m: f"{m.species}-{m.embodiment}")
    def test_every_model_manifest_is_v2_with_all_nodes_deliverable(self, model_id):
        manifest = load_stage_manifest(model_id)
        assert manifest.schema == STAGE_MANIFEST_SCHEMA_V2
        assert all(entry.deliverable for entry in manifest.stages)
        expected_labels = ["hold", "recover", "locomote"] if model_id in RECOVERY_MODELS else ["hold", "locomote"]
        assert manifest.recipe_labels == (*expected_labels, "follow")
        for entry in manifest.stages:
            assert (model_id.path(_CONFIGS_DIR) / entry.config_file).is_file()
        # Follow has no legacy number, so the numbered ladder still ends at locomote.
        assert [entry.id for entry in manifest.advancing_stages] == ["hold", "locomote"]

    def test_tyrannosaurus_rex_declares_edges_deliverables_and_labels(self):
        manifest = load_stage_manifest(ModelId("tyrannosaurus_rex", "anatomical"))
        assert [(entry.id, entry.warm_start_from, entry.deliverable, entry.recipe) for entry in manifest.stages] == [
            ("hold", None, True, "hold"),
            # locomote's parent is hold until plan A2 flips it to recover.
            ("recover", "hold", True, "recover"),
            ("locomote", "hold", True, "locomote"),
            ("follow_direction", "locomote", True, "follow"),
        ]

    @pytest.mark.parametrize("model_id", INTEGER_MODELS, ids=lambda m: f"{m.species}-{m.embodiment}")
    def test_the_integer_models_declare_no_recovery(self, model_id):
        manifest = load_stage_manifest(model_id)
        assert [(entry.id, entry.warm_start_from, entry.recipe) for entry in manifest.stages] == [
            ("hold", None, "hold"),
            ("locomote", "hold", "locomote"),
            ("follow_direction", "locomote", "follow"),
        ]
        with pytest.raises(StageManifestError) as undeclared:
            manifest.resolve("recover")
        assert (
            str(undeclared.value)
            == f"{model_id} has no stage 'recover'; declared stages: ['hold', 'locomote', 'follow_direction']"
        )
        # The retired id is refused naming its replacement, whether or not the model declares it.
        with pytest.raises(StageManifestError) as retired:
            manifest.resolve("recovery")
        assert str(retired.value) == (
            f"{model_id} has no stage 'recovery': 'recovery' was renamed to 'recover' (decision D-D82); use 'recover'"
        )

    def test_v2_manifest_does_not_move_any_dirname(self):
        """Removing the hunt node (decision D-D59), the last entry of every manifest that had one, moves no other
        stage's directory: each remaining dirname keeps its pre-Phase-A position, under the stage id decision D-D82
        gave it."""
        from environments.shared.stage_manifest import stage_dirname

        pre_phase_a = {
            TYRANNOSAURUS_REX: ["01_hold", "02_recover", "03_locomote"],
            VELOCIRAPTOR_MONGOLIENSIS: ["01_hold", "02_locomote"],
            ModelId("brachiosaurus_altithorax", "anatomical"): ["01_hold", "02_locomote"],
            ModelId("dibothrosuchus_elaphros", "anatomical"): ["01_hold", "02_locomote"],
            # The two Compsognathus models landed (PRs #521-#526) on the
            # T-Rex layout with v1 manifests; their v2 files keep it.
            COMPSOGNATHUS_LONGIPES: ["01_hold", "02_recover", "03_locomote"],
            COMPSOGNATHUS_LONGIPES_ROBOT: ["01_hold", "02_recover", "03_locomote"],
        }
        # Allosaurus and both Triceratops embodiments joined after the v2 migration.
        assert set(pre_phase_a) == set(MODEL_IDS) - {
            ALLOSAURUS_FRAGILIS,
            TRICERATOPS_HORRIDUS_ROBOT,
            TRICERATOPS_HORRIDUS_ANATOMICAL,
        }
        for model_id, names in pre_phase_a.items():
            manifest = load_stage_manifest(model_id)
            names = [*names, f"{len(names) + 1:02d}_follow_direction"]
            assert [stage_dirname(model_id, entry.reference) for entry in manifest.stages] == names
            assert [stage_dirname(model_id, entry.id) for entry in manifest.stages] == names


#: The tables each model's recover.toml inherits from its hold.toml
#: through ``extends`` (CU-13).  Never ``curriculum``; never ``sac`` for the
#: T-Rex, whose recover stage is PPO-only (giving it hold's never-run
#: ``[sac]`` would move two golden digest lines).
RECOVERY_EXTENDS = {
    TYRANNOSAURUS_REX: ["stage", "env", "ppo"],
    COMPSOGNATHUS_LONGIPES: ["stage", "env", "ppo", "sac"],
    COMPSOGNATHUS_LONGIPES_ROBOT: ["stage", "env", "ppo", "sac"],
}
#: The one ``[env]`` delta, in the order each recover.toml declares it.
PERTURBATION_KEYS = [
    "perturbation_capture_velocity_multiple",
    "perturbation_interval",
    "perturbation_jitter",
    "perturbation_duration",
    "perturbation_direction",
]
#: The T-Rex keys recover.toml writes out with hold's values rather than
#: inheriting them (the cleanup plan's CU-13 row).
TYRANNOSAURUS_REX_REDECLARED_ENV_KEYS = ["foot_contact_gate", "foot_contact_weight", "foot_contact_saturation_force"]
#: The T-Rex [env] keys recover.toml overrides with ITS OWN value, in place
#: (decision D-D27): the settled stance-width capture moves before the first
#: push, which lands at 200 +- 50 steps.
TYRANNOSAURUS_REX_OVERRIDDEN_ENV_KEYS = {"stance_width_settle_steps": 140}


def _ordered(value):
    """*value* with every mapping turned into its item list, so ``==`` also compares key order."""
    if isinstance(value, dict):
        return [(key, _ordered(sub)) for key, sub in value.items()]
    return value


def _raw_stage_toml(model_id, stage_id):
    import tomllib

    path = model_id.path(_CONFIGS_DIR) / load_stage_manifest(model_id).by_id(stage_id).config_file
    with open(path, "rb") as handle:
        return tomllib.load(handle)


class TestRecoveryStageConfig:
    """The recover stage config is the hold stage's task plus exactly one delta, inherited through ``extends``.

    The resolved tables are pinned with their KEY ORDER.  Every golden digest
    hashes sorted JSON, so neither the digest snapshot nor ``--exact`` would
    see an order change, but ``stage_config.json`` is written unsorted and
    result bundles hash its bytes.
    """

    def test_loads_by_semantic_id_and_only_by_it(self):
        from environments.shared.config import load_stage_config

        config = load_stage_config(ModelId("tyrannosaurus_rex", "anatomical"), "recover")
        assert config["name"] == "recover"
        env = config["env_kwargs"]
        assert env["perturbation_capture_velocity_multiple"] == 1.5
        # Integer loading is untouched: 2 still means locomote.
        assert (
            load_stage_config(ModelId("tyrannosaurus_rex", "anatomical"), 2)["name"]
            == load_stage_config(ModelId("tyrannosaurus_rex", "anatomical"), "locomote")["name"]
        )

    def test_every_recovery_stage_is_covered(self):
        models_with_recovery = [
            model_id
            for model_id in MODEL_IDS
            if "recover" in [entry.id for entry in load_stage_manifest(model_id).stages]
        ]
        assert sorted(models_with_recovery) == sorted(RECOVERY_EXTENDS)

    @pytest.mark.parametrize("model_id", sorted(RECOVERY_EXTENDS), ids=lambda m: f"{m.species}-{m.embodiment}")
    def test_extends_stance_for_the_declared_tables_never_curriculum(self, model_id):
        extends = _raw_stage_toml(model_id, "recover")["extends"]
        assert extends == {"stage": "hold", "tables": RECOVERY_EXTENDS[model_id]}
        assert "curriculum" not in extends["tables"]
        if model_id == TYRANNOSAURUS_REX:
            assert "sac" not in extends["tables"]

    @pytest.mark.parametrize("model_id", sorted(RECOVERY_EXTENDS), ids=lambda m: f"{m.species}-{m.embodiment}")
    def test_the_file_declares_only_its_deltas(self, model_id):
        recovery = _raw_stage_toml(model_id, "recover")
        stance = _raw_stage_toml(model_id, "hold")
        redeclared = TYRANNOSAURUS_REX_REDECLARED_ENV_KEYS if model_id == TYRANNOSAURUS_REX else []
        overridden = TYRANNOSAURUS_REX_OVERRIDDEN_ENV_KEYS if model_id == TYRANNOSAURUS_REX else {}
        assert list(recovery) == ["extends", "stage", "env", "ppo", "curriculum"]
        assert list(recovery["stage"]) == ["name", "description"]
        assert list(recovery["env"]) == redeclared + list(overridden) + PERTURBATION_KEYS
        assert {key: recovery["env"][key] for key in redeclared} == {key: stance["env"][key] for key in redeclared}
        assert {key: recovery["env"][key] for key in overridden} == overridden
        assert all(stance["env"][key] != value for key, value in overridden.items())
        assert recovery["ppo"] == {"ent_coef_decay_timesteps": 2_000_000}

    @pytest.mark.parametrize("model_id", sorted(RECOVERY_EXTENDS), ids=lambda m: f"{m.species}-{m.embodiment}")
    def test_resolved_env_is_stance_plus_exactly_the_perturbation_block_in_order(self, model_id):
        from environments.shared.config import load_stage_config

        stance = load_stage_config(model_id, "hold")
        recovery = load_stage_config(model_id, "recover")
        assert (recovery["name"], recovery["description"]) != (stance["name"], stance["description"])
        perturbation = [(key, recovery["env_kwargs"][key]) for key in PERTURBATION_KEYS]
        overridden = TYRANNOSAURUS_REX_OVERRIDDEN_ENV_KEYS if model_id == TYRANNOSAURUS_REX else {}
        expected = [(key, overridden.get(key, value)) for key, value in stance["env_kwargs"].items()]
        assert _ordered(recovery["env_kwargs"]) == expected + perturbation

    @pytest.mark.parametrize("model_id", sorted(RECOVERY_EXTENDS), ids=lambda m: f"{m.species}-{m.embodiment}")
    def test_resolved_algorithm_tables_are_stance_but_the_entropy_horizon_in_order(self, model_id):
        from environments.shared.config import load_stage_config

        stance = load_stage_config(model_id, "hold")
        recovery = load_stage_config(model_id, "recover")
        # [ppo] is hold's with exactly one measured delta, overridden in
        # place: ent_coef_decay_timesteps is anchored to recover's own 3M
        # budget (2M, ~2/3 — the same ratio as hold's 7M-of-11M) because
        # the 20260821_142144 pilot trained its whole budget at ent_coef >=
        # 0.0014 when the mirrored 7M horizon never completed (2026-08
        # review §3.4).  policy_kwargs, nested, comes over whole.
        assert stance["ppo_kwargs"]["ent_coef_decay_timesteps"] == 7_000_000
        expected_ppo = {**stance["ppo_kwargs"], "ent_coef_decay_timesteps": 2_000_000}
        assert _ordered(recovery["ppo_kwargs"]) == _ordered(expected_ppo)
        assert "policy_kwargs" in recovery["ppo_kwargs"]
        if "sac" in RECOVERY_EXTENDS[model_id]:
            assert recovery["sac_kwargs"] and _ordered(recovery["sac_kwargs"]) == _ordered(stance["sac_kwargs"])
        else:
            assert stance["sac_kwargs"] and recovery["sac_kwargs"] == {}

    @pytest.mark.parametrize("model_id", sorted(RECOVERY_EXTENDS), ids=lambda m: f"{m.species}-{m.embodiment}")
    def test_curriculum_is_the_recovery_files_own(self, model_id):
        from environments.shared.config import load_stage_config

        curriculum = load_stage_config(model_id, "recover")["curriculum_kwargs"]
        assert _ordered(curriculum) == _ordered(_raw_stage_toml(model_id, "recover")["curriculum"])
        assert curriculum["gate_kind"] == "recover_quality/v1"
        # All three recovery stages inherit hold's environment, never its six-heading certificate.
        assert load_stage_config(model_id, "hold")["curriculum_kwargs"]["gate_kind"] == "hold_quality_heading/v1"

    def test_gate_declares_the_frozen_recovery_kind(self):
        import tomllib

        from environments.shared.curriculum.gate_schema import validate_gate_config

        recovery = tomllib.load(open("configs/tyrannosaurus_rex/anatomical/recover.toml", "rb"))
        curriculum = recovery["curriculum"]
        # Frozen 2026-08-28 (plan P5): the none/v1 placeholder is gone and the
        # declared kind validates whether or not the run advances. Advancement
        # is still not implied by the config — the verdict comes only from the
        # stage directory's frozen gate_resolution.json, which
        # test_recovery_gate_config.py pins along with the thresholds.
        assert curriculum["gate_kind"] == "recover_quality/v1"
        assert validate_gate_config("recover", curriculum) == "recover_quality/v1"
        assert validate_gate_config("recover", curriculum, advancement_enabled=False) == "recover_quality/v1"


class TestStageLabels:
    def test_legacy_integers_keep_their_historical_form(self):
        from environments.shared.stage_manifest import stage_label

        assert stage_label(1) == "stage1"
        assert stage_label(3) == "stage3"

    def test_semantic_ids_are_their_own_label(self):
        from environments.shared.stage_manifest import stage_label

        assert stage_label("recover") == "recover"

    def test_open_ids_are_their_own_label(self):
        from environments.shared.stage_manifest import stage_label

        # A species-free helper cannot know the manifest: shape is the contract.
        assert stage_label("follow_direction") == "follow_direction"
        assert stage_label("sprint") == "sprint"

    def test_legacy_label_shape_cannot_be_minted_as_an_id_label(self):
        from environments.shared.stage_manifest import stage_label

        with pytest.raises(StageManifestError, match="stage{N} label shape is reserved"):
            stage_label("stage4")
        assert stage_label(4) == "stage4"

    def test_malformed_references_are_fatal(self):
        from environments.shared.stage_manifest import stage_label

        for bad in ("Sprint", "stage4", "", "hold-2"):
            with pytest.raises(StageManifestError, match="invalid stage reference"):
                stage_label(bad)
        with pytest.raises(StageManifestError, match="invalid stage reference"):
            stage_label(True)


class TestLoadAllStages:
    def test_tyrannosaurus_rex_gains_recovery_without_moving_the_integers(self):
        from environments.shared.config import load_all_stages

        configs = load_all_stages(ModelId("tyrannosaurus_rex", "anatomical"))
        assert list(configs) == [1, "recover", 2, "follow_direction"]  # manifest order
        assert configs[2]["name"] == "locomote"
        assert configs["recover"]["env_kwargs"]["perturbation_capture_velocity_multiple"] == 1.5

    def test_the_declared_legacy_pair_is_untouched(self):
        from environments.shared.config import load_all_stages

        assert list(load_all_stages(ModelId("velociraptor_mongoliensis", "anatomical"))) == [1, 2, "follow_direction"]

    def test_the_legacy_curriculum_ignores_semantic_only_stages(self):
        """thresholds_from_configs must not validate the recover stage's gate under
        advancement — that would refuse the whole legacy 1→2→3 curriculum the
        moment a species gains a manifest, since the in-training curriculum
        cannot evaluate recover_quality/v1 and correctly refuses it."""
        from environments.shared.config import load_all_stages
        from environments.shared.curriculum.manager import thresholds_from_configs

        thresholds = thresholds_from_configs(load_all_stages(ModelId("tyrannosaurus_rex", "anatomical")))
        assert sorted(thresholds) == [1, 2]


class TestCliStageParsing:
    def test_digits_are_legacy_numbers_and_words_are_ids(self):
        from environments.shared.cli import _parse_stage_ref

        assert _parse_stage_ref("2") == 2
        assert _parse_stage_ref("recover") == "recover"


class TestStageDirnames:
    """Run-directory naming (2026-08-20): 01_hold style, readers accept all."""

    def test_dirnames_sort_in_curriculum_order_and_carry_the_id(self):
        from environments.shared.stage_manifest import stage_dirname

        names = [
            stage_dirname(ModelId("tyrannosaurus_rex", "anatomical"), ref) for ref in ("hold", "recover", "locomote")
        ]
        assert names == ["01_hold", "02_recover", "03_locomote"]
        assert names == sorted(names)

    def test_integer_refs_keep_their_legacy_meaning(self):
        from environments.shared.stage_manifest import stage_dirname

        # stage 2 is locomote FOREVER — at position 3 in the manifest.
        assert stage_dirname(ModelId("tyrannosaurus_rex", "anatomical"), 2) == "03_locomote"
        assert stage_dirname(ModelId("velociraptor_mongoliensis", "anatomical"), 2) == "02_locomote"

    def test_candidates_cover_every_generation_newest_first(self):
        from environments.shared.stage_manifest import stage_dir_candidates

        assert stage_dir_candidates(ModelId("tyrannosaurus_rex", "anatomical"), 1) == ("01_hold", "stage1", "hold")
        assert stage_dir_candidates(ModelId("tyrannosaurus_rex", "anatomical"), "recover") == (
            "02_recover",
            "recover",
        )

    def test_open_id_dirname_and_candidates(self, tmp_path, monkeypatch):
        from environments.shared import stage_manifest
        from environments.shared.stage_manifest import stage_dir_candidates, stage_dirname

        monkeypatch.setattr(stage_manifest, "_CONFIGS_DIR", _write_manifest(tmp_path, PROBE, OPEN_ID_BODY))
        assert stage_dirname(PROBE, "follow_direction") == "03_follow_direction"
        assert stage_dir_candidates(PROBE, "follow_direction") == ("03_follow_direction", "follow_direction")
        assert stage_dirname(PROBE, 2) == "02_locomote"

    def test_find_stage_dir_prefers_whatever_exists(self, tmp_path):
        from environments.shared.stage_manifest import find_stage_dir

        legacy = tmp_path / "legacy_run"
        (legacy / "stage1").mkdir(parents=True)
        assert find_stage_dir(legacy, 1).name == "stage1"

        modern = tmp_path / "modern_run"
        (modern / "01_hold").mkdir(parents=True)
        (modern / "02_recover").mkdir()
        assert find_stage_dir(modern, 1).name == "01_hold"
        assert find_stage_dir(modern, "recover").name == "02_recover"

        # Missing stays legible: the historical name comes back for errors.
        assert find_stage_dir(modern, 3).name == "stage3"

    def test_find_stage_dir_is_exact_for_prefix_sharing_ids(self, tmp_path):
        from environments.shared.stage_manifest import find_stage_dir

        run = tmp_path / "run"
        (run / "06_follow_direction_speed").mkdir(parents=True)
        # Only the longer id exists: the shorter one must not match it.
        assert find_stage_dir(run, "follow_direction").name == "follow_direction"
        (run / "05_follow_direction").mkdir()
        assert find_stage_dir(run, "follow_direction").name == "05_follow_direction"
        assert find_stage_dir(run, "follow_direction_speed").name == "06_follow_direction_speed"


class TestStageRefFromDirname:
    """The one species-free reader of run-directory names (decision D-A12)."""

    def test_every_generation(self, tmp_path, monkeypatch):
        from environments.shared import stage_manifest

        assert stage_ref_from_dirname("stage1") == 1
        assert stage_ref_from_dirname("stage3") == 3
        assert stage_ref_from_dirname("03_locomote") == 2
        assert stage_ref_from_dirname("01_hold") == 1
        assert stage_ref_from_dirname("02_recover") == "recover"
        assert stage_ref_from_dirname("recover") == "recover"
        assert stage_ref_from_dirname("hold") == 1
        # A folder named by a retired stage id reads as no stage (decision D-D82 (6)).
        for name in (
            "01_stance",
            "02_recovery",
            "03_locomotion",
            "stance",
            "recovery",
            "locomotion",
            "stage4",
            "stage01",
            "stage1b",
            "models",
            "replays",
            "ancestors",
            "figures",
            "",
            "3_hold",
            "03_stage2",
        ):
            assert stage_ref_from_dirname(name) is None, name
        # Species-free, an NN_<word> directory cannot claim to be a stage.
        assert stage_ref_from_dirname("05_follow_direction") is None
        assert stage_ref_from_dirname("01_experiments") is None
        assert stage_ref_from_dirname("01_experiments", model_id=ModelId("tyrannosaurus_rex", "anatomical")) is None
        # With a species that declares the id, the NN_id form resolves to it.
        monkeypatch.setattr(stage_manifest, "_CONFIGS_DIR", _write_manifest(tmp_path, PROBE, OPEN_ID_BODY))
        assert stage_ref_from_dirname("05_follow_direction", model_id=PROBE) == "follow_direction"
        assert stage_ref_from_dirname("02_locomote", model_id=PROBE) == 2
        # A bare open id never reads as a stage, declared or not.
        assert stage_ref_from_dirname("follow_direction") is None
        assert stage_ref_from_dirname("follow_direction", model_id=PROBE) is None
        assert stage_ref_from_dirname("stage1", model_id=PROBE) == 1

    def test_species_check_requires_the_id_to_be_declared(self):
        assert stage_ref_from_dirname("02_recover", model_id=ModelId("tyrannosaurus_rex", "anatomical")) == "recover"
        assert stage_ref_from_dirname("recover", model_id=ModelId("tyrannosaurus_rex", "anatomical")) == "recover"
        # velociraptor declares no recover stage: reserved is not enough.
        assert stage_ref_from_dirname("02_recover", model_id=ModelId("velociraptor_mongoliensis", "anatomical")) is None
        assert stage_ref_from_dirname("recover", model_id=ModelId("velociraptor_mongoliensis", "anatomical")) is None
        assert stage_ref_from_dirname("03_locomote", model_id=ModelId("velociraptor_mongoliensis", "anatomical")) == 2
        # A manifest that cannot load is not swallowed.
        with pytest.raises(StageManifestError, match="config directory not found"):
            stage_ref_from_dirname("01_hold", model_id=ModelId("pterodactylus_antiquus", "anatomical"))


class TestSerializedStageKeys:
    """resolve_stage_key and the canonical reference/key spellings.

    Added with the bundle/catalog migration (2026-08-23): JSON object keys
    and CSV cells force every stage reference through a string, and this is
    the one place that decides what those strings mean.
    """

    def test_decimal_strings_are_legacy_numbers_never_positions(self):
        from environments.shared.stage_manifest import resolve_stage_key

        # "2" means locomote (legacy) even though recover holds
        # manifest position 2 — the no-silent-renumbering guarantee.
        assert resolve_stage_key(ModelId("tyrannosaurus_rex", "anatomical"), "2").id == "locomote"
        assert resolve_stage_key(ModelId("tyrannosaurus_rex", "anatomical"), 2).id == "locomote"
        assert resolve_stage_key(ModelId("tyrannosaurus_rex", "anatomical"), "recover").id == "recover"

    def test_unknown_and_malformed_keys_fail_closed(self):
        from environments.shared.stage_manifest import StageManifestError, resolve_stage_key

        with pytest.raises(StageManifestError):
            resolve_stage_key(ModelId("tyrannosaurus_rex", "anatomical"), "warp")
        with pytest.raises(StageManifestError):
            resolve_stage_key(ModelId("tyrannosaurus_rex", "anatomical"), "4")
        with pytest.raises(StageManifestError):
            resolve_stage_key(ModelId("velociraptor_mongoliensis", "anatomical"), "recover")
        with pytest.raises(StageManifestError):
            resolve_stage_key(ModelId("tyrannosaurus_rex", "anatomical"), True)

    def test_canonical_reference_and_key_spellings(self, tmp_path):
        from environments.shared.stage_manifest import load_stage_manifest

        manifest = load_stage_manifest(ModelId("tyrannosaurus_rex", "anatomical"))
        assert [entry.reference for entry in manifest.stages] == [1, "recover", 2, "follow_direction"]
        assert [entry.key for entry in manifest.stages] == ["1", "recover", "2", "follow_direction"]
        # An open id serializes as itself, exactly like recover.
        pilot = load_stage_manifest(PROBE, configs_dir=_write_manifest(tmp_path, PROBE, OPEN_ID_BODY))
        assert [entry.reference for entry in pilot.stages] == [1, 2, "follow_direction", "follow_direction_speed"]
        assert [entry.key for entry in pilot.stages] == ["1", "2", "follow_direction", "follow_direction_speed"]

    def test_advancing_stages_are_the_numbered_pair(self):
        """The numbered stages; the third, the hunt, left with decision D-D59."""
        from environments.shared.stage_manifest import load_stage_manifest

        assert [
            entry.id for entry in load_stage_manifest(ModelId("tyrannosaurus_rex", "anatomical")).advancing_stages
        ] == ["hold", "locomote"]
        assert [
            entry.id
            for entry in load_stage_manifest(ModelId("velociraptor_mongoliensis", "anatomical")).advancing_stages
        ] == ["hold", "locomote"]
        # Two vocabularies: advancing (integer-keyed manager) is not
        # deliverables (publication); they coincide only for the numbered stages.
        tyrannosaurus_rex = load_stage_manifest(ModelId("tyrannosaurus_rex", "anatomical"))
        assert [entry.id for entry in tyrannosaurus_rex.advancing_stages] == ["hold", "locomote"]
        assert [entry.id for entry in tyrannosaurus_rex.deliverables] == [
            "hold",
            "recover",
            "locomote",
            "follow_direction",
        ]
        velociraptor_mongoliensis = load_stage_manifest(ModelId("velociraptor_mongoliensis", "anatomical"))
        assert [entry.id for entry in velociraptor_mongoliensis.advancing_stages] == [
            entry.id for entry in velociraptor_mongoliensis.deliverables[:-1]
        ]


@pytest.mark.parametrize("model_id", MODEL_IDS, ids=str)
def test_optional_follow_target_and_retrain_boundary(model_id):
    from environments.shared.train_base import _resolve_curriculum_target, _resolve_retrain_from

    manifest = load_stage_manifest(model_id)
    assert _resolve_curriculum_target(manifest, None) == (manifest.by_id("locomote"), manifest.advancing_stages)
    follow = manifest.by_id("follow_direction")
    for target in ("follow", follow.id):
        entry, chain = _resolve_curriculum_target(manifest, target)
        assert entry == follow
        assert chain == (*manifest.advancing_stages, follow)
        assert _resolve_retrain_from(manifest, follow.id, chain) == follow
    with pytest.raises(ValueError, match="non-advancing"):
        _resolve_retrain_from(manifest, follow.id, manifest.advancing_stages)

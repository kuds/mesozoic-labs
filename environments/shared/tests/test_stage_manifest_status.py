"""The recipe status of a stage-manifest node: ``status``, ``status_reason`` and ``status_doc``.

The maintainer's answer of 2026-11-30 to the SB3 notebook review: every ``[[stages]]`` node says whether its recipe is
tuned, a pilot or held, why in one plain sentence, and where that is recorded; the resolve cell prints it in the chain
table and warns before a held node trains (``test_notebook_session.py`` executes that). Here:

* the loader validates the keys (an unknown status, a status without its reason, a malformed doc are refused);
* every committed node declares them, in plain text with no decision ids, and its doc exists;
* the labels keep two invariants: no node is trusted more than the node it warm-starts from, and no walk is tuned
  while the walk bars are provisional;
* the keys are presentation only: a status change moves no stage config, no digest-harness line and no byte of the
  generated species catalog.
"""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from environments.shared import config as config_module
from environments.shared import species_catalog
from environments.shared import stage_manifest as stage_manifest_module
from environments.shared.model_id import ModelId
from environments.shared.species_names import model_ids
from environments.shared.stage_manifest import (
    RECIPE_STATUS_KEYS,
    RECIPE_STATUS_MEANINGS,
    RECIPE_STATUSES,
    STAGE_MANIFEST_SCHEMA_V1,
    STAGE_MANIFEST_SCHEMA_V2,
    StageEntry,
    StageManifestError,
    load_stage_manifest,
)

from .notebook_cells import REPO_ROOT
from .test_retired_species_identifiers import retired_names

MODEL_IDS = model_ids()
PROBE = ModelId("probe_species", "anatomical")
TYRANNOSAURUS_REX = ModelId("tyrannosaurus_rex", "anatomical")
COMPSOGNATHUS_LONGIPES_ROBOT = ModelId("compsognathus_longipes", "robot")

V1 = f'schema = "{STAGE_MANIFEST_SCHEMA_V1}"\n'
V2 = f'schema = "{STAGE_MANIFEST_SCHEMA_V2}"\n'
STANCE = '[[stages]]\nid = "stance"\nconfig = "stance.toml"\nlegacy_number = 1\nrecipe = "stance"\n'
V2_STANCE = STANCE + "deliverable = true\n"
#: The order of trust: a node may be trusted no more than its parent.
TRUST = {"tuned": 0, "pilot": 1, "held": 2}


def _load(tmp_path: Path, body: str):
    model_dir = PROBE.path(tmp_path)
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "stance.toml").write_text("[stage]\nname = 'x'\n")
    (model_dir / "stages.toml").write_text(body)
    return load_stage_manifest(PROBE, configs_dir=tmp_path)


def _with(**keys: object) -> str:
    """The v2 stance manifest with *keys* appended to its entry as TOML (a JSON string is a TOML basic string)."""
    rendered = ""
    for key, value in keys.items():
        if isinstance(value, str):
            literal = json.dumps(value)
        else:
            literal = str(value).lower() if isinstance(value, bool) else str(value)
        rendered += f"{key} = {literal}\n"
    return V2 + V2_STANCE + rendered


# ------------------------------------------------------------------------------------------------ the loader
class TestLoaderValidation:
    def test_the_vocabulary_is_tuned_pilot_held_in_the_order_of_trust(self):
        assert RECIPE_STATUSES == ("tuned", "pilot", "held") == tuple(RECIPE_STATUS_MEANINGS)
        assert RECIPE_STATUS_KEYS == {"status", "status_reason", "status_doc"}

    def test_the_three_keys_load_under_v2(self, tmp_path):
        manifest = _load(
            tmp_path,
            _with(status="held", status_reason='Waits on "the" revision.', status_doc="docs/NEXT_STEPS.md#3-x_y"),
        )
        (entry,) = manifest.stages
        assert (entry.status, entry.status_reason, entry.status_doc) == (
            "held",
            'Waits on "the" revision.',
            "docs/NEXT_STEPS.md#3-x_y",
        )

    def test_status_doc_is_optional_and_an_entry_may_declare_no_status(self, tmp_path):
        (entry,) = _load(tmp_path / "a", _with(status="pilot", status_reason="Provisional bars.")).stages
        assert (entry.status, entry.status_reason, entry.status_doc) == ("pilot", "Provisional bars.", None)
        (entry,) = _load(tmp_path / "b", V2 + V2_STANCE).stages
        assert (entry.status, entry.status_reason, entry.status_doc) == (None, None, None)
        entry = StageEntry("x", 1, "x.toml", None)
        assert (entry.status, entry.status_reason, entry.status_doc) == (None, None, None)

    @pytest.mark.parametrize("key", ['status = "tuned"', 'status_reason = "Settled."', 'status_doc = "docs/X.md"'])
    def test_a_v1_body_with_a_status_key_is_fatal(self, tmp_path, key):
        with pytest.raises(StageManifestError, match=r"unknown keys .*declare schema 'mesozoic.stage-manifest/v2'"):
            _load(tmp_path, V1 + STANCE.replace('recipe = "stance"\n', "") + key + "\n")

    @pytest.mark.parametrize("status", ["certified", "Tuned", "hold", "", 1, True])
    def test_an_unknown_status_is_fatal(self, tmp_path, status):
        with pytest.raises(StageManifestError, match=r"stage 'stance': status .* is not one of \['tuned', 'pilot'"):
            _load(tmp_path, _with(status=status, status_reason="Some reason."))

    @pytest.mark.parametrize(
        "reason",
        [None, "", "   ", "No full stop", " Leading space.", "Trailing space. ", "Two\nlines.", 3],
        ids=["missing", "empty", "blank", "no-stop", "leading", "trailing", "newline", "number"],
    )
    def test_a_status_needs_a_one_line_reason_ending_in_a_full_stop(self, tmp_path, reason):
        keys: dict[str, object] = {"status": "pilot"}
        if reason is not None:
            keys["status_reason"] = reason
        with pytest.raises(StageManifestError, match=r"status 'pilot' needs a status_reason, one line of plain text"):
            _load(tmp_path, _with(**keys))

    @pytest.mark.parametrize(
        "keys",
        [{"status_reason": "A reason."}, {"status_doc": "docs/NEXT_STEPS.md"}],
        ids=["reason", "doc"],
    )
    def test_a_reason_or_a_doc_without_a_status_is_fatal(self, tmp_path, keys):
        with pytest.raises(StageManifestError, match="status_reason and status_doc describe a status; declare status"):
            _load(tmp_path, _with(**keys))

    @pytest.mark.parametrize(
        "doc",
        [
            "/docs/NEXT_STEPS.md",
            "../docs/NEXT_STEPS.md",
            "docs/../NEXT_STEPS.md",
            "docs/NEXT_STEPS.txt",
            "https://example.org/NEXT_STEPS.md",
            "docs/NEXT_STEPS.md#Bad Anchor",
            "docs/NEXT_STEPS.md#",
            "docs\\NEXT_STEPS.md",
            ".hidden.md",
            "",
            7,
        ],
    )
    def test_status_doc_must_be_a_repository_relative_markdown_path(self, tmp_path, doc):
        with pytest.raises(StageManifestError, match=r"status_doc .* must be a repository-relative Markdown path"):
            _load(tmp_path, _with(status="tuned", status_reason="Settled.", status_doc=doc))

    def test_status_is_left_out_of_equality_and_hashing(self, tmp_path):
        """Two entries that differ only in their status are the same node, so a manifest read before a status edit
        and one read after it hold the same entries (``entry in chain`` and the resolved chain keep matching)."""
        plain = _load(tmp_path / "plain", V2 + V2_STANCE)
        held = _load(tmp_path / "held", _with(status="held", status_reason="Waits.", status_doc="docs/A.md"))
        assert plain == held and hash(plain.stages[0]) == hash(held.stages[0])
        assert plain.stages[0].status is None and held.stages[0].status == "held"
        entry = plain.stages[0]
        assert replace(entry, status="pilot", status_reason="Other.", status_doc="docs/B.md#c") == entry


# ------------------------------------------------------------------------------------------ the committed labels
def _nodes():
    for model_id in MODEL_IDS:
        for entry in load_stage_manifest(model_id).stages:
            yield pytest.param(model_id, entry, id=f"{model_id.species}-{model_id.embodiment}-{entry.id}")


def _github_anchors(markdown: str) -> set[str]:
    """The heading anchors GitHub gives a Markdown file: lower case, punctuation dropped, spaces as hyphens."""
    anchors = set()
    for line in markdown.splitlines():
        heading = re.match(r"^#{1,6}\s+(.*?)\s*#*\s*$", line)
        if heading:
            text = re.sub(r"[^\w\- ]", "", heading.group(1).strip().lower())
            anchors.add(text.replace(" ", "-"))
    return anchors


#: Decision and plan ids, pull-request numbers and dates: the notebook prints the reason, which carries none of them.
_NOT_PLAIN = re.compile(r"\bD-?[A-Z]?-?\d+\b|\bGQ-\d+|\bCU-\d+|\bPR-[A-Z]?\d+|#\d+|\b\d{4}-\d{2}-\d{2}\b")
#: Short species names the retired-identifier guard does not cover; it covers the rest (``retired_names``).
_NICKNAMES = re.compile(r"\b(t-?rex|compy|trike|allo)\b", re.IGNORECASE)


class TestCommittedLabels:
    @pytest.mark.parametrize("model_id, entry", list(_nodes()))
    def test_every_node_declares_a_status_a_plain_reason_and_a_doc_that_exists(self, model_id, entry):
        assert entry.status in RECIPE_STATUSES, f"{model_id} {entry.id} declares no status"
        reason = entry.status_reason
        assert reason and reason.endswith(".") and "\n" not in reason
        assert _NOT_PLAIN.search(reason) is None, f"{model_id} {entry.id}: {reason!r} names a decision, PR or date"
        aliases = retired_names(reason) + _NICKNAMES.findall(reason)
        assert not aliases, f"{model_id} {entry.id}: {reason!r} uses a short species alias {aliases}"
        assert entry.status_doc, f"{model_id} {entry.id} names no doc"
        path, _, anchor = entry.status_doc.partition("#")
        doc = REPO_ROOT / path
        assert doc.is_file(), f"{model_id} {entry.id}: {entry.status_doc} does not exist"
        if anchor:
            assert anchor in _github_anchors(doc.read_text(encoding="utf-8")), f"{entry.status_doc}: no such heading"

    @pytest.mark.parametrize("model_id", MODEL_IDS, ids=lambda m: f"{m.species}-{m.embodiment}")
    def test_no_node_is_trusted_more_than_the_node_it_warm_starts_from(self, model_id):
        """A node trains from its parent's certified handoff, so a held parent holds it and a pilot parent's result
        may need retraining with it."""
        manifest = load_stage_manifest(model_id)
        for entry in manifest.stages:
            parent = manifest.parent_of(entry.id)
            if parent is not None:
                assert TRUST[entry.status] >= TRUST[parent.status], (model_id, entry.id, parent.id)

    @pytest.mark.parametrize("model_id", MODEL_IDS, ids=lambda m: f"{m.species}-{m.embodiment}")
    def test_no_walk_is_tuned_while_the_walk_bars_are_provisional(self, model_id):
        """Every walk is judged on the provisional command_tracking/v1 bars until the T. rex walk pilot settles them
        (docs/NEXT_STEPS.md section 3); when they freeze, this test changes with the labels."""
        from environments.shared.config import load_all_stages

        configs = load_all_stages(model_id)
        for entry in load_stage_manifest(model_id).stages:
            if configs[entry.reference]["curriculum_kwargs"].get("gate_kind") == "command_tracking/v1":
                assert entry.status != "tuned", (model_id, entry.id)


# ------------------------------------------------------------------------------------- a status change moves nothing
def _rewrite_statuses(configs_root: Path, how: str) -> None:
    """Change every committed node's status keys in the copy at *configs_root*: ``cycle`` moves each status one step
    (tuned -> pilot -> held -> tuned) with another reason and doc; ``strip`` deletes the three keys."""
    following = dict(zip(RECIPE_STATUSES, RECIPE_STATUSES[1:] + RECIPE_STATUSES[:1], strict=True))
    for manifest in sorted(configs_root.glob("*/*/stages.toml")):
        lines = []
        for line in manifest.read_text(encoding="utf-8").splitlines():
            key = line.split("=", 1)[0].strip() if "=" in line else ""
            if key not in RECIPE_STATUS_KEYS:
                lines.append(line)
            elif how == "cycle" and key == "status":
                lines.append(f'status = "{following[line.split(chr(34))[1]]}"')
            elif how == "cycle" and key == "status_reason":
                lines.append('status_reason = "Another reason entirely."')
            elif how == "cycle":
                lines.append('status_doc = "docs/ROADMAP.md"')
        manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture(scope="module")
def configs_trees(tmp_path_factory) -> dict[str, Path]:
    """Three copies of the repository's ``configs/``: as committed, every status cycled, every status stripped."""
    trees = {}
    for how in ("committed", "cycle", "strip"):
        root = tmp_path_factory.mktemp(f"status_{how}") / "configs"
        shutil.copytree(stage_manifest_module._CONFIGS_DIR, root)
        if how != "committed":
            _rewrite_statuses(root, how)
        trees[how] = root
    # The rewrite did change what the manifests declare.
    committed = [e.status for e in load_stage_manifest(TYRANNOSAURUS_REX, trees["committed"]).stages]
    cycled = [e.status for e in load_stage_manifest(TYRANNOSAURUS_REX, trees["cycle"]).stages]
    stripped = [e.status for e in load_stage_manifest(TYRANNOSAURUS_REX, trees["strip"]).stages]
    assert committed != cycled and None not in committed and set(stripped) == {None}
    return trees


def _point_at(monkeypatch: pytest.MonkeyPatch, root: Path) -> None:
    """Every reader of the configs root (the stage manifest, the stage config loader, the species catalog)."""
    monkeypatch.setattr(stage_manifest_module, "_CONFIGS_DIR", root)
    monkeypatch.setattr(config_module, "_CONFIGS_DIR", root)
    monkeypatch.setattr(species_catalog, "DEFAULT_CONFIGS_DIR", root)


class TestAStatusChangeMovesNothing:
    def test_no_stage_config_gate_or_recipe_digest_moves(self, configs_trees, monkeypatch):
        """The configs every digest is derived from, and the gate and recipe digests themselves, for every node."""
        from environments.shared.config import hyperparameters_sha256, load_all_stages
        from environments.shared.curriculum.gate_schema import gate_config_sha256, gate_config_view

        def read(root: Path) -> dict:
            _point_at(monkeypatch, root)
            out = {}
            for model_id in MODEL_IDS:
                manifest = load_stage_manifest(model_id)
                configs = load_all_stages(model_id)
                for entry in manifest.stages:
                    config = configs[entry.reference]
                    out[(model_id, entry.id)] = (
                        entry,
                        config,
                        gate_config_sha256(gate_config_view(config.get("curriculum_kwargs", {}))),
                        hyperparameters_sha256(config, "PPO"),
                        hyperparameters_sha256(config, "SAC"),
                    )
            return out

        committed = read(configs_trees["committed"])
        for how in ("cycle", "strip"):
            assert read(configs_trees[how]) == committed, how

    def test_no_digest_harness_stage_line_moves(self, configs_trees, monkeypatch):
        """The digest snapshot's stage section (task fingerprint, gate, hyperparameters, stage_config.json view) for
        two models with a recovery node, whose pushed tasks derive their force from the plant."""
        from environments.shared.harnesses import digest_snapshot
        from environments.shared.plant_contract import current_plant_identity

        models = [COMPSOGNATHUS_LONGIPES_ROBOT, TYRANNOSAURUS_REX]
        monkeypatch.setattr(digest_snapshot, "_models", lambda: models)
        identities = {model_id: current_plant_identity(model_id) for model_id in models}

        def lines(root: Path) -> list[str]:
            _point_at(monkeypatch, root)
            out = digest_snapshot._Snapshot(REPO_ROOT, keep=True)
            digest_snapshot.stage_section(out, identities)
            assert out.errors == 0, out.kept
            return out.kept

        committed = lines(configs_trees["committed"])
        assert sum("\ttask_sha256\t" in line for line in committed) == 6
        snapshot = (REPO_ROOT / "configs" / "digest_snapshot.generated.txt").read_text(encoding="utf-8").splitlines()
        assert set(committed) <= set(snapshot), "the copy reads as the committed snapshot"
        for how in ("cycle", "strip"):
            assert lines(configs_trees[how]) == committed, how

    def test_the_generated_species_catalog_does_not_move(self, configs_trees, monkeypatch):
        """The catalog exports each node's fields by name and no status, so the website adapter, the README table and
        docs/SPECIES_CATALOG.md, all rendered from it, read the same."""
        rendered = {}
        for how, root in configs_trees.items():
            _point_at(monkeypatch, root)
            rendered[how] = species_catalog.render_catalog_json(species_catalog.build_catalog())
        assert rendered["cycle"] == rendered["committed"] == rendered["strip"]
        assert '"status_reason"' not in rendered["committed"] and '"status_doc"' not in rendered["committed"]

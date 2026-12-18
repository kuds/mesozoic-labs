"""Build the public species catalog from executable and versioned sources.

The hand-authored species manifest contains presentation metadata and pointers
only; the catalog lists one entry per model, the pair (species, embodiment) of
decision D-D33, in manifest order. Interface dimensions come from the environments/MJCF models, layered plant
identity comes from the committed generated plant manifest, curriculum facts come
from the stage TOML files, and published metrics come from immutable result
summaries. The generated JSON is committed so the Docusaurus site can build
without requiring Python or MuJoCo in its Node.js build environment.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import posixpath
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any, cast

import mujoco

from environments.shared import record_fields
from environments.shared.config import load_all_stages, load_stage_config
from environments.shared.curriculum import StageThreshold
from environments.shared.curriculum.command_tracking_gate import (
    COMMAND_TRACKING_GATE_KIND,
    COMMAND_TRACKING_THRESHOLD_KEYS,
    FOLLOW_PROFILE,
    GAIT_CRITERIA,
    GAIT_LIMBS_KEY,
    TOLERANCE_OVERRIDE_KEYS,
)
from environments.shared.curriculum.gate_schema import (
    FLOOR_TRUTH_STANCE_GATE_KINDS,
    GATE_KINDS,
    STANCE_GATE_KIND,
    GateSchemaError,
    declared_certification_seeds,
    retired_gate_declarations,
)
from environments.shared.curriculum.recovery_gate import RECOVERY_GATE_KIND
from environments.shared.curriculum.stance_gate_v2 import (
    EPISODE_CRITERION_KEYS,
    STANCE_GATE_V2_KIND,
    STANCE_V2_THRESHOLD_KEYS,
)
from environments.shared.curriculum.stance_heading_gate import STANCE_HEADING_GATE_KIND
from environments.shared.model_id import EMBODIMENT_LABELS, EMBODIMENTS, ModelId
from environments.shared.paths import REPOSITORY_ROOT as REPOSITORY_ROOT
from environments.shared.plant_contract import (
    GENERATED_MANIFEST_PATH,
    PHYSICS_SCHEMA,
    PLANT_MANIFEST_SCHEMA,
    POLICY_INTERFACE_SCHEMA,
    SOURCE_SCHEMA,
    VISUAL_SCHEMA,
)
from environments.shared.result_schema import (
    ALLOWED_MODEL_REVISION_STATUSES,
    ALLOWED_TRAINING_BACKENDS,
    ALLOWED_VERIFICATION_STATUSES,
    PROVENANCE_IDENTIFIERS,
    ResultSchemaError,
    ordered_stage_entries,
    primary_deliverable_key,
    validate_provenance,
    validate_result_summary,
)
from environments.shared.result_scope import certification_fields
from environments.shared.run_tree import CERTIFY
from environments.shared.species_names import SPECIES_MANIFEST_SCHEMA_VERSION as SPECIES_MANIFEST_SCHEMA_VERSION
from environments.shared.species_names import _read_manifest as _read_species_manifest
from environments.shared.stage_manifest import stage_display_name

DEFAULT_CONFIGS_DIR = REPOSITORY_ROOT / "configs"
DEFAULT_MANIFEST_PATH = REPOSITORY_ROOT / "configs" / "species_manifest.toml"
DEFAULT_PLANT_MANIFEST_PATH = GENERATED_MANIFEST_PATH
DEFAULT_OUTPUT_PATH = REPOSITORY_ROOT / "website" / "src" / "data" / "species.generated.json"
DEFAULT_README_PATH = REPOSITORY_ROOT / "README.md"
DEFAULT_CATALOG_PAGE_PATH = REPOSITORY_ROOT / "docs" / "SPECIES_CATALOG.md"

#: The root README's generated blocks (decision D-A10, amended by cleanup CU-17):
#: one row per model, linking its full entry, and the notebook inventory.
README_BLOCKS = {
    "species": ("<!-- BEGIN GENERATED: SPECIES -->", "<!-- END GENERATED: SPECIES -->"),
    "notebooks": ("<!-- BEGIN GENERATED: NOTEBOOKS -->", "<!-- END GENERATED: NOTEBOOKS -->"),
}

#: docs/SPECIES_CATALOG.md, which this module writes whole: every model's full
#: entry and the published run summaries.  Its links are written relative to
#: CATALOG_PAGE_DIR, the page's directory under the repository root.
CATALOG_PAGE_DIR = "docs"
CATALOG_PAGE_BLOCKS = {
    "species": ("<!-- BEGIN GENERATED: SPECIES -->", "<!-- END GENERATED: SPECIES -->"),
    "results": ("<!-- BEGIN GENERATED: RESULTS -->", "<!-- END GENERATED: RESULTS -->"),
}

#: A model's page on the documentation site; ``website/docs/models/<species>/<embodiment>.mdx``
#: renders the same entry from the catalog JSON
#: (test_readme_species_summary_rows_keep_anchors_and_resolve).
SITE_MODEL_PAGE_URL = "https://mesozoiclabs.com/docs/models/{species}/{embodiment}"

#: The catalog JSON's schema.  5 (decision D-D33): a top-level ``models`` list,
#: one entry per (species, embodiment) in manifest order, each naming its
#: ``species``, ``embodiment``, ``species_display_name`` and model
#: ``display_name``; the ``species`` list with its ``id`` and ``aliases`` is gone.
CATALOG_SCHEMA_VERSION = 5

ALLOWED_CAPABILITY_STATUSES = {"implemented", "experimental", "in_progress", "planned", "not_started"}
DEFAULT_STAGE_THRESHOLD = StageThreshold()

#: The measured gate kind a ``none/v1`` pilot stage graduates to, keyed by
#: semantic stage id.  ``none/v1`` is the recorded non-advancing placeholder
#: (curriculum.gate_schema): the recover stage's real gate —
#: ``recover_quality/v1`` — was frozen by P5 on 2026-08-28, and the
#: committed trex config now declares it, so this map is dormant for trex;
#: it stays so that any stage run as a pilot (a future species' recover stage,
#: or a deliberate regression to none/v1) names what is pending instead of
#: rendering the pilot as though it had no gate at all.  Keyed by stage id, not
#: species, so any species that gains a recover stage inherits the honest
#: description.
_PENDING_GATE_KINDS = {"recover": RECOVERY_GATE_KIND}

#: The units a deliverable headline metric can carry; the website formats
#: by unit, so this vocabulary is part of the catalog contract.
HEADLINE_UNITS = frozenset({"percent", "m/s", "ratio"})


class CatalogError(ValueError):
    """Raised when catalog inputs are incomplete or contradictory."""


# ── Deliverable headline metrics (plan §4.3, decision D-A9) ───────────────
#
# Which statistic headlines a published deliverable is chosen by the gate
# kind it was certified under: a hold policy is judged on unsupported duty
# and full-horizon episodes, a recover policy on its recovery-success lower
# bound and a locomote policy on velocity.  Each spec is
# ``(summary key, label, unit)``; the VALUE is read from the published stage
# row under that key, and a statistic the summary does not carry (hold and
# recover, whose per-stage gate metrics reach summary.json in a later phase
# — decision D-B15) is published with a null value and the key still named,
# so a reader sees what the gate measured rather than a blank.
#
# The registry is keyed by exactly ``set(GATE_KINDS)`` (pinned): a gate kind
# added to the schema without a headline entry is a catalog failure, never a
# silently metric-less deliverable.
_HeadlineSpec = tuple[str, str, str]


def _stance_headline_specs(current_gate: dict[str, Any]) -> list[_HeadlineSpec]:
    return [
        ("unsupported_duty_ucb", "unsupported duty 95% UCB", "ratio"),
        ("full_horizon_fraction", "full-horizon episodes", "percent"),
    ]


def _stance_v2_headline_specs(current_gate: dict[str, Any]) -> list[_HeadlineSpec]:
    # The floor-truth hold gate (D-D23) certifies the exact binomial lower
    # bound on the fraction of panel episodes classified clean; the raw
    # fraction follows it so a reader sees both the bound and what it
    # bounds.  The summary does not carry either yet (D-B15), so both
    # publish null with the key named, exactly as the v1 hold pair does.
    return [
        ("stance_clean_lcb", "clean hold episodes LCB95", "ratio"),
        ("stance_clean_fraction", "clean hold episodes", "percent"),
    ]


def _stance_heading_headline_specs(current_gate: dict[str, Any]) -> list[_HeadlineSpec]:
    # The six-heading certificate (D-D32) certifies the exact binomial lower
    # bound on the fraction of SEEDS clean at every heading of its grid --
    # the grouped statistic, never the pooled episodes -- and the fraction
    # it bounds follows, as for v2.  Null until the summary carries them
    # (D-B15).
    return [
        ("stance_heading_clean_seed_lcb", "seeds clean at all six headings LCB95", "ratio"),
        ("stance_heading_clean_seed_fraction", "seeds clean at all six headings", "percent"),
    ]


def _recovery_headline_specs(current_gate: dict[str, Any]) -> list[_HeadlineSpec]:
    return [("recovery_success_lcb", "recovery success LCB95", "ratio")]


def _reward_and_length_headline_specs(current_gate: dict[str, Any]) -> list[_HeadlineSpec]:
    # The historical gate measures whatever the stage declares: a locomote stage
    # (velocity floor) headlines its velocity.
    specs: list[_HeadlineSpec] = []
    if current_gate.get("min_avg_forward_velocity") is not None:
        specs.append(("avg_forward_vel", "avg. forward velocity", "m/s"))
    return specs


def _command_tracking_headline_specs(current_gate: dict[str, Any]) -> list[_HeadlineSpec]:
    # The command-tracking gate (D-D61) certifies exact binomial lower bounds
    # on per-episode success: the walk profile's cruise family (with its
    # stand family judged on a fraction beside it) and the follow profile's
    # panel.  The profile key names which.  Null until the summary carries
    # them (D-B15), as for the hold kinds.
    if current_gate.get("profile") == FOLLOW_PROFILE:
        return [("command_follow_success_lcb", "command-following episodes LCB95", "ratio")]
    return [
        ("command_cruise_success_lcb", "cruise episodes on the command LCB95", "ratio"),
        ("command_stand_success_fraction", "stand episodes holding the stop", "percent"),
    ]


def _no_headline_specs(current_gate: dict[str, Any]) -> list[_HeadlineSpec]:
    # none/v1 certifies nothing, so nothing headlines it.
    return []


_HEADLINE_BY_GATE_KIND: dict[str, Callable[[dict[str, Any]], list[_HeadlineSpec]]] = {
    STANCE_GATE_KIND: _stance_headline_specs,
    STANCE_GATE_V2_KIND: _stance_v2_headline_specs,
    STANCE_HEADING_GATE_KIND: _stance_heading_headline_specs,
    RECOVERY_GATE_KIND: _recovery_headline_specs,
    COMMAND_TRACKING_GATE_KIND: _command_tracking_headline_specs,
    "reward_and_length/v1": _reward_and_length_headline_specs,
    "none/v1": _no_headline_specs,
}

if set(_HEADLINE_BY_GATE_KIND) != set(GATE_KINDS):  # pragma: no cover - import-time contract
    raise RuntimeError(
        "species_catalog._HEADLINE_BY_GATE_KIND must name exactly the gate kinds in "
        f"curriculum.gate_schema.GATE_KINDS; missing {sorted(set(GATE_KINDS) - set(_HEADLINE_BY_GATE_KIND))}, "
        f"extra {sorted(set(_HEADLINE_BY_GATE_KIND) - set(GATE_KINDS))}"
    )


def _deliverable_headline(
    gate_kind: str | None,
    stage_row: dict[str, Any],
    current_gate: dict[str, Any],
) -> list[dict[str, Any]]:
    """The headline metrics of a deliverable certified under *gate_kind*.

    Each entry is ``{key, label, value, unit}``; ``value`` is the published
    stage row's statistic under ``key`` or null when the summary does not
    record it.  A null *gate_kind* (a record whose verdict and config both
    left the kind unrecorded) headlines nothing: choosing a metric by the
    CURRENT gate would present a statistic the certifying gate never
    measured.  A non-null kind outside the registry is fatal, and a retired
    one (``task_success/v1``, decision D-D59) says so.
    """
    if gate_kind is None:
        return []
    retired = retired_gate_declarations({"gate_kind": gate_kind})
    if retired:
        raise CatalogError("; ".join(retired))
    specs = _HEADLINE_BY_GATE_KIND.get(gate_kind)
    if specs is None:
        raise CatalogError(
            f"no headline metric registered for gate kind {gate_kind!r}; "
            f"species_catalog._HEADLINE_BY_GATE_KIND knows {sorted(_HEADLINE_BY_GATE_KIND)}"
        )
    headline: list[dict[str, Any]] = []
    for key, label, unit in specs(current_gate):
        if unit not in HEADLINE_UNITS:  # pragma: no cover - registry contract
            raise CatalogError(f"headline unit {unit!r} for {key} is not one of {sorted(HEADLINE_UNITS)}")
        headline.append(
            {
                "key": key,
                "label": label,
                "value": _optional_number(stage_row.get(key), field=f"headline metric {key}"),
                "unit": unit,
            }
        )
    return headline


def _repo_path(relative_path: str, *, field: str) -> Path:
    """Resolve and validate a repository-relative manifest path."""
    path = (REPOSITORY_ROOT / relative_path).resolve()
    try:
        path.relative_to(REPOSITORY_ROOT)
    except ValueError as exc:
        raise CatalogError(f"{field} must stay within the repository: {relative_path}") from exc
    if not path.exists():
        raise CatalogError(f"{field} does not exist: {relative_path}")
    return path


def _load_manifest(path: Path) -> dict[str, Any]:
    """The species manifest at *path*, read and checked by the one manifest reader (``species_names``)."""
    try:
        return _read_species_manifest(path)
    except (OSError, ValueError) as exc:
        raise CatalogError(f"species manifest {path}: {exc}") from exc


# The shared field validators (``record_fields``), raising CatalogError.
_require_mapping = partial(record_fields.require_mapping, error=CatalogError)
_require_nonempty_string = partial(record_fields.require_nonempty_string, error=CatalogError)
_optional_nonempty_string = partial(record_fields.optional_nonempty_string, error=CatalogError)
_require_positive_int = partial(record_fields.require_positive_int, error=CatalogError)
_optional_number = partial(record_fields.optional_number, error=CatalogError)
_require_sha256 = partial(record_fields.require_sha256, error=CatalogError)


def _load_plant_manifest(path: Path) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as manifest_file:
            manifest = json.load(manifest_file)
    except (OSError, json.JSONDecodeError) as exc:
        raise CatalogError(f"cannot read generated plant manifest {path}: {exc}") from exc
    manifest = _require_mapping(manifest, field="generated plant manifest")
    if manifest.get("schema") != PLANT_MANIFEST_SCHEMA:
        raise CatalogError(f"generated plant manifest must use schema {PLANT_MANIFEST_SCHEMA}")
    _require_positive_int(manifest.get("fingerprint_tool_version"), field="plant fingerprint_tool_version")
    generated_with = _require_mapping(manifest.get("generated_with"), field="plant generated_with")
    _require_nonempty_string(generated_with.get("mujoco"), field="plant generated_with.mujoco")
    _require_positive_int(
        generated_with.get("float_significant_digits"),
        field="plant generated_with.float_significant_digits",
    )
    _require_mapping(manifest.get("plants"), field="plant manifest plants")
    return manifest


def _load_environment(entrypoint: str) -> type[Any]:
    module_name, separator, class_name = entrypoint.partition(":")
    if not separator or not module_name or not class_name:
        raise CatalogError(f"invalid environment entrypoint: {entrypoint}")
    try:
        module = importlib.import_module(module_name)
        environment_class = getattr(module, class_name)
    except (ImportError, AttributeError) as exc:
        raise CatalogError(f"cannot import environment entrypoint: {entrypoint}") from exc
    return cast(type[Any], environment_class)


def _space_dimension(space: Any, *, label: str) -> int:
    shape = getattr(space, "shape", None)
    if not shape:
        raise CatalogError(f"{label} space must have a fixed shape")
    return int(math.prod(shape))


def _model_facts(model_path: Path) -> dict[str, int | float]:
    model = mujoco.MjModel.from_xml_path(str(model_path))
    dynamic_mass = sum(
        float(mass) for mass, mocap_id in zip(model.body_mass, model.body_mocapid, strict=True) if mocap_id == -1
    )
    return {
        "nq": int(model.nq),
        "nv": int(model.nv),
        "nu": int(model.nu),
        "dynamic_mass_kg": round(dynamic_mass, 6),
    }


def _environment_facts(entrypoint: str, expected_nu: int) -> dict[str, Any]:
    environment_class = _load_environment(entrypoint)
    environment = environment_class()
    try:
        observation_dim = _space_dimension(environment.observation_space, label="observation")
        action_dim = _space_dimension(environment.action_space, label="action")
    finally:
        environment.close()
    if action_dim != expected_nu:
        raise CatalogError(f"{entrypoint} action dimension {action_dim} does not match model.nu {expected_nu}")
    return {
        "entrypoint": entrypoint,
        "observation_dim": observation_dim,
        "action_dim": action_dim,
    }


def _public_plant_contract(
    model_id: ModelId,
    raw_entry: Any,
    *,
    model_relative_path: str,
    model: dict[str, Any],
    environment: dict[str, Any],
) -> dict[str, Any]:
    """Validate one generated plant entry and select its public contract."""
    entry = _require_mapping(raw_entry, field=f"plant contract for {model_id}")
    try:
        same_model = model_id.matches(entry)
    except ValueError as exc:
        raise CatalogError(f"plant contract for {model_id} does not name its model: {exc}") from exc
    if not same_model:
        raise CatalogError(
            f"plant contract model mismatch for {model_id}: {entry.get('species')}/{entry.get('embodiment')}"
        )
    if entry.get("model_path") != model_relative_path:
        raise CatalogError(
            f"plant contract model_path mismatch for {model_id}: expected {model_relative_path}, "
            f"got {entry.get('model_path')}"
        )

    source = _require_mapping(entry.get("source"), field=f"plant source for {model_id}")
    if source.get("schema") != SOURCE_SCHEMA:
        raise CatalogError(f"plant source for {model_id} must use schema {SOURCE_SCHEMA}")
    if source.get("root") != model_relative_path:
        raise CatalogError(f"plant source root mismatch for {model_id}: {source.get('root')}")

    policy = _require_mapping(entry.get("policy_interface"), field=f"plant policy interface for {model_id}")
    if policy.get("schema") != POLICY_INTERFACE_SCHEMA:
        raise CatalogError(f"plant policy interface for {model_id} must use schema {POLICY_INTERFACE_SCHEMA}")
    policy_revision = _require_positive_int(policy.get("revision"), field=f"{model_id} policy revision")
    policy_observation_dim = _require_positive_int(
        policy.get("observation_dim"), field=f"{model_id} plant observation_dim"
    )
    policy_action_dim = _require_positive_int(policy.get("action_dim"), field=f"{model_id} plant action_dim")
    if policy_observation_dim != environment["observation_dim"]:
        raise CatalogError(
            f"plant observation_dim mismatch for {model_id}: contract={policy_observation_dim}, "
            f"environment={environment['observation_dim']}"
        )
    if policy_action_dim != environment["action_dim"]:
        raise CatalogError(
            f"plant action_dim mismatch for {model_id}: contract={policy_action_dim}, "
            f"environment={environment['action_dim']}"
        )

    physics = _require_mapping(entry.get("physics"), field=f"plant physics for {model_id}")
    if physics.get("schema") != PHYSICS_SCHEMA:
        raise CatalogError(f"plant physics for {model_id} must use schema {PHYSICS_SCHEMA}")
    physics_revision = _require_positive_int(physics.get("revision"), field=f"{model_id} physics revision")
    for dimension in ("nq", "nv", "nu"):
        contract_value = _require_positive_int(physics.get(dimension), field=f"{model_id} plant {dimension}")
        if contract_value != model[dimension]:
            raise CatalogError(
                f"plant {dimension} mismatch for {model_id}: contract={contract_value}, model={model[dimension]}"
            )

    visual = _require_mapping(entry.get("visual"), field=f"plant visual for {model_id}")
    if visual.get("schema") != VISUAL_SCHEMA:
        raise CatalogError(f"plant visual for {model_id} must use schema {VISUAL_SCHEMA}")
    visual_revision = _require_positive_int(visual.get("revision"), field=f"{model_id} visual revision")

    return {
        "bundle_sha256": _require_sha256(entry.get("bundle_sha256"), field=f"{model_id} plant bundle"),
        "source_closure_sha256": _require_sha256(source.get("closure_sha256"), field=f"{model_id} source closure"),
        "policy_interface": {
            "schema": POLICY_INTERFACE_SCHEMA,
            "revision": policy_revision,
            "observation_schema": _require_nonempty_string(
                policy.get("observation_schema"), field=f"{model_id} observation_schema"
            ),
            "sha256": _require_sha256(policy.get("sha256"), field=f"{model_id} policy interface"),
        },
        "physics": {
            "schema": PHYSICS_SCHEMA,
            "revision": physics_revision,
            "sha256": _require_sha256(physics.get("sha256"), field=f"{model_id} physics"),
        },
        "visual": {
            "schema": VISUAL_SCHEMA,
            "revision": visual_revision,
            "sha256": _require_sha256(visual.get("sha256"), field=f"{model_id} visual"),
        },
    }


def _configs_root(configs_dir: "Path | str | None") -> Path:
    """The configs directory the catalog reads stage manifests and TOMLs from.

    ``None`` is the repository's ``configs/``; a test may point at a tree
    of its own without monkeypatching the loaders' private constants.
    """
    return DEFAULT_CONFIGS_DIR if configs_dir is None else Path(configs_dir).resolve()


def _load_manifest_and_configs(
    model_id: ModelId, configs_dir: "Path | str | None" = None
) -> "tuple[Any, dict[int | str, dict[str, Any]]]":
    """The model's stage manifest and every stage config it declares, in manifest order."""
    from environments.shared.stage_manifest import StageManifestError, load_stage_manifest

    root = _configs_root(configs_dir)
    try:
        manifest = load_stage_manifest(model_id, root)
    except StageManifestError as exc:
        raise CatalogError(f"cannot load the stage manifest for {model_id}: {exc}") from exc
    if configs_dir is None:
        return manifest, load_all_stages(model_id)
    # A non-default root bypasses load_all_stages (which reads the
    # repository's configs/) by naming each TOML explicitly; the manifest
    # already validated that every config file exists.
    configs: dict[int | str, dict[str, Any]] = {
        entry.reference: load_stage_config(
            model_id, entry.reference, config_path=str(model_id.path(root) / entry.config_file)
        )
        for entry in manifest.stages
    }
    return manifest, configs


def _stage_config_path(model_id: ModelId, stage_ref: "int | str", configs_dir: "Path | str | None" = None) -> Path:
    from environments.shared.stage_manifest import StageManifestError, load_stage_manifest

    root = _configs_root(configs_dir)
    try:
        entry = load_stage_manifest(model_id, root).resolve(stage_ref)
    except StageManifestError as exc:
        raise CatalogError(f"cannot resolve stage {stage_ref} config for {model_id}: {exc}") from exc
    return model_id.path(root) / entry.config_file


#: The ``hold_quality/v2`` keys the catalog exports beside the shared ones,
#: on a stage that declares the kind -- or the six-heading certificate
#: (D-D32), which declares the same keys -- and on no other.  Exported only there
#: so a stage on any other kind exports exactly the keys it always did: no
#: committed stage declares v2 yet, and the website adapter
#: (``website/src/data/species.ts`` ``RawStage.advancement_gate``) declares
#: exactly the keys the catalog exports, which
#: ``test_website_adapter_declares_every_exported_key`` pins both ways -- the
#: first stage to adopt v2 therefore cannot regenerate the catalog without
#: also teaching the site these keys and its ``formatGate`` the v2 arm below.
_STANCE_V2_EXPORTED_KEYS = tuple(
    sorted(
        STANCE_V2_THRESHOLD_KEYS
        - {"min_avg_reward", "min_eval_episodes", "required_consecutive", "min_full_horizon_fraction"}
    )
)


#: The ``command_tracking/v1`` keys the catalog exports beside the shared
#: ones on a stage that declares the kind (decision D-D61), and on no other:
#: both profiles' keys, declared or null, so the published gate is the one the
#: post-stage judge enforces.  Like the v2 keys, the first committed stage to
#: declare the kind cannot regenerate the catalog without teaching the website
#: adapter (``website/src/data/species.ts`` ``RawStage.advancement_gate``)
#: these keys and its ``formatGate`` this arm, which
#: ``test_website_adapter_declares_every_exported_key`` pins both ways.
_COMMAND_TRACKING_EXPORTED_KEYS = tuple(sorted(COMMAND_TRACKING_THRESHOLD_KEYS - {"required_consecutive"}))


def _advancement_gate(entry: Any, curriculum: dict[str, Any]) -> dict[str, Any]:
    """The stage's effective early-advancement gate as the catalog exports it."""
    gate = {
        # The declared gate KIND drives rendering: a none/v1
        # pilot must read as "non-advancing", never as an empty
        # criteria list that looks like a free pass.
        "gate_kind": curriculum.get("gate_kind"),
        "pending_gate_kind": _PENDING_GATE_KINDS.get(entry.id) if curriculum.get("gate_kind") == "none/v1" else None,
        "min_avg_reward": curriculum.get("min_avg_reward"),
        "min_avg_episode_length": curriculum.get("min_avg_episode_length"),
        "min_avg_forward_velocity": curriculum.get("min_avg_forward_vel"),
        # hold_quality/v1. Exported so the published gate is the
        # one actually enforced: a hold-gated stage whose only
        # listed criterion was its reward rail would read as gated
        # on a threshold its own statue clears by 68%.
        "min_full_horizon_fraction": curriculum.get("min_full_horizon_fraction"),
        "max_unsupported_duty": curriculum.get("max_unsupported_duty"),
        "max_unsupported_duty_ucb": curriculum.get("max_unsupported_duty_ucb"),
        # recover_quality/v1. The certifying criteria are frozen
        # in the stage directory's gate_resolution.json
        # (curriculum/gate_resolver); the config declares the same
        # numbers and reporting/gates refuses when the two
        # disagree, so exporting the declared values publishes the
        # enforced gate rather than an episode-count shell.
        "min_recovery_success_lcb": curriculum.get("min_recovery_success_lcb"),
        "min_paired_success_delta_lcb": curriculum.get("min_paired_success_delta_lcb"),
        "recovery_t_recover_steps": curriculum.get("recovery_t_recover_steps"),
        "recovery_dwell_steps": curriculum.get("recovery_dwell_steps"),
        "min_eval_episodes": int(curriculum.get("min_eval_episodes", DEFAULT_STAGE_THRESHOLD.min_eval_episodes)),
        "required_consecutive": int(
            curriculum.get("required_consecutive", DEFAULT_STAGE_THRESHOLD.required_consecutive)
        ),
    }
    if curriculum.get("gate_kind") in FLOOR_TRUTH_STANCE_GATE_KINDS:
        # hold_quality/v2 (D-D23) and the six-heading certificate (D-D32):
        # their own criteria, declared or null, so the published gate is the
        # floor-truth one actually enforced rather than a list that shows
        # only the shared rail and panel size.
        gate.update({key: curriculum.get(key) for key in _STANCE_V2_EXPORTED_KEYS})
    if curriculum.get("gate_kind") == COMMAND_TRACKING_GATE_KIND:
        # command_tracking/v1 (D-D61): its profile and every bar, declared or
        # null, so the published gate is the panel the judge enforces.
        gate.update({key: curriculum.get(key) for key in _COMMAND_TRACKING_EXPORTED_KEYS})
    return gate


def current_advancement_gates(model_id: ModelId, configs_dir: "Path | str | None" = None) -> dict[str, dict[str, Any]]:
    """The gate each of the model's stages declares TODAY, by stage id."""
    manifest, configs = _load_manifest_and_configs(model_id, configs_dir)
    return {
        entry.id: _advancement_gate(entry, configs[entry.reference]["curriculum_kwargs"]) for entry in manifest.stages
    }


def _public_video_path(relative_path: str) -> str:
    prefix = "website/static"
    if not relative_path.startswith(f"{prefix}/"):
        raise CatalogError(f"stage video must be under {prefix}: {relative_path}")
    return relative_path[len(prefix) :]


def _build_stages(
    model_id: ModelId,
    raw_videos: list[dict[str, Any]],
    *,
    configs_dir: "Path | str | None" = None,
) -> list[dict[str, Any]]:
    from environments.shared.stage_manifest import StageManifestError

    manifest, configs = _load_manifest_and_configs(model_id, configs_dir)
    # Videos are keyed by stage id (species manifest schema 2 and later); the legacy
    # number stays an accepted alias because the stage manifest resolves
    # both spellings an entry can carry, and fails closed on anything the
    # model does not declare.  Two spellings of one stage are a duplicate.
    video_by_stage: dict[str, dict[str, Any]] = {}
    for raw_video in raw_videos:
        raw_stage_ref = raw_video["stage"]
        try:
            video_entry = manifest.resolve(raw_stage_ref)
        except StageManifestError as exc:
            raise CatalogError(f"stage video for {model_id} names an unknown stage {raw_stage_ref!r}: {exc}") from exc
        stage_number = video_entry.reference
        if video_entry.id in video_by_stage:
            raise CatalogError(f"duplicate stage video for {model_id} stage {stage_number}")
        relative_path = str(raw_video["path"])
        video_path = _repo_path(relative_path, field=f"{model_id} stage {stage_number} video")
        poster_path = REPOSITORY_ROOT / "website" / "static" / "img" / "posters" / f"{video_path.stem}.jpg"
        if not poster_path.exists():
            raise CatalogError(f"poster does not exist for {relative_path}: {poster_path.relative_to(REPOSITORY_ROOT)}")
        algorithm = _require_nonempty_string(
            raw_video.get("algorithm"), field=f"{model_id} stage {stage_number} video algorithm"
        )
        backend = raw_video.get("backend")
        backend_version = _optional_nonempty_string(
            raw_video.get("backend_version"), field=f"{model_id} stage {stage_number} video backend_version"
        )
        model_revision_status = raw_video.get("model_revision_status")
        verification_status = raw_video.get("verification_status")
        if backend not in ALLOWED_TRAINING_BACKENDS:
            raise CatalogError(f"invalid stage-video backend for {model_id} stage {stage_number}: {backend}")
        if model_revision_status not in ALLOWED_MODEL_REVISION_STATUSES:
            raise CatalogError(
                f"invalid stage-video model_revision_status for {model_id} stage {stage_number}: "
                f"{model_revision_status}"
            )
        if verification_status not in ALLOWED_VERIFICATION_STATUSES:
            raise CatalogError(
                f"invalid stage-video verification_status for {model_id} stage {stage_number}: {verification_status}"
            )
        identifiers = {key: raw_video.get(key) for key in PROVENANCE_IDENTIFIERS}
        for key, value in identifiers.items():
            identifiers[key] = _optional_nonempty_string(value, field=f"{model_id} stage {stage_number} video {key}")
        if model_revision_status == "current" or verification_status == "verified":
            missing = [key for key, value in identifiers.items() if not value]
            if backend_version is None:
                missing.append("backend_version")
            if missing:
                raise CatalogError(
                    f"current or verified stage video for {model_id} stage {stage_number} "
                    f"is missing identifiers: {missing}"
                )
        video_by_stage[video_entry.id] = {
            "path": _public_video_path(relative_path),
            "algorithm": algorithm,
            "backend": str(backend),
            "backend_version": backend_version,
            "model_revision_status": str(model_revision_status),
            "verification_status": str(verification_status),
            **identifiers,
        }

    # config_path is rendered relative to the configs root's parent: the
    # repository root for the committed tree (unchanged), a temporary root
    # for a test's fixture tree.
    path_root = _configs_root(configs_dir).parent
    stages: list[dict[str, Any]] = []
    # Every stage the manifest declares, in manifest (curriculum) order —
    # not the retired hardcoded (1, 2, 3), which silently dropped the
    # recover stage from the generated tables.
    for entry in manifest.stages:
        stage_config = configs[entry.reference]
        curriculum = stage_config["curriculum_kwargs"]
        config_path = _stage_config_path(model_id, entry.reference, configs_dir)
        name = str(stage_config["name"])
        stages.append(
            {
                "id": entry.id,
                "position": entry.position,
                # The legacy number, or null for semantic-only stages
                # (recover).  Display goes through "label": rendering a
                # position here would renumber history, and inventing "1b"
                # would mint a number the manifest never declared.
                "number": entry.legacy_number,
                "label": entry.key,
                "name": name,
                "title": stage_display_name(entry.reference, name),
                "description": str(stage_config["description"]),
                "config_path": config_path.relative_to(path_root).as_posix(),
                "timesteps": int(curriculum["timesteps"]),
                # The recipe DAG (stage manifest v2, plan §4.1): whether this
                # node's certified checkpoint is a published policy, the
                # EARLIER stage id it warm-starts from (null for a root), and
                # the behavior label it belongs to.  Top-level rather than
                # inside advancement_gate, which stays the gate alone.  A v1
                # manifest derives these as the loader did
                # before v2 (last advancing entry the only deliverable, no
                # labels), so the catalog never invents a recipe.
                "deliverable": entry.deliverable,
                "warm_start_from": entry.warm_start_from,
                "recipe": entry.recipe,
                # The publication bar (plan §4.5, decision D-B9): how many
                # distinct-seed runs certify this node before its
                # deliverable stops being provisional.  Top-level like the
                # DAG keys — it is a property of publication, not of the
                # gate, and enters no gate digest.
                "certification_seeds": _declared_certification_seeds(curriculum, stage=entry.reference),
                "advancement_gate": _advancement_gate(entry, curriculum),
                "video": video_by_stage.get(entry.id),
            }
        )
    return stages


def _validate_provenance(provenance: Any, *, result_path: str) -> dict[str, Any]:
    """Validate result provenance while preserving the catalog error API."""
    try:
        return validate_provenance(provenance, result_path=result_path)
    except ResultSchemaError as exc:
        raise CatalogError(str(exc)) from exc


def _validate_result_summary(summary: Any, *, model_id: ModelId, relative_path: str) -> dict[str, Any]:
    """Validate public results while preserving the catalog error API.

    Publishable, not complete (decision D-A2): a run that certified hold
    but failed locomote publishes its certified deliverables as ``partial``.  A
    summary is read at schema 5 alone (decision D-D63 retired schema 2), so
    every published result certifies at least one deliverable.
    """
    try:
        validated = validate_result_summary(
            summary,
            expected_model_id=model_id,
            relative_path=relative_path,
            require_complete=False,
            require_publishable=True,
        )
    except ResultSchemaError as exc:
        raise CatalogError(str(exc)) from exc
    kind = validated["provenance"].get("run_kind", CERTIFY)
    if kind != CERTIFY:
        raise CatalogError(f"{relative_path} records a {kind} run, which cannot be promoted")
    return validated


def _declared_certification_seeds(curriculum: dict[str, Any], *, stage: "int | str") -> int:
    try:
        return declared_certification_seeds(curriculum, stage=stage)
    except GateSchemaError as exc:
        raise CatalogError(str(exc)) from exc


def current_certification_seeds(model_id: ModelId, configs_dir: "Path | str | None" = None) -> dict[str, int]:
    """The ``certification_seeds`` each of the model's stages declares TODAY, by stage id (default 1).

    What a published replication count is read against (decision D-B10):
    the catalog re-derives ``provisional`` from the CURRENT declaration,
    the way ``gate_retired`` is read against the current gate kind, so
    raising a stage's bar relabels a committed n = 1 bundle without
    republishing it.  The recorded flag is audited at publication.
    """
    manifest, configs = _load_manifest_and_configs(model_id, configs_dir)
    return {
        entry.id: _declared_certification_seeds(configs[entry.reference]["curriculum_kwargs"], stage=entry.reference)
        for entry in manifest.stages
    }


def current_gate_kinds(model_id: ModelId, configs_dir: "Path | str | None" = None) -> dict[str, "str | None"]:
    """The gate kind each of the model's stages declares TODAY, by stage id.

    What a published verdict is compared against: a ``stage_passed`` earned
    under a different (or unrecorded) gate is a pass of a retired gate, and
    the catalog says so instead of re-serving the bare boolean beneath the
    current gate's description (review SS5).
    """
    manifest, configs = _load_manifest_and_configs(model_id, configs_dir)
    return {entry.id: configs[entry.reference]["curriculum_kwargs"].get("gate_kind") for entry in manifest.stages}


def _max_reported_velocity(stage_summaries: list[dict[str, Any]]) -> int | float | None:
    reported_velocities = [
        stage["avg_forward_vel"] for stage in stage_summaries if stage["avg_forward_vel"] is not None
    ]
    return max(reported_velocities) if reported_velocities else None


def _refuse_excluded_run(provenance: Any, *, relative_path: str) -> None:
    """A committed result of a run that never counts (the stance-landing decision of 2026-11-06) is a catalog
    failure."""
    from .run_exclusions import excluded_provenance_reasons

    if not isinstance(provenance, dict):
        return
    reasons = excluded_provenance_reasons(provenance)
    if reasons:
        raise CatalogError(f"result {relative_path} is never a committed result: {reasons[0]}")


def _build_result(model_id: ModelId, relative_path: str) -> dict[str, Any]:
    result_path = _repo_path(relative_path, field=f"{model_id} result summary")
    with result_path.open(encoding="utf-8") as result_file:
        summary = _validate_result_summary(json.load(result_file), model_id=model_id, relative_path=relative_path)

    # Manifest order, manifest vocabulary: a recover-bearing summary renders
    # its stage between hold and locomote, and sorting never calls int()
    # on a key (the semantic id has no integer).  The summary was validated
    # above, so resolution cannot fail here except through the same
    # CatalogError channel.
    try:
        stage_entries = ordered_stage_entries(summary["stages"], model_id=model_id, field=f"stages in {relative_path}")
    except ResultSchemaError as exc:
        raise CatalogError(str(exc)) from exc
    declared_gates = current_gate_kinds(model_id)
    stage_summaries: list[dict[str, Any]] = []
    for stage_key, entry in stage_entries:
        raw_stage = summary["stages"][stage_key]
        recorded_gate = raw_stage.get("gate_kind")
        current_gate = declared_gates.get(entry.id)
        stage_summaries.append(
            {
                "id": entry.id,
                "position": entry.position,
                "number": entry.legacy_number,
                "label": entry.key,
                # The recipe DAG as the CURRENT manifest declares it for this
                # stage, so a ladder row says which behavior it now belongs
                # to; certification is per deliverable below, never inferred
                # from these two keys.
                "recipe": entry.recipe,
                "deliverable": entry.deliverable,
                "name": raw_stage.get("name", entry.id),
                "description": raw_stage.get("description", ""),
                "timesteps": raw_stage.get("timesteps"),
                "best_eval_reward": raw_stage.get("best_eval_reward"),
                "selected_model_reward": raw_stage.get("selected_model_reward"),
                "final_eval_reward": raw_stage.get("final_eval_reward"),
                "avg_forward_vel": raw_stage.get("avg_forward_vel"),
                "avg_episode_length": raw_stage.get("avg_episode_length"),
                "mean_success_rate": raw_stage.get("mean_success_rate"),
                "course_eligible_starts": raw_stage.get("course_eligible_starts"),
                "course_completions": raw_stage.get("course_completions"),
                "training_time": raw_stage.get("training_time"),
                "stage_passed": raw_stage.get("stage_passed"),
                # Provenance for the verdict: the gate the summary recorded
                # (None for a producer that predates the key), the gate the
                # model declares now, and whether the two differ.
                "gate_kind": recorded_gate,
                "current_gate_kind": current_gate,
                "gate_retired": recorded_gate is None or recorded_gate != current_gate,
            }
        )

    validated_provenance = _validate_provenance(summary["provenance"], result_path=relative_path)
    _refuse_excluded_run(summary["provenance"], relative_path=relative_path)
    raw_stages_by_id = {entry.id: summary["stages"][stage_key] for stage_key, entry in stage_entries}
    deliverables, primary_deliverable, target_deliverable = _build_result_deliverables(
        model_id, summary, validated_provenance, raw_stages_by_id, relative_path=relative_path
    )
    # The exported provenance is the identity/status surface alone.  The
    # block also validates to its deliverables map, ancestors, primary and
    # target (and a canonical one to run_id, seeds, ...); those are published
    # ONLY through the per-deliverable rows below, so the website adapter's
    # RawResult.provenance holds the same six keys for every result.
    provenance = {
        key: validated_provenance[key]
        for key in ("model_revision_status", "verification_status", "evaluation_episodes", *PROVENANCE_IDENTIFIERS)
    }
    max_average_forward_velocity = _max_reported_velocity(stage_summaries)
    return {
        "summary_path": relative_path,
        "algorithm": summary["algorithm"],
        "backend": summary["backend"],
        "backend_version": summary.get("backend_version"),
        "date": summary["date"],
        "hardware": summary.get("hardware"),
        "seed": summary.get("seed"),
        "parallel_envs": summary.get("parallel_envs"),
        "total_timesteps": summary.get(
            "total_timesteps", sum(stage.get("timesteps") or 0 for stage in stage_summaries)
        ),
        "total_training_time": summary.get("total_training_time"),
        "final_avg_reward": summary.get("final_avg_reward"),
        # The fastest reported stage velocity.  The website headlines a result
        # by its primary deliverable (below), and by this only for a result
        # without one, which schema 5 never publishes (decision D-D63 retired
        # the schema-2 ladder summaries that had none). The stage-3
        # task-success headline left with the hunt nodes (decision D-D59).
        "max_average_forward_velocity": max_average_forward_velocity,
        "provenance": provenance,
        # Per-deliverable publication (schema 4 onward).
        "deliverables": deliverables,
        "primary_deliverable": primary_deliverable,
        "target_deliverable": target_deliverable,
        "stages": stage_summaries,
    }


def _build_result_deliverables(
    model_id: ModelId,
    summary: dict[str, Any],
    provenance: dict[str, Any],
    raw_stages_by_id: dict[str, dict[str, Any]],
    *,
    relative_path: str,
) -> "tuple[list[dict[str, Any]], str | None, str | None]":
    """The published deliverables of one result, in manifest order.

    *provenance* is the VALIDATED provenance block (its ``deliverables``
    map, primary and target); *raw_stages_by_id* maps each recorded stage's
    id to its summary row as written, so a headline reads the statistic the
    summary records (``unsupported_duty_ucb``, ``full_horizon_fraction``,
    ``recovery_success_lcb`` once a later phase exports them — D-A9,
    deferred by D-B15) rather than the ladder projection, which carries
    only the fixed ladder columns.

    Each ``provenance.deliverables`` record becomes a row carrying its gate kind,
    certification, model hash, replication count, the CURRENT
    ``certification_seeds`` and the provisional label re-derived from the
    two (plan §4.5, decisions D-B10/D-B11: the catalog validates the
    record — the schema has already refused a malformed replication — and
    never aggregates across bundles), and its gate-kind headline; the
    primary and target come from the explicit provenance keys, and a primary
    that is absent, unknown, uncertified or not the one the deliverables
    imply is a catalog failure.
    """
    schema_version = summary.get("schema_version")
    raw_records = provenance.get("deliverables")
    if not raw_records:
        raise CatalogError(f"schema-{schema_version} result {relative_path} publishes no provenance.deliverables")
    try:
        entries = ordered_stage_entries(
            raw_records, model_id=model_id, field=f"provenance.deliverables in {relative_path}"
        )
    except ResultSchemaError as exc:
        raise CatalogError(str(exc)) from exc
    current_gates = current_advancement_gates(model_id)
    current_seeds = current_certification_seeds(model_id)
    deliverables: list[dict[str, Any]] = []
    for key, entry in entries:
        record = raw_records[key]
        stage_row = raw_stages_by_id.get(entry.id)
        if stage_row is None:
            raise CatalogError(
                f"provenance.deliverables in {relative_path} names stage {key!r}, which the summary does not record"
            )
        deliverables.append(
            {
                "id": entry.id,
                "stage_key": key,
                "label": entry.key,
                "recipe": entry.recipe,
                "gate_kind": record["gate_kind"],
                "model_hash": record["model_hash"],
                # Catalog entry has passed provenance, tree and exclusion checks.
                # Retain the recorded certification and apply the current seed requirement.
                **certification_fields(
                    source="training",
                    run_kind=provenance.get("run_kind", CERTIFY),
                    panel_passed=stage_row.get("stage_passed"),
                    gate_kind=record["gate_kind"],
                    deliverable=record,
                    publishable=True,
                    required_seeds=current_seeds[entry.id],
                ),
                "headline": _deliverable_headline(record["gate_kind"], stage_row, current_gates[entry.id]),
            }
        )
    certified_by_key = {row["stage_key"]: row["certified"] for row in deliverables}
    target_deliverable = provenance.get("target_deliverable")
    primary_deliverable = provenance.get("primary_deliverable")
    if primary_deliverable is None:
        raise CatalogError(f"schema-{schema_version} result {relative_path} names no primary deliverable")
    if primary_deliverable not in certified_by_key:
        raise CatalogError(
            f"primary deliverable {primary_deliverable!r} in {relative_path} is not among the published "
            f"deliverables {sorted(certified_by_key)}"
        )
    if not certified_by_key[primary_deliverable]:
        raise CatalogError(
            f"primary deliverable {primary_deliverable!r} in {relative_path} is not certified; the catalog "
            "publishes only a certified primary"
        )
    try:
        expected_primary = primary_deliverable_key(raw_records, model_id=model_id, target=target_deliverable)
    except ResultSchemaError as exc:
        raise CatalogError(str(exc)) from exc
    if primary_deliverable != expected_primary:
        raise CatalogError(
            f"primary deliverable {primary_deliverable!r} in {relative_path} is not the one its deliverables "
            f"and target {target_deliverable!r} imply ({expected_primary!r})"
        )
    return deliverables, str(primary_deliverable), None if target_deliverable is None else str(target_deliverable)


def _build_success_metrics(
    model_id: ModelId, raw_metrics: Any, expected_backends: set[str] | None = None
) -> list[dict[str, Any]]:
    if not isinstance(raw_metrics, list) or not raw_metrics:
        raise CatalogError(f"{model_id} must define at least one backend-scoped success metric")

    covered_backends: set[str] = set()
    metrics: list[dict[str, Any]] = []
    for index, raw_metric_value in enumerate(raw_metrics, start=1):
        raw_metric = _require_mapping(raw_metric_value, field=f"{model_id} success metric {index}")
        backends = raw_metric.get("backends")
        if not isinstance(backends, list) or not backends:
            raise CatalogError(f"{model_id} success metric {index} must name at least one backend")
        if any(backend not in ALLOWED_TRAINING_BACKENDS for backend in backends):
            raise CatalogError(f"{model_id} success metric {index} has invalid backends: {backends}")
        if len(set(backends)) != len(backends):
            raise CatalogError(f"{model_id} success metric {index} repeats a backend")
        duplicate_backends = covered_backends.intersection(backends)
        if duplicate_backends:
            raise CatalogError(f"{model_id} defines more than one success metric for {sorted(duplicate_backends)}")
        covered_backends.update(backends)
        metrics.append(
            {
                "backends": list(backends),
                "key": _require_nonempty_string(
                    raw_metric.get("key"), field=f"key for {model_id} success metric {index}"
                ),
                "label": _require_nonempty_string(
                    raw_metric.get("label"), field=f"label for {model_id} success metric {index}"
                ),
                "definition": _require_nonempty_string(
                    raw_metric.get("definition"), field=f"definition for {model_id} success metric {index}"
                ),
            }
        )

    expected = ALLOWED_TRAINING_BACKENDS if expected_backends is None else expected_backends
    if covered_backends != expected:
        missing = sorted(expected - covered_backends)
        extra = sorted(covered_backends - expected)
        raise CatalogError(f"{model_id} success metric backends mismatch; missing={missing}, unsupported={extra}")
    return metrics


def _build_deliverable_metrics(
    model_id: ModelId,
    raw_metrics: Any,
    expected_backends: set[str] | None = None,
    *,
    configs_dir: "Path | str | None" = None,
) -> list[dict[str, Any]]:
    """Validate a model's ``deliverable_metrics`` against its stage manifest.

    Each entry names a deliverable (a recipe label or a deliverable stage
    id, resolved exactly as the notebook's ``BEHAVIOR`` knob is — a label
    means its deepest deliverable), the backends the definition holds for,
    and the metric's key, label and definition.  Fail-closed: an unknown
    deliverable or label, a backend the model does not train, and two
    entries for one (stage, backend) are all fatal.  Coverage: every
    deliverable the manifest declares has a ``stable-baselines3``
    definition, the evidence backend (plan §4.9), so a newly declared
    deliverable cannot publish with no stated semantics.
    """
    from environments.shared.stage_manifest import StageManifestError

    manifest, _configs = _load_manifest_and_configs(model_id, configs_dir)
    if not isinstance(raw_metrics, list):
        raise CatalogError(f"{model_id} deliverable_metrics must be a list")
    expected = ALLOWED_TRAINING_BACKENDS if expected_backends is None else expected_backends

    covered: set[tuple[str, str]] = set()
    metrics: list[dict[str, Any]] = []
    for index, raw_metric_value in enumerate(raw_metrics, start=1):
        raw_metric = _require_mapping(raw_metric_value, field=f"{model_id} deliverable metric {index}")
        deliverable = _require_nonempty_string(
            raw_metric.get("deliverable"), field=f"deliverable for {model_id} deliverable metric {index}"
        )
        try:
            entry = manifest.resolve_behavior(deliverable)
        except StageManifestError as exc:
            raise CatalogError(
                f"{model_id} deliverable metric {index} names unknown deliverable {deliverable!r}: {exc}"
            ) from exc
        backends = raw_metric.get("backends")
        if not isinstance(backends, list) or not backends:
            raise CatalogError(f"{model_id} deliverable metric {index} must name at least one backend")
        unknown_backends = [backend for backend in backends if backend not in ALLOWED_TRAINING_BACKENDS]
        if unknown_backends:
            raise CatalogError(f"{model_id} deliverable metric {index} has unknown backends: {unknown_backends}")
        untrained = sorted(set(backends) - expected)
        if untrained:
            raise CatalogError(
                f"{model_id} deliverable metric {index} names backends the model does not train: {untrained}"
            )
        if len(set(backends)) != len(backends):
            raise CatalogError(f"{model_id} deliverable metric {index} repeats a backend")
        for backend in backends:
            scope = (entry.id, str(backend))
            if scope in covered:
                raise CatalogError(
                    f"{model_id} defines more than one deliverable metric for stage {entry.id!r} on {backend}"
                )
            covered.add(scope)
        metrics.append(
            {
                "deliverable": deliverable,
                "stage_id": entry.id,
                "backends": [str(backend) for backend in backends],
                "key": _require_nonempty_string(
                    raw_metric.get("key"), field=f"key for {model_id} deliverable metric {index}"
                ),
                "label": _require_nonempty_string(
                    raw_metric.get("label"), field=f"label for {model_id} deliverable metric {index}"
                ),
                "definition": _require_nonempty_string(
                    raw_metric.get("definition"), field=f"definition for {model_id} deliverable metric {index}"
                ),
            }
        )

    uncovered = [entry.id for entry in manifest.deliverables if (entry.id, "stable-baselines3") not in covered]
    if uncovered:
        raise CatalogError(
            f"{model_id} deliverable_metrics must define a stable-baselines3 metric for every manifest "
            f"deliverable; missing {uncovered}"
        )
    return metrics


def build_catalog(
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    plant_manifest_path: Path = DEFAULT_PLANT_MANIFEST_PATH,
) -> dict[str, Any]:
    """Build and validate the deterministic public species catalog: one entry per manifest model."""
    manifest_path = manifest_path.resolve()
    manifest = _load_manifest(manifest_path)
    plant_manifest_path = plant_manifest_path.resolve()
    plant_manifest = _load_plant_manifest(plant_manifest_path)
    raw_plant_entries = _require_mapping(plant_manifest["plants"], field="plant manifest plants")

    raw_capabilities = manifest.get("project_capabilities", {})
    capabilities: dict[str, dict[str, str]] = {}
    for capability_id, capability in raw_capabilities.items():
        status = capability.get("status")
        if status not in ALLOWED_CAPABILITY_STATUSES:
            raise CatalogError(f"invalid capability status for {capability_id}: {status}")
        capabilities[capability_id] = {"label": str(capability["label"]), "status": str(status)}

    raw_notebooks = sorted(manifest.get("notebooks", []), key=lambda item: int(item["display_order"]))
    notebook_ids: set[str] = set()
    notebooks: list[dict[str, Any]] = []
    for raw_notebook in raw_notebooks:
        notebook_id = str(raw_notebook["id"])
        if notebook_id in notebook_ids:
            raise CatalogError(f"duplicate notebook id: {notebook_id}")
        notebook_ids.add(notebook_id)
        notebook_path = str(raw_notebook["path"])
        _repo_path(notebook_path, field=f"notebook {notebook_id}")
        notebooks.append(
            {
                "id": notebook_id,
                "label": str(raw_notebook["label"]),
                "description": str(raw_notebook["description"]),
                "path": notebook_path,
            }
        )

    species_tables: dict[str, Any] = manifest["species"]
    manifest_models = [
        ModelId(species, embodiment)
        for species in sorted(species_tables, key=lambda name: int(species_tables[name]["display_order"]))
        for embodiment in EMBODIMENTS
        if embodiment in species_tables[species]["embodiments"]
    ]
    manifested_result_paths: set[str] = set()
    models: list[dict[str, Any]] = []
    for model_id in manifest_models:
        species_table = species_tables[model_id.species]
        raw_model = species_table["embodiments"][model_id.embodiment]

        # Both are derived from the pair (decision D-D33) and stay explicit
        # in the manifest only so a reader sees them; they must agree.
        entrypoint = str(raw_model["env_entrypoint"])
        expected_entrypoint = f"{model_id.package}.env:{model_id.env_class_name}"
        if entrypoint != expected_entrypoint:
            raise CatalogError(f"{model_id} env_entrypoint must be {expected_entrypoint}, got {entrypoint}")
        model_relative_path = str(raw_model["model_path"])
        expected_model_path = model_id.asset_path(Path("environments")).as_posix()
        if model_relative_path != expected_model_path:
            raise CatalogError(f"{model_id} model_path must be {expected_model_path}, got {model_relative_path}")
        model_path = _repo_path(model_relative_path, field=f"{model_id} model")
        model: dict[str, Any] = {"path": model_relative_path, **_model_facts(model_path)}
        environment = _environment_facts(entrypoint, int(model["nu"]))
        plant_species = raw_plant_entries.get(model_id.species)
        model["plant_contract"] = _public_plant_contract(
            model_id,
            plant_species.get(model_id.embodiment) if isinstance(plant_species, dict) else None,
            model_relative_path=model_relative_path,
            model=model,
            environment=environment,
        )

        training_notebook_ids = [str(notebook_id) for notebook_id in raw_model.get("training_notebooks", [])]
        training_backends = set(raw_model["training_backends"])
        if not training_backends or training_backends - ALLOWED_TRAINING_BACKENDS:
            raise CatalogError(f"{model_id} has invalid training backends: {training_backends}")
        if "sb3_training" in training_notebook_ids and "stable-baselines3" not in training_backends:
            raise CatalogError(f"{model_id} advertises unsupported notebook sb3_training")
        unknown_notebooks = sorted(set(training_notebook_ids) - notebook_ids)
        if unknown_notebooks:
            raise CatalogError(f"{model_id} references unknown notebooks: {unknown_notebooks}")

        result_summary_paths = [str(path) for path in raw_model.get("result_summary_paths", [])]
        duplicate_result_paths = manifested_result_paths.intersection(result_summary_paths)
        if duplicate_result_paths:
            raise CatalogError(f"result summaries are listed more than once: {sorted(duplicate_result_paths)}")
        manifested_result_paths.update(result_summary_paths)

        species_display_name = str(species_table["display_name"])
        models.append(
            {
                "species": model_id.species,
                "embodiment": model_id.embodiment,
                "species_display_name": species_display_name,
                # The model display name, always derived (species_names.model_display_name).
                "display_name": f"{species_display_name} ({EMBODIMENT_LABELS[model_id.embodiment]})",
                "tagline": str(raw_model["tagline"]),
                "gait": str(raw_model["gait"]),
                "specialty": str(raw_model["specialty"]),
                "environment": environment,
                "model": model,
                "training_notebooks": training_notebook_ids,
                "success_metrics": _build_success_metrics(
                    model_id, raw_model.get("success_metrics"), training_backends
                ),
                "deliverable_metrics": _build_deliverable_metrics(
                    model_id, raw_model.get("deliverable_metrics", []), training_backends
                ),
                "stages": _build_stages(model_id, raw_model.get("stage_videos", [])),
                "historical_results": [_build_result(model_id, result_path) for result_path in result_summary_paths],
            }
        )

    discovered_result_paths = {
        path.relative_to(REPOSITORY_ROOT).as_posix()
        for path in (REPOSITORY_ROOT / "results").glob("*/*/*/summary.json")
    }
    if manifested_result_paths != discovered_result_paths:
        missing = sorted(discovered_result_paths - manifested_result_paths)
        unknown = sorted(manifested_result_paths - discovered_result_paths)
        raise CatalogError(f"manifest/result summary coverage mismatch; unlisted={missing}, unknown={unknown}")

    # An implemented model is an environments/<species>/<embodiment>/ holding
    # env.py and assets/; a shared package (environments/shared/, a future
    # robotics package) holds no such pair, so it is never mistaken for one.
    manifest_pairs = {(model_id.species, model_id.embodiment) for model_id in manifest_models}
    implemented_models = {
        (path.parent.name, path.name)
        for path in (REPOSITORY_ROOT / "environments").glob("*/*")
        if path.is_dir() and (path / "env.py").is_file() and (path / "assets").is_dir()
    }
    if manifest_pairs != implemented_models:
        missing = sorted("/".join(pair) for pair in implemented_models - manifest_pairs)
        unknown = sorted("/".join(pair) for pair in manifest_pairs - implemented_models)
        raise CatalogError(f"manifest/implemented model coverage mismatch; unlisted={missing}, unknown={unknown}")
    missing_readmes = sorted(
        species
        for species in species_tables
        if not (REPOSITORY_ROOT / "environments" / species / "README.md").is_file()
    )
    if missing_readmes:
        raise CatalogError(f"species without environments/<species>/README.md: {missing_readmes}")

    plant_pairs = {
        (species, embodiment)
        for species, entries in raw_plant_entries.items()
        for embodiment in (entries if isinstance(entries, dict) else {})
    }
    if manifest_pairs != plant_pairs:
        missing = sorted("/".join(pair) for pair in manifest_pairs - plant_pairs)
        unknown = sorted("/".join(pair) for pair in plant_pairs - manifest_pairs)
        raise CatalogError(f"plant/species manifest coverage mismatch; missing={missing}, unknown={unknown}")

    return {
        # v3 (2026-08-23): stage rows carry manifest identity (id / position /
        # label, nullable legacy number) and gate kinds, and species with a
        # semantic stage (trex recovery) list it in curriculum order.  The
        # nullable "number" is shape-breaking for a consumer that assumed an
        # integer, hence the bump.
        # v4 (2026-09-12, decision D-A8): stage rows carry the recipe DAG
        # (deliverable / warm_start_from / recipe), result rows publish
        # per-deliverable certification with a gate-kind headline
        # (deliverables / primary_deliverable / target_deliverable, [] and
        # nulls for every schema-2/3 ladder summary), per-stage result rows
        # carry recipe / deliverable, and species carry deliverable_metrics
        # beside the untouched success_metrics.  The website adapter guards
        # on this number, hence the bump.
        # v5 (decision D-D33): one entry per model under "models", named by
        # species and embodiment, with no id or aliases.
        "schema_version": CATALOG_SCHEMA_VERSION,
        "manifest_path": manifest_path.relative_to(REPOSITORY_ROOT).as_posix(),
        "plant_manifest": {
            "path": plant_manifest_path.relative_to(REPOSITORY_ROOT).as_posix(),
            "schema": PLANT_MANIFEST_SCHEMA,
            "fingerprint_tool_version": int(plant_manifest["fingerprint_tool_version"]),
            "generated_with": dict(plant_manifest["generated_with"]),
        },
        "project_capabilities": capabilities,
        "notebooks": notebooks,
        "models": models,
    }


def render_catalog_json(catalog: dict[str, Any]) -> str:
    """Serialize a catalog deterministically for source control."""
    return json.dumps(catalog, indent=2, ensure_ascii=False) + "\n"


def _format_millions(value: int | float | None) -> str:
    if value is None:
        return "—"
    millions = value / 1_000_000
    return f"{millions:g}M"


def _format_number(value: int | float | None, *, suffix: str = "") -> str:
    if value is None:
        return "—"
    return f"{value:.2f}{suffix}"


def _format_percent(value: int | float | None) -> str:
    if value is None:
        return "—"
    return f"{value * 100:.1f}%"


def _format_course(stage: dict[str, Any]) -> str:
    """Avoid assigning an eligible denominator to historical task rates."""
    starts = stage.get("course_eligible_starts")
    rate = _format_percent(stage["mean_success_rate"])
    if starts is None:
        return "—" if stage["mean_success_rate"] is None else f"legacy {rate} (eligibility unrecorded)"
    if starts == 0:
        return "— (0 eligible starts)"
    return f"{stage['course_completions']}/{starts} ({rate})"


def _format_verdict(stage: dict[str, Any]) -> str:
    """Render a stage verdict with its gate provenance (mirrored in the site's TSX).

    A verdict earned under a gate the species no longer declares — or under
    no recorded gate at all, which every pre-provenance summary is — reads as
    a pass/fail of that RETIRED gate, never as a bare "Yes" beneath the
    current gate's description.
    """
    passed = stage["stage_passed"]
    if passed is None:
        return "—"
    if not stage["gate_retired"]:
        return "Yes" if passed else "No"
    gate = stage["gate_kind"] or "reward gate"
    return f"{'passed' if passed else 'failed'} retired gate ({gate})"


def _format_evaluation_episodes(value: int | None) -> str:
    if value is None:
        return "evaluation episode count not recorded"
    return f"{value} evaluation episodes"


def _format_backend(backend: str, version: str | None = None) -> str:
    label = {"stable-baselines3": "Stable-Baselines3", "jax-mjx": "JAX/MJX"}.get(backend, backend)
    return f"{label} {version}" if version else f"{label} (version not recorded)"


def _success_metric_for_backend(model: dict[str, Any], backend: str) -> dict[str, Any]:
    for metric in model["success_metrics"]:
        if backend in metric["backends"]:
            return cast(dict[str, Any], metric)
    raise CatalogError(f"{model['species']}/{model['embodiment']} has no success metric for backend {backend}")


def _anchor(model: dict[str, Any]) -> str:
    """A catalog entry's one anchor, ``<species>-<embodiment>`` (``ModelId.anchor``)."""
    return f"{model['species']}-{model['embodiment']}"


def _species_readme(model: dict[str, Any]) -> str:
    """The repository path of the model's species README, ``environments/<species>/README.md``."""
    return f"environments/{model['species']}/README.md"


def _stage_heading(stage: dict[str, Any]) -> str:
    """``1 — Hold`` / ``recover — Recover``: the label the tables address a stage by."""
    return f"{stage['label']} — {stage['title']}"


def _format_recipe(stage: dict[str, Any]) -> str:
    """The behavior label a stage belongs to, tagged when its checkpoint is published."""
    recipe = stage.get("recipe")
    if recipe is None:
        return "—"
    return f"{recipe} (deliverable)" if stage.get("deliverable") else str(recipe)


def _format_warm_start(stage: dict[str, Any], stage_headings: dict[str, str]) -> str:
    """The parent row's heading, or a dash for a root node."""
    parent = stage.get("warm_start_from")
    if parent is None:
        return "—"
    try:
        return stage_headings[parent]
    except KeyError:
        # The stage manifest only accepts edges to declared earlier entries,
        # so this is a catalog bug, not a manifest error.
        raise CatalogError(f"stage {stage['id']} warm-starts from {parent!r}, which the model does not list") from None


def _format_headline_metric(metric: dict[str, Any]) -> str:
    """``clean hold episodes 96.7%`` / ``unsupported duty 95% UCB not recorded`` (D-A9)."""
    value = metric["value"]
    if value is None:
        return f"{metric['label']} not recorded"
    unit = metric["unit"]
    if unit == "percent":
        rendered = _format_percent(value)
    elif unit == "m/s":
        rendered = _format_number(value, suffix=" m/s")
    else:
        rendered = _format_number(value)
    return f"{metric['label']} {rendered}"


def _format_replication(deliverable: dict[str, Any]) -> str:
    """``2 runs of 2 seeds`` / ``1 run of 2 seeds; provisional`` (plan §4.5, D-B11: count and N always shown).

    Mirrors ``formatReplication`` in ``website/src/components/SpeciesCatalog/index.tsx``;
    test_website_replication_formatter_mirrors_python pins the phrases on both sides.
    """
    count = deliverable["replication_count"]
    seeds = deliverable["certification_seeds"]
    text = f"{count} run{'' if count == 1 else 's'} of {seeds} seed{'' if seeds == 1 else 's'}"
    return text + ("; provisional" if deliverable["provisional"] else "")


def _format_deliverable(deliverable: dict[str, Any], *, primary: bool) -> str:
    """One published deliverable with its certification, gate, replication and headline."""
    status = "certified" if deliverable["certified"] else "not certified"
    if deliverable["replicated"]:
        status = "replicated"
    if primary:
        status += ", primary"
    details = [
        status,
        f"gate {deliverable['gate_kind'] or 'not recorded'}",
        _format_replication(deliverable),
        *(_format_headline_metric(metric) for metric in deliverable["headline"]),
    ]
    behavior = deliverable["recipe"] or deliverable["id"]
    return f"{deliverable['label']} — {behavior} ({'; '.join(details)})"


def _format_advancement_gate(gate: dict[str, Any]) -> str:
    # A none/v1 stage is a recorded NON-ADVANCING pilot: it has no criteria
    # to list, and rendering the episode/consecutive defaults below would
    # dress the placeholder up as a permissive gate.  Say what it is, and —
    # when the stage vocabulary knows its measured successor (recover →
    # recover_quality/v1) — what it is waiting on.
    if gate.get("gate_kind") == "none/v1":
        text = "non-advancing pilot (gate_kind none/v1); never advances"
        if gate.get("pending_gate_kind"):
            text += f"; gate {gate['pending_gate_kind']} pending calibration (P5)"
        return text
    # A recover_quality/v1 verdict is produced once, post-stage, from the
    # frozen gate_resolution.json (curriculum/gate_resolver) -- the
    # in-training scheduler refuses the kind outright -- so the generic
    # consecutive-passes tail below would publish hysteresis that never
    # applies to it. Render the frozen criteria and say where the verdict
    # comes from.
    if gate.get("gate_kind") == "recover_quality/v1":
        recovery_criteria = [f"recovery success LCB95 ≥ {gate['min_recovery_success_lcb']:g}"]
        if gate.get("min_paired_success_delta_lcb") is not None:
            recovery_criteria.append(
                f"paired Δ vs each required frozen null LCB95 ≥ {gate['min_paired_success_delta_lcb']:g}"
            )
        recovery_criteria.extend(
            [
                f"re-entry ≤ {gate['recovery_t_recover_steps']:g} steps + {gate['recovery_dwell_steps']:g}-step dwell",
                f"≥ {gate['min_eval_episodes']} episodes/evaluation",
                "handoff chosen by the gated statistic on a separate selection panel",
                "verdict from the frozen gate_resolution.json (post-stage; fail-closed when absent or stale)",
            ]
        )
        return "; ".join(recovery_criteria)
    # A hold_quality/v2 verdict is produced once, post-stage, from the
    # floor-truth hold_gate_report.json rolled on the handoff pair at the
    # certification panel seeds (D-D23); the in-training manager refuses the
    # kind outright, so the consecutive-passes tail is not rendered. Every
    # declared per-episode criterion is listed under its key, because the
    # keys are what the TOML and the report name; both rails are rendered as
    # "reward rail" so the generic path's "reward ≥ " stays unique to it.
    if gate.get("gate_kind") == "hold_quality/v2":
        stance_criteria = [
            f"clean hold episodes LCB95 ≥ {gate['min_clean_hold_lcb']:g} over ≥ {gate['min_eval_episodes']} "
            f"episodes (settle {gate['settle_steps']:g} steps)"
        ]
        per_episode = [
            f"{key} {'≥' if key.startswith('min_') else '≤'} {gate[key]:g}"
            for key in EPISODE_CRITERION_KEYS
            if gate.get(key) is not None
        ]
        stance_criteria.append("an episode is clean when it reaches the horizon with " + ", ".join(per_episode))
        if gate.get("min_full_horizon_fraction") is not None:
            stance_criteria.append(f"full-horizon episodes ≥ {_format_percent(gate['min_full_horizon_fraction'])}")
        if gate.get("max_hop_or_fall_episodes") is not None:
            stance_criteria.append(f"hop-or-fall episodes ≤ {gate['max_hop_or_fall_episodes']:g}")
        if gate["min_avg_reward"] is not None:
            stance_criteria.append(f"reward rail ≥ {gate['min_avg_reward']:g}")
        if gate.get("min_avg_reward_statue_ratio") is not None:
            stance_criteria.append(f"reward rail ≥ {gate['min_avg_reward_statue_ratio']:g} × the statue's")
        stance_criteria.append(
            "verdict from the floor-truth hold_gate_report.json on the handoff pair (post-stage; fail-closed "
            "when absent)"
        )
        return "; ".join(stance_criteria)
    # A hold_quality_heading/v1 verdict (the six-heading certificate, D-D32)
    # is produced once, post-stage, from hold_heading_report.json: the v2
    # criteria at every heading of the fixed whole-scene grid, each heading's
    # full v2 decision, and the bound on seeds clean at every heading -- so
    # min_eval_episodes and min_clean_hold_lcb read as both the per-heading
    # and the grouped panel. No consecutive-passes tail, as for v2.
    if gate.get("gate_kind") == "hold_quality_heading/v1":
        heading_criteria = [
            f"seeds clean at all six headings (whole scene turned -90, -45, 0, 45, 90, 180°) LCB95 ≥ "
            f"{gate['min_clean_hold_lcb']:g} over ≥ {gate['min_eval_episodes']} seeds (settle "
            f"{gate['settle_steps']:g} steps)",
            f"at every heading, clean hold episodes LCB95 ≥ {gate['min_clean_hold_lcb']:g} over the same seeds",
        ]
        per_episode = [
            f"{key} {'≥' if key.startswith('min_') else '≤'} {gate[key]:g}"
            for key in EPISODE_CRITERION_KEYS
            if gate.get(key) is not None
        ]
        heading_criteria.append("an episode is clean when it reaches the horizon with " + ", ".join(per_episode))
        if gate.get("min_full_horizon_fraction") is not None:
            heading_criteria.append(
                f"full-horizon episodes ≥ {_format_percent(gate['min_full_horizon_fraction'])} at every heading"
            )
        if gate.get("max_hop_or_fall_episodes") is not None:
            heading_criteria.append(f"hop-or-fall episodes ≤ {gate['max_hop_or_fall_episodes']:g} at every heading")
        if gate["min_avg_reward"] is not None:
            heading_criteria.append(f"reward rail ≥ {gate['min_avg_reward']:g} at every heading")
        if gate.get("min_avg_reward_statue_ratio") is not None:
            heading_criteria.append(
                f"reward rail ≥ {gate['min_avg_reward_statue_ratio']:g} × the statue's at the same heading"
            )
        heading_criteria.append(
            "handoff chosen by the gated statistic on a separate selection grid; "
            "verdict from the six-heading hold_heading_report.json on that pair (post-stage; fail-closed "
            "when absent, never the yaw-zero panel)"
        )
        return "; ".join(heading_criteria)
    # A command_tracking/v1 verdict (D-D61) is produced once, post-stage, from
    # command_tracking_report.json: the stage's command panel rolled on the
    # handoff its gated statistic chose; the in-training manager refuses the
    # kind, so no consecutive-passes tail, as for the hold kinds.
    if gate.get("gate_kind") == COMMAND_TRACKING_GATE_KIND:
        return _format_command_tracking_gate(gate)
    criteria: list[str] = []
    if gate["min_avg_reward"] is not None:
        criteria.append(f"reward ≥ {gate['min_avg_reward']:g}")
    if gate["min_avg_episode_length"] is not None:
        criteria.append(f"episode length ≥ {gate['min_avg_episode_length']:g}")
    if gate["min_avg_forward_velocity"] is not None:
        criteria.append(f"avg. velocity ≥ {gate['min_avg_forward_velocity']:g} m/s")
    if gate.get("min_full_horizon_fraction") is not None:
        criteria.append(f"full-horizon episodes ≥ {_format_percent(gate['min_full_horizon_fraction'])}")
    if gate.get("max_unsupported_duty") is not None:
        criteria.append(f"unsupported duty ≤ {gate['max_unsupported_duty']:g}")
    if gate.get("max_unsupported_duty_ucb") is not None:
        criteria.append(f"unsupported duty 95% upper bound ≤ {gate['max_unsupported_duty_ucb']:g}")
    criteria.append(f"≥ {gate['min_eval_episodes']} episodes/evaluation")
    criteria.append(f"{gate['required_consecutive']} consecutive passes")
    return "; ".join(criteria)


def _format_command_tracking_gate(gate: dict[str, Any]) -> str:
    """The ``command_tracking/v1`` criteria as the catalog renders them: the profile's families, the gait clause, the source."""
    if gate.get("profile") == FOLLOW_PROFILE:
        criteria = [
            f"command-following episodes success LCB95 ≥ {gate['min_follow_success_lcb']:g} and survival LCB95 ≥ "
            f"{gate['min_follow_survival_lcb']:g} over ≥ {gate['min_follow_episodes']:g} episodes of ≥ "
            f"{gate['min_follow_horizon_s']:g} s",
            "an episode succeeds when it survives, stays in tolerance on ≥ "
            f"{_format_percent(gate['min_follow_tracking_fraction'])} of its steps, settles ≥ "
            f"{_format_percent(gate['min_follow_event_settle_fraction'])} of its commands, ≥ "
            f"{_format_percent(gate['min_follow_stop_settle_fraction'])} of its stops and ≥ "
            f"{_format_percent(gate['min_follow_turn_settle_fraction'])} of its turns (each where the schedule draws "
            "them) and passes the gait clause",
            f"≥ {gate['min_follow_command_episodes']:g} episodes exposed to each of stops and turns",
        ]
        if gate.get("min_follow_course_fraction") is not None:
            criteria.append(
                f"course ≥ {_format_percent(gate['min_follow_course_fraction'])} of "
                f"{gate['follow_course_distance_m']:g} m"
            )
        if gate.get("min_follow_reference_delta_lcb") is not None:
            criteria.append(f"paired Δ success vs the parent policy LCB95 ≥ {gate['min_follow_reference_delta_lcb']:g}")
    else:
        criteria = [
            f"cruise episodes (a non-zero reset command) success LCB95 ≥ {gate['min_cruise_success_lcb']:g} and "
            f"survival LCB95 ≥ {gate['min_cruise_survival_lcb']:g} over ≥ {gate['min_cruise_episodes']:g} episodes",
            "a cruise episode succeeds when it reaches the horizon, settles its initial heading within 1 s + "
            "|error| / yaw_rate_max + the stage's tracking window ([commands] tracking_window_s, decision D-D64) "
            "and holds it 1 s, stays in tolerance on ≥ "
            f"{_format_percent(gate['min_cruise_tracking_fraction'])} of its steps after the settle (its velocity "
            "and yaw-rate errors read on that window's means), makes ≥ "
            f"{gate['min_cruise_speed_ratio']:g} × the commanded speed along the heading after 2 s and passes the "
            "gait clause",
            f"stand episodes (an exactly zero command) over ≥ {gate['min_stand_episodes']:g}: ≥ "
            f"{_format_percent(gate['min_stand_success_fraction'])} hold the stop (it settles, and holds on ≥ "
            f"{_format_percent(gate['min_stand_hold_fraction'])} of the steps after 1 s) and ≤ "
            f"{gate['max_stand_falls']:g} fall",
        ]
        if gate.get("max_stand_displacement_m") is not None:
            criteria.append(f"stand displacement after 1 s ≤ {gate['max_stand_displacement_m']:g} m")
        if gate.get("min_stand_all_limb_support_fraction") is not None:
            criteria.append(
                f"all feet supporting after 1 s on ≥ {_format_percent(gate['min_stand_all_limb_support_fraction'])} "
                "of stand steps"
            )
        if gate.get("max_stand_touchdown_rate") is not None:
            criteria.append(f"stand touchdowns after 1 s ≤ {gate['max_stand_touchdown_rate']:g} per foot per second")
    bars = [
        f"{key} {'≥' if direction == 'min' else '≤'} {gate[key]:g}"
        for key, _, direction in GAIT_CRITERIA
        if gate.get(key) is not None
    ]
    criteria.append(f"gait clause ({GAIT_LIMBS_KEY} {gate.get(GAIT_LIMBS_KEY)}): " + ", ".join(bars))
    overrides = [f"{key} {gate[key]:g}" for key, _ in TOLERANCE_OVERRIDE_KEYS if gate.get(key) is not None]
    if overrides:
        criteria.append("tolerances overridden for the gate: " + ", ".join(overrides))
    criteria.append(
        "handoff chosen by the gated statistic on a separate selection panel; verdict from "
        "command_tracking_report.json on that pair (post-stage; fail-closed when absent)"
    )
    return "; ".join(criteria)


def _page_link(path: str, page_dir: str) -> str:
    """A repository-relative path as a link from a page in ``page_dir`` (``"."`` is the root)."""
    return posixpath.relpath(path, page_dir)


def render_readme_species_summary(catalog: dict[str, Any]) -> str:
    """Render the root README's model table: one row per model, linking its full entry.

    Each row carries the model's one explicit ``<a id>`` anchor,
    ``<species>-<embodiment>`` (decision D-D33 dropped the alias anchors), as
    its catalog entry does.
    """
    lines = [
        "<!-- Generated by `python -m environments.shared.species_catalog` from `configs/species_manifest.toml`",
        "and the executable environments. Regenerate this block after changing a model. -->",
        "",
        "| Model | Gait | Observations | Actions | Details |",
        "|---|---|---:|---:|---|",
    ]
    catalog_page = DEFAULT_CATALOG_PAGE_PATH.relative_to(REPOSITORY_ROOT).as_posix()
    for model in catalog["models"]:
        anchor = _anchor(model)
        page = SITE_MODEL_PAGE_URL.format(species=model["species"], embodiment=model["embodiment"])
        environment = model["environment"]
        lines.append(
            f'| <a id="{anchor}"></a>[{model["display_name"]}]({page}) | {model["gait"]} | '
            f"{environment['observation_dim']} | {environment['action_dim']} | "
            f"[README]({_species_readme(model)}) · [Stages]({catalog_page}#{anchor}) |"
        )
    lines += [
        "",
        f"The [species catalog]({catalog_page}) lists each model's training budgets, pass criteria and run summaries.",
    ]
    return "\n".join(lines)


def render_readme_species(catalog: dict[str, Any], *, page_dir: str = ".") -> str:
    """Render every model's full catalog entry: specifications, current stages, success semantics.

    The SPECIES block of docs/SPECIES_CATALOG.md (the root README's until
    cleanup CU-17).  ``page_dir`` is the directory of the page that embeds the
    block; its links are written relative to it.
    """
    lines = [
        "The active-species tables are generated from `configs/species_manifest.toml`, the layered plant contract,",
        "the executable Gymnasium environments, compiled MJCF models, and current stage TOML files. The budgets and",
        "gates shown are for the Stable-Baselines3 curriculum path. Do not edit the generated block by hand.",
    ]
    for entry in catalog["models"]:
        environment = entry["environment"]
        model = entry["model"]
        plant = model["plant_contract"]
        lines.extend(
            [
                "",
                f'<a id="{_anchor(entry)}"></a>',
                "",
                f"### {entry['display_name']}",
                "",
                f"{entry['tagline']}. **Specialty:** {entry['specialty']}.",
                "",
                "| Generated specification | Value |",
                "|---|---|",
                f"| Observation dimension | {environment['observation_dim']} |",
                f"| Action dimension / actuators | {environment['action_dim']} |",
                f"| Generalized coordinates / velocities | nq={model['nq']}, nv={model['nv']} |",
                f"| Compiled dynamic model mass | {model['dynamic_mass_kg']:.1f} kg |",
                "| Plant contract revisions | "
                f"policy r{plant['policy_interface']['revision']}; "
                f"physics r{plant['physics']['revision']}; visual r{plant['visual']['revision']} "
                f"([details]({_page_link('docs/PLANT_CONTRACT.md', page_dir)})) |",
                f"| Model | `{model['path']}` |",
                "",
                "| Current stage | Recipe | Warm-start from | Objective | SB3 configured budget | "
                "SB3 early-advancement gate |",
                "|---|---|---|---|---:|---:|",
            ]
        )
        stage_headings = {stage["id"]: _stage_heading(stage) for stage in entry["stages"]}
        for stage in entry["stages"]:
            # The row label is the stage's canonical reference: the legacy
            # number where one exists, the semantic id (recover) where none
            # does — the manifest is the authority, and no "1b" is invented.
            # The recipe column says which behavior the node belongs to and
            # whether its checkpoint is a published deliverable; the
            # warm-start column names the parent row by ITS label, so an
            # edge reads as the table reads.
            lines.append(
                f"| {stage_headings[stage['id']]} | {_format_recipe(stage)} | "
                f"{_format_warm_start(stage, stage_headings)} | {stage['description']} | "
                f"{_format_millions(stage['timesteps'])} | "
                f"{_format_advancement_gate(stage['advancement_gate'])} |"
            )
        lines.extend(["", "**Backend-specific success semantics:**"])
        for metric in entry["success_metrics"]:
            scopes = " / ".join(
                _format_backend(backend).replace(" (version not recorded)", "") for backend in metric["backends"]
            )
            lines.append(f"- **{scopes} — {metric['label']}:** {metric['definition']}")
        lines.extend(["", "**Per-deliverable success semantics:**"])
        for metric in entry["deliverable_metrics"]:
            scopes = " / ".join(
                _format_backend(backend).replace(" (version not recorded)", "") for backend in metric["backends"]
            )
            lines.append(
                f"- **{metric['deliverable']} ({stage_headings[metric['stage_id']]}) · {scopes} — "
                f"{metric['label']}:** {metric['definition']}"
            )
        lines.extend(["", f"[Full documentation →]({_page_link(_species_readme(entry), page_dir)})"])
    return "\n".join(lines)


def render_readme_results(catalog: dict[str, Any], *, page_dir: str = ".") -> str:
    """Render provenance-labelled historical experiment summaries.

    The RESULTS block of docs/SPECIES_CATALOG.md (the root README's until
    cleanup CU-17); ``page_dir`` as in :func:`render_readme_species`.  Decision
    D-A10's golden pins this rendering byte for byte.
    """
    lines = [
        "The summaries below are historical experiment records generated from the versioned JSON files under",
        "`results/`. They are not evidence for the current model revision unless provenance is marked both current",
        "and verified. Current stage budgets may therefore differ from the steps reported here.",
    ]
    for model in catalog["models"]:
        for result in model["historical_results"]:
            provenance = result["provenance"]
            result_metric = _success_metric_for_backend(model, result["backend"])
            lines.extend(
                [
                    "",
                    f"### {model['display_name']} ({result['algorithm'].upper()} · "
                    f"{_format_backend(result['backend']).replace(' (version not recorded)', '')}) — {result['date']}",
                    "",
                    f"**Provenance:** {provenance['model_revision_status'].title()} model; "
                    f"{provenance['verification_status']}; "
                    f"{_format_evaluation_episodes(provenance['evaluation_episodes'])}; "
                    f"{_format_backend(result['backend'], result['backend_version'])}. "
                    f"**Run total:** {_format_millions(result['total_timesteps'])} steps; "
                    f"{result['total_training_time'] or 'time not recorded'}. "
                    f"[Source summary]({_page_link(result['summary_path'], page_dir)}).",
                    "",
                    "| Stage | Peak training eval reward | Selected reward | Final forward velocity | Final course completions / eligible starts | Trained steps | Stage gate passed |",
                    "|---|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for stage in result["stages"]:
                lines.append(
                    f"| {stage['label']} — {stage_display_name(stage['label'], str(stage['name']))} | "
                    f"{_format_number(stage['best_eval_reward'])} | "
                    f"{_format_number(stage['selected_model_reward'])} | "
                    f"{_format_number(stage['avg_forward_vel'], suffix=' m/s')} | "
                    f"{_format_course(stage)} | "
                    f"{_format_millions(stage['timesteps'])} | {_format_verdict(stage)} |"
                )
            # Every published result certifies at least one deliverable (schema 5 alone is read; decision D-D63
            # retired the schema-2 ladder summaries, which published none and rendered no line here).
            lines.extend(
                [
                    "",
                    "**Deliverables:** "
                    + " · ".join(
                        _format_deliverable(
                            deliverable, primary=deliverable["stage_key"] == result["primary_deliverable"]
                        )
                        for deliverable in result["deliverables"]
                    ),
                ]
            )
            lines.extend(
                [
                    "",
                    f"**Current {_format_backend(result['backend']).replace(' (version not recorded)', '')} "
                    "catalog definition for this task label:** "
                    f"{result_metric['definition']}",
                ]
            )
    if not any(model["historical_results"] for model in catalog["models"]):
        # Decision D-D59 deleted the four historical ladder summaries with
        # the hunt nodes their last stage trained; an empty block says so rather
        # than ending on a preamble with nothing under it.
        lines.extend(["", "No result summary is published under `results/` at present."])
    return "\n".join(lines)


def render_readme_notebooks(catalog: dict[str, Any]) -> str:
    """Render the public notebook inventory."""
    lines = ["| Notebook | Description |", "|---|---|"]
    for notebook in catalog["notebooks"]:
        lines.append(f"| [`{notebook['path']}`]({notebook['path']}) | {notebook['description']} |")
    return "\n".join(lines)


def _replace_generated_block(source: str, block_name: str, content: str) -> str:
    begin, end = README_BLOCKS[block_name]
    if source.count(begin) != 1 or source.count(end) != 1:
        raise CatalogError(f"README must contain exactly one {block_name} generated block")
    before, remainder = source.split(begin, 1)
    _, after = remainder.split(end, 1)
    return f"{before}{begin}\n{content.rstrip()}\n{end}{after}"


def render_readme(source: str, catalog: dict[str, Any]) -> str:
    """Replace all generator-managed README sections deterministically."""
    rendered = source
    rendered = _replace_generated_block(rendered, "species", render_readme_species_summary(catalog))
    rendered = _replace_generated_block(rendered, "notebooks", render_readme_notebooks(catalog))
    return rendered


def render_catalog_page(catalog: dict[str, Any]) -> str:
    """Render docs/SPECIES_CATALOG.md whole: a short header, the SPECIES block and the RESULTS block."""
    species_begin, species_end = CATALOG_PAGE_BLOCKS["species"]
    results_begin, results_end = CATALOG_PAGE_BLOCKS["results"]
    lines = [
        "# Species catalog",
        "",
        "<!-- Written whole by `python -m environments.shared.species_catalog`, which CI runs with `--check`;",
        "do not edit by hand. -->",
        "",
        "This catalog lists registered training environments and their published run summaries. The",
        "[root README](../README.md#species) links to each entry and its model page on",
        "[mesozoiclabs.com](https://mesozoiclabs.com). For scripted swimming and tabletop arm trials, see the",
        "[marine animal examples](../README.md#marine-animal-examples).",
        "",
        "## Species",
        "",
        species_begin,
        render_readme_species(catalog, page_dir=CATALOG_PAGE_DIR).rstrip(),
        species_end,
        "",
        "## Training Results",
        "",
        results_begin,
        render_readme_results(catalog, page_dir=CATALOG_PAGE_DIR).rstrip(),
        results_end,
    ]
    return "\n".join(lines) + "\n"


def write_catalog(
    output_path: Path = DEFAULT_OUTPUT_PATH,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    readme_path: Path = DEFAULT_README_PATH,
    plant_manifest_path: Path = DEFAULT_PLANT_MANIFEST_PATH,
    catalog_page_path: Path = DEFAULT_CATALOG_PAGE_PATH,
) -> None:
    """Build and write the generated catalog JSON, the README blocks and the catalog page.

    All three are rendered, and the page's path is checked, before any of them is written.
    """
    catalog = build_catalog(manifest_path, plant_manifest_path)
    readme_source = readme_path.read_text(encoding="utf-8")
    rendered_readme = render_readme(readme_source, catalog)
    rendered_page = render_catalog_page(catalog)
    if catalog_page_path.is_dir() or not catalog_page_path.parent.is_dir():
        raise CatalogError(f"cannot write the species catalog page: {catalog_page_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(render_catalog_json(catalog), encoding="utf-8")
    readme_path.write_text(rendered_readme, encoding="utf-8")
    catalog_page_path.write_text(rendered_page, encoding="utf-8")


def check_catalog(
    output_path: Path = DEFAULT_OUTPUT_PATH,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    readme_path: Path = DEFAULT_README_PATH,
    plant_manifest_path: Path = DEFAULT_PLANT_MANIFEST_PATH,
    catalog_page_path: Path = DEFAULT_CATALOG_PAGE_PATH,
) -> None:
    """Raise when committed catalog outputs are missing or stale."""
    catalog = build_catalog(manifest_path, plant_manifest_path)
    expected = render_catalog_json(catalog)
    if not output_path.exists():
        raise CatalogError(f"generated catalog is missing: {output_path.relative_to(REPOSITORY_ROOT)}")
    actual = output_path.read_text(encoding="utf-8")
    if actual != expected:
        raise CatalogError(
            "generated species catalog is stale; run "
            "`python -m environments.shared.species_catalog` and commit the result"
        )
    readme_source = readme_path.read_text(encoding="utf-8")
    if render_readme(readme_source, catalog) != readme_source:
        raise CatalogError(
            "generated README species data is stale; run "
            "`python -m environments.shared.species_catalog` and commit the result"
        )
    if not catalog_page_path.is_file():
        raise CatalogError(f"generated species catalog page is missing: {catalog_page_path}")
    if catalog_page_path.read_text(encoding="utf-8") != render_catalog_page(catalog):
        raise CatalogError(
            "generated species catalog page is stale; run "
            "`python -m environments.shared.species_catalog` and commit the result"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--plant-manifest", type=Path, default=DEFAULT_PLANT_MANIFEST_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--readme", type=Path, default=DEFAULT_README_PATH)
    parser.add_argument(
        "--catalog-page",
        type=Path,
        default=DEFAULT_CATALOG_PAGE_PATH,
        help="Where the species catalog page is written or checked; its links are written for docs/ "
        "(CATALOG_PAGE_DIR), so a page elsewhere serves checks and tests only",
    )
    parser.add_argument("--check", action="store_true", help="Fail instead of writing when generated data is stale")
    args = parser.parse_args(argv)

    try:
        if args.check:
            check_catalog(args.output, args.manifest, args.readme, args.plant_manifest, args.catalog_page)
            print(f"Species catalog is current: {args.output}, {args.readme} and {args.catalog_page}")
        else:
            write_catalog(args.output, args.manifest, args.readme, args.plant_manifest, args.catalog_page)
            print(f"Wrote species catalog: {args.output}, {args.readme} and {args.catalog_page}")
    except CatalogError as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Tests for the generated public species catalog."""

from __future__ import annotations

import ast
import json
import posixpath
import re
import tomllib
from copy import deepcopy
from pathlib import Path
from typing import Any, cast

import pytest

from environments.shared.config import load_stage_config
from environments.shared.curriculum.gate_schema import GATE_KINDS
from environments.shared.curriculum.stance_gate_v2 import EPISODE_CRITERION_KEYS
from environments.shared.model_id import ModelId
from environments.shared.result_schema import certified_deliverables
from environments.shared.species_catalog import (
    _COMMAND_TRACKING_EXPORTED_KEYS,
    _HEADLINE_BY_GATE_KIND,
    _STANCE_V2_EXPORTED_KEYS,
    CATALOG_PAGE_DIR,
    DEFAULT_CATALOG_PAGE_PATH,
    DEFAULT_MANIFEST_PATH,
    DEFAULT_OUTPUT_PATH,
    DEFAULT_PLANT_MANIFEST_PATH,
    DEFAULT_README_PATH,
    DEFAULT_STAGE_THRESHOLD,
    REPOSITORY_ROOT,
    CatalogError,
    _build_deliverable_metrics,
    _build_result,
    _build_stages,
    _deliverable_headline,
    _format_deliverable,
    _format_verdict,
    _max_reported_velocity,
    _validate_result_summary,
    build_catalog,
    check_catalog,
    current_certification_seeds,
    current_gate_kinds,
    main,
    render_catalog_json,
    render_catalog_page,
    render_readme_results,
    render_readme_species,
    render_readme_species_summary,
)
from environments.shared.species_names import model_ids
from environments.shared.stage_manifest import load_stage_manifest, resolve_stage_key

from .notebook_cells import cell_sources, code_cell_sources

VELOCIRAPTOR_MONGOLIENSIS = ModelId("velociraptor_mongoliensis", "anatomical")
ALLOSAURUS_FRAGILIS = ModelId("allosaurus_fragilis", "anatomical")
TYRANNOSAURUS_REX = ModelId("tyrannosaurus_rex", "anatomical")
BRACHIOSAURUS_ALTITHORAX = ModelId("brachiosaurus_altithorax", "anatomical")
DIBOTHROSUCHUS_ELAPHROS = ModelId("dibothrosuchus_elaphros", "anatomical")
COMPSOGNATHUS_LONGIPES = ModelId("compsognathus_longipes", "anatomical")
COMPSOGNATHUS_LONGIPES_ROBOT = ModelId("compsognathus_longipes", "robot")
TRICERATOPS_HORRIDUS = ModelId("triceratops_horridus", "anatomical")
TRICERATOPS_HORRIDUS_ROBOT = ModelId("triceratops_horridus", "robot")
MODEL_IDS = (
    VELOCIRAPTOR_MONGOLIENSIS,
    TYRANNOSAURUS_REX,
    BRACHIOSAURUS_ALTITHORAX,
    DIBOTHROSUCHUS_ELAPHROS,
    COMPSOGNATHUS_LONGIPES,
    COMPSOGNATHUS_LONGIPES_ROBOT,
    ALLOSAURUS_FRAGILIS,
    TRICERATOPS_HORRIDUS,
    TRICERATOPS_HORRIDUS_ROBOT,
)


def _models(catalog: dict[str, Any]) -> dict[ModelId, dict[str, Any]]:
    """The catalog's model rows keyed by model (decision D-D33: a row names its species and embodiment)."""
    return {ModelId.from_record(entry): entry for entry in catalog["models"]}


def test_catalog_derives_current_model_and_stage_facts() -> None:
    """Pins the catalog schema and the per-species model/stage facts.

    Re-pinned 3 -> 4 on 2026-09-12 (decision D-A8): stage rows carry the
    recipe DAG and result rows publish per-deliverable certification, and
    the website adapter guards on this number, so the bump is the contract.
    Re-pinned 4 -> 5 on 2026-10-11 (decision D-D33): the rows are the models,
    each naming its species and embodiment.
    """
    catalog = build_catalog()
    assert catalog["schema_version"] == 5
    models = _models(catalog)

    assert {
        model_id: (
            entry["environment"]["observation_dim"],
            entry["environment"]["action_dim"],
            entry["model"]["nq"],
            entry["model"]["nv"],
            entry["model"]["nu"],
            entry["model"]["dynamic_mass_kg"],
        )
        for model_id, entry in models.items()
    } == {
        # Observation widths carry the Phase C 3-dim command segment
        # (BEHAVIOR_RECIPES_PLAN §4.6): 67/61/83/77/53/43 -> 70/64/86/80/56/46.
        # The heading-free observation (plant_versions note 18) replaced the
        # trex's and the anatomical compsognathus's 4-wide quaternion with
        # 3-wide projected gravity: 64/56 -> 63/55 (the velociraptor's 70 -> 69,
        # note 21).  The velociraptor's life-size plant (note 22, the
        # maintainer's decision of 2026-11-08): 23 hinges, 17 servos, six
        # per-site foot channels, 15 kg (r4: 69, 22, 31, 30, 22, 13.5).
        # The target-free revision dropped the 4 target channels from all
        # seven and made the brachiosaurus, the dibothrosuchus and the robot
        # heading-free too: 45/71/63/86/80/55/46 -> 41/67/59/81/75/51/41; the
        # T-Rex's bite box (0.2 kg) and the dibothrosuchus's snap box
        # (0.02 kg) left with it (85.72 -> 85.52, 8.65 -> 8.63 kg).
        ALLOSAURUS_FRAGILIS: (41, 10, 19, 18, 10, 1482.2),
        VELOCIRAPTOR_MONGOLIENSIS: (67, 17, 30, 29, 17, 15.0),
        TYRANNOSAURUS_REX: (59, 15, 28, 27, 15, 85.52),
        BRACHIOSAURUS_ALTITHORAX: (81, 30, 38, 37, 30, 175.3),
        DIBOTHROSUCHUS_ELAPHROS: (75, 27, 35, 34, 27, 8.63),
        COMPSOGNATHUS_LONGIPES: (51, 14, 24, 23, 14, 1.0),
        COMPSOGNATHUS_LONGIPES_ROBOT: (41, 12, 19, 18, 12, 1.5856),
        TRICERATOPS_HORRIDUS: (71, 26, 33, 32, 26, 5936.0),
        # The 60 cm robot keeps the fixed facial masses outside the observed hinges and leg actions.
        TRICERATOPS_HORRIDUS_ROBOT: (59, 12, 27, 26, 12, 15.5),
    }

    assert [stage["timesteps"] for stage in models[VELOCIRAPTOR_MONGOLIENSIS]["stages"]] == [
        11_000_000,
        8_000_000,
    ]
    # Every model's hold stage is 11M (2026-11-26). The trex 1a hold-gated
    # stage outgrew its 6M budget first -- run 20260802_203215's best
    # evaluation was its last, at 6.0M of 6M. Raised 10M -> 11M on main
    # (08a66b3) for the seeded replicate campaign, then 11M -> 12M on main
    # (3261967b), when the velociraptor hold stage also went 6M -> 12M
    # (cdffea89). Both returned to 11M so that a T. rex hold stage at the
    # 40-episode, 50,000-step evaluation cadence trains, judges and publishes
    # inside one ~24 h Colab session; the allosaurus (3M), brachiosaurus (6M)
    # and dibothrosuchus (6M) hold stages rose to it so that every hold stage
    # shares one budget.
    #
    # Three rows in MANIFEST order: the recover stage (3M, recover.toml)
    # sits between hold and locomote, labelled by its semantic id — it
    # has no legacy number and none is invented for it. The bite hunt
    # (legacy 3) left with decision D-D59.
    assert [stage["timesteps"] for stage in models[TYRANNOSAURUS_REX]["stages"]] == [
        11_000_000,
        3_000_000,
        8_000_000,
    ]
    assert [
        (stage["id"], stage["number"], stage["label"], stage["position"])
        for stage in models[TYRANNOSAURUS_REX]["stages"]
    ] == [
        ("hold", 1, "1", 1),
        ("recover", None, "recover", 2),
        ("locomote", 2, "2", 3),
    ]
    # The recipe DAG the committed v2 manifest declares (plan §4.1): every
    # node a deliverable, recover and locomote both rooted on hold, each
    # node labelled by its own id since decision D-D82 ("hold", as "stance"
    # was since D-D38; "recover", the label of D-D35; "locomote").
    assert [
        (stage["id"], stage["deliverable"], stage["warm_start_from"], stage["recipe"])
        for stage in models[TYRANNOSAURUS_REX]["stages"]
    ] == [
        ("hold", True, None, "hold"),
        ("recover", True, "hold", "recover"),
        ("locomote", True, "hold", "locomote"),
    ]
    for model_id in (VELOCIRAPTOR_MONGOLIENSIS, BRACHIOSAURUS_ALTITHORAX, DIBOTHROSUCHUS_ELAPHROS):
        assert [stage["deliverable"] for stage in models[model_id]["stages"]] == [True, True]
        assert [stage["warm_start_from"] for stage in models[model_id]["stages"]] == [None, "hold"]
        assert [stage["recipe"] for stage in models[model_id]["stages"]] == ["hold", "locomote"]
    assert [stage["timesteps"] for stage in models[BRACHIOSAURUS_ALTITHORAX]["stages"]] == [
        11_000_000,
        16_000_000,
    ]
    assert [stage["timesteps"] for stage in models[DIBOTHROSUCHUS_ELAPHROS]["stages"]] == [
        11_000_000,
        12_000_000,
    ]


def test_catalog_publishes_layered_plant_contract() -> None:
    """Re-pinned plant-manifest/v1 -> v2 on 2026-10-11 (decision D-D33): plants are keyed by species and
    embodiment."""
    catalog = build_catalog()

    assert catalog["plant_manifest"] == {
        "path": "configs/plant_manifest.generated.json",
        "schema": "mesozoic.plant-manifest/v2",
        "fingerprint_tool_version": 2,
        "generated_with": {"mujoco": "3.10.0", "float_significant_digits": 12},
    }
    # Two schemas since the target-free revision: every biped on one heading-free layout rooted at the pelvis,
    # every quadruped on one rooted at the torso.
    expected_observation_schemas = {
        ALLOSAURUS_FRAGILIS: "bipedal-heading-free/v1",
        VELOCIRAPTOR_MONGOLIENSIS: "bipedal-heading-free/v1",
        TYRANNOSAURUS_REX: "bipedal-heading-free/v1",
        BRACHIOSAURUS_ALTITHORAX: "quadrupedal-heading-free/v1",
        DIBOTHROSUCHUS_ELAPHROS: "quadrupedal-heading-free/v1",
        COMPSOGNATHUS_LONGIPES: "bipedal-heading-free/v1",
        COMPSOGNATHUS_LONGIPES_ROBOT: "bipedal-heading-free/v1",
        TRICERATOPS_HORRIDUS: "quadrupedal-heading-free/v1",
        TRICERATOPS_HORRIDUS_ROBOT: "quadrupedal-heading-free/v1",
    }
    # The T-Rex is at physics r5 for the theropod stance correction: the home
    # keyframe moved off a near-straight knee onto a 135 deg one and the leg
    # ctrlranges were re-centred on it, so both the compiled dynamics and the
    # control interface changed. Its visual revision is deliberately NOT bumped
    # -- the visual layer fingerprints geom/site/material/camera definitions,
    # all of which are body-local and unchanged by a pose edit.
    #
    # The three home-keyframe-residual species then took one more policy bump
    # for the bounded reset height (plant_versions note 5); brachiosaurus does
    # not carry home_reset and so stayed at r3 for that one.
    # Ground settling at reset (note 6) then bumped ALL FOUR, brachiosaurus
    # included: settling applies to every species regardless of keyframe style.
    # Brachiosaurus then took a physics bump (leg servo kp doubled so the
    # animal can statically carry its own weight) and a policy bump (migrated
    # to the home-keyframe-residual mapping the other species use) for the
    # stance repair in plant_versions note 7, and one more bump of each for
    # the foot-sensor repair in note 8 (pad sites enlarged, meta sensors
    # appended, pad + meta summed per leg on both backends; the physics layer
    # fingerprints nsite/nsensor, so new sites move it even though dynamics
    # are unchanged).
    # The perturbation engine (note 11) bumped every policy revision once
    # more: reset/step learned to derive and apply push schedules, and the
    # interface hash covers reset's source through home_reset on all four
    # species. Physics and visual are untouched — no MJCF edit, and with
    # perturbation off (every stage but recover) the episode is
    # bit-identical to the previous plant.
    # Phase C (BEHAVIOR_RECIPES_PLAN §4.6, plant_versions note 12) bumped
    # every policy revision once more: the 3-dim command segment is appended
    # to all six observations. Physics and visual are again untouched.
    # T-Rex physics r8 (plant_versions note 13) re-sized the hip-roll servos
    # (kp 150 -> 600): PHYSICS only, policy and visual unchanged.
    # Velociraptor then took one bump of all three for its stance repair
    # (plant_versions note 14): springref at the standing pose, flat toes at
    # 0.5 mm contact, a gravity-preloaded home ctrl, and metatarsus + digit-4
    # touch sites and sensors summed into the foot observation (which made it
    # SB3-only).
    # The anatomical compsognathus then took one bump of all three (plant_versions
    # note 15): a one-density tail, a metatarsus capsule 4 mm short of the MTP and
    # digit II medial on both feet (physics, visual, and the regenerated home
    # preload), and the soft-cubic leg residual of CompsognathusLongipesAnatomicalEnv.
    # The robot is untouched.
    # T-Rex physics r9 (plant_versions note 16) switched the friction cone to
    # elliptic: PHYSICS only, policy and visual unchanged. Velociraptor r4,
    # brachiosaurus r5 and dibothrosuchus r2 (note 17) did the same.
    # The heading-free observation (note 18) bumped the T-Rex's and the
    # anatomical compsognathus's policy revisions once more (projected
    # gravity, heading-frame velocity, pelvis-frame target; the T-Rex SB3-only
    # with it): POLICY only, physics and visual unchanged, the robot untouched.
    # The binomial rename (plant_versions note 19, decision D-D33) bumped every
    # policy revision once more: the hashed methods' qualnames moved to the
    # species base classes. POLICY only, physics and visual unchanged.
    # T-Rex physics r10 (plant_versions note 20, decision D-D44) preloaded the
    # tail pitch springs: PHYSICS only, policy and visual unchanged.
    # Velociraptor heading-free observations (plant_versions note 21,
    # the maintainer's decision of 2026-11-06): POLICY only, physics and visual unchanged.
    # The velociraptor's life-size plant (note 22, the maintainer's decision of
    # 2026-11-08): PHYSICS, POLICY and VISUAL.
    # The reconstructed Compsognathus anatomy changes the hindlimb, foot
    # contacts, passive flexor and home preload: physics/visual r3, policy r6.
    # Brachiosaurus and dibothrosuchus declared SB3-only when the frozen MJX
    # interface core was removed (plant_versions note 23): POLICY only,
    # physics and visual unchanged.
    # The target-free revision (the prey, food and course targets out of every
    # scene, the hunt-only claw collision, bite box and snap box out of the
    # bodies, every observation heading-free) bumped all three on all seven.
    # The 60 cm Triceratops has revised mass and hardware placement. The fixed jaw and lids
    # change the policy's body inventory while preserving the observation and action widths.
    expected_policy_revisions = {
        ALLOSAURUS_FRAGILIS: 2,
        VELOCIRAPTOR_MONGOLIENSIS: 15,
        TYRANNOSAURUS_REX: 17,
        BRACHIOSAURUS_ALTITHORAX: 12,
        DIBOTHROSUCHUS_ELAPHROS: 11,
        COMPSOGNATHUS_LONGIPES: 7,
        COMPSOGNATHUS_LONGIPES_ROBOT: 4,
        TRICERATOPS_HORRIDUS: 1,
        TRICERATOPS_HORRIDUS_ROBOT: 2,
    }
    expected_physics_revisions = {
        ALLOSAURUS_FRAGILIS: 2,
        VELOCIRAPTOR_MONGOLIENSIS: 6,
        TYRANNOSAURUS_REX: 12,
        BRACHIOSAURUS_ALTITHORAX: 7,
        DIBOTHROSUCHUS_ELAPHROS: 4,
    }
    expected_visual_revisions = {
        ALLOSAURUS_FRAGILIS: 2,
        VELOCIRAPTOR_MONGOLIENSIS: 7,
        TYRANNOSAURUS_REX: 6,
        BRACHIOSAURUS_ALTITHORAX: 6,
        DIBOTHROSUCHUS_ELAPHROS: 4,
    }
    for revisions in (expected_physics_revisions, expected_visual_revisions):
        revisions.update(
            {
                COMPSOGNATHUS_LONGIPES: 4,
                COMPSOGNATHUS_LONGIPES_ROBOT: 2,
                TRICERATOPS_HORRIDUS: 1,
                TRICERATOPS_HORRIDUS_ROBOT: 2,
            }
        )
    # Every table pins every model (review M4): a new model fails here, naming the table.
    for name, table in (
        ("expected_policy_revisions", expected_policy_revisions),
        ("expected_observation_schemas", expected_observation_schemas),
        ("expected_physics_revisions", expected_physics_revisions),
        ("expected_visual_revisions", expected_visual_revisions),
    ):
        assert set(table) == set(_models(catalog)) == set(model_ids()), name
    digest_pattern = re.compile(r"sha256:[0-9a-f]{64}")
    for model_id, entry in _models(catalog).items():
        plant = entry["model"]["plant_contract"]
        assert digest_pattern.fullmatch(plant["bundle_sha256"])
        assert digest_pattern.fullmatch(plant["source_closure_sha256"])
        assert plant["policy_interface"]["revision"] == expected_policy_revisions[model_id]
        assert plant["policy_interface"]["observation_schema"] == expected_observation_schemas[model_id]
        assert plant["physics"]["revision"] == expected_physics_revisions[model_id]
        assert plant["visual"]["revision"] == expected_visual_revisions[model_id]
        for layer in ("policy_interface", "physics", "visual"):
            assert digest_pattern.fullmatch(plant[layer]["sha256"])


def test_catalog_keeps_current_configs_separate_from_historical_results(tmp_path: Path, monkeypatch: Any) -> None:
    """A published row reports the budget its run trained, never the stage's current one. Run on the historical
    fixture filed as a T-Rex summary, since ``results/`` holds none (decision D-D59)."""
    current_locomotion = next(stage for stage in _build_catalog_stages(TYRANNOSAURUS_REX) if stage["number"] == 2)
    summary = _tyrannosaurus_rex_historical_summary()
    summary["stages"]["2"]["timesteps"] = 7_999_488
    summary["total_timesteps"] = sum(stage["timesteps"] for stage in summary["stages"].values())
    result = _build_result_from(tmp_path, monkeypatch, summary)

    published_locomotion = next(stage for stage in result["stages"] if stage["number"] == 2)
    assert current_locomotion["timesteps"] == 8_000_000
    assert published_locomotion["timesteps"] == 7_999_488
    assert result["provenance"]["model_revision_status"] == "historical"
    assert result["provenance"]["verification_status"] == "unverified"


def test_catalog_uses_nullable_video_for_unpublished_stage() -> None:
    catalog = build_catalog()
    tyrannosaurus_rex = _models(catalog)[TYRANNOSAURUS_REX]
    assert [stage["id"] for stage in tyrannosaurus_rex["stages"] if stage["video"] is None] == ["recover"]


def test_catalog_labels_published_videos_with_artifact_provenance() -> None:
    catalog = build_catalog()
    videos = [stage["video"] for entry in catalog["models"] for stage in entry["stages"] if stage["video"] is not None]

    # Hold and locomote videos of the velociraptor, the T-Rex and the brachiosaurus; the two stage-3 hunt videos
    # left with decision D-D59.
    assert len(videos) == 6
    assert all(video["algorithm"] == "PPO" for video in videos)
    assert all(video["backend"] == "stable-baselines3" for video in videos)
    assert all(video["backend_version"] is None for video in videos)
    assert all(video["model_revision_status"] == "historical" for video in videos)
    assert all(video["verification_status"] == "unverified" for video in videos)


def _command_walk_gate(*, biped: bool, flight_cap: bool) -> dict[str, Any]:
    """A live locomote stage's exported gate (decisions D-D61 and D-D62): the shared keys, nulls for every kind it does
    not declare, the walk profile's PROVISIONAL_WALK_THRESHOLDS, the follow profile's keys null, and the animal's gait
    clause (the biped's six separators, its 0.05 flight cap below Froude 0.5; the quadruped's three floors and the
    optional lead-swap bar)."""
    from environments.shared.curriculum.command_tracking_gate import (
        PROVISIONAL_BIPED_FLIGHT_FRACTION,
        PROVISIONAL_BIPED_GAIT_THRESHOLDS,
        PROVISIONAL_QUADRUPED_GAIT_THRESHOLDS,
        PROVISIONAL_WALK_THRESHOLDS,
    )

    gait = dict(PROVISIONAL_BIPED_GAIT_THRESHOLDS if biped else PROVISIONAL_QUADRUPED_GAIT_THRESHOLDS)
    if biped and flight_cap:
        gait["max_flight_fraction"] = PROVISIONAL_BIPED_FLIGHT_FRACTION
    if not biped:
        gait["min_lead_swaps_per_stride"] = 1.0
    return (
        {
            "gate_kind": "command_tracking/v1",
            "pending_gate_kind": None,
            "min_avg_reward": None,
            "min_avg_episode_length": None,
            "min_avg_forward_velocity": None,
            "min_full_horizon_fraction": None,
            "max_unsupported_duty": None,
            "max_unsupported_duty_ucb": None,
            "min_recovery_success_lcb": None,
            "min_paired_success_delta_lcb": None,
            "recovery_t_recover_steps": None,
            "recovery_dwell_steps": None,
            "min_eval_episodes": DEFAULT_STAGE_THRESHOLD.min_eval_episodes,
            "required_consecutive": DEFAULT_STAGE_THRESHOLD.required_consecutive,
        }
        | {key: None for key in _COMMAND_TRACKING_EXPORTED_KEYS}
        | {"profile": "walk", **PROVISIONAL_WALK_THRESHOLDS, **gait}
    )


def test_catalog_exports_effective_early_advancement_gates() -> None:
    catalog = build_catalog()
    models = _models(catalog)

    # Stage-1 reward gates are COLLAPSE RAILS: 0.60 x each species' zero-action
    # statue standing reward at the 1a operating point (reset noise 0.05),
    # measured over 40 episodes with
    # environments/shared/scripts/stance_quality_baseline.py -- trex 3766.6
    # (physics r10 with the D-D27 hold task; 3756.8 on physics r8 and r9:
    # the settled width reference, the
    # load gate and the floor-impact, airborne and raw-command terms; 3766.1
    # under the r8 hold task: settled neck target, foot flatness and stance
    # width; 3495.2 on r7 with the 20260810 shaping pack:
    # tail_home_pose 0.25 at the settled-droop targets, action_saturation
    # 0.5, leg broad fraction 0.25; 3241.3 before the pack, 3270.3 at
    # tolerance 0.20, 3271.8 on the r6 plant), velociraptor 3241.7 (physics
    # r6, the target-free plant, whose hold stage pays no heading term; 3341.0 on
    # the life-size physics r5 with the neck home pose beside the tail, impact and
    # airborne terms; 3091.3 on r4 with the 2026-11-06 terms, 2843.0 on r4
    # before them, 2842.8 on r3 with its stance-quality terms, 1745.8 on the r2 plant),
    # brachiosaurus 1739.1 (on
    # the plant repaired by plant_versions notes 7-8; 1749.6 on physics r6, 1738.4 on r5),
    # dibothrosuchus 2499.2 (physics r4, the target-free plant, whose hold
    # stage pays no heading term; 2598.3 on r3, 2598.5 on physics r2); the elliptic
    # cone of note 17 moves none of the three rails.
    #
    # A rail sits BELOW its statue deliberately. Section 9 showed the statue
    # is the reward optimum -- it collects 97.0% of the theoretical maximum
    # while paying zero energy and smoothness cost -- so a threshold above it
    # is unreachable and one below it is clearable by a statue. The rail's
    # only job is to reject a policy that has discarded most of the available
    # return; what separates competent from passive is the episode-level
    # stance_success gate, which is not built yet.
    #
    # 0.60 rather than section 12's 0.89: the measured collapse bottomed at
    # 0.27 x statue, so 0.60 clears it by better than 2x, while 0.89 sat within
    # ~2.4% of a competent policy's estimated ceiling and risked rejecting the
    # very policy it was meant to admit. The previous values (trex 1840,
    # everyone else the 100.0 placeholder) were all cleared by their own
    # species' statue and certified nothing.
    stage_one_min_avg_reward = {
        # 0.60 x the statue's standing reward at leg_home_pose_weight 0.5.
        # Was briefly 2550 while that weight was 1.5 (statue 4250.4), reverted
        # with it in issue #491. The FRACTION is the invariant, not the reward.
        # Re-derived at tolerance 0.10 (statue 3241.3 -> rail 1940), then
        # again for the 20260810 shaping pack: statue 3495.2, x0.60 = 2097.1
        # -> 2100 nearest-10, for physics r8 with its hold task: statue
        # 3766.1, x0.60 = 2259.7 -> 2260, for the D-D27 follow-up: statue
        # 3756.8, x0.60 = 2254.1 -> 2250, and for physics r10 (D-D44): statue
        # 3766.6, x0.60 = 2260.0 -> 2260.
        TYRANNOSAURUS_REX: 2260.0,
        # 0.60 x 3241.7 = 1945.0 -> 1950 nearest-10 (physics r6; 2000 on r5's 3341.0, 1850 on r4's 3091.3, 1710 on
        # 2842.8 before the 2026-11-06 [env], 1050 on the r2 plant).
        VELOCIRAPTOR_MONGOLIENSIS: 1950.0,
        BRACHIOSAURUS_ALTITHORAX: 1050.0,
        # 0.60 x 2499.2 = 1499.5 -> 1500 nearest-10 (physics r4; 1560 on r3's 2598.5).
        DIBOTHROSUCHUS_ELAPHROS: 1500.0,
        TRICERATOPS_HORRIDUS: 900.0,
        # D40's 900, 0.60 x the statue's 1500.0 (physics r1; decision D52's rail).
        TRICERATOPS_HORRIDUS_ROBOT: 900.0,
    }

    # T-Rex 1a moved to hold_quality/v1 and then, with physics r8, to
    # hold_quality/v2 (D-D24; its six-heading certificate since D-D32 reads
    # the same block), and velociraptor 1a from reward_and_length/v1
    # to hold_quality/v2 with physics r3 (D-D25); neither kind consumes
    # min_avg_episode_length: min_full_horizon_fraction states section 12's
    # >= 95% requirement directly instead of encoding it as a step count. Their
    # min_avg_reward stays, demoted to a rail. The other two species are still
    # on reward_and_length/v1 pending their own hold calibration.
    stage_one_length = {
        TYRANNOSAURUS_REX: None,
        VELOCIRAPTOR_MONGOLIENSIS: None,
        BRACHIOSAURUS_ALTITHORAX: 950,
        DIBOTHROSUCHUS_ELAPHROS: 950,
        TRICERATOPS_HORRIDUS: None,
        TRICERATOPS_HORRIDUS_ROBOT: None,
    }
    # The hold bound's power is specified at n=40; the other species keep
    # the historical default.
    stage_one_eval_episodes = {
        TYRANNOSAURUS_REX: 40,
        VELOCIRAPTOR_MONGOLIENSIS: 40,
        BRACHIOSAURUS_ALTITHORAX: 10,
        DIBOTHROSUCHUS_ELAPHROS: 10,
        TRICERATOPS_HORRIDUS: 40,
        TRICERATOPS_HORRIDUS_ROBOT: 40,
    }
    # Reward-and-length hold stages have no contact quality criteria.
    stance_null: dict[str, float | None] = {
        "min_full_horizon_fraction": None,
        "max_unsupported_duty": None,
        "max_unsupported_duty_ucb": None,
    }
    # T-Rex 1a's hold_quality/v2 block (configs/tyrannosaurus_rex/anatomical/hold.toml, D-D24),
    # judged at six headings under hold_quality_heading/v1 since D-D32:
    # v1's duty pair exports null, and the v2 keys are exported beside the
    # shared ones on this stage alone, each declared value or null.
    tyrannosaurus_rex_stance_v2: dict[str, float | None] = {key: None for key in _STANCE_V2_EXPORTED_KEYS} | {
        "min_clean_stance_lcb": 0.80,
        "settle_steps": 200,
        "min_all_feet_support": 0.98,
        "max_touchdown_rate": 0.25,
        "max_window_displacement_m": 0.10,
        "min_foot_load_share": 0.40,
        "max_actuator_saturation_fraction": 0.10,
        "max_settle_airborne_substeps": 0,
        "max_window_airborne_substeps": 0,
        "max_settle_peak_floor_force_bw": 1.5,
        "min_foot_load_share_windowed": 0.35,
        "max_foot_contact_fraction": 0.02,
        "max_phantom_support_fraction": 0.05,
        "max_nonfoot_load_fraction": 0.02,
        "max_sole_tilt_deg": 2.0,
        "max_sole_corner_lift_m": 0.004,
        "min_sole_contacts": 1.5,
        "min_avg_reward_statue_ratio": 0.60,
        # The hold follow-up (D-D27): the settle re-seat, settle steps, turning and the hop-or-fall rail.
        "max_settle_stance_width_change_m": 0.08,
        "max_settle_touchdowns": 2,
        "max_episode_yaw_change_deg": 25.0,
        "max_hop_or_fall_episodes": 1,
        # The pad's fore-aft centre of pressure (D-D28): the seed-44 left foot on its pad's front edge.
        "max_sole_cop_fore_aft": 0.80,
    }
    # Velociraptor 1a's block (configs/velociraptor_mongoliensis/anatomical/hold.toml,
    # D-D25): no box sole, so the flatness bars are the support-geom duty and
    # coverage, with the settle-window width change and the statue's own
    # load share beside them; the sole keys export null. The foot bars sit
    # mid-gap between the statue and the audited hacks, so a statue with
    # command jitter stays clean; on the life-size plant of physics r5 the
    # settle peak no longer does (kept and flagged in hold.toml). Every bar
    # was kept on r5's six-heading statue panels (720/720 episodes clean).
    velociraptor_mongoliensis_stance_v2: dict[str, float | None] = {key: None for key in _STANCE_V2_EXPORTED_KEYS} | {
        "min_clean_stance_lcb": 0.80,
        "settle_steps": 100,
        "min_all_feet_support": 0.98,
        "max_touchdown_rate": 0.25,
        "max_window_displacement_m": 0.10,
        "min_foot_load_share": 0.40,
        "max_actuator_saturation_fraction": 0.10,
        "max_settle_airborne_substeps": 0,
        "max_settle_peak_floor_force_bw": 2.0,
        "min_support_geom_duty": 0.50,
        "min_support_geom_coverage": 0.80,
        "max_settle_stance_width_change_m": 0.05,
        "min_foot_load_share_windowed": 0.35,
        "min_foot_load_share_statue_ratio": 0.80,
        "max_foot_contact_fraction": 0.02,
        "max_phantom_support_fraction": 0.05,
        "max_nonfoot_load_fraction": 0.01,
        "min_avg_reward_statue_ratio": 0.60,
        # The T-Rex's D-D27 rails, set on the r4 statue's six-heading panels (2026-11-06).
        "max_settle_touchdowns": 2,
        "max_episode_yaw_change_deg": 25.0,
        "max_hop_or_fall_episodes": 1,
    }
    # The adult's hold stage uses its own ten-second, four-foot calibration.
    triceratops_horridus_stance_v2: dict[str, float | None] = {key: None for key in _STANCE_V2_EXPORTED_KEYS} | {
        "min_clean_stance_lcb": 0.80,
        "settle_steps": 75,
        "min_all_feet_support": 0.98,
        "max_touchdown_rate": 0.25,
        "max_actuator_saturation_fraction": 0.10,
        "max_settle_airborne_substeps": 0,
        "max_settle_peak_floor_force_bw": 1.4,
        "max_window_displacement_m": 0.025,
        "min_foot_load_share": 0.16,
        "max_nonfoot_load_fraction": 0.02,
    }
    # The Triceratops robot's six-heading certificate (configs/triceratops_horridus/robot/hold.toml, decision D52):
    # the five bars copied from the biped certificates, the five measured on its own statue panel, the four optional
    # guards the owner added at the D54 review at the T-Rex's values (D60) and no statue-relative rail.
    triceratops_horridus_robot_stance_v2: dict[str, float | None] = {key: None for key in _STANCE_V2_EXPORTED_KEYS} | {
        "min_clean_stance_lcb": 0.80,
        "settle_steps": 24,
        "min_all_feet_support": 0.98,
        "max_touchdown_rate": 0.25,
        "max_window_displacement_m": 0.0008,
        "min_foot_load_share": 0.17,
        "max_actuator_saturation_fraction": 0.10,
        "max_settle_airborne_substeps": 0,
        "max_settle_peak_floor_force_bw": 1.23,
        "max_foot_contact_fraction": 0.02,
        "max_phantom_support_fraction": 0.05,
        "max_nonfoot_load_fraction": 0.02,
        "max_episode_yaw_change_deg": 25.0,
    }
    stage_one_stance: dict[ModelId, dict[str, float | None]] = {
        TYRANNOSAURUS_REX: {
            "min_full_horizon_fraction": 0.95,
            "max_unsupported_duty": None,
            "max_unsupported_duty_ucb": None,
            **tyrannosaurus_rex_stance_v2,
        },
        VELOCIRAPTOR_MONGOLIENSIS: {
            "min_full_horizon_fraction": 0.95,
            "max_unsupported_duty": None,
            "max_unsupported_duty_ucb": None,
            **velociraptor_mongoliensis_stance_v2,
        },
        BRACHIOSAURUS_ALTITHORAX: stance_null,
        DIBOTHROSUCHUS_ELAPHROS: stance_null,
        TRICERATOPS_HORRIDUS: {
            **stance_null,
            **triceratops_horridus_stance_v2,
            "min_full_horizon_fraction": 0.95,
        },
        TRICERATOPS_HORRIDUS_ROBOT: {
            "min_full_horizon_fraction": 0.95,
            "max_unsupported_duty": None,
            "max_unsupported_duty_ucb": None,
            **triceratops_horridus_robot_stance_v2,
        },
    }

    # Recover stages declare recover_quality/v1 criteria; every numbered
    # stage exports nulls for them.
    recovery_null: dict[str, float | None] = {
        "min_recovery_success_lcb": None,
        "min_paired_success_delta_lcb": None,
        "recovery_t_recover_steps": None,
        "recovery_dwell_steps": None,
    }
    stage_one_gate_kind = {
        # The six-heading certificate since D-D32 (v2's block judged at six whole-scene headings).
        TYRANNOSAURUS_REX: "hold_quality_heading/v1",
        VELOCIRAPTOR_MONGOLIENSIS: "hold_quality_heading/v1",
        BRACHIOSAURUS_ALTITHORAX: "reward_and_length/v1",
        DIBOTHROSUCHUS_ELAPHROS: "reward_and_length/v1",
        TRICERATOPS_HORRIDUS: "hold_quality/v2",
        TRICERATOPS_HORRIDUS_ROBOT: "hold_quality_heading/v1",
    }

    for model_id, entry in models.items():
        if model_id == ALLOSAURUS_FRAGILIS:
            assert [stage["id"] for stage in entry["stages"]] == ["hold", "locomote"]
            stance, walk = (stage["advancement_gate"] for stage in entry["stages"])
            assert stance["gate_kind"] == "hold_quality/v1"
            assert stance["min_full_horizon_fraction"] == 0.95
            assert stance["max_unsupported_duty"] == stance["max_unsupported_duty_ucb"] == 0.02
            assert stance["min_eval_episodes"] == 40
            # The live locomote stage of decision D-D62: command_tracking/v1's walk profile and the biped clause
            # with its cap.
            assert walk == _command_walk_gate(biped=True, flight_cap=True) | {
                "max_stand_displacement_m": 0.08,
                "min_stand_all_limb_support_fraction": 0.97,
                "max_stand_touchdown_rate": 0.07,
            }
            assert stance["min_avg_forward_velocity"] is None
            continue
        if model_id.species == "compsognathus_longipes":
            stages_by_id = {stage["id"]: stage for stage in entry["stages"]}
            assert list(stages_by_id) == ["hold", "recover", "locomote"]
            first, second = (stages_by_id[stage_id]["advancement_gate"] for stage_id in ("hold", "locomote"))
            if model_id == COMPSOGNATHUS_LONGIPES:
                # The anatomical hold stage moved to hold_quality/v2 with physics r2 (D-D26) and to the six-heading
                # certificate, which declares the same keys, with D-D32; the robot keeps v1.
                assert first["gate_kind"] == "hold_quality_heading/v1"
                assert first["min_avg_reward"] == 2740
                assert first["min_avg_reward_statue_ratio"] == 0.6
                assert first["min_clean_stance_lcb"] == 0.8
                assert first["max_unsupported_duty"] is None and first["max_unsupported_duty_ucb"] is None
                # Its own pad centre-of-pressure bar, measured on the r2 statue after D-D28 landed first.
                assert first["max_sole_cop_fore_aft"] == 0.70
            else:
                assert first["gate_kind"] == "hold_quality/v1"
                assert first["min_avg_reward"] == 1800
                assert first["max_unsupported_duty"] == 0.02
                assert first["max_unsupported_duty_ucb"] == 0.02
            assert first["min_full_horizon_fraction"] == 0.95
            assert first["min_eval_episodes"] == 40
            # The live locomote stage (D-D62): its reward_and_length/v1 keys left with the gate, min_eval_episodes
            # 20 among them, so the export reads the default the kind never consults.
            assert second == _command_walk_gate(biped=True, flight_cap=True)
            # The semantic recover row is published without renumbering the
            # advancing curriculum or turning its pilot verdict into a handoff.
            assert [stage.id for stage in load_stage_manifest(model_id).advancing_stages] == ["hold", "locomote"]
            assert [stages_by_id[stage_id]["number"] for stage_id in ("hold", "locomote")] == [1, 2]
            recovery = stages_by_id["recover"]
            assert recovery["number"] is None
            assert recovery["label"] == "recover"
            assert recovery["timesteps"] == 3_000_000
            assert recovery["advancement_gate"] == {
                "gate_kind": "recover_quality/v1",
                "pending_gate_kind": None,
                "min_avg_reward": None,
                "min_avg_episode_length": None,
                "min_avg_forward_velocity": None,
                "min_eval_episodes": 40,
                "required_consecutive": 3,
                "min_recovery_success_lcb": 0.5,
                "min_paired_success_delta_lcb": 0.1,
                "recovery_t_recover_steps": 40,
                "recovery_dwell_steps": 20,
                **stance_null,
            }
            continue
        # Gates are addressed by LEGACY number, not by list position: the
        # Tyrannosaurus rex list has three rows because the recover stage sits at
        # position 2, and the numbered stages must be unaffected by it.
        # Legacy 3, the hunt, left every manifest with decision D-D59.
        gates_by_number = {stage["number"]: stage["advancement_gate"] for stage in entry["stages"]}
        assert sorted(number for number in gates_by_number if number is not None) == [1, 2]
        stage_one, stage_two = (gates_by_number[number] for number in (1, 2))
        assert stage_one == {
            "gate_kind": stage_one_gate_kind[model_id],
            "pending_gate_kind": None,
            "min_avg_reward": stage_one_min_avg_reward[model_id],
            "min_avg_episode_length": stage_one_length[model_id],
            "min_avg_forward_velocity": None,
            "min_eval_episodes": stage_one_eval_episodes[model_id],
            "required_consecutive": 3,
            **stage_one_stance[model_id],
            **recovery_null,
        }
        # Stage 2 is the live locomote stage of decision D-D62 on command_tracking/v1's walk profile: its hold and
        # recover fields export as nulls, and the reward_and_length/v1 floors it no longer declares as nulls too.
        quadruped = model_id in {
            BRACHIOSAURUS_ALTITHORAX,
            DIBOTHROSUCHUS_ELAPHROS,
            TRICERATOPS_HORRIDUS,
            TRICERATOPS_HORRIDUS_ROBOT,
        }
        expected_walk = _command_walk_gate(biped=not quadruped, flight_cap=model_id != VELOCIRAPTOR_MONGOLIENSIS)
        if model_id in (VELOCIRAPTOR_MONGOLIENSIS, TYRANNOSAURUS_REX):
            expected_walk.update(
                max_stand_displacement_m=0.10,
                min_stand_all_limb_support_fraction=0.98,
                max_stand_touchdown_rate=0.125 if model_id == TYRANNOSAURUS_REX else 0.25,
            )
        assert stage_two == expected_walk, model_id

    # The recover stage exports its frozen recover_quality/v1 gate (P5,
    # 2026-08-28): the certifying criteria the resolution was frozen at, no
    # pending placeholder, and no invented number. Full-dict equality so a
    # silently added or dropped export key fails here, as for the numbered
    # stages above.
    tyrannosaurus_rex_recovery = next(
        stage for stage in models[TYRANNOSAURUS_REX]["stages"] if stage["id"] == "recover"
    )
    assert tyrannosaurus_rex_recovery["number"] is None
    assert tyrannosaurus_rex_recovery["label"] == "recover"
    assert tyrannosaurus_rex_recovery["timesteps"] == 3_000_000
    assert tyrannosaurus_rex_recovery["advancement_gate"] == {
        "gate_kind": "recover_quality/v1",
        "pending_gate_kind": None,
        "min_avg_reward": None,
        "min_avg_episode_length": None,
        "min_avg_forward_velocity": None,
        "min_eval_episodes": 40,
        "required_consecutive": 3,
        "min_recovery_success_lcb": 0.30,
        "min_paired_success_delta_lcb": 0.20,
        "recovery_t_recover_steps": 100,
        "recovery_dwell_steps": 50,
        **stance_null,
    }
    assert tyrannosaurus_rex_recovery["video"] is None

    # Stages addressed by legacy NUMBER, not list index: trex's list gained
    # a recover row at position 2, and "stage 2" must keep meaning
    # locomote (the no-silent-renumbering invariant). The forward locomote
    # stage's velocity floors (velociraptor 2.1, T-Rex 1.0, brachiosaurus
    # 0.75 m/s) left with reward_and_length/v1 (decision D-D62): each locomote
    # stage's cruise speed now lives in its [commands] table, which the gate
    # does not export.
    def _gate(model_id: ModelId, number: int) -> dict:
        return next(stage["advancement_gate"] for stage in models[model_id]["stages"] if stage["number"] == number)

    for model_id in (VELOCIRAPTOR_MONGOLIENSIS, TYRANNOSAURUS_REX, BRACHIOSAURUS_ALTITHORAX):
        assert _gate(model_id, 2)["min_avg_forward_velocity"] is None
        assert _gate(model_id, 2)["profile"] == "walk"
    # The success-rate floor and the task-success bound left the export with the gate (decision D-D59).
    for entry in models.values():
        for stage in entry["stages"]:
            assert not {"min_success_rate", "min_success_lcb"} & set(stage["advancement_gate"]), stage["id"]


def test_catalog_scopes_success_semantics_to_training_backends() -> None:
    catalog = build_catalog()
    models = _models(catalog)

    # Velociraptor is SB3-only since policy-interface revision 11, the T-Rex
    # since revision 14, and brachiosaurus and dibothrosuchus since revisions
    # 11 and 10 (plant_versions note 23, the frozen MJX core removed), so each
    # catalog carries its SB3 semantics alone: the proximity proxies the MJX
    # path scored are gone with it. Since decision D-D59 removed the hunts,
    # the six models that had one stated the locomote stage's gated forward
    # velocity as their backend success metric, and the Allosaurus its walking
    # course; since decision D-D62 every model states its live locomote stage's
    # command-tracking gate, word for word the locomote deliverable's.
    for model_id in model_ids():
        metrics = models[model_id]["success_metrics"]
        assert [metric["backends"] for metric in metrics] == [["stable-baselines3"]], model_id
        walk = next(metric for metric in models[model_id]["deliverable_metrics"] if metric["deliverable"] == "locomote")
        assert {key: metrics[0][key] for key in ("key", "label", "definition")} == {
            key: walk[key] for key in ("key", "label", "definition")
        }, model_id
        assert metrics[0]["key"] == "command_tracking"
        assert "command_tracking/v1" in metrics[0]["label"]
        definition = metrics[0]["definition"]
        assert "about 15% of its episodes are stand episodes" in definition and "D-D62" in definition
        for retired in ("prey", "reward_and_length/v1", "forward velocity"):
            assert retired not in definition, (model_id, retired)
        # summary.json carries the locomote stage's counts and bounds since decision D-D61 (reporting.summaries),
        # which the catalog headlines; the hold stage's "not exported" sentence does not describe the locomote
        # stage.
        assert "exported to summary.json from the admitted command_tracking_report.json" in definition, model_id
        assert "not exported to summary.json" not in definition, model_id
        # The Allosaurus' course stays a recorded event along the commanded heading, never a gate criterion.
        assert ("course_complete" in definition) == (model_id == ALLOSAURUS_FRAGILIS)
    for model_id in model_ids():
        assert all(metric["backends"] == ["stable-baselines3"] for metric in models[model_id]["success_metrics"])
        assert all(metric["backends"] == ["stable-baselines3"] for metric in models[model_id]["deliverable_metrics"]), (
            model_id
        )


def test_manifest_covers_all_curated_results_and_implemented_models() -> None:
    catalog = build_catalog()
    manifested_results = {
        result["summary_path"] for entry in catalog["models"] for result in entry["historical_results"]
    }
    # Coverage equality with the committed files: a result is results/<species>/<embodiment>/<algorithm>/.
    # Both are empty since decision D-D59 deleted the four historical ladder summaries with the hunt nodes.
    curated_results = {
        path.relative_to(REPOSITORY_ROOT).as_posix()
        for path in (REPOSITORY_ROOT / "results").glob("*/*/*/summary.json")
    }
    assert (REPOSITORY_ROOT / "results").is_dir()
    assert manifested_results == curated_results == set()

    manifested_models = set(_models(catalog))
    implemented_models = {
        ModelId(path.parent.name, path.name)
        for path in (REPOSITORY_ROOT / "environments").glob("*/*")
        if path.is_dir() and (path / "env.py").is_file() and (path / "assets").is_dir()
    }
    assert implemented_models and manifested_models == implemented_models
    robot = _models(catalog)[COMPSOGNATHUS_LONGIPES_ROBOT]
    assert robot["environment"]["entrypoint"] == (
        "environments.compsognathus_longipes.robot.env:CompsognathusLongipesRobotEnv"
    )


def _published_summary() -> dict[str, Any]:
    """The complete schema-5 historical fixture (``result_bundle_helpers.HISTORICAL_SUMMARY``): ``results/`` holds no
    summary since decision D-D59."""
    from .result_bundle_helpers import HISTORICAL_SUMMARY

    return deepcopy(HISTORICAL_SUMMARY)


def test_result_validator_rejects_missing_public_metric() -> None:
    summary = deepcopy(_published_summary())
    del summary["stages"]["1"]["best_eval_reward"]

    with pytest.raises(CatalogError, match="best_eval_reward is required"):
        _validate_result_summary(
            summary,
            model_id=VELOCIRAPTOR_MONGOLIENSIS,
            relative_path="results/velociraptor_mongoliensis/anatomical/ppo/summary.json",
        )


def test_result_validator_rejects_invalid_success_rate_and_step_totals() -> None:
    summary = deepcopy(_published_summary())
    summary["stages"]["2"]["mean_success_rate"] = 1.1
    with pytest.raises(CatalogError, match="must be between 0 and 1"):
        _validate_result_summary(
            summary,
            model_id=VELOCIRAPTOR_MONGOLIENSIS,
            relative_path="results/velociraptor_mongoliensis/anatomical/ppo/summary.json",
        )

    summary = deepcopy(_published_summary())
    summary["total_timesteps"] += 1
    with pytest.raises(CatalogError, match="stage totals sum"):
        _validate_result_summary(
            summary,
            model_id=VELOCIRAPTOR_MONGOLIENSIS,
            relative_path="results/velociraptor_mongoliensis/anatomical/ppo/summary.json",
        )


def test_result_validator_uses_backend_aware_paths() -> None:
    summary = deepcopy(_published_summary())
    summary["backend"] = "jax-mjx"

    validated = _validate_result_summary(
        summary,
        model_id=VELOCIRAPTOR_MONGOLIENSIS,
        relative_path="results/velociraptor_mongoliensis/anatomical/jax_ppo/summary.json",
    )
    assert validated is summary

    with pytest.raises(CatalogError, match=r"expected jax_ppo for jax-mjx"):
        _validate_result_summary(
            summary,
            model_id=VELOCIRAPTOR_MONGOLIENSIS,
            relative_path="results/velociraptor_mongoliensis/anatomical/ppo/summary.json",
        )


def test_shared_result_errors_remain_catalog_errors() -> None:
    summary = deepcopy(_published_summary())
    del summary["provenance"]["config_hash"]

    with pytest.raises(CatalogError, match="provenance.*missing fields"):
        _validate_result_summary(
            summary,
            model_id=VELOCIRAPTOR_MONGOLIENSIS,
            relative_path="results/velociraptor_mongoliensis/anatomical/ppo/summary.json",
        )


def test_max_reported_velocity_preserves_negative_values_and_missing_data() -> None:
    assert _max_reported_velocity([{"avg_forward_vel": -2.0}, {"avg_forward_vel": -0.5}]) == -0.5
    assert _max_reported_velocity([{"avg_forward_vel": None}]) is None


def test_committed_catalog_is_current() -> None:
    check_catalog()


def test_missing_manifest_path_is_rejected(tmp_path: Path) -> None:
    manifest_text = DEFAULT_MANIFEST_PATH.read_text(encoding="utf-8")
    broken_manifest = tmp_path / "species_manifest.toml"
    broken_manifest.write_text(
        manifest_text.replace("notebooks/sb3_training.ipynb", "notebooks/missing_training.ipynb", 1),
        encoding="utf-8",
    )

    with pytest.raises(CatalogError, match="does not exist"):
        build_catalog(broken_manifest)


def test_catalog_refuses_a_species_that_does_not_train_on_sb3(tmp_path: Path) -> None:
    # Velociraptor declares itself SB3-only (policy-interface revision 11), so
    # the broken copy flips that declaration rather than adding a second one.
    # The manifest reader refuses jax-mjx before the catalog's sb3_training
    # check is reached: the backend was removed (plant_versions note 23).
    declaration = 'model_path = "environments/velociraptor_mongoliensis/anatomical/assets/velociraptor_mongoliensis_anatomical.xml"\ntraining_backends = ["stable-baselines3"]\n'
    manifest_text = DEFAULT_MANIFEST_PATH.read_text(encoding="utf-8")
    assert manifest_text.count(declaration) == 1
    broken_manifest = tmp_path / "species_manifest.toml"
    broken_manifest.write_text(
        manifest_text.replace(declaration, declaration.replace('["stable-baselines3"]', '["jax-mjx"]')),
        encoding="utf-8",
    )

    with pytest.raises(
        CatalogError,
        match=r"velociraptor_mongoliensis/anatomical training_backends must be a non-empty subset of "
        r"\('stable-baselines3',\)",
    ):
        build_catalog(broken_manifest)


def test_catalog_rejects_plant_contract_that_disagrees_with_environment(tmp_path: Path) -> None:
    plant_manifest = json.loads(DEFAULT_PLANT_MANIFEST_PATH.read_text(encoding="utf-8"))
    plant_manifest["plants"]["velociraptor_mongoliensis"]["anatomical"]["policy_interface"]["observation_dim"] += 1
    stale_manifest = tmp_path / "plant_manifest.generated.json"
    stale_manifest.write_text(json.dumps(plant_manifest), encoding="utf-8")

    with pytest.raises(CatalogError, match="plant observation_dim mismatch for velociraptor_mongoliensis/anatomical"):
        build_catalog(plant_manifest_path=stale_manifest)


def test_public_notebook_references_are_manifested_and_exist() -> None:
    catalog = build_catalog()
    allowed_paths = {notebook["path"] for notebook in catalog["notebooks"]}
    public_documents = [
        REPOSITORY_ROOT / "README.md",
        *sorted((REPOSITORY_ROOT / "environments").glob("*/README.md")),
        *sorted((REPOSITORY_ROOT / "website" / "blog").rglob("*.md")),
        *sorted((REPOSITORY_ROOT / "website" / "docs").rglob("*.md")),
        *sorted((REPOSITORY_ROOT / "website" / "docs").rglob("*.mdx")),
        *sorted((REPOSITORY_ROOT / "docs").glob("*.md")),
    ]
    notebook_pattern = re.compile(r"notebooks/[A-Za-z0-9_./-]+\.ipynb")

    referenced_paths: set[str] = set()
    for document in public_documents:
        referenced_paths.update(notebook_pattern.findall(document.read_text(encoding="utf-8")))

    assert referenced_paths <= allowed_paths
    assert all((REPOSITORY_ROOT / path).is_file() for path in referenced_paths)


def test_training_notebooks_do_not_restore_stale_public_defaults() -> None:
    sb3 = "\n".join(cell_sources(REPOSITORY_ROOT / "notebooks" / "sb3_training.ipynb"))
    assert '.get("timesteps",' not in sb3
    assert "GPU-Specific Recommended Settings" not in sb3


def test_sb3_notebook_refuses_a_hybrid_model_and_vecnormalize_checkpoint() -> None:
    source_text = "\n".join(cell_sources(REPOSITORY_ROOT / "notebooks" / "sb3_training.ipynb"))
    # The notebook's evaluation is reporting.evaluate_stage_checkpoints (consolidation PR-14c).
    library = (REPOSITORY_ROOT / "environments/shared/reporting/stage_artifacts.py").read_text(encoding="utf-8")

    assert library.count("refusing to evaluate or export a hybrid checkpoint") == 2
    assert "using final VecNormalize for best model" not in source_text + library


def test_sb3_notebook_enforces_the_gate_it_no_longer_evaluates() -> None:
    """The chain loop must halt on every node's recorded gate verdict.

    The notebook used to carry an inline checklist over min_avg_reward /
    min_avg_episode_length / min_avg_forward_vel / min_success_rate. That was
    deleted in favour of the shared `reporting.gates.evaluate_stage_gate`,
    which `generate_stage_artifacts` runs and records onto the results dict --
    so the notebook's remaining job is purely to ENFORCE the recorded verdict.

    Nothing pinned that it still does. Deleting the enforcement block leaves
    the whole `environments/shared/tests` suite green while every run silently
    advances on a failed gate, which is section 12.1's lesson ("a gate the
    trainer never calls is not a gate") reappearing one level up.

    Re-pinned for the behavior-chain loop (Phase A WS5): the three per-stage
    artifact cells collapsed into ONE chain cell whose enforcement runs for
    every node (recover included), writes the bundle BEFORE `halt` releases
    the runtime and raises (invariant 5), and ONE manual single-node cell that
    records a verdict without ever enforcing it.
    """
    code_cells = code_cell_sources(REPOSITORY_ROOT / "notebooks" / "sb3_training.ipynb")

    chain_cells = [cell for cell in code_cells if "# ===== BEHAVIOR CHAIN LOOP =====" in cell]
    manual_cells = [cell for cell in code_cells if "# ===== MANUAL SINGLE NODE" in cell]
    assert len(chain_cells) == 1, "expected exactly one behavior chain loop cell"
    assert len(manual_cells) == 1, "expected exactly one manual single-node cell"
    chain = chain_cells[0]
    assert "results = generate_stage_artifacts(" in chain, (
        "the chain loop must capture generate_stage_artifacts' return value into results; "
        "the gate verdict is recorded onto the dict it returns"
    )
    assert 'if not results["publication_gate_passed"]:' in chain, "the chain loop does not halt on the recorded verdict"
    assert '"; ".join(results["gate_failures"])' in chain, "the chain loop does not report which criteria failed"
    assert "halt(_gate_msg," in chain, "the chain loop warns about gate failure without halting"
    assert chain.index("save_run_bundle(chain_results()") < chain.index("halt(_gate_msg,"), (
        "on a failed gate the bundle is written, then halt releases the runtime and raises"
    )
    manual = manual_cells[0]
    assert "generate_stage_artifacts(" in manual, "the manual cell must still judge and record the node's verdict"
    for token in ("halt(", "disconnect_runtime(", "raise RuntimeError(_gate_msg)"):
        assert token not in manual, f"the manual single-node cell records its verdict but never enforces it ({token})"

    # The deleted checklist must not creep back: a second implementation that
    # knows nothing about `gate_kind` is the exact defect that let a hold-
    # gated stage advance on its reward rail.
    #
    # Scoped to the cells the checklist actually lived in -- `train_stage`,
    # the chain loop and the manual cell. The zero-action baseline cell
    # legitimately reads `min_avg_reward` to report whether the statue clears
    # the rail, which is a diagnostic about the gate rather than a second copy.
    #
    # Comment lines are excluded because the cell that replaced the checklist
    # explains what it deleted, and naming the retired keys is the point.
    gate_cells = [cell for cell in code_cells if "def train_stage(" in cell or "generate_stage_artifacts(" in cell]
    assert gate_cells, "expected to find the training and artifact cells"
    executable = "\n".join(
        line for cell in gate_cells for line in cell.splitlines() if not line.lstrip().startswith("#")
    )
    for retired in (
        'get("min_avg_reward"',
        'get("min_avg_episode_length"',
        'get("min_avg_forward_vel"',
        'get("min_success_rate"',
        "gate_failures.append(",
        "gate_failures = []",
    ):
        assert retired not in executable, (
            f"{retired!r} is back in the notebook — the curriculum gate belongs in "
            "reporting.gates.evaluate_stage_gate, not in a private per-caller checklist"
        )


def test_sb3_notebook_routes_every_bundle_write_through_chain_results() -> None:
    """Every summary/bundle write passes chain_results(); no hand-threaded stage list survives.

    Re-pinned from ``test_sb3_notebook_finalizes_complete_bundle_once`` for the
    behavior-chain loop (Phase A WS5): ``curriculum_results(results_1, ...)`` —
    which spliced the opt-in recover pilot into a hand-threaded list — is gone
    with the per-stage cells. ``chain_results()`` is the one source of the
    stage-results list (NODE_RESULTS in manifest order), so a save can never
    drop a node this run holds results for, and the ``results_N`` / ``path_N``
    / ``dir_N`` / ``results_r`` variables the old cells threaded forward are
    pinned absent from every code cell.
    """
    code_cells = code_cell_sources(REPOSITORY_ROOT / "notebooks" / "sb3_training.ipynb")

    bundle_calls = [
        line.strip()
        for cell in code_cells
        for line in cell.splitlines()
        if "save_run_bundle(" in line and not line.lstrip().startswith(("def ", "#"))
    ]
    summary_calls = [
        line.strip()
        for cell in code_cells
        for line in cell.splitlines()
        if "write_training_summary(RUN_DIR," in line and not line.lstrip().startswith("#")
    ]
    assert bundle_calls and summary_calls
    assert all("save_run_bundle(chain_results()" in call for call in bundle_calls), bundle_calls
    assert all("write_training_summary(RUN_DIR, chain_results())" in call for call in summary_calls), summary_calls
    joined = "\n".join(code_cells)
    assert "curriculum_results(" not in joined
    assert "save_run_bundle([" not in joined
    for stale in (
        "results_1",
        "results_2",
        "results_3",
        "path_1",
        "path_2",
        "path_3",
        "dir_1",
        "dir_2",
        "dir_3",
        "results_r",
    ):
        assert re.search(rf"\b{stale}\b", joined) is None, (
            f"{stale} is a hand-threaded stage variable; read NODE_HANDOFF"
        )

    completion_cells = [cell for cell in code_cells if 'print("Training complete!")' in cell]
    assert len(completion_cells) == 1
    assert "validate_result_bundle(RUN_DIR, require_complete=True)" in completion_cells[0]


@pytest.mark.parametrize("model_id", MODEL_IDS, ids=lambda m: f"{m.species}-{m.embodiment}")
def test_public_model_pages_render_generated_catalog(model_id: ModelId) -> None:
    page = (
        REPOSITORY_ROOT / "website" / "docs" / "models" / model_id.species / f"{model_id.embodiment}.mdx"
    ).read_text(encoding="utf-8")

    assert "import SpeciesCatalog from '@site/src/components/SpeciesCatalog';" in page
    assert f"requireModel('{model_id.species}', '{model_id.embodiment}')" in page
    assert "<SpeciesCatalog species={" in page


def test_every_species_model_page_is_tracked_by_git() -> None:
    """A page present on disk but untracked builds locally and breaks CI.

    ``.gitignore`` carried an unanchored ``models/`` rule for training
    artifacts, which also matched ``website/docs/models/``.  Pages added before
    that rule stayed tracked (git never ignores tracked files), so the
    directory looked fine while every *new* page was silently dropped by
    ``git add -A``.  The Docusaurus build then failed on a sidebar entry
    pointing at a document that did not exist in the checkout.  Checking
    presence on disk cannot catch this; only tracking can.
    """
    import subprocess

    try:
        tracked = subprocess.run(
            ["git", "ls-files", "website/docs/models"],
            cwd=REPOSITORY_ROOT,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):  # pragma: no cover - git absent
        pytest.skip("git is not available")
    if tracked.returncode != 0:  # pragma: no cover - not a work tree
        pytest.skip("not a git work tree")

    tracked_pages = set(tracked.stdout.split())
    for entry in build_catalog()["models"]:
        page = f"website/docs/models/{entry['species']}/{entry['embodiment']}.mdx"
        assert page in tracked_pages, (
            f"{page} is not tracked by git. It may exist locally while being excluded by a "
            f".gitignore rule, which builds fine here and fails the Docusaurus job in CI."
        )


def test_default_paths_are_inside_repository() -> None:
    assert DEFAULT_MANIFEST_PATH.is_relative_to(REPOSITORY_ROOT)
    assert DEFAULT_PLANT_MANIFEST_PATH.is_relative_to(REPOSITORY_ROOT)
    assert DEFAULT_OUTPUT_PATH.is_relative_to(REPOSITORY_ROOT)
    assert DEFAULT_README_PATH.is_relative_to(REPOSITORY_ROOT)
    assert DEFAULT_CATALOG_PAGE_PATH.is_relative_to(REPOSITORY_ROOT)
    # The page's links are rendered relative to CATALOG_PAGE_DIR, so the two must agree.
    assert DEFAULT_CATALOG_PAGE_PATH.parent.relative_to(REPOSITORY_ROOT).as_posix() == CATALOG_PAGE_DIR


# Review SS5: a published stage_passed is rendered with the gate it was earned
# under.  The summaries committed until decision D-D59 predated gate
# provenance and were certified by the retired reward gate, while the
# Tyrannosaurus rex hold stage now declares the six-heading certificate
# hold_quality_heading/v1 (D-D32) — a bare "Yes" beneath that description
# misstates what was measured.


def test_current_gate_kinds_follow_the_manifest() -> None:
    # The Tyrannosaurus rex hunt, the one stage on task_success/v1 (plan §4.4, WS-B2), left
    # with every other hunt by decision D-D59, and the kind with it.  Every
    # locomote stage moved from reward_and_length/v1 to command_tracking/v1
    # with its live command (decision D-D62), so a published locomote verdict
    # earned under the forward locomote stage's gate renders as a retired
    # gate's.
    assert current_gate_kinds(TYRANNOSAURUS_REX) == {
        "hold": "hold_quality_heading/v1",
        "recover": "recover_quality/v1",
        "locomote": "command_tracking/v1",
    }
    assert current_gate_kinds(VELOCIRAPTOR_MONGOLIENSIS) == {
        "hold": "hold_quality_heading/v1",
        "locomote": "command_tracking/v1",
    }
    for model_id in model_ids():
        assert current_gate_kinds(model_id)["locomote"] == "command_tracking/v1", model_id


def test_published_verdicts_carry_gate_provenance(tmp_path: Path, monkeypatch: Any) -> None:
    """A historical row's verdicts name the gate they passed (none recorded: a retired reward gate)."""
    catalog = build_catalog()
    result = _build_result_from(tmp_path, monkeypatch, _tyrannosaurus_rex_historical_summary())
    stance = next(stage for stage in result["stages"] if stage["id"] == "hold")
    assert stance["stage_passed"] is True
    assert stance["gate_kind"] is None
    assert stance["current_gate_kind"] == "hold_quality_heading/v1"
    assert stance["gate_retired"] is True

    _models(catalog)[TYRANNOSAURUS_REX]["historical_results"] = [result]
    rendered = render_readme_results(catalog)
    assert "| 1 — Hold | 1964.43 | 0.11 m/s | — | 6M | passed retired gate (reward gate) |" in rendered
    assert "| Yes |" not in rendered


def test_a_verdict_under_the_current_gate_renders_as_a_bare_pass(tmp_path: Path, monkeypatch: Any) -> None:
    summary = _tyrannosaurus_rex_historical_summary()
    summary["stages"]["1"]["gate_kind"] = "hold_quality_heading/v1"

    result = _build_result_from(tmp_path, monkeypatch, summary)

    stages = {stage["id"]: stage for stage in result["stages"]}
    assert stages["hold"]["gate_retired"] is False
    assert _format_verdict(stages["hold"]) == "Yes"
    assert stages["locomote"]["gate_retired"] is True
    assert _format_verdict(stages["locomote"]) == "passed retired gate (reward gate)"
    # The stage row's recorded gate relabels no deliverable: each is published under the gate its own record
    # names (the reward gate here), certified as its record says.
    assert [(row["stage_key"], row["gate_kind"], row["certified"]) for row in result["deliverables"]] == [
        ("1", "reward_and_length/v1", True),
        ("2", "reward_and_length/v1", True),
    ]
    assert (result["primary_deliverable"], result["target_deliverable"]) == ("2", "2")


@pytest.mark.parametrize(
    ("stage", "expected"),
    [
        ({"stage_passed": None, "gate_kind": None, "gate_retired": True}, "—"),
        ({"stage_passed": True, "gate_kind": "hold_quality/v1", "gate_retired": False}, "Yes"),
        ({"stage_passed": False, "gate_kind": "hold_quality/v1", "gate_retired": False}, "No"),
        ({"stage_passed": True, "gate_kind": None, "gate_retired": True}, "passed retired gate (reward gate)"),
        (
            {"stage_passed": True, "gate_kind": "hold_quality/v0", "gate_retired": True},
            "passed retired gate (hold_quality/v0)",
        ),
        (
            {"stage_passed": False, "gate_kind": "reward_and_length/v1", "gate_retired": True},
            "failed retired gate (reward_and_length/v1)",
        ),
    ],
)
def test_format_verdict_labels_retired_gates(stage: dict[str, Any], expected: str) -> None:
    assert _format_verdict(stage) == expected


# ── Catalog schema 4: the recipe DAG, per-deliverable publication, and the
# generated README (BEHAVIOR_RECIPES_PLAN §4.3, decisions D-A8 / D-A9 / D-A10).


def _build_catalog_stages(model_id: ModelId) -> list[dict[str, Any]]:
    return cast(list[dict[str, Any]], _models(build_catalog())[model_id]["stages"])


def test_stage_rows_carry_the_recipe_dag() -> None:
    """Every stage row exports deliverable / warm_start_from / recipe as top-level keys.

    Top-level, not inside advancement_gate: the full-dict gate pins above
    must keep holding, and the edge is a property of the node, not of its
    gate.  The values are the committed v2 manifest's, not a derivation.
    """
    for stage in _build_catalog_stages(TYRANNOSAURUS_REX):
        assert {"deliverable", "warm_start_from", "recipe"} <= set(stage)
        assert not {"deliverable", "warm_start_from", "recipe"} & set(stage["advancement_gate"])
    manifest = load_stage_manifest(TYRANNOSAURUS_REX)
    for stage in _build_catalog_stages(TYRANNOSAURUS_REX):
        entry = manifest.by_id(stage["id"])
        assert (stage["deliverable"], stage["warm_start_from"], stage["recipe"]) == (
            entry.deliverable,
            entry.warm_start_from,
            entry.recipe,
        )


def test_stage_rows_carry_recipe_edges_for_every_model() -> None:
    """Every non-root row names an EARLIER row id (list order is topological)."""
    for model_id, entry in _models(build_catalog()).items():
        seen: list[str] = []
        roots = 0
        for stage in entry["stages"]:
            parent = stage["warm_start_from"]
            if parent is None:
                roots += 1
            else:
                assert parent in seen, f"{model_id} {stage['id']} warm-starts from a later or unknown {parent!r}"
            seen.append(stage["id"])
        assert roots >= 1
        assert any(stage["deliverable"] for stage in entry["stages"])


def test_a_summary_without_deliverables_is_not_published_and_no_stage3_headline(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """No committed model publishes a result, and a summary that certifies no deliverable is never published.

    A schema-2 ladder summary published none: a reward-gate pass relabelled "certified" would mint a certification
    nothing measured, so its row carried no deliverable.  Schema 2 is retired (decision D-D63), and a schema-5
    summary without a deliverables map is refused, never published with an empty one.  The stage-3 task-success
    headline (`stage3_success_rate`) left with the hunt nodes (decision D-D59), with the four historical ladder
    summaries that carried it; a published row keeps its fastest stage velocity.
    """
    assert all(entry["historical_results"] == [] for entry in build_catalog()["models"])
    bare = _tyrannosaurus_rex_historical_summary()
    for key in ("deliverables", "primary_deliverable", "target_deliverable"):
        del bare["provenance"][key]
    with pytest.raises(CatalogError, match="without provenance.deliverables, so it certifies nothing"):
        _build_result_from(tmp_path, monkeypatch, bare)
    row = _build_result_from(tmp_path, monkeypatch, _tyrannosaurus_rex_historical_summary())
    assert [deliverable["stage_key"] for deliverable in row["deliverables"]] == ["1", "2"]
    assert (row["primary_deliverable"], row["target_deliverable"]) == ("2", "2")
    assert "stage3_success_rate" not in row
    assert row["max_average_forward_velocity"] == 3.47
    assert [stage["id"] for stage in row["stages"]] == ["hold", "locomote"]
    assert all({"recipe", "deliverable"} <= set(stage) for stage in row["stages"])


_SHA = "sha256:" + "a" * 64


def _tyrannosaurus_rex_historical_summary() -> dict[str, Any]:
    """The complete schema-5 historical fixture (``result_bundle_helpers.HISTORICAL_SUMMARY``) filed as a T-Rex
    summary: its hold and locomote rows and their deliverable records, under the T-Rex's identity in the summary and
    its provenance. ``results/`` holds no summary since decision D-D59."""
    summary = _published_summary()
    summary.update(TYRANNOSAURUS_REX.record())
    summary["provenance"].update(TYRANNOSAURUS_REX.record())
    return summary


def _tyrannosaurus_rex_v5_summary(
    verdicts: dict[str, bool],
    *,
    target: str | None,
    primary: str | None,
    bundle_status: str,
) -> dict[str, Any]:
    """The historical fixture filed as a T-Rex summary (:func:`_tyrannosaurus_rex_historical_summary`) re-cut with
    the T-Rex's current gate kinds and the given verdicts, at the writers' schema (v5; it was schema 4 until
    decision D-D33 retired it).
    *verdicts* is keyed ``"1"`` (hold) and ``"2"`` (locomote); the committed T-Rex summary this was built on, whose
    stage 3 was the bite hunt, left with decision D-D59.

    Non-canonical provenance (historical, identifiers null), which is the
    shape the catalog validates: `provenance.species` / `backend` plus the
    deliverables map, primary and target.  Certification is recomputed
    from the recorded verdicts through the shared rule so a fixture can
    never claim more than its chain supports.
    """
    summary = _tyrannosaurus_rex_historical_summary()
    summary["bundle_status"] = bundle_status
    summary["stages"] = {key: stage for key, stage in summary["stages"].items() if key in verdicts}
    gates = current_gate_kinds(TYRANNOSAURUS_REX)
    manifest = load_stage_manifest(TYRANNOSAURUS_REX)
    for key, passed in verdicts.items():
        summary["stages"][key]["stage_passed"] = passed
        summary["stages"][key]["gate_kind"] = gates[resolve_stage_key(TYRANNOSAURUS_REX, key).id]
    summary["total_timesteps"] = sum(int(stage["timesteps"]) for stage in summary["stages"].values())
    entries = [(entry.key, entry) for entry in manifest.stages if entry.key in verdicts]
    certified = certified_deliverables(entries, verdicts, None, model_id=TYRANNOSAURUS_REX)
    summary["provenance"].update(
        {
            "species": "tyrannosaurus_rex",
            "embodiment": "anatomical",
            "backend": "stable-baselines3",
            "deliverables": {
                key: {
                    "model_path": f"{key}/models/best_model.zip",
                    "model_hash": _SHA,
                    "normalization_hash": _SHA,
                    "gate_kind": summary["stages"][key]["gate_kind"],
                    "certified": certified[key],
                    "replication": {
                        "count": 1,
                        "runs": [{"run_id": "tyrannosaurus_rex-anatomical-test", "training_seed": 42}],
                    },
                }
                for key in verdicts
            },
            "primary_deliverable": primary,
            "target_deliverable": target,
        }
    )
    return cast(dict[str, Any], summary)


def _build_result_from(tmp_path: Path, monkeypatch: Any, summary: dict[str, Any]) -> dict[str, Any]:
    from environments.shared import species_catalog

    summary_path = tmp_path / "summary.json"
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    monkeypatch.setattr(species_catalog, "_repo_path", lambda relative_path, *, field: summary_path)
    return _build_result(TYRANNOSAURUS_REX, "results/tyrannosaurus_rex/anatomical/ppo/summary.json")


def test_v4_partial_summary_publishes_certified_deliverables(tmp_path: Path, monkeypatch: Any) -> None:
    """A failed-locomote run publishes its certified trunk (plan §8.5) with gate-kind headlines.

    Hold certified, locomote failed: the primary is hold ("1"), the target
    locomote stays recorded, every deliverable row carries its gate kind,
    certification, hash, replication and headline, and the hold headline
    names its statistics with null values (D-A9).
    """
    summary = _tyrannosaurus_rex_v5_summary({"1": True, "2": False}, target="2", primary="1", bundle_status="partial")

    result = _build_result_from(tmp_path, monkeypatch, summary)

    assert result["primary_deliverable"] == "1"
    assert result["target_deliverable"] == "2"
    assert [
        (row["id"], row["stage_key"], row["label"], row["recipe"], row["certified"]) for row in result["deliverables"]
    ] == [
        ("hold", "1", "1", "hold", True),
        ("locomote", "2", "2", "locomote", False),
    ]
    by_id = {row["id"]: row for row in result["deliverables"]}
    assert by_id["hold"]["gate_kind"] == "hold_quality_heading/v1"
    assert by_id["hold"]["model_hash"] == _SHA
    assert by_id["hold"]["replication_count"] == 1
    # Seed replication (plan §4.5, D-B10/D-B11): the bar is the CURRENT
    # config's — trex hold declares 2, every other stage the default 1 —
    # so a one-run hold is provisional and a one-run locomote stage is not.
    assert (by_id["hold"]["certification_seeds"], by_id["hold"]["provisional"]) == (2, True)
    assert (by_id["locomote"]["certification_seeds"], by_id["locomote"]["provisional"]) == (1, False)
    # The six-heading certificate (D-D32) headlines the grouped bound over seeds clean at every heading.
    assert by_id["hold"]["headline"] == [
        {
            "key": "stance_heading_clean_seed_lcb",
            "label": "seeds clean at all six headings LCB95",
            "value": None,
            "unit": "ratio",
        },
        {
            "key": "stance_heading_clean_seed_fraction",
            "label": "seeds clean at all six headings",
            "value": None,
            "unit": "percent",
        },
    ]
    # A failed deliverable keeps its gate-kind headline: since decision D-D62 the locomote stage's
    # command_tracking/v1 statistics, the cruise family's success bound and the stand family's hold fraction, null
    # until the summary carries them (D-A9, deferred by D-B15); the forward locomote stage's velocity headline left
    # with its gate.
    assert by_id["locomote"]["gate_kind"] == "command_tracking/v1"
    assert by_id["locomote"]["headline"] == [
        {
            "key": "command_cruise_success_lcb",
            "label": "cruise episodes on the command LCB95",
            "value": None,
            "unit": "ratio",
        },
        {
            "key": "command_stand_success_fraction",
            "label": "stand episodes holding the stop",
            "value": None,
            "unit": "percent",
        },
    ]
    # The ladder velocity is untouched by the per-deliverable rows, and no stage-3 headline exists (D-D59).
    assert "stage3_success_rate" not in result
    assert result["max_average_forward_velocity"] == 3.47
    # The exported provenance is the same six-key identity/status surface a
    # v2 row exports: the validated block's deliverables map, primary and
    # target are published only through the rows above, never duplicated
    # under a second shape the CATALOG ROWS contract does not name.
    assert sorted(result["provenance"]) == [
        "config_hash",
        "evaluation_episodes",
        "model_hash",
        "model_revision_status",
        "repository_commit",
        "verification_status",
    ]


def test_provisional_is_rederived_from_the_current_config(tmp_path: Path, monkeypatch: Any) -> None:
    """Decision D-B10: the catalog re-derives ``provisional`` from the CURRENT ``certification_seeds``.

    A hold bundle recorded at n = 1 under a bar of 1 (``provisional: false``
    when written) is relabelled provisional once the config declares 2,
    without republishing; the same bundle with two runs recorded is not.
    The recorded pair is validated (the schema refuses an inconsistent one)
    but never re-served over the current bar.
    """
    summary = _tyrannosaurus_rex_v5_summary({"1": True, "2": True}, target="2", primary="2", bundle_status="complete")
    stance = summary["provenance"]["deliverables"]["1"]
    stance.update({"certification_seeds": 1, "provisional": False})

    row = next(r for r in _build_result_from(tmp_path, monkeypatch, summary)["deliverables"] if r["id"] == "hold")
    assert (row["replication_count"], row["certification_seeds"], row["provisional"]) == (1, 2, True)

    stance["replication"] = {
        "count": 2,
        "runs": [
            {"run_id": "tyrannosaurus_rex-anatomical-test", "training_seed": 42},
            {"run_id": "tyrannosaurus_rex-anatomical-seed-44", "training_seed": 44},
        ],
    }
    stance.update({"certification_seeds": 2, "provisional": False})
    row = next(r for r in _build_result_from(tmp_path, monkeypatch, summary)["deliverables"] if r["id"] == "hold")
    assert (row["replication_count"], row["certification_seeds"], row["provisional"]) == (2, 2, False)

    # A recorded pair that contradicts itself is a schema failure, never a
    # silently reduced count.
    stance.update({"certification_seeds": 2, "provisional": True})
    with pytest.raises(CatalogError, match="provisional must equal replication.count < certification_seeds"):
        _build_result_from(tmp_path, monkeypatch, summary)


def test_stage_rows_carry_the_current_certification_seeds() -> None:
    """Every stage row exports ``certification_seeds`` top-level (never inside the gate): two hold stages 2, else 1."""
    for model_id, entry in _models(build_catalog()).items():
        expected = current_certification_seeds(model_id)
        for stage in entry["stages"]:
            assert stage["certification_seeds"] == expected[stage["id"]]
            assert "certification_seeds" not in stage["advancement_gate"]
            assert stage["certification_seeds"] == (
                2
                if (model_id, stage["id"]) in {(TYRANNOSAURUS_REX, "hold"), (VELOCIRAPTOR_MONGOLIENSIS, "hold")}
                else 1
            )


@pytest.mark.parametrize(
    ("gate_kind", "statistics"),
    [
        # A hold stage certified under v1 (every trex hold stage before physics r8)
        # headlines v1's statistics even now that the stage declares v2: the
        # headline follows the gate that certified the deliverable.
        ("hold_quality/v1", {"unsupported_duty_ucb": 0.01, "full_horizon_fraction": 0.99}),
        ("hold_quality/v2", {"stance_clean_lcb": 0.887, "stance_clean_fraction": 0.975}),
    ],
)
def test_v4_headline_reads_the_statistic_the_summary_records(
    tmp_path: Path, monkeypatch: Any, gate_kind: str, statistics: dict[str, float]
) -> None:
    """A hold statistic recorded in the summary stage row surfaces in the headline.

    Phase A summaries record none (so the value is null, D-A9), but the
    headline is valued from the summary stage AS WRITTEN, not from the
    ladder projection that carries only the fixed ladder columns: Phase
    B's export must surface without a second catalog edit.
    """
    summary = _tyrannosaurus_rex_v5_summary({"1": True, "2": True}, target="2", primary="2", bundle_status="complete")
    summary["stages"]["1"]["gate_kind"] = gate_kind
    summary["provenance"]["deliverables"]["1"]["gate_kind"] = gate_kind
    summary["stages"]["1"].update(statistics)

    result = _build_result_from(tmp_path, monkeypatch, summary)

    stance = next(row for row in result["deliverables"] if row["id"] == "hold")
    assert stance["gate_kind"] == gate_kind
    assert [(metric["key"], metric["value"]) for metric in stance["headline"]] == list(statistics.items())
    # The ladder row keeps its fixed columns: the statistic is not projected there.
    assert not set(statistics) & set(result["stages"][0])


def test_v4_summary_whose_primary_is_spelled_by_id_over_numeric_keys_is_rejected(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """A primary that names a stage by id while the deliverables are keyed by number fails closed.

    The primary is a KEY of provenance.deliverables; "locomote" over a map
    keyed "1", "2" resolves to a stage but matches no key.  The shared
    validator rejects it with a message naming the keys (a CatalogError
    here, never a bare StopIteration escaping ``python -m ...species_catalog``).
    """
    summary = _tyrannosaurus_rex_v5_summary(
        {"1": True, "2": True}, target="2", primary="locomote", bundle_status="complete"
    )
    with pytest.raises(CatalogError, match=r"'locomote', which is not a key of provenance.deliverables \['1', '2'\]"):
        _build_result_from(tmp_path, monkeypatch, summary)


def test_v4_summary_whose_primary_is_uncertified_is_rejected(tmp_path: Path, monkeypatch: Any) -> None:
    """The catalog never headlines a failed leaf: an uncertified primary is fatal."""
    summary = _tyrannosaurus_rex_v5_summary({"1": True, "2": False}, target="2", primary="2", bundle_status="partial")
    with pytest.raises(CatalogError, match="not certified"):
        _build_result_from(tmp_path, monkeypatch, summary)

    # A certified primary that is not the one the deliverables and target
    # imply (locomote is the certified target, so hold cannot be primary).
    summary = _tyrannosaurus_rex_v5_summary({"1": True, "2": True}, target="2", primary="1", bundle_status="complete")
    with pytest.raises(CatalogError, match="is not the one its deliverables and target"):
        _build_result_from(tmp_path, monkeypatch, summary)

    summary = _tyrannosaurus_rex_v5_summary({"1": True, "2": False}, target="2", primary=None, bundle_status="partial")
    with pytest.raises(CatalogError, match="no primary deliverable"):
        _build_result_from(tmp_path, monkeypatch, summary)


def test_v4_summary_with_unknown_deliverable_stage_is_rejected(tmp_path: Path, monkeypatch: Any) -> None:
    """A deliverable key outside the species' manifest vocabulary fails closed."""
    summary = _tyrannosaurus_rex_v5_summary({"1": True, "2": True}, target="2", primary="2", bundle_status="complete")
    summary["provenance"]["deliverables"]["follow_direction"] = deepcopy(summary["provenance"]["deliverables"]["2"])
    with pytest.raises(CatalogError, match="follow_direction"):
        _build_result_from(tmp_path, monkeypatch, summary)


def test_walk_only_v4_summary_is_publishable(tmp_path: Path, monkeypatch: Any) -> None:
    """A locomote-targeted run, the whole chain since decision D-D59, publishes (plan §8.5) with no stage-3 headline."""
    summary = _tyrannosaurus_rex_v5_summary({"1": True, "2": True}, target="2", primary="2", bundle_status="complete")

    result = _build_result_from(tmp_path, monkeypatch, summary)

    assert [row["id"] for row in result["deliverables"]] == ["hold", "locomote"]
    assert all(row["certified"] for row in result["deliverables"])
    assert result["primary_deliverable"] == "2"
    assert result["target_deliverable"] == "2"
    assert "stage3_success_rate" not in result
    assert [stage["id"] for stage in result["stages"]] == ["hold", "locomote"]


@pytest.mark.parametrize(
    ("gate_kind", "stage_row", "current_gate", "expected"),
    [
        (
            "hold_quality/v1",
            {"avg_forward_vel": 0.02},
            {"min_full_horizon_fraction": 0.95},
            [("unsupported_duty_ucb", None, "ratio"), ("full_horizon_fraction", None, "percent")],
        ),
        # The statistic recorded (Phase B's export): the value passes through.
        (
            "hold_quality/v1",
            {"unsupported_duty_ucb": 0.01, "full_horizon_fraction": 0.99},
            {"min_full_horizon_fraction": 0.95},
            [("unsupported_duty_ucb", 0.01, "ratio"), ("full_horizon_fraction", 0.99, "percent")],
        ),
        (
            "recover_quality/v1",
            {},
            {"min_recovery_success_lcb": 0.3},
            [("recovery_success_lcb", None, "ratio")],
        ),
        (
            "recover_quality/v1",
            {"recovery_success_lcb": 0.42},
            {"min_recovery_success_lcb": 0.3},
            [("recovery_success_lcb", 0.42, "ratio")],
        ),
        (
            "reward_and_length/v1",
            {"avg_forward_vel": 3.47, "mean_success_rate": None},
            {"min_avg_forward_velocity": 1.0},
            [("avg_forward_vel", 3.47, "m/s")],
        ),
        # A success rate is never a headline: the success floor left with the hunt nodes (decision D-D59).
        (
            "reward_and_length/v1",
            {"avg_forward_vel": 1.68, "mean_success_rate": 0.9667},
            {"min_avg_forward_velocity": 2.0},
            [("avg_forward_vel", 1.68, "m/s")],
        ),
        # A reward-only rail headlines nothing: no floor is declared.
        ("reward_and_length/v1", {"avg_forward_vel": 0.02}, {"min_avg_reward": 1050.0}, []),
        (
            "hold_quality/v2",
            {"mean_success_rate": 1.0},
            {"min_clean_stance_lcb": 0.8},
            [("stance_clean_lcb", None, "ratio"), ("stance_clean_fraction", None, "percent")],
        ),
        ("none/v1", {"mean_success_rate": 1.0}, {}, []),
        # Unrecorded gate kind: nothing measured, nothing headlined.
        (None, {"mean_success_rate": 1.0}, {}, []),
    ],
)
def test_headline_metric_by_gate_kind(
    gate_kind: str | None,
    stage_row: dict[str, Any],
    current_gate: dict[str, Any],
    expected: list[tuple[str, Any, str]],
) -> None:
    """The headline is chosen by the certifying gate kind and valued from the stage row.

    Hold and recover name their statistics with null values in Phase A
    (D-A9) and carry the value through as soon as the summary stage records
    it; reward_and_length headlines velocity when the current gate declares
    its floor; none/v1 and an unrecorded kind headline nothing.
    """
    headline = _deliverable_headline(gate_kind, stage_row, current_gate)
    assert [(metric["key"], metric["value"], metric["unit"]) for metric in headline] == expected
    assert all(set(metric) == {"key", "label", "value", "unit"} for metric in headline)


def test_unknown_gate_kind_has_no_headline_and_is_fatal() -> None:
    """A kind the registry does not know is a catalog failure that names the registry."""
    with pytest.raises(CatalogError, match="_HEADLINE_BY_GATE_KIND"):
        _deliverable_headline("tracking_quality/v1", {}, {})


def test_a_deliverable_certified_under_the_retired_task_success_gate_is_fatal_naming_the_decision() -> None:
    """task_success/v1 left with the hunt nodes (decision D-D59): its headline went too, and the refusal says why."""
    with pytest.raises(
        CatalogError, match=r"gate_kind 'task_success/v1' was removed with the hunt nodes \(decision D-D59\)"
    ):
        _deliverable_headline("task_success/v1", {"selected_model_success_lcb": 0.5006}, {})


def test_a_stance_v2_stage_exports_and_renders_its_own_criteria() -> None:
    """hold_quality/v2 (D-D23): its keys are exported on a v2 stage and on no other, and rendered by key.

    A stage on any other kind (the compsognathus robot's hold stage keeps v1) exports
    exactly the keys it always did, and the website adapter declares the v2
    keys as optional (it pins the exported keys both ways); the v2 rendering
    names the bound, the per-episode criteria under their TOML keys, both
    rails as "reward rail", and where the verdict comes from -- and no
    consecutive-passes tail, since the manager refuses the kind.
    """
    from environments.shared.species_catalog import _advancement_gate, _format_advancement_gate
    from environments.shared.stage_manifest import load_stage_manifest

    from .stance_v2_helpers import V2_CURRICULUM

    entry = load_stage_manifest(ModelId("compsognathus_longipes", "robot")).resolve(1)
    v1_curriculum = load_stage_config(ModelId("compsognathus_longipes", "robot"), 1)["curriculum_kwargs"]
    assert v1_curriculum["gate_kind"] == "hold_quality/v1"
    v1_gate = _advancement_gate(entry, v1_curriculum)
    assert "min_clean_stance_lcb" not in v1_gate and "max_sole_corner_lift_m" not in v1_gate
    gate = _advancement_gate(entry, {**V2_CURRICULUM, "min_avg_reward_statue_ratio": 0.6})
    assert set(gate) - set(v1_gate) >= {"min_clean_stance_lcb", "settle_steps", "max_sole_corner_lift_m"}
    assert gate["min_clean_stance_lcb"] == 0.8 and gate["min_support_geom_duty"] is None
    text = _format_advancement_gate(gate)
    assert text.startswith("clean hold episodes LCB95 ≥ 0.8 over ≥ 40 episodes (settle 200 steps)")
    assert "min_all_feet_support ≥ 0.98" in text and "max_settle_peak_floor_force_bw ≤ 1.5" in text
    assert "min_foot_load_share_statue_ratio ≥ 0.8" in text
    assert "reward rail ≥ 0.6 × the statue's" in text
    assert "min_support_geom_duty" not in text  # undeclared criteria are not rendered
    assert "consecutive passes" not in text and "verdict from the floor-truth stance_gate_report.json" in text


def test_every_registered_gate_kind_has_a_headline() -> None:
    """The headline registry is keyed by exactly the schema's gate kinds.

    A gate kind added to curriculum.gate_schema.GATE_KINDS without a
    headline entry would publish metric-less deliverables; a stale entry
    would describe a gate nothing declares.
    """
    assert set(_HEADLINE_BY_GATE_KIND) == set(GATE_KINDS)


def test_deliverable_metrics_cover_every_declared_deliverable() -> None:
    """Every manifest deliverable of every model has a stable-baselines3 definition.

    The rows resolve exactly as the notebook's BEHAVIOR knob does, so the
    published semantics attach to the node a chain would actually target.
    """
    catalog = build_catalog()
    for model_id, entry in _models(catalog).items():
        manifest = load_stage_manifest(model_id)
        metrics = entry["deliverable_metrics"]
        assert metrics, model_id
        for metric in metrics:
            assert set(metric) == {"deliverable", "stage_id", "backends", "key", "label", "definition"}
            assert manifest.resolve_behavior(metric["deliverable"]).id == metric["stage_id"]
        sb3_covered = {metric["stage_id"] for metric in metrics if "stable-baselines3" in metric["backends"]}
        assert {node.id for node in manifest.deliverables} <= sb3_covered, model_id
        # The per-backend success metrics are untouched beside them.
        assert entry["success_metrics"]
        assert all(set(metric) == {"backends", "key", "label", "definition"} for metric in entry["success_metrics"])

    with pytest.raises(CatalogError, match=r"missing \['locomote'\]"):
        _build_deliverable_metrics(
            VELOCIRAPTOR_MONGOLIENSIS,
            [
                {
                    "deliverable": "hold",
                    "backends": ["stable-baselines3"],
                    "key": "k",
                    "label": "l",
                    "definition": "d",
                },
            ],
            {"stable-baselines3", "jax-mjx"},
        )


def _metric(deliverable: str, *backends: str) -> dict[str, Any]:
    # No backend named means the evidence backend, stable-baselines3.
    scoped = list(backends) or ["stable-baselines3"]
    return {"deliverable": deliverable, "backends": scoped, "key": "k", "label": "l", "definition": "d"}


def test_deliverable_metrics_reject_unknown_and_duplicate_scopes() -> None:
    """Label resolution follows the manifest; unknown names, backends and duplicate scopes fail closed."""
    # "hold" is the hold node on every model, "recover" the trex recover node and "locomote" the locomote node,
    # each its id and its label since decision D-D82 (it renamed the labels "stance", of decision D-D38, and "walk"
    # with their ids, and the id "recovery" to "recover", the label of decision D-D35); a stage id names its node too.
    tyrannosaurus_rex = _build_deliverable_metrics(
        TYRANNOSAURUS_REX,
        [_metric("hold"), _metric("recover"), _metric("locomote")],
        {"stable-baselines3", "jax-mjx"},
    )
    assert [(metric["deliverable"], metric["stage_id"]) for metric in tyrannosaurus_rex] == [
        ("hold", "hold"),
        ("recover", "recover"),
        ("locomote", "locomote"),
    ]
    by_id = _build_deliverable_metrics(
        TYRANNOSAURUS_REX,
        [_metric("hold"), _metric("recover"), _metric("locomote")],
        {"stable-baselines3"},
    )
    assert [metric["stage_id"] for metric in by_id] == [metric["stage_id"] for metric in tyrannosaurus_rex]
    velociraptor_mongoliensis = _build_deliverable_metrics(
        VELOCIRAPTOR_MONGOLIENSIS,
        [_metric("hold"), _metric("locomote")],
        {"stable-baselines3", "jax-mjx"},
    )
    assert [metric["stage_id"] for metric in velociraptor_mongoliensis] == ["hold", "locomote"]
    # The labels decision D-D82 renamed ("stance" and "walk", until then each node's label) are refused naming the
    # rename, never aliased.
    for old, new in (("stance", "hold"), ("walk", "locomote")):
        with pytest.raises(CatalogError) as excinfo:
            _build_deliverable_metrics(VELOCIRAPTOR_MONGOLIENSIS, [_metric(old)], {"stable-baselines3"})
        assert str(excinfo.value) == (
            f"velociraptor_mongoliensis/anatomical deliverable metric 1 names unknown deliverable '{old}': "
            f"velociraptor_mongoliensis/anatomical has no behavior '{old}': '{old}' was renamed to '{new}' "
            f"(decision D-D82); use '{new}'"
        )

    with pytest.raises(CatalogError, match="unknown deliverable 'follow_direction'"):
        _build_deliverable_metrics(TYRANNOSAURUS_REX, [_metric("follow_direction")], {"stable-baselines3"})
    with pytest.raises(CatalogError, match="unknown backends: \\['torch'\\]"):
        _build_deliverable_metrics(TYRANNOSAURUS_REX, [_metric("hold", "torch")], {"stable-baselines3"})
    with pytest.raises(CatalogError, match="does not train: \\['jax-mjx'\\]"):
        _build_deliverable_metrics(
            ModelId("compsognathus_longipes", "anatomical"), [_metric("hold", "jax-mjx")], {"stable-baselines3"}
        )
    # The recover node's stage id "recovery", its second spelling beside the label "recover" until decision D-D82
    # renamed the id to the label, is refused naming the rename, never counted as that node.
    with pytest.raises(CatalogError) as excinfo:
        _build_deliverable_metrics(TYRANNOSAURUS_REX, [_metric("recover"), _metric("recovery")], {"stable-baselines3"})
    assert str(excinfo.value) == (
        "tyrannosaurus_rex/anatomical deliverable metric 2 names unknown deliverable 'recovery': "
        "tyrannosaurus_rex/anatomical has no behavior 'recovery': 'recovery' was renamed to 'recover' "
        "(decision D-D82); use 'recover'"
    )
    # One spelling twice is a duplicate scope.
    with pytest.raises(CatalogError, match="more than one deliverable metric for stage 'hold'"):
        _build_deliverable_metrics(TYRANNOSAURUS_REX, [_metric("hold"), _metric("hold")], {"stable-baselines3"})
    # "stand", the hold node's label until decision D-D38 (then "stance" until D-D82), is retired: refused naming
    # both renames and "hold", not aliased.
    with pytest.raises(
        CatalogError,
        match=re.escape("unknown deliverable 'stand'")
        + ".*"
        + re.escape(
            "'stand' was renamed to 'stance' (decision D-D38) and 'stance' to 'hold' (decision D-D82); use 'hold'"
        ),
    ):
        _build_deliverable_metrics(VELOCIRAPTOR_MONGOLIENSIS, [_metric("stand")], {"stable-baselines3"})
    # "hunt", the removed hunt nodes' label (decision D-D59), is retired too: refused naming "walk" and its rename to
    # "locomote", on every model.
    for model_id in (VELOCIRAPTOR_MONGOLIENSIS, TYRANNOSAURUS_REX, ALLOSAURUS_FRAGILIS):
        with pytest.raises(
            CatalogError,
            match=re.escape("unknown deliverable 'hunt'")
            + ".*"
            + re.escape(
                "'hunt' was removed with every node it labelled (decision D-D59) and 'walk', the behavior those nodes "
                "were trained from, was renamed to 'locomote' (decision D-D82); use 'locomote'"
            ),
        ):
            _build_deliverable_metrics(model_id, [_metric("hunt")], {"stable-baselines3"})
    # "recover" names nothing on a model without a recover node.
    with pytest.raises(CatalogError, match="unknown deliverable 'recover'"):
        _build_deliverable_metrics(VELOCIRAPTOR_MONGOLIENSIS, [_metric("recover")], {"stable-baselines3"})


def test_deliverable_metrics_for_reward_gated_stance_say_so() -> None:
    """Reward-cleared hold is labelled by gate kind, never claimed as hold quality (plan §4.8)."""
    models = _models(build_catalog())

    def stance_definition(model_id: ModelId) -> str:
        return next(
            str(metric["definition"])
            for metric in models[model_id]["deliverable_metrics"]
            if metric["stage_id"] == "hold" and "stable-baselines3" in metric["backends"]
        )

    for model_id in (BRACHIOSAURUS_ALTITHORAX, DIBOTHROSUCHUS_ELAPHROS):
        definition = stance_definition(model_id)
        assert "reward_and_length/v1" in definition, model_id
        assert "statue" in definition, model_id
        assert "certified hold quality" in definition, model_id
    # A hold-quality hold stage names the kind its stage declares today: trex moved to
    # hold_quality/v2 with physics r8 (D-D24), velociraptor from the reward gate
    # with physics r3 (D-D25) and the anatomical compsognathus with physics r2
    # (D-D26); trex and the anatomical compsognathus to the six-heading
    # certificate (D-D32), and velociraptor with the decision of 2026-11-06, whose definition names
    # the v2 decision it applies at each heading; the compsognathus robot keeps v1.
    expected = {
        TYRANNOSAURUS_REX: "hold_quality_heading/v1",
        VELOCIRAPTOR_MONGOLIENSIS: "hold_quality_heading/v1",
        COMPSOGNATHUS_LONGIPES: "hold_quality_heading/v1",
        COMPSOGNATHUS_LONGIPES_ROBOT: "hold_quality/v1",
        TRICERATOPS_HORRIDUS: "hold_quality/v2",
        # The robot adopted the six-heading certificate in decision D52.
        TRICERATOPS_HORRIDUS_ROBOT: "hold_quality_heading/v1",
    }
    for model_id, kind in expected.items():
        assert current_gate_kinds(model_id)["hold"] == kind, model_id
        definition = stance_definition(model_id)
        assert kind in definition, model_id
        if kind == "hold_quality_heading/v1":
            assert "hold_quality/v2 decision" in definition and "hold_quality/v1" not in definition, model_id
            assert "-90, -45, 0, 45, 90 and 180 degrees" in definition, model_id
        else:
            other = "hold_quality/v1" if kind == "hold_quality/v2" else "hold_quality/v2"
            assert other not in definition and "hold_quality_heading/v1" not in definition, model_id


def test_species_manifest_schema_version_is_3(tmp_path: Path) -> None:
    """The committed manifest is schema 3 and the reader refuses schema 2.

    Re-pinned 2 -> 3 on 2026-10-11 (decision D-D33): one table per species, one per embodiment.
    """
    manifest_text = DEFAULT_MANIFEST_PATH.read_text(encoding="utf-8")
    with DEFAULT_MANIFEST_PATH.open("rb") as handle:
        assert tomllib.load(handle)["schema_version"] == 3
    stale = tmp_path / "species_manifest.toml"
    stale.write_text(manifest_text.replace("schema_version = 3", "schema_version = 2", 1), encoding="utf-8")
    with pytest.raises(CatalogError, match="declares schema_version 2; this reader accepts 3"):
        build_catalog(stale)


def _video(stage: "int | str") -> dict[str, Any]:
    return {
        "stage": stage,
        "path": "website/static/videos/tyrannosaurus_rex_anatomical_ppo_stage1_best.mp4",
        "algorithm": "PPO",
        "backend": "stable-baselines3",
        "model_revision_status": "historical",
        "verification_status": "unverified",
    }


def test_stage_videos_accept_ids_and_integer_aliases_interchangeably() -> None:
    """Videos are keyed by stage id; the legacy integer is an alias, and both together are a duplicate."""
    by_id = _build_stages(TYRANNOSAURUS_REX, [_video("hold")])
    by_number = _build_stages(TYRANNOSAURUS_REX, [_video(1)])
    assert by_id == by_number
    assert by_id[0]["video"] is not None
    assert by_id[0]["video"]["path"] == "/videos/tyrannosaurus_rex_anatomical_ppo_stage1_best.mp4"

    with pytest.raises(CatalogError, match="duplicate stage video"):
        _build_stages(TYRANNOSAURUS_REX, [_video("hold"), _video(1)])
    # A semantic-only stage is reachable by its id.
    recovery = next(
        stage for stage in _build_stages(TYRANNOSAURUS_REX, [_video("recover")]) if stage["id"] == "recover"
    )
    assert recovery["video"] is not None
    with pytest.raises(CatalogError, match="unknown stage"):
        _build_stages(TYRANNOSAURUS_REX, [_video("follow_direction")])


def test_committed_stage_videos_are_keyed_by_id() -> None:
    """The committed manifest spells every stage video by id, and the generated rows are unchanged."""
    with DEFAULT_MANIFEST_PATH.open("rb") as handle:
        manifest = tomllib.load(handle)
    models = [
        (ModelId(species, embodiment), table)
        for species, species_table in manifest["species"].items()
        for embodiment, table in species_table["embodiments"].items()
    ]
    assert models
    for model_id, table in models:
        declared = {entry.id for entry in load_stage_manifest(model_id).stages}
        for video in table.get("stage_videos", []):
            assert isinstance(video["stage"], str), (model_id, video["stage"])
            assert video["stage"] in declared
    # Migration is presentation-neutral: the committed rows still label the
    # six historical videos (eight until the two stage-3 hunt videos left
    # with decision D-D59) exactly as test_catalog_labels_published_videos
    # pins, keyed onto the stage rows by id.
    videos = {
        (model_id, stage["id"]): stage["video"]["path"]
        for model_id, entry in _models(build_catalog()).items()
        for stage in entry["stages"]
        if stage["video"] is not None
    }
    assert videos[(TYRANNOSAURUS_REX, "hold")] == "/videos/tyrannosaurus_rex_anatomical_ppo_stage1_best.mp4"
    assert (
        videos[(BRACHIOSAURUS_ALTITHORAX, "locomote")]
        == "/videos/brachiosaurus_altithorax_anatomical_ppo_stage2_best.mp4"
    )
    assert (TYRANNOSAURUS_REX, "recover") not in videos
    assert not any(stage_id == "behavior" for _, stage_id in videos)


def test_readme_species_table_renders_recipe_edges() -> None:
    """The SPECIES table gains Recipe and Warm-start-from columns (D-A10), parent named by its row label."""
    rendered = render_readme_species(build_catalog())
    assert (
        "| Current stage | Recipe | Warm-start from | Objective | SB3 configured budget | SB3 early-advancement gate |"
        in rendered
    )
    assert "| 1 — Hold | hold (deliverable) | — |" in rendered
    assert "| recover — Recover | recover (deliverable) | 1 — Hold |" in rendered
    assert "| 2 — Locomote | locomote (deliverable) | 1 — Hold |" in rendered
    # No hunt row since decision D-D59.
    assert "hunt (deliverable)" not in rendered and "| 3 — " not in rendered
    assert "**Per-deliverable success semantics:**" in rendered
    # Every model names its deliverables by recipe label (D-D35): the robot's hold stage is "hold" and its recover
    # stage "recover", each its id and its label since decision D-D82.
    assert "- **hold (1 — Hold) · Stable-Baselines3 — Hold quality (hold_quality/v1):**" in rendered
    assert (
        "- **recover (recover — Recover) · Stable-Baselines3 — Recovery under pushes (recover_quality/v1):**"
        in rendered
    )
    assert "- **recovery (" not in rendered and "- **stand (" not in rendered
    assert "- **stance (" not in rendered and "- **walk (" not in rendered
    assert "- **hold (1 — Hold) · Stable-Baselines3 — Reward-gated hold (reward_and_length/v1):**" in rendered
    # The velociraptor hold stage certifies under the floor-truth gate since physics r3 (D-D25), judged at six
    # headings since its heading-free observation (2026-11-06), as the trex and anatomical compsognathus hold
    # stages are.
    assert (
        "- **hold (1 — Hold) · Stable-Baselines3 — Hold quality at six headings (hold_quality_heading/v1):**"
        in rendered
    )
    assert "Hold quality (hold_quality/v2)" not in rendered


#: The RESULTS preamble, then the line an empty block ends on (decision D-D59 deleted every committed summary).
RESULTS_PREAMBLE = (
    "The summaries below are historical experiment records generated from the versioned JSON files under\n"
    "`results/`. They are not evidence for the current model revision unless provenance is marked both current\n"
    "and verified. Current stage budgets may therefore differ from the steps reported here.\n"
)
NO_RESULTS_LINE = "No result summary is published under `results/` at present.\n"


def test_readme_results_block_says_no_summary_is_published() -> None:
    """With no committed summary (decision D-D59 deleted the four historical ladder summaries, whose last stage was a
    hunt), the generated RESULTS block is the preamble and one line saying so, on the catalog page as rendered."""
    catalog = build_catalog()
    expected = RESULTS_PREAMBLE + "\n" + NO_RESULTS_LINE
    assert render_readme_results(catalog).rstrip() + "\n" == expected
    assert render_readme_results(catalog, page_dir=CATALOG_PAGE_DIR).rstrip() + "\n" == expected
    committed = DEFAULT_CATALOG_PAGE_PATH.read_text(encoding="utf-8")
    begin, end = "<!-- BEGIN GENERATED: RESULTS -->\n", "<!-- END GENERATED: RESULTS -->"
    assert committed.count(begin) == 1 and committed.count(end) == 1
    assert committed.split(begin, 1)[1].split(end, 1)[0] == expected
    assert "GENERATED: RESULTS" not in DEFAULT_README_PATH.read_text(encoding="utf-8")


def test_readme_results_block_renders_a_historical_summary_with_stance_labels(tmp_path: Path, monkeypatch: Any) -> None:
    """A historical section renders its stage rows as D-A10's golden held them, the hold label normalized, and
    one Deliverables line.

    D-A10's golden pinned the block of the four committed summaries byte for byte; with those summaries deleted
    (decision D-D59) the stage rows are pinned on the historical fixture, whose two stage rows are the hold and
    locomote rows of the velociraptor PPO section that golden held (``1 — Balance`` relabelled ``1 — Hold``, as it
    was ``1 — Stance`` from the amendment of 2026-10-10 until decision D-D82; the recorded ``locomotion`` name is
    shown as recorded, never aliased), and whose run total is re-summed over those two stages.  Its schema-5
    deliverable records add the Deliverables line a schema-2 ladder section never had (decision D-D63 retired schema
    2); the hold deliverable is provisional against the velociraptor's current two certification seeds.  The
    empty-block line is not emitted.
    """
    from environments.shared import species_catalog

    catalog = build_catalog()
    summary_path = tmp_path / "summary.json"
    summary_path.write_text(json.dumps(_published_summary()), encoding="utf-8")
    monkeypatch.setattr(species_catalog, "_repo_path", lambda relative_path, *, field: summary_path)
    relative = "results/velociraptor_mongoliensis/anatomical/ppo/summary.json"
    _models(catalog)[VELOCIRAPTOR_MONGOLIENSIS]["historical_results"] = [
        _build_result(VELOCIRAPTOR_MONGOLIENSIS, relative)
    ]
    walk_definition = next(
        metric["definition"]
        for metric in _models(catalog)[VELOCIRAPTOR_MONGOLIENSIS]["success_metrics"]
        if "stable-baselines3" in metric["backends"]
    )
    section = (
        "### Velociraptor mongoliensis (Anatomical) (PPO · Stable-Baselines3) — 2026-03-15\n"
        "\n"
        "**Provenance:** Historical model; unverified; evaluation episode count not recorded; Stable-Baselines3 "
        "(version not recorded). **Run total:** 14M steps; 7:33:20. "
        "[Source summary](results/velociraptor_mongoliensis/anatomical/ppo/summary.json).\n"
        "\n"
        "| Stage | Best eval reward | Avg. forward velocity | Task success | Trained steps | Passed |\n"
        "|---|---:|---:|---:|---:|---:|\n"
        "| 1 — Hold | 1964.43 | 0.11 m/s | — | 6M | passed retired gate (reward gate) |\n"
        "| 2 — Locomotion | 2678.68 | 3.47 m/s | — | 8M | passed retired gate (reward gate) |\n"
        "\n"
        "**Deliverables:** 1 — hold (certified; gate reward_and_length/v1; 1 run of 2 seeds; provisional) · "
        "2 — locomote (certified, primary; gate reward_and_length/v1; 1 run of 1 seed)\n"
        "\n"
        f"**Current Stable-Baselines3 catalog definition for this task label:** {walk_definition}\n"
    )
    assert render_readme_results(catalog).rstrip() + "\n" == RESULTS_PREAMBLE + "\n" + section
    on_page = section.replace("](results/", "](../results/")
    assert render_readme_results(catalog, page_dir=CATALOG_PAGE_DIR).rstrip() + "\n" == (
        RESULTS_PREAMBLE + "\n" + on_page
    )


def test_readme_species_summary_rows_keep_anchors_and_resolve() -> None:
    """One README row per model keeps its public anchor, and its three links resolve (cleanup CU-17).

    The anchor is the model's ``<species>-<embodiment>`` (decision D-D33; the
    retired IDs and aliases have none).  The catalog-entry link lands on that
    anchor in docs/SPECIES_CATALOG.md, and the README link on the species'
    README.  The model-page link is built from the model, so
    ``website/docs/models/<species>/<embodiment>.mdx`` exists, sets no
    ``slug`` of its own and renders the entry (``SpeciesCatalog``).
    """
    catalog = build_catalog()
    rendered = render_readme_species_summary(catalog)
    rows = [line for line in rendered.splitlines() if line.startswith("| <a id=")]
    assert len(rows) == len(catalog["models"])
    page = DEFAULT_CATALOG_PAGE_PATH.read_text(encoding="utf-8")
    for entry, row in zip(catalog["models"], rows, strict=True):
        model_id = ModelId.from_record(entry)
        assert row.count("|") == 7, "a manifest field must not carry a table pipe"
        assert f'<a id="{model_id.anchor}"></a>' in row
        assert f'<a id="{model_id.anchor}"></a>' in page
        package_readme = Path(entry["model"]["path"]).parents[2] / "README.md"
        assert package_readme == Path("environments") / model_id.species / "README.md"
        assert f"]({package_readme.as_posix()})" in row
        assert (REPOSITORY_ROOT / package_readme).is_file()
        assert f"](docs/SPECIES_CATALOG.md#{model_id.anchor})" in row
        assert f"](https://mesozoiclabs.com/docs/models/{model_id.species}/{model_id.embodiment})" in row
        model_page = REPOSITORY_ROOT / "website" / "docs" / "models" / model_id.species / f"{model_id.embodiment}.mdx"
        assert model_page.is_file()
        model_source = model_page.read_text(encoding="utf-8")
        assert "slug:" not in model_source.split("---", 2)[1]
        assert "<SpeciesCatalog species={" in model_source
    committed = DEFAULT_README_PATH.read_text(encoding="utf-8")
    begin, end = "<!-- BEGIN GENERATED: SPECIES -->\n", "\n<!-- END GENERATED: SPECIES -->"
    assert committed.split(begin, 1)[1].split(end, 1)[0] == rendered


def _markdown_anchors(path: Path) -> set[str]:
    """The fragments a Markdown file serves: its ``<a id>`` anchors and GitHub's heading slugs."""
    anchors: set[str] = set()
    slugs: dict[str, int] = {}
    fenced = False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.lstrip().startswith("```"):
            fenced = not fenced
        if fenced:
            continue
        anchors.update(re.findall(r'<a id="([^"]+)"', line))
        heading = re.match(r"#{1,6} +(.+?) *$", line)
        if heading:
            slug = re.sub(r"[^\w\- ]", "", heading.group(1).replace("`", "").lower()).replace(" ", "-")
            anchors.add(f"{slug}-{slugs[slug]}" if slug in slugs else slug)
            slugs[slug] = slugs.get(slug, 0) + 1
    return anchors


def test_catalog_page_is_generated_whole_and_its_links_resolve() -> None:
    """docs/SPECIES_CATALOG.md is exactly the generator's output, and its links resolve (cleanup CU-17).

    Every relative link on the page, and every link into it from the root
    README, the species READMEs and docs/, reaches a file and, where it names
    one, an anchor or heading on it: the page's ``../README.md#species`` and
    the docs' ``SPECIES_CATALOG.md#training-results`` among them.
    """
    page = DEFAULT_CATALOG_PAGE_PATH.read_text(encoding="utf-8")
    assert page == render_catalog_page(build_catalog())
    link = re.compile(r"\]\(([^)\s]+)\)")
    outbound = [(DEFAULT_CATALOG_PAGE_PATH, target) for target in link.findall(page)]
    sources = [DEFAULT_README_PATH, *REPOSITORY_ROOT.glob("environments/*/README.md")]
    inbound = [
        (source, target)
        for source in [*sources, *REPOSITORY_ROOT.glob("docs/*.md")]
        for target in link.findall(source.read_text(encoding="utf-8"))
        if "SPECIES_CATALOG.md" in target
    ]
    assert outbound and inbound
    for source, target in outbound + inbound:
        if target.startswith(("http://", "https://")):
            continue
        path, _, fragment = target.partition("#")
        resolved = (source.parent / path).resolve() if path else source
        assert resolved.exists(), f"{source.name}: {target}"
        if fragment and resolved.suffix == ".md":
            assert fragment in _markdown_anchors(resolved), f"{source.name}: {target}"


def test_catalog_page_blocks_differ_from_the_root_renderings_only_in_their_links() -> None:
    """The page's two blocks are the root-relative renderings with each link rewritten for docs/ (CU-17).

    Every link the two renderers write is a repository path, none external: the
    velociraptor's external model-card link was dropped (cleanup CU-17).
    """
    catalog = build_catalog()
    link = re.compile(r"\]\(([^)\s]+)\)")
    for render in (render_readme_species, render_readme_results):
        root_relative = render(catalog)
        targets = link.findall(root_relative)
        # The RESULTS block holds no link while no summary is published (decision D-D59); a rendered section's
        # links are test_readme_results_block_renders_a_historical_summary_with_stance_labels's.
        assert targets or render is render_readme_results
        assert not [t for t in targets if t.startswith(("http://", "https://", "/", "../", "#"))]
        rebased = link.sub(lambda m: f"]({posixpath.relpath(m.group(1), CATALOG_PAGE_DIR)})", root_relative)
        assert render(catalog, page_dir=CATALOG_PAGE_DIR) == rebased


def test_check_catalog_refuses_a_stale_or_missing_catalog_page(tmp_path: Path) -> None:
    """A hand edit of a generated cell, or a missing page, fails ``--check`` (cleanup CU-17)."""
    # The velociraptor's row: 67 since its policy interface r15 (71 at r14, 69 before).
    page = DEFAULT_CATALOG_PAGE_PATH.read_text(encoding="utf-8")
    assert "| Observation dimension | 67 |" in page
    edited = tmp_path / "SPECIES_CATALOG.md"
    edited.write_text(
        page.replace("| Observation dimension | 67 |", "| Observation dimension | 68 |", 1), encoding="utf-8"
    )
    with pytest.raises(CatalogError, match="species catalog page is stale"):
        check_catalog(catalog_page_path=edited)
    with pytest.raises(CatalogError, match="species catalog page is missing"):
        check_catalog(catalog_page_path=tmp_path / "absent.md")


def test_main_writes_each_output_where_it_is_told_and_checks_the_same_paths(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``main`` writes the JSON, the README blocks and the page to the paths given; ``--check`` reads the same.

    A page path that is a directory, or whose directory does not exist, stops it before any output is
    written (cleanup CU-17).
    """
    readme = tmp_path / "README.md"
    committed_readme = DEFAULT_README_PATH.read_text(encoding="utf-8")
    first_row = next(line for line in committed_readme.splitlines() if line.startswith("| <a id="))
    stale_readme = committed_readme.replace(first_row, "| stale |", 1)
    readme.write_text(stale_readme, encoding="utf-8")
    output = tmp_path / "data" / "species.generated.json"
    page = tmp_path / "SPECIES_CATALOG.md"
    paths = ["--output", str(output), "--readme", str(readme), "--catalog-page", str(page)]
    assert main(paths) == 0
    catalog = build_catalog()
    assert output.read_text(encoding="utf-8") == render_catalog_json(catalog)
    assert readme.read_text(encoding="utf-8") == committed_readme
    assert page.read_text(encoding="utf-8") == render_catalog_page(catalog)
    assert main([*paths, "--check"]) == 0
    capsys.readouterr()
    edited = page.read_text(encoding="utf-8").replace(
        "| Observation dimension | 67 |", "| Observation dimension | 68 |", 1
    )
    page.write_text(edited, encoding="utf-8")
    with pytest.raises(SystemExit) as stale:
        main([*paths, "--check"])
    assert stale.value.code == 2 and "species catalog page is stale" in capsys.readouterr().err
    page.write_text(render_catalog_page(catalog), encoding="utf-8")
    readme.write_text(stale_readme, encoding="utf-8")
    with pytest.raises(SystemExit) as stale_blocks:
        main([*paths, "--check"])
    assert stale_blocks.value.code == 2 and "README species data is stale" in capsys.readouterr().err
    readme.write_text(committed_readme, encoding="utf-8")
    with pytest.raises(SystemExit) as directory:
        main([*paths[:-1], str(tmp_path), "--check"])
    assert directory.value.code == 2 and "species catalog page is missing" in capsys.readouterr().err
    output.unlink()
    readme.write_text(stale_readme, encoding="utf-8")
    with pytest.raises(SystemExit) as onto_directory:
        main([*paths[:-1], str(tmp_path)])
    assert onto_directory.value.code == 2 and "cannot write the species catalog page" in capsys.readouterr().err
    assert not output.exists() and readme.read_text(encoding="utf-8") == stale_readme
    with pytest.raises(SystemExit) as unwritable:
        main([*paths[:-1], str(tmp_path / "absent" / "SPECIES_CATALOG.md")])
    assert unwritable.value.code == 2 and "cannot write the species catalog page" in capsys.readouterr().err
    assert not output.exists()


def test_readme_results_render_deliverables_for_v4_summary(tmp_path: Path, monkeypatch: Any) -> None:
    """A result under the deliverable rules (schema 5; schema 4 before decision D-D33) adds one Deliverables line of
    its own, and the section beside it stays as it was."""
    catalog = build_catalog()
    summary = _tyrannosaurus_rex_v5_summary({"1": True, "2": False}, target="2", primary="1", bundle_status="partial")
    v4_result = _build_result_from(tmp_path, monkeypatch, summary)
    (tmp_path / "historical").mkdir()
    historical_result = _build_result_from(
        tmp_path / "historical", monkeypatch, _tyrannosaurus_rex_historical_summary()
    )
    tyrannosaurus_rex = _models(catalog)[TYRANNOSAURUS_REX]
    tyrannosaurus_rex["historical_results"] = [historical_result]
    baseline = render_readme_results(catalog)
    tyrannosaurus_rex["historical_results"] = [historical_result, v4_result]

    rendered = render_readme_results(catalog)

    assert "**Deliverables:** " in rendered
    assert (
        "1 — hold (certified, primary; gate hold_quality_heading/v1; 1 run of 2 seeds; provisional; "
        "seeds clean at all six headings LCB95 not recorded; seeds clean at all six headings not recorded) · "
        "2 — locomote (not certified; gate command_tracking/v1; 1 run of 1 seed; cruise episodes on the command LCB95 "
        "not recorded; stand episodes holding the stop not recorded)"
    ) in rendered
    # Count and bar are always rendered (D-B11); only a count below the bar says provisional.
    replicated = {**v4_result["deliverables"][0], "replication_count": 2, "provisional": False}
    assert "; 2 runs of 2 seeds; " in _format_deliverable(replicated, primary=False)
    assert "provisional" not in _format_deliverable(replicated, primary=False)
    assert baseline.count("**Deliverables:**") == 1 and rendered.count("**Deliverables:**") == 2
    # The section beside it is untouched by the new one (headed by the model display name, D-D33).
    assert rendered.startswith(baseline.rstrip("\n"))
    assert rendered.count("### Tyrannosaurus rex (Anatomical) (PPO") == 2


# ── Website adapter pins (WS4, decisions D-A8, D-A10, D-A13) ──────────────
#
# The site's TypeScript is not imported by any Python test runner, and the
# Docusaurus build does not type-check, so the adapter's contract with the
# generated catalog is pinned here as SOURCE TEXT: a catalog key the site
# never declares, a schema bump the site does not guard, or a gate phrase
# the two renderers spell differently fails this file, which runs on every
# website/src/** PR.

WEBSITE_SRC = REPOSITORY_ROOT / "website" / "src"


def _website_source(relative_path: str) -> str:
    return (WEBSITE_SRC / relative_path).read_text(encoding="utf-8")


def _python_function_code(source: str, name: str) -> str:
    """The source of top-level function *name* with its docstring removed — the code the mirror pins read."""
    module = ast.parse(source)
    for node in module.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            body = node.body[1:] if ast.get_docstring(node) is not None else node.body
            return "\n".join(ast.get_source_segment(source, statement) or "" for statement in body)
    raise AssertionError(f"no top-level function {name!r}")


def _ts_block(source: str, header: str) -> str:
    """The text between *header*'s opening brace and its matching close brace."""
    start = source.index(header)
    open_brace = source.index("{", start)
    depth = 0
    for index in range(open_brace, len(source)):
        if source[index] == "{":
            depth += 1
        elif source[index] == "}":
            depth -= 1
            if depth == 0:
                return source[open_brace + 1 : index]
    raise AssertionError(f"unterminated block after {header!r}")


def _ts_declared_keys(block: str) -> set[str]:
    """The property names declared at the top level of one TS object type."""
    depth = 0
    keys: set[str] = set()
    for line in block.splitlines():
        stripped = line.strip()
        if depth == 0:
            match = re.match(r"^([a-z][a-z0-9_]*)\??:", stripped)
            if match:
                keys.add(match.group(1))
        depth += stripped.count("{") + stripped.count("<") - stripped.count("}") - stripped.count(">")
    return keys


def test_website_adapter_pins_the_catalog_schema_version() -> None:
    """species.ts refuses any catalog schema but the one build_catalog emits (D-A8).

    The guard is the site's only defence against a regenerated JSON whose
    rows changed shape under an unchanged adapter, so its literal is pinned
    to the Python constant rather than to a number typed twice.
    """
    source = _website_source("data/species.ts")
    guards = re.findall(r"if \(catalog\.schema_version !== (\d+)\) throw", source)
    assert guards == [str(build_catalog()["schema_version"])]


def test_website_adapter_declares_every_exported_key(tmp_path: Path, monkeypatch: Any) -> None:
    """Every key the catalog exports per row is declared by the matching Raw* TS type, and vice versa.

    Two-sided: an exported key the adapter never declares is a field the
    site silently drops (the seven gate keys were, before WS4 — D-A13), and
    a declared key the catalog no longer exports is a field the site reads
    as undefined.  The result, deliverable and provenance pins take the
    historical fixture's row (no summary is committed since decision D-D59)
    AND a partial fixture under the current gate kinds, so the six-key
    provenance projection holds for the first summary committed.
    """
    source = _website_source("data/species.ts")
    catalog = build_catalog()
    models = catalog["models"]
    stage_rows = [stage for entry in models for stage in entry["stages"]]
    (tmp_path / "historical").mkdir()
    results = [_build_result_from(tmp_path / "historical", monkeypatch, _tyrannosaurus_rex_historical_summary())]
    v4_result = _build_result_from(
        tmp_path,
        monkeypatch,
        _tyrannosaurus_rex_v5_summary({"1": True, "2": False}, target="2", primary="1", bundle_status="partial"),
    )
    videos = [stage["video"] for stage in stage_rows if stage["video"] is not None]
    assert videos, "at least one published video is needed to pin the video row"

    def exported(rows: list[dict[str, Any]]) -> set[str]:
        keys: set[str] = set()
        for row in rows:
            keys |= set(row)
        return keys

    stage_block = _ts_block(source, "interface RawStage ")
    result_block = _ts_block(source, "interface RawResult ")
    species_block = _ts_block(source, "interface RawSpecies ")
    expectations = {
        "RawCatalog": (_ts_block(source, "interface RawCatalog "), exported([catalog])),
        "RawSpecies": (species_block, exported(models)),
        "RawStage": (stage_block, exported(stage_rows)),
        "RawStage.advancement_gate": (
            _ts_block(stage_block, "advancement_gate:"),
            exported([stage["advancement_gate"] for stage in stage_rows]),
        ),
        "RawStage.video": (_ts_block(stage_block, "video:"), exported(videos)),
        "RawResult": (result_block, exported([*results, v4_result])),
        "RawResult.provenance": (
            _ts_block(result_block, "provenance:"),
            exported([result["provenance"] for result in [*results, v4_result]]),
        ),
        "RawResultStage": (
            _ts_block(source, "interface RawResultStage "),
            exported([stage for result in results for stage in result["stages"]]),
        ),
        "RawResultDeliverable": (
            _ts_block(source, "interface RawResultDeliverable "),
            exported(v4_result["deliverables"]),
        ),
        "RawHeadlineMetric": (
            _ts_block(source, "interface RawHeadlineMetric "),
            exported([metric for row in v4_result["deliverables"] for metric in row["headline"]]),
        ),
        "RawSuccessMetric": (
            _ts_block(source, "interface RawSuccessMetric "),
            exported([metric for entry in models for metric in entry["success_metrics"]]),
        ),
        "RawDeliverableMetric": (
            _ts_block(source, "interface RawDeliverableMetric "),
            exported([metric for entry in models for metric in entry["deliverable_metrics"]]),
        ),
    }
    mismatches = {
        name: (sorted(exported_keys - _ts_declared_keys(block)), sorted(_ts_declared_keys(block) - exported_keys))
        for name, (block, exported_keys) in expectations.items()
        if _ts_declared_keys(block) != exported_keys
    }
    assert mismatches == {}, f"(undeclared, stale) keys per Raw type: {mismatches}"


def test_website_gate_formatter_mirrors_python() -> None:
    """formatGate in SpeciesCatalog/index.tsx renders the same phrases, in the same branch order, as _format_advancement_gate.

    Both renderers are pinned against one phrase list, so a criterion added
    to one and not the other fails here whichever side moved.  The branch
    order pin (none/v1, then recover_quality/v1, then hold_quality/v2,
    then the six-heading certificate, then command_tracking/v1, then the generic path) keeps the
    frozen-verdict sentence on the recover row, the floor-truth report
    sentence on the v2 hold row, and the consecutive-passes tail off all
    three, on both sides.  The hold_quality/v2 rails are rendered as
    "reward rail" so the generic path's "reward ≥ " stays unique to it.
    task_success/v1's branch and the generic path's success-rate criterion
    left with the gate and min_success_rate (decision D-D59), on both sides.
    The command_tracking/v1 branch, which every locomote stage takes since decision
    D-D62, delegates to ``_format_command_tracking_gate`` and
    ``formatCommandTrackingGate``, whose phrases and order are pinned the same way.
    """
    python_source = (REPOSITORY_ROOT / "environments/shared/species_catalog.py").read_text(encoding="utf-8")
    python_body = python_source.split("def _format_advancement_gate(", 1)[1].split("\ndef ", 1)[0]
    tsx_source = _website_source("components/SpeciesCatalog/index.tsx")
    tsx_body = "function formatGate(" + _ts_block(tsx_source, "function formatGate(")
    # The command_tracking/v1 branch delegates to one function on each side (decisions D-D61 and D-D62).
    python_command = python_source.split("def _format_command_tracking_gate(", 1)[1].split("\ndef ", 1)[0]
    tsx_command = _ts_block(tsx_source, "function formatCommandTrackingGate(")

    phrases = [
        "non-advancing pilot (gate_kind none/v1); never advances",
        " pending calibration (P5)",
        "recovery success LCB95 ≥ ",
        "paired Δ vs each required frozen null LCB95 ≥ ",
        "re-entry ≤ ",
        "-step dwell",
        "verdict from the frozen gate_resolution.json (post-stage; fail-closed when absent or stale)",
        "reward rail ≥ ",
        "clean hold episodes LCB95 ≥ ",
        " over ≥ ",
        "episodes (settle ",
        "an episode is clean when it reaches the horizon with ",
        " × the statue's",
        "verdict from the floor-truth stance_gate_report.json on the handoff pair (post-stage; fail-closed ",
        "seeds clean at all six headings (whole scene turned -90, -45, 0, 45, 90, 180°) LCB95 ≥ ",
        "at every heading, clean hold episodes LCB95 ≥ ",
        " over the same seeds",
        " at every heading",
        " × the statue's at the same heading",
        "handoff chosen by the gated statistic on a separate selection grid; ",
        "verdict from the six-heading stance_heading_report.json on that pair (post-stage; fail-closed ",
        "handoff chosen by the gated statistic on a separate selection panel",
        "reward ≥ ",
        "episode length ≥ ",
        "avg. velocity ≥ ",
        " m/s",
        "full-horizon episodes ≥ ",
        "unsupported duty ≤ ",
        "unsupported duty 95% upper bound ≤ ",
        " episodes/evaluation",
        " consecutive passes",
    ]
    missing = {
        phrase: [side for side, body in (("python", python_body), ("tsx", tsx_body)) if phrase not in body]
        for phrase in phrases
    }
    assert {phrase: sides for phrase, sides in missing.items() if sides} == {}
    command_phrases = [
        # The walk profile (every committed locomote stage since decision D-D62).
        "cruise episodes (a non-zero reset command) success LCB95 ≥ ",
        " and survival LCB95 ≥ ",
        " over ≥ ",
        "a cruise episode succeeds when it reaches the horizon, settles its initial heading within 1 s + ",
        "|error| / yaw_rate_max + the stage's tracking window ([commands] tracking_window_s, decision D-D64) ",
        "and holds it 1 s, stays in tolerance on ≥ ",
        " of its steps after the settle (its velocity ",
        "and yaw-rate errors read on that window's means), makes ≥ ",
        " × the commanded speed along the heading after 2 s and passes the ",
        "stand episodes (an exactly zero command) over ≥ ",
        " hold the stop (it settles, and holds on ≥ ",
        " of the steps after 1 s) and ≤ ",
        " fall",
        "stand displacement after 1 s ≤ ",
        "all feet supporting after 1 s on ≥ ",
        "stand touchdowns after 1 s ≤ ",
        # The follow profile.
        "command-following episodes success LCB95 ≥ ",
        " episodes of ≥ ",
        "an episode succeeds when it survives, stays in tolerance on ≥ ",
        " of its steps, settles ≥ ",
        " of its commands, ≥ ",
        " of its stops and ≥ ",
        " of its turns (each where the schedule draws ",
        " episodes exposed to each of stops and turns",
        "course ≥ ",
        "paired Δ success vs the parent policy LCB95 ≥ ",
        # Both.
        "gait clause (",
        "tolerances overridden for the gate: ",
        "handoff chosen by the gated statistic on a separate selection panel; verdict from ",
        "command_tracking_report.json on that pair (post-stage; fail-closed when absent)",
    ]
    missing = {
        phrase: [side for side, body in (("python", python_command), ("tsx", tsx_command)) if phrase not in body]
        for phrase in command_phrases
    }
    assert {phrase: sides for phrase, sides in missing.items() if sides} == {}
    for body in (python_command, tsx_command):
        # The follow branch first, then the walk's; the gait clause, the overrides and the source close both.
        follow, walk = body.index("command-following episodes"), body.index("cruise episodes (a non-zero")
        assert follow < walk < body.index("gait clause (") < body.index("tolerances overridden")
        assert body.index("tolerances overridden") < body.index("handoff chosen by the gated statistic")
        assert " consecutive passes" not in body and "episodes/evaluation" not in body

    for body in (python_body, tsx_body):
        for retired in ("task_success/v1", "task success", "min_success_rate", "minSuccessRate"):
            assert retired not in body, retired
        none_branch = body.index("none/v1")
        recovery_branch = body.index("recover_quality/v1")
        stance_v2_branch = body.index("hold_quality/v2")
        heading_branch = body.index("hold_quality_heading/v1")
        command_branch = body.index("command_tracking/v1")
        # Anchored on a phrase ONLY the generic path emits: "reward ≥ " would
        # resolve inside a branch that rendered its rail with the same words.
        generic_path = body.index("avg. velocity ≥ ")
        assert none_branch < recovery_branch < stance_v2_branch < heading_branch < command_branch < generic_path
        # The certificate's sentences belong to its own branch.
        assert heading_branch < body.index("seeds clean at all six headings") < generic_path
        assert heading_branch < body.index("verdict from the six-heading stance_heading_report.json") < generic_path
        # The floor-truth sentences belong to the hold_quality/v2 branch.
        assert stance_v2_branch < body.index("clean hold episodes LCB95 ≥ ") < generic_path
        assert stance_v2_branch < body.index("verdict from the floor-truth stance_gate_report.json") < generic_path
        # The consecutive-passes tail belongs to the generic path only.
        assert body.index(" consecutive passes") > generic_path
        assert body.index("verdict from the frozen gate_resolution.json") < stance_v2_branch
        # The floor-truth rail is "reward rail ≥ "; the plain criterion is generic, rendered after every rail
        # (comments, which name the phrase to explain the rule, are not renderings).
        assert stance_v2_branch < body.index("reward rail ≥ ") < generic_path
        code = "\n".join(line for line in body.splitlines() if not line.lstrip().startswith(("#", "//")))
        assert code.index("reward ≥ ") > code.rindex("reward rail ≥ ")


def test_website_stance_criteria_follow_the_gate() -> None:
    """species.ts lists the hold_quality/v2 per-episode criteria in the gate's own order.

    The site renders a v2 stage's criteria from ``STANCE_V2_EPISODE_CRITERIA``
    as the catalog renders them from ``stance_gate_v2.EPISODE_CRITERION_KEYS``,
    so the two lists must be one list: a criterion the gate adds that the site
    never lists is a declared bar the site drops from the published gate.
    """
    source = _website_source("data/species.ts")
    block = source.split("export const STANCE_V2_EPISODE_CRITERIA = [", 1)[1].split("] as const;", 1)[0]
    assert re.findall(r"'([a-z0-9_]+)'", block) == list(EPISODE_CRITERION_KEYS)


def test_website_command_criteria_follow_the_gate() -> None:
    """species.ts lists the command_tracking/v1 gait bars and tolerance overrides in the gate's own order.

    The site renders a command stage's gait clause from ``COMMAND_GAIT_CRITERIA`` and its overrides from
    ``COMMAND_TOLERANCE_OVERRIDES`` as the catalog renders them from ``command_tracking_gate.GAIT_CRITERIA`` and
    ``TOLERANCE_OVERRIDE_KEYS``, so each pair must be one list (decision D-D62: every locomote stage declares the kind).
    """
    from environments.shared.curriculum.command_tracking_gate import GAIT_CRITERIA, TOLERANCE_OVERRIDE_KEYS

    source = _website_source("data/species.ts")
    gait = source.split("export const COMMAND_GAIT_CRITERIA = [", 1)[1].split("] as const;", 1)[0]
    overrides = source.split("export const COMMAND_TOLERANCE_OVERRIDES = [", 1)[1].split("] as const;", 1)[0]
    assert re.findall(r"'([a-z0-9_]+)'", gait) == [key for key, _, _ in GAIT_CRITERIA]
    assert re.findall(r"'([a-z0-9_]+)'", overrides) == [key for key, _ in TOLERANCE_OVERRIDE_KEYS]
    adapter = _ts_block(source, "function adaptCommandTrackingGate(")
    assert "gate.gate_kind !== 'command_tracking/v1'" in adapter
    assert "commandTracking: adaptCommandTrackingGate(stage.advancement_gate)" in source


def test_website_replication_formatter_mirrors_python() -> None:
    """formatReplication in SpeciesCatalog/index.tsx renders the same phrases as _format_replication.

    ``{count} run(s) of {N} seed(s)`` plus ``provisional`` (plan §4.5, D-B11) is
    pinned on both sides so the catalog page's line and the site's Runs column
    cannot drift; ``headlineFor`` carries the same count-of-N phrase into the landing
    headline of a provisional primary.  The gate-formatter pin above keeps its
    own anchors: this test reads only the replication formatters.
    """
    python_source = (REPOSITORY_ROOT / "environments/shared/species_catalog.py").read_text(encoding="utf-8")
    python_body = _python_function_code(python_source, "_format_replication")
    tsx_source = _website_source("components/SpeciesCatalog/index.tsx")
    tsx_body = "\n".join(
        line
        for line in _ts_block(tsx_source, "function formatReplication(").splitlines()
        if not line.strip().startswith("//")
    )
    # The rendered fragments, read from the CODE of both renderers (the
    # Python docstring and the TSX comments are stripped above, so a phrase
    # only a comment still carries does not satisfy the pin).
    phrases = [" run", " of ", " seed", "; provisional"]
    missing = {
        phrase: [side for side, body in (("python", python_body), ("tsx", tsx_body)) if phrase not in body]
        for phrase in phrases
    }
    assert {phrase: sides for phrase, sides in missing.items() if sides} == {}
    # The singular/plural pair is decided the same way on both sides, once
    # for the runs and once for the seeds.
    assert python_body.count("== 1 else 's'") == 2
    assert tsx_body.count("=== 1 ? '' : 's'") == 2
    assert '"; provisional"' in python_body and "'; provisional'" in tsx_body
    assert "formatReplication(deliverable)" in tsx_source, "the Runs column renders the formatter"

    adapter = _website_source("data/species.ts")
    headline_body = adapter.split("export function headlineFor(", 1)[1].split("\nexport ", 1)[0]
    assert "(provisional, ${primary.replicationCount} of ${primary.certificationSeeds} seeds)" in headline_body


def test_animal_page_uses_catalog_stage_and_result_identity() -> None:
    """Recover has a stage ID and display label, but no legacy stage number (D-A13).

    The animal page lists studies for the selected model, including those without
    a recording. Its player identifies the stage and reports the clip's provenance.
    Result headlines come from the same schema-aware adapter as before.
    """
    page = _website_source("components/AnimalPage/index.tsx")
    study = _website_source("components/AnimalPage/MovementStudy.tsx")
    assert "stage.number" not in page
    assert "key={stage.id}" in page
    assert "label={stage.title}" in page
    assert "stage ${stage.label}: ${stage.title}" in page
    assert "video.modelRevisionStatus" in page and "video.verificationStatus" in page
    assert "aria-label={recording.label}" in study and "{recording.caption}" in study

    assert "model.featuredResult" in page
    assert "headlineFor(result)" in page
    assert "headline.value" in page and "headline.label" in page
    assert "result.provenance.modelRevisionStatus" in page and "result.provenance.verificationStatus" in page

    # The stage-3 task-success headline left with the hunt nodes (decision D-D59): nothing reads it, and a ladder
    # result headlines its fastest stage velocity through the same adapter.
    readers = sorted(
        path.relative_to(WEBSITE_SRC).as_posix()
        for path in WEBSITE_SRC.rglob("*.ts*")
        if "stage3SuccessRate" in path.read_text(encoding="utf-8")
        or "stage3_success_rate" in path.read_text(encoding="utf-8")
    )
    assert readers == []
    adapter = _website_source("data/species.ts")
    assert "label: 'Max. avg. forward velocity'" in adapter and "result.maxAverageForwardVelocity" in adapter


def test_a_committed_result_of_a_run_that_never_counts_is_refused(tmp_path: Path, monkeypatch: Any) -> None:
    """The stance-landing decision of 2026-11-06: _build_result refuses a summary whose provenance names an excluded
    commit (environments/shared/run_exclusions.py), through its own call site, not only the helper."""
    from environments.shared.species_catalog import CatalogError

    summary = _tyrannosaurus_rex_v5_summary({"1": True, "2": False}, target="2", primary="1", bundle_status="partial")
    _build_result_from(tmp_path, monkeypatch, summary)
    summary["provenance"]["repository_commit"] = "1dfe2327f773007fa7fd68460dc0c53740936ff9"
    with pytest.raises(CatalogError, match="never a committed result"):
        _build_result_from(tmp_path, monkeypatch, summary)

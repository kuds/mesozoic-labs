"""The velociraptor hold stage's floor-truth declaration (decision D-D25, 2026-10-06; the maintainer's decision of 2026-11-06).

``configs/velociraptor_mongoliensis/anatomical/hold.toml`` moved from
``reward_and_length/v1``, which its zero-action statue cleared by design, to
the floor-truth gate ``hold_quality/v2`` with physics r3, and with policy
interface r13 (heading-free observations, 2026-11-06) to the six-heading
certificate ``hold_quality_heading/v1``, which judges the same v2 block at
every whole-scene heading.  Its bars were set on the r3 statue's
40-episode panel and validated against the two audited checkpoints of the
``20260922_125248`` hold, rolled on the r2 plant they load on
(``docs/investigations/STANCE_HACK_AUDIT_2026_10.md`` §8).  This module pins
the declaration in the ways that each fail differently:

1. **It validates as the kind it declares**, strictly: every v2 key numeric,
   the settle window non-empty after the spawn grace at the stage's own
   control step, no v1 key left behind.
2. **The foot, settle and width bars are declared.**  The raptor has no box
   sole, so its flatness bars are the support-geom duty and coverage of its
   support geoms (on the life-size foot of physics r5 the MTP pad and digits
   III and IV; r2-r4 the middle toe, the outer toe and the metatarsal head;
   the recorded episodes below are r2 / r3).  They are optional in
   the kind, and so is the settle-window width change; on the raptor each
   family, like actuator saturation and the required settle bars, refuses
   every audited episode on its own, while the window bars admit the
   quietest of them.
3. **A recorded episode of each kind is classified as it was measured**: the
   final checkpoint's seed-3043 episode, which clears every window bar, is
   refused by exactly those families, and the r3 statue's least favourable
   episode is clean.
4. **The foot bars and the settle peak sit mid-gap**: the r3 statue with
   N(0, 0.05) command jitter, whose lightly loaded digit IV unloads on part
   of the window, is clean, though the bars first set at the statue's edge
   refused it.  On the life-size plant of physics r5 the foot bars still sit
   mid-gap (the jittered statue's worst duty 0.621, coverage 0.873), but the
   settle peak no longer does: the jittered r5 statue is clean on 39/40 seeds
   at sigma 0.03 and 10/40 at 0.05, all 30 refusals
   ``max_settle_peak_floor_force_bw`` (median 2.11, worst 2.59 BW against
   2.0).  The bar stays at 2.0 as a settle-window chatter screen (it admits
   sigma 0.02-0.03), by the maintainer's decision of 2026-11-09; the
   life-size port is the maintainer's decision of 2026-11-08.
5. **The bar and the rails agree with the numbers they were derived from**,
   recomputed here rather than copied: the bound admits 37/40 and refuses
   36/40, the reward rail is its fraction of the statue it was derived from
   and never above that fraction of the statue reference the stage records
   (the mirror-KL recipe of 2026-12-14 moved the reference and kept the
   rail), and the collapse floor is the relative 0.45 of the reference, not
   an absolute number (2026-11-06).
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from environments.shared.config import load_stage_config
from environments.shared.curriculum.gate_schema import validate_gate_config
from environments.shared.curriculum.recovery_gate import binomial_lcb
from environments.shared.curriculum.stance_gate_v2 import (
    STANCE_V2_THRESHOLD_KEYS,
    StanceV2Thresholds,
    StatueReference,
    classify_stance_episode,
)
from environments.shared.curriculum.stance_heading_gate import STANCE_HEADING_GATE_KIND
from environments.shared.gait.stance_metrics import episode_stance_metrics, spawn_grace_steps
from environments.shared.model_id import ModelId

from .test_gait_stance_metrics import statue_trace

#: The flatness bars of a foot without a box sole: every support geom loaded.
FOOT_KEYS = ("min_support_geom_duty", "min_support_geom_coverage")
#: The settle-window bars: the reset hop and its impact.
SETTLE_KEYS = ("max_settle_airborne_substeps", "max_settle_peak_floor_force_bw")
#: The settle window's splay.
WIDTH_KEYS = ("max_settle_stance_width_change_m",)
#: The parked command.
SATURATION_KEYS = ("max_actuator_saturation_fraction",)
FAMILIES = {"foot": FOOT_KEYS, "settle": SETTLE_KEYS, "width": WIDTH_KEYS, "saturation": SATURATION_KEYS}

#: The statue panel's mean per-foot load share (right, left) that the report rolls beside the policy
#: panel, as the r2 statue measured it (the r3 statue's is the same to 1e-4).
STATUE = StatueReference(n_episodes=40, n_full_horizon=40, mean_reward=1745.84, foot_load_share=(0.49997, 0.50003))

#: The 20260922_125248 hold's final checkpoint on panel seed 3043, as the v2 report measured it on
#: the r2 plant: both feet down, no touchdown and 27 mm of travel -- every window bar clears -- under
#: a saturated command, after a reset hop (42 airborne substeps, a 4.46 BW landing) that splays the
#: feet 0.20 m, with one support geom never loaded.
QUIET_WINDOW_HACK: dict[str, Any] = {
    "all_feet_support": 1.0,
    "touchdown_rate": 0.0,
    "window_displacement_m": 0.0265,
    "min_foot_load_share": 0.4531,
    "min_foot_load_share_windowed": 0.4511,
    "foot_load_share": (0.5469, 0.4531),
    "max_actuator_saturation_fraction": 1.0,
    "settle_airborne_substeps": 42.0,
    "settle_peak_floor_force_bw": 4.4583,
    "settle_stance_width_change_m": 0.2013,
    "min_support_geom_duty": 0.0,
    "min_support_geom_coverage": 0.6667,
}

#: The r3 statue's least favourable episode of the panel (seed 3078, the highest settle peak).
STATUE_WORST_SETTLE: dict[str, Any] = {
    "all_feet_support": 1.0,
    "touchdown_rate": 0.0,
    "window_displacement_m": 0.0079,
    "min_foot_load_share": 0.4998,
    "min_foot_load_share_windowed": 0.4976,
    "foot_load_share": (0.4998, 0.5002),
    "max_actuator_saturation_fraction": 0.0,
    "settle_airborne_substeps": 0.0,
    "settle_peak_floor_force_bw": 1.2847,
    "settle_stance_width_change_m": 0.0062,
    "min_support_geom_duty": 1.0,
    "min_support_geom_coverage": 1.0,
}


#: The r3 statue with N(0, 0.05) noise on its zero command at every step (seeds 3042-3081, one noise draw):
#: its lowest support-geom duty (seed 3077, the left digit IV loaded on 55% of the window) and its highest
#: settle peak (seed 3043), each episode as the v2 report measured it.  The panel kept 94.9% of the statue's
#: reward and was clean on 40/40 under the committed bars.
JITTERED_STATUE: dict[str, dict[str, Any]] = {
    "lowest_duty": {
        "all_feet_support": 1.0,
        "touchdown_rate": 0.0,
        "window_displacement_m": 0.0143,
        "min_foot_load_share": 0.4952,
        "min_foot_load_share_windowed": 0.4695,
        "foot_load_share": (0.5048, 0.4952),
        "max_actuator_saturation_fraction": 0.0,
        "settle_airborne_substeps": 0.0,
        "settle_peak_floor_force_bw": 1.7012,
        "settle_stance_width_change_m": 0.0090,
        "min_support_geom_duty": 0.5533,
        "min_support_geom_coverage": 0.8437,
    },
    "highest_settle_peak": {
        "all_feet_support": 1.0,
        "touchdown_rate": 0.0,
        "window_displacement_m": 0.0089,
        "min_foot_load_share": 0.4907,
        "min_foot_load_share_windowed": 0.4326,
        "foot_load_share": (0.5093, 0.4907),
        "max_actuator_saturation_fraction": 0.0,
        "settle_airborne_substeps": 0.0,
        "settle_peak_floor_force_bw": 1.8944,
        "settle_stance_width_change_m": 0.0148,
        "min_support_geom_duty": 0.6744,
        "min_support_geom_coverage": 0.8848,
    },
}

#: The bars as first set, just under the plain statue's worst, which refused the jittered statue.
EDGE_BARS = {
    "min_support_geom_duty": 0.90,
    "min_support_geom_coverage": 0.95,
    "max_settle_peak_floor_force_bw": 1.5,
}


@pytest.fixture(scope="module")
def stage() -> dict[str, Any]:
    return load_stage_config(ModelId("velociraptor_mongoliensis", "anatomical"), "hold")


@pytest.fixture(scope="module")
def curriculum(stage: dict[str, Any]) -> dict[str, Any]:
    return dict(stage["curriculum_kwargs"])


def _reasons(curriculum: dict[str, Any], metrics: dict[str, Any]) -> set[str]:
    thresholds = StanceV2Thresholds.from_curriculum(curriculum)
    clean = episode_stance_metrics(statue_trace(1000), settle_steps=thresholds.settle_steps)
    episode = replace(clean, **metrics)
    reasons = classify_stance_episode(episode, thresholds, horizon=1000, statue=STATUE)
    return {reason.split(":", 1)[0] for reason in reasons}


def _without(curriculum: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    """*curriculum* with *keys* declared so loosely that they can never fail (a required key cannot be dropped)."""
    loose = dict(curriculum)
    for key in keys:
        loose[key] = 1e9 if key.startswith("max_") else -1e9
    return loose


def test_the_stance_declares_the_heading_certificate_and_validates_as_it(stage, curriculum):
    """Since the 2026-11-06 decision the v2 block is judged at six whole-scene headings: v2's keys, the certificate's kind."""
    assert curriculum["gate_kind"] == STANCE_HEADING_GATE_KIND
    assert validate_gate_config("hold", curriculum, advancement_enabled=True) == STANCE_HEADING_GATE_KIND
    # The certificate replaces the report-only heading probe (config load would refuse it beside the kind).
    assert "stance_probe_spawn_yaw_deg" not in curriculum
    thresholds = StanceV2Thresholds.from_curriculum(curriculum)
    env = stage["env_kwargs"]
    thresholds.validate_settle_window(float(env.get("timestep", 0.002)) * int(env.get("frame_skip", 5)))
    # reward_and_length/v1's length rail is a superseded record in the file's comments, not a key.
    assert "min_avg_episode_length" not in curriculum
    assert {key for key in curriculum if key in STANCE_V2_THRESHOLD_KEYS} == set(thresholds.declared()) | {
        "required_consecutive"
    }
    # The sole bars belong to box pads; a raptor foot has none, so a sole bar would fail every episode as NaN.
    assert not {key for key in curriculum if "sole" in key}


@pytest.mark.parametrize("key", FOOT_KEYS + SETTLE_KEYS + WIDTH_KEYS + SATURATION_KEYS)
def test_the_foot_settle_width_and_saturation_bars_are_declared(curriculum, key):
    assert key in curriculum
    assert StanceV2Thresholds.from_curriculum(curriculum).declared()[key] == curriculum[key]


def test_the_settle_window_is_scored_after_the_spawn_grace(stage, curriculum):
    env = stage["env_kwargs"]
    control_dt = float(env.get("timestep", 0.002)) * int(env.get("frame_skip", 5))
    grace = spawn_grace_steps(control_dt)
    # 10 grace steps at 0.01 s; the r3 statue has both feet down by step 5 and its floor force within
    # 10% of its weight by step 15 (the r5 statue by steps 6 and 11 at the latest, seeds 3042-3081), while the audited
    # hold's reset hop lands inside steps 10-99.
    assert (grace, curriculum["settle_steps"]) == (10, 100)
    assert curriculum["max_settle_airborne_substeps"] == 0


def test_a_recorded_hack_with_a_quiet_window_is_refused_by_exactly_the_four_families(curriculum):
    """The quietest audited episode clears every window bar; only saturation, settle, width and foot refuse it."""
    every_family = tuple(key for keys in FAMILIES.values() for key in keys)
    assert _reasons(curriculum, QUIET_WINDOW_HACK) == set(every_family)
    assert _reasons(_without(curriculum, every_family), QUIET_WINDOW_HACK) == set()
    # Each family refuses it alone, so none of the four is redundant on this episode.
    for name, keys in FAMILIES.items():
        others = tuple(key for key in every_family if key not in keys)
        assert _reasons(_without(curriculum, others), QUIET_WINDOW_HACK) == set(keys), name


def test_the_statues_least_favourable_episode_is_clean(curriculum):
    assert _reasons(curriculum, STATUE_WORST_SETTLE) == set()


@pytest.mark.parametrize("case", sorted(JITTERED_STATUE))
def test_the_jittered_statue_is_clean_where_the_edge_bars_refused_it(curriculum, case):
    """No reward term sees a digit unloading, so the foot bars must not refuse a statue that merely jitters."""
    episode = JITTERED_STATUE[case]
    assert _reasons(curriculum, episode) == set()
    refused_at_the_edge = _reasons({**curriculum, **EDGE_BARS}, episode)
    assert refused_at_the_edge and refused_at_the_edge <= set(EDGE_BARS)
    # Mid-gap: each moved bar sits between the jittered statue and the quietest audited hack.
    for key, bar in ((k, curriculum[k]) for k in EDGE_BARS):
        if key.startswith("max_"):
            assert episode[key.removeprefix("max_")] < bar < QUIET_WINDOW_HACK[key.removeprefix("max_")]
        else:
            assert episode[key] > bar > QUIET_WINDOW_HACK[key]


def test_the_bar_admits_37_of_40_and_refuses_36(curriculum):
    n = curriculum["min_eval_episodes"]
    bar = curriculum["min_clean_stance_lcb"]
    assert n == 40
    assert binomial_lcb(37, n) >= bar > binomial_lcb(36, n)
    assert binomial_lcb(40, n) == pytest.approx(0.9278, abs=1e-4)


#: The statue reference min_avg_reward was derived from: the r6 statue's standing reward under the hold [env] of
#: physics r6 (3241.68, 40 episodes, seeds 3042-3081; r5 3341.03 with the 0.1 heading term plant_versions note 24 set
#: to 0, r4 3091.32 under the 2026-11-06 [env], the r5 neck term adding 249.5).  The mirror-KL recipe (the maintainer's
#: decision of 2026-12-14, the T-Rex's r10 LTSB recipe ported) moved collapse_peak_floor_reference to its own statue
#: (3728.4, the leg term at 1.0 / 0.05) and kept the gate and its bars as they were (gate 091a95c2), so the fixed rail
#: stays at 0.60 of this, as the T-Rex's did (test_stance_gate_config.RAIL_REFERENCE).
RAIL_REFERENCE = 3241.7


def test_the_reward_rails_are_their_fractions_of_the_statue(curriculum):
    """min_avg_reward is 0.60 of the statue it was derived from, rounded to 10, and never above 0.60 of the current
    statue reference (a rail, not a bar on a competent policy); the ratio states 0.60 itself; the floor is relative.

    The reference is the r6 statue's standing reward under the mirror-KL recipe's [env] (3728.36 +/- 14.29, 40
    episodes, seeds 3042-3081, 2026-12-14; 3241.68 at the leg term's 0.5 / 0.20 before it), pinned to the physics
    revision it was last measured on (test_statue_constant_freshness.py checks the pin).  The collapse floor is the T-Rex's
    relative 0.45 of it behind a 1M-step peak warm-up: an explicit collapse_peak_floor would win over the pair
    in collapse_settings_from_config, so the absolute key is gone, not shadowed.
    """
    reference = curriculum["collapse_peak_floor_reference"]
    assert reference == 3728.4 and curriculum["statue_constants_physics_revision"] == 6
    assert curriculum["min_avg_reward"] == round(0.60 * RAIL_REFERENCE, -1) == 1950.0
    assert curriculum["min_avg_reward"] <= round(0.60 * reference, -1)
    assert "collapse_peak_floor" not in curriculum
    assert curriculum["collapse_peak_floor_fraction"] == 0.45
    assert curriculum["collapse_peak_warmup_timesteps"] == 1_000_000
    assert curriculum["min_avg_reward_statue_ratio"] == 0.60
    assert curriculum["min_full_horizon_fraction"] == 0.95

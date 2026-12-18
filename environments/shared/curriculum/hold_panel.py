"""Panel sizes and gate statistics for the two floor-contact Hold protocols.

A reset seed contributes one observation to the confidence bound. At six
headings the observation is clean only if *all* its policy episodes are.
Statue rows and checkpoint selection runs never add observations.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from .stance_gate_v2 import STANCE_GATE_V2_KIND
from .stance_heading_gate import STANCE_HEADING_GATE_KIND

HOLD_COUNTS = ("stance_required_seeds", "stance_observed_seeds", "stance_heading_count", "stance_policy_episodes")
# Count, fraction and one-sided 95% lower bound, in the unit the gate judges.
HOLD_STATISTICS = {
    STANCE_GATE_V2_KIND: ("stance_clean_count", "stance_clean_fraction", "stance_clean_lcb"),
    STANCE_HEADING_GATE_KIND: (
        "stance_heading_clean_seeds",
        "stance_heading_clean_seed_fraction",
        "stance_heading_clean_seed_lcb",
    ),
}
HOLD_SUMMARY_KEYS = (
    *HOLD_COUNTS,
    "clean_stance_lcb_threshold",
    *HOLD_STATISTICS[STANCE_GATE_V2_KIND],
    *HOLD_STATISTICS[STANCE_HEADING_GATE_KIND],
)
HOLD_STAGE_RESULT_KEYS = (
    *HOLD_SUMMARY_KEYS,
    "stance_n_episodes",
    "stance_statue_mean_reward",
    "stance_heading_n_seeds",
    "stance_heading_statue_mean_reward_min",
)


def hold_panel_counts(kind: str, thresholds: Mapping[str, Any], result: Mapping[str, Any]) -> dict[str, Any]:
    """Read the *scored* panel dimensions from a gate result's as_dict().

    The judge checks one row per distinct seed in each panel, and the
    complete Cartesian grid for the heading protocol. Use actual scored rows,
    never the requested panel size, the gate minimum or the statue panel.
    """
    if kind == STANCE_HEADING_GATE_KIND:
        panels = result.get("per_heading") or ()
        seeds = result.get("n_seeds")
    elif kind == STANCE_GATE_V2_KIND:
        panels = (result,)
        seeds = result.get("n_episodes")
    else:
        return {}
    sizes = [panel.get("n_episodes") for panel in panels]
    if not sizes or any(type(size) is not int or size <= 0 for size in sizes):
        return {}
    return {
        "stance_required_seeds": thresholds.get("min_eval_episodes"),
        "stance_observed_seeds": seeds,
        "stance_heading_count": len(sizes),
        "stance_policy_episodes": sum(sizes),
    }


def hold_panel_metrics(kind: str, thresholds: Mapping[str, Any], result: Mapping[str, Any]) -> dict[str, Any]:
    """The unrounded measurements shared by stage verdicts and evidence replay."""
    count, fraction, bound = HOLD_STATISTICS[kind]
    grouped = kind == STANCE_HEADING_GATE_KIND
    return {
        **hold_panel_counts(kind, thresholds, result),
        "clean_stance_lcb_threshold": thresholds.get("min_clean_hold_lcb"),
        count: result.get("n_clean_seeds" if grouped else "n_clean"),
        fraction: result.get("clean_seed_fraction" if grouped else "clean_fraction"),
        bound: result.get("clean_seed_lcb" if grouped else "clean_lcb"),
    }


def hold_stage_result(kind: str, thresholds: Mapping[str, Any], result: Mapping[str, Any]) -> dict[str, Any]:
    """Add the protocol-specific denominator and statue reference to the panel metrics."""
    metrics = hold_panel_metrics(kind, thresholds, result)
    if kind == STANCE_GATE_V2_KIND:
        return {
            **metrics,
            "stance_n_episodes": result.get("n_episodes"),
            "stance_statue_mean_reward": result.get("statue_mean_reward"),
        }
    rewards = [cell.get("statue_mean_reward") for cell in result.get("per_heading") or ()]
    complete = all(type(r) in (int, float) and math.isfinite(r) for r in rewards)
    return {
        **metrics,
        "stance_heading_n_seeds": result.get("n_seeds"),
        "stance_heading_statue_mean_reward_min": min(rewards) if rewards and complete else None,
    }

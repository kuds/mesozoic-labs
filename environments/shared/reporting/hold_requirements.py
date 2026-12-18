"""Human-readable limits for the configured hold certificate and its saved measurements."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Mapping
from typing import Any

from ..constants import PUBLICATION_SEED_START
from ..curriculum.recovery_gate import binomial_lcb
from ..curriculum.stance_gate_v2 import EPISODE_CRITERION_KEYS, StanceV2Thresholds
from ..curriculum.stance_heading_gate import STANCE_HEADING_GATE_KIND
from ..gait.constants import LOAD_WINDOW_S
from .handoff_choice import stance_selection_plan

# Labels and display units only. The gate owns which criteria apply and their limits.
_METRICS = {
    "min_all_feet_support": ("all-feet support", "{:.2%}"),
    "max_touchdown_rate": ("touchdowns per foot", "{:g}/s"),
    "max_window_displacement_m": ("net drift", "{:.2f} mm"),
    "min_foot_load_share": ("foot load share", "{:.2%}"),
    "max_actuator_saturation_fraction": ("actuator saturation", "{:.2%}"),
    "max_settle_airborne_substeps": ("airborne substeps during settling", "{:g}"),
    "max_settle_peak_floor_force_bw": ("peak settling force", "{:g} × body weight"),
    "min_foot_load_share_windowed": (f"foot load share per {LOAD_WINDOW_S:g} s", "{:.2%}"),
    "max_foot_contact_fraction": ("foot-on-foot contact", "{:.2%}"),
    "max_phantom_support_fraction": ("phantom support", "{:.2%}"),
    "max_nonfoot_load_fraction": ("nonfoot load", "{:.2%}"),
    "max_settle_stance_width_change_m": ("stance width change during settling", "{:.2f} mm"),
    "min_support_geom_duty": ("support duty per pad/toe", "{:.2%}"),
    "min_support_geom_coverage": ("mean pad/toe coverage", "{:.2%}"),
    "max_sole_tilt_deg": ("sole tilt", "{:g}°"),
    "max_sole_tilt_excess_deg": ("sole tilt above home", "{:g}°"),
    "max_sole_corner_lift_m": ("sole corner lift", "{:.2f} mm"),
    "min_sole_contacts": ("mean sole contacts", "{:g}"),
    "max_episode_yaw_change_deg": ("episode yaw change", "{:g}°"),
    "max_settle_touchdowns": ("touchdowns during settling", "{:g}"),
    "max_sole_cop_fore_aft": ("sole pressure offset", "{:.2%} of half-length"),
    "max_window_airborne_substeps": ("airborne substeps after settling", "{:g}"),
    "max_window_peak_floor_force_bw": ("peak force after settling", "{:g} × body weight"),
    "max_foot_cop_fore_aft": ("foot pressure offset", "{:.2%} of half-length"),
    "min_foot_load_share_statue_ratio": ("foot load share", "{:.2%} of zero-action reference"),
    "min_avg_reward_statue_ratio": ("mean reward", "{:.2%} of zero-action reference"),
    "min_full_horizon_fraction": ("episodes surviving the horizon", "{:.2%}"),
    "max_hop_or_fall_episodes": ("episodes with a hop or fall", "{:g}"),
    "min_avg_reward": ("mean reward", "{:g}"),
}


def hold_metric_label(key: str) -> str:
    """Display name of a threshold in the requirements or the recorded report."""
    return _METRICS[key][0]


def format_hold_metric(key: str, value: float) -> str:
    """Format a threshold and its measured value in the same units."""
    return _METRICS[key][1].format(1000 * value if key.endswith("_m") else value)


def _limits(criteria: Mapping[str, float]) -> list[str]:
    items = []
    for key, value in criteria.items():
        symbol = "≥" if key.startswith("min_") else "≤"
        items.append(f"{hold_metric_label(key)} {symbol} {format_hold_metric(key, value)}")
    return ["    " + "  |  ".join(items[i : i + 2]) for i in range(0, len(items), 2)]


def render_hold_requirements(stage_config: Mapping[str, Any]) -> str:
    """Describe the hold grids and thresholds, or return an empty string for unrelated stages."""
    curriculum = stage_config.get("curriculum_kwargs") or {}
    if curriculum.get("gate_kind") != STANCE_HEADING_GATE_KIND:
        return ""

    thresholds = StanceV2Thresholds.from_curriculum(curriculum)
    plan = stance_selection_plan(curriculum)
    selection = plan["seeds"]
    n = len(selection)
    if not n:
        return "Hold certification disabled by hold_report_episodes. This stage cannot certify."
    grid = plan["heading_grid_deg"]
    headings = ", ".join(f"{yaw:g}°" for yaw in grid)
    horizon = stage_config.get("env_kwargs", {}).get("max_episode_steps")
    duration = f"{horizon} steps" if horizon is not None else "the full horizon"

    # Invert the exact gate bound, without judging any run. A diagnostic panel can be too small.
    target = thresholds.min_clean_hold_lcb
    minimum = bisect_left(range(n + 1), target, key=lambda k: binomial_lcb(k, n))
    needed = f"≥ {minimum}/{n} clean" if minimum <= n else "unattainable with this many seeds"
    limits = thresholds.declared()
    episode = {key: limits.pop(key) for key in EPISODE_CRITERION_KEYS if key in limits}
    panel = {k: v for k, v in limits.items() if k not in {"min_eval_episodes", "min_clean_hold_lcb", "settle_steps"}}
    lines = [
        "Hold certification requirements",
        f"  Planned panel  {n} reset seed{'s' if n != 1 else ''} × {len(grid)} headings ({headings}) = "
        f"{n * len(grid)} policy episodes per grid",
        f"  This gate requires at least {thresholds.min_eval_episodes} distinct reset seeds.",
        f"  Candidate selection (if needed) {selection[0]}–{selection[-1]}  |  "
        f"Certification {PUBLICATION_SEED_START}–{PUBLICATION_SEED_START + n - 1}",
        f"  One-sided 95% lower bound (LCB95) ≥ {target:g} ({needed}) for each heading and for seeds clean at every heading",
    ]
    if n < thresholds.min_eval_episodes:
        lines.append("  Too few seeds for certification.")
    if panel:
        lines.extend(["  Additional limits at each heading", *_limits(panel)])
    lines.extend(
        [
            f"  A clean episode survives {duration} ({thresholds.settle_steps} settling steps) and meets all limits",
            *_limits(episode),
        ]
    )
    return "\n".join(lines)

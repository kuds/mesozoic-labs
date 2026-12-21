"""Short shifts in biped and quadruped Hold, measured from the existing floor trace.

Report only. The certificate keeps its whole-hold shares and fixed, non-overlapping
blocks. Here every full second after settling is eligible, including the last one.
All start times are seconds from the start of scoring. Ties use the first window,
then the first foot in trace order.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ..action_statistics import OSCILLATION_FIELDS, action_oscillation
from .constants import LOAD_WINDOW_S
from .events import down_mask, steps_for
from .reductions import NAN, check_settle, finite_max
from .stance_metrics import box_sole_samples

if TYPE_CHECKING:
    from .recorder import EpisodeTrace

_QUADRUPED = ("fr", "fl", "rr", "rl")
_BIPED = ("r", "l")
HOLD_LEGS = {"biped_hold": _BIPED, "quadruped_hold": _QUADRUPED}
_COMMON_FIELDS = (
    "foot_load_share_sliding_min",
    "lightest_foot_sliding",
    "lightest_foot_start_s",
    "lightest_window_mean_force_n",
    "lightest_window_all_feet_support",
    *OSCILLATION_FIELDS,
)
_PAIR_FIELDS = (
    "front_load_imbalance_sliding_max",
    "rear_load_imbalance_sliding_max",
)
_PRESSURE_FIELDS = (
    "sole_cop_fore_aft_sliding_max",
    "worst_sole_sliding",
    "worst_sole_start_s",
    "worst_sole_loaded_fraction",
    "worst_sole_signed_cop_fore_aft",
)
TEXT_FIELDS = frozenset(("lightest_foot_sliding", "worst_sole_sliding"))


def _leg_fields(labels: Sequence[str]) -> tuple[str, ...]:
    return (
        *(f"{label}_load_share_sliding_min" for label in labels),
        *(f"{label}_lightest_window_share" for label in labels),
    )


HOLD_WINDOW_FIELDS = _COMMON_FIELDS + _leg_fields(_BIPED + _QUADRUPED) + _PAIR_FIELDS + _PRESSURE_FIELDS


def hold_window_fields(labels: Sequence[str], box_labels: Sequence[str]) -> tuple[str, ...]:
    """Only emit measurements supported by this foot layout, in a stable order."""
    if len(labels) == 2 and set(labels) == set(_BIPED):
        fields = _COMMON_FIELDS + _leg_fields(_BIPED)
    elif len(labels) == 4 and set(labels) == set(_QUADRUPED):
        fields = _COMMON_FIELDS + _leg_fields(_QUADRUPED) + _PAIR_FIELDS
    else:
        return ()
    return fields + _PRESSURE_FIELDS if box_labels else fields


def _load_windows(trace: "EpisodeTrace", settle: int, width: int, out: dict[str, float | str]) -> None:
    # Integrate forces before division. Averaging instantaneous shares would
    # give a nearly airborne step as much influence as a loaded one.
    force = np.asarray(trace.leg_floor_mean[settle:], dtype=np.float64)
    if not np.isfinite(force).all():
        return
    loads = sliding_window_view(force, width, axis=0).sum(axis=-1)
    total = loads.sum(axis=1, keepdims=True)
    # As for the fixed blocks, a fully airborne second has zero shares.
    shares = np.divide(loads, total, out=np.zeros_like(loads), where=total > 0)
    i, j = np.unravel_index(shares.argmin(), shares.shape)
    out["foot_load_share_sliding_min"] = float(shares[i, j])
    out["lightest_foot_sliding"] = trace.labels[j] if total[i, 0] > 0 else ""
    out["lightest_foot_start_s"] = float(i * trace.dt)
    out["lightest_window_mean_force_n"] = float(total[i, 0] / width)
    down = trace.leg_down_frac[settle + i : settle + i + width]
    if np.isfinite(down).all():
        out["lightest_window_all_feet_support"] = float(down_mask(down).all(axis=1).mean())
    for index, label in enumerate(trace.labels):
        out[f"{label}_load_share_sliding_min"] = float(shares[:, index].min())
        out[f"{label}_lightest_window_share"] = float(shares[i, index])
    if len(trace.labels) == 2:
        return
    # A single right/left sum can hide a shift onto a diagonal. Each pair
    # has its own denominator. No load on either leg has no defined split.
    for pair, right, left in (("front", "fr", "fl"), ("rear", "rr", "rl")):
        right_load = loads[:, trace.labels.index(right)]
        left_load = loads[:, trace.labels.index(left)]
        pair_load = right_load + left_load
        supported = pair_load > 0
        out[f"{pair}_load_imbalance_sliding_max"] = finite_max(
            np.abs(right_load[supported] - left_load[supported]) / pair_load[supported]
        )


def episode_hold_windows(trace: "EpisodeTrace", *, settle_steps: int) -> dict[str, float | str]:
    """One row per episode. Short traces keep unmeasured values, never padded samples."""
    if not hold_window_fields(trace.labels, ()):
        return {}
    settle = check_settle(settle_steps)
    width = steps_for(LOAD_WINDOW_S, trace.dt)
    # On early termination identify box soles from the available geometry,
    # but never score a settling step.
    window = slice(settle if trace.length > settle else 0, None)
    box, loaded, scores = box_sole_samples(trace, window)
    boxes = np.flatnonzero(box)
    keys = hold_window_fields(trace.labels, [trace.labels[j] for j in boxes])
    out: dict[str, float | str] = {k: "" if k in TEXT_FIELDS else NAN for k in keys}
    if trace.length - settle < width:
        return out
    out.update(action_oscillation(trace.action[settle:], steps_for(1.0, trace.dt)))
    _load_windows(trace, settle, width, out)
    if boxes.size:
        means = sliding_window_view(scores, width, axis=0).mean(axis=-1)
        i, column = np.unravel_index(means.argmax(), means.shape)
        j = boxes[column]
        contact = loaded[i : i + width, j]
        out["sole_cop_fore_aft_sliding_max"] = float(means[i, column])
        out["worst_sole_sliding"] = trace.labels[j]
        out["worst_sole_start_s"] = float(i * trace.dt)
        out["worst_sole_loaded_fraction"] = float(contact.mean())
        if contact.any():
            signed = trace.sole_cop[settle + i : settle + i + width, j, 0]
            out["worst_sole_signed_cop_fore_aft"] = float(signed[contact].mean())
    return out

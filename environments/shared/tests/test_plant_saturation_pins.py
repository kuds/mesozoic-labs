"""Regression pins on the plant saturation of the four models with no plant contract of their own.

The velociraptor, T. rex, brachiosaurus and dibothrosuchus pin their gait
headroom in their own ``test_anatomical_actuator_bounds.py``.  The
Allosaurus, both Compsognathus and the Triceratops robot carry stiff servos
that saturate under the shared excitation partly by design (0.03-0.14 rad of
force margin, against 1.5 rad on those four models' gait legs), so an
absolute ceiling would call them wrong.  These are regression pins instead
(the user's decision, PR #771): measured with
``actuator_saturation_report.measure`` (5 s of the shared gait excitation
about the home controls), each actuator's share of the standing phase at its
force cap may not rise more than :data:`MARGIN` above its value on
2026-12-16, and the body may not fall more than :data:`FALL_MARGIN_S`
earlier.  A pin at 1.0 cannot fail (the hips already sit near their cap
while standing); it is listed so a reader sees the number.  Re-measure and
re-pin after any intended actuator change.
"""

from __future__ import annotations

import pytest

from environments.shared.model_id import ModelId
from environments.shared.scripts.actuator_saturation_report import measure

#: A recorded share may rise this much (the standing phases are 100-260 steps, about 0.4-1% a step).
MARGIN = 0.05
#: The fall may come this much earlier.
FALL_MARGIN_S = 0.05
#: Any actuator not listed: its recorded standing share was at most 0.01.
UNLISTED_CEILING = 0.01 + MARGIN

#: Per model: the standing-phase share each saturating actuator had, and the fall time (None: stays up).
RECORDED: dict[ModelId, tuple[dict[str, float], float | None]] = {
    ModelId("compsognathus_longipes", "anatomical"): (
        {
            "r_hip_pitch_act": 0.9695,
            "l_hip_pitch_act": 0.9656,
            "l_hip_roll_act": 0.4618,
            "l_ankle_act": 0.3931,
            "r_knee_act": 0.2939,
            "l_knee_act": 0.2863,
            "r_hip_roll_act": 0.2748,
            "tail_1_yaw_act": 0.1603,
            "r_ankle_act": 0.1412,
            "neck_pitch_act": 0.1260,
            "tail_1_pitch_act": 0.0687,
            "r_toe_act": 0.0229,
        },
        0.524,
    ),
    ModelId("compsognathus_longipes", "robot"): (
        {
            "left_hip_pitch_act": 0.9604,
            "right_hip_pitch_act": 0.8515,
            "right_knee_act": 0.8218,
            "right_hip_roll_act": 0.6634,
            "left_knee_act": 0.4554,
            "right_ankle_act": 0.2772,
            "left_ankle_act": 0.2673,
            "right_hip_yaw_act": 0.1782,
            "left_hip_roll_act": 0.1782,
            "left_ankle_roll_act": 0.0495,
            "right_ankle_roll_act": 0.0396,
        },
        0.202,
    ),
    ModelId("allosaurus_fragilis", "anatomical"): (
        {
            "r_hip_pitch": 0.8750,
            "l_hip_pitch": 0.8144,
            "l_mtp": 0.2917,
            "l_knee": 0.2803,
            "l_hip_roll": 0.2235,
            "r_hip_roll": 0.2197,
            "r_mtp": 0.1780,
            "l_ankle": 0.1629,
            "r_ankle": 0.1136,
            "r_knee": 0.0227,
        },
        0.528,
    ),
    # Nominal plant: training and evaluation draw its force limits down to x0.85 per episode, which this leaves out.
    ModelId("triceratops_horridus", "robot"): (
        {"rr_pitch": 0.2472, "rl_flexion": 0.2220, "rl_pitch": 0.1958, "rr_flexion": 0.1364, "fr_pitch": 0.0534},
        None,
    ),
}


@pytest.fixture(scope="module", params=list(RECORDED), ids=str)
def measured(request):
    return request.param, measure(request.param)


def test_no_actuator_saturates_more_than_recorded(measured):
    model_id, result = measured
    recorded, _fall = RECORDED[model_id]
    assert set(recorded) <= set(result.names), "a pinned actuator was renamed or removed: re-pin"
    over = {
        name: (round(float(share), 4), recorded.get(name, UNLISTED_CEILING - MARGIN))
        for name, share in zip(result.names, result.standing)
        if share > min(1.0, recorded.get(name, UNLISTED_CEILING - MARGIN) + MARGIN)
    }
    assert not over, f"{model_id}: standing-phase saturation rose (measured, recorded): {over}"


def test_the_body_falls_no_earlier_than_recorded(measured):
    model_id, result = measured
    _recorded, fall = RECORDED[model_id]
    measured_fall = None if result.fall_step is None else result.fall_step * result.model.opt.timestep
    if fall is None:
        assert measured_fall is None, f"{model_id} now falls at {measured_fall:.2f} s under the excitation"
    elif measured_fall is not None:
        assert measured_fall >= fall - FALL_MARGIN_S, f"{model_id} falls at {measured_fall:.2f} s, recorded {fall} s"

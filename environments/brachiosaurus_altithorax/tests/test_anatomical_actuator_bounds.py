"""Plant-characterization tests for the brachiosaurus's bounded actuators.

The July 2026 hardening sized position-actuator ``forcerange`` at
~0.62-0.73x kp against settling under the XML home-keyframe controls only.
Under a diagonal-pair trot that clipped 20-33% of hip-pitch torque even at
a slow 1.5 Hz walk cycle — the same plant defect that collapsed velociraptor stage-2 twice
(see docs/investigations/STAGE2_RECOMMENDATIONS.md), and this species'
only stage-2 pass was a 1.12 m/s walk. The four hip-pitch actuators were
re-sized to 1.5x kp, which measures ~0% gait clipping; knees, ankles,
and toes measured 0% at their original sizing and keep it. These tests
pin that contract.

Run ``environments/shared/scripts/actuator_saturation_report.py
brachiosaurus`` for the full per-actuator numbers on the current model.
"""

from environments.brachiosaurus_altithorax.anatomical.env import BrachiosaurusAltithoraxAnatomicalEnv
from environments.shared.tests.actuator_bounds_helpers import (
    ActuatorBoundsContract,
    ActuatorBoundsTable,
    Ceiling,
    Excitation,
)

LEGS = ("fr", "fl", "rr", "rl")
TABLE = ActuatorBoundsTable(
    env_factory=BrachiosaurusAltithoraxAnatomicalEnv,
    gait_headroom=frozenset(f"{leg}_hip_pitch_act" for leg in LEGS),
    # The non-raised actuators keep the July 2026 spike-cap sizing, ~0.62-0.73x kp rather than one ratio.
    spike_cap=(0.55, 0.85),
    ratio_tolerance=0.05,
    excitations=(
        # At ~0.65x kp the hip caps clipped 20-33% of a slow 1.5 Hz walk and 44-51% of this 2.5 Hz trot; at 1.5x kp
        # both ~0%.  Knees keep their spike caps and may graze them (~1% at 1.5 Hz).
        Excitation("trot", (Ceiling("hip", 0.10, tuple(f"{leg}_hip_pitch_act" for leg in LEGS)),)),
    ),
)


class TestActuatorBounds(ActuatorBoundsContract):
    TABLE = TABLE

"""Plant-characterization tests for the Dibothrosuchus's bounded actuators.

Undersized ``forcerange`` caps are a documented stage-2 failure mode in this
repository: caps sized only against settling under the XML home-keyframe
controls clipped 20-40% of leg torque under gait excitation and collapsed
velociraptor and brachiosaurus locomotion (see
docs/investigations/STAGE2_RECOMMENDATIONS.md).

Hip pitch, knee and ankle actuators carry 1.5 times their proportional gain
as a torque limit. Other position actuators carry 0.7 times their gain.
The quiet-stance and oscillatory tests exercise these caps at the seeded
reset pose. The 4 Hz full-range stress excitation can fold the limbs into
the body or tip the model over. The separate reference-walk test measures
actual stepping and weight transfer.

Run ``python environments/shared/scripts/actuator_saturation_report.py
--model-id dibothrosuchus_elaphros anatomical`` for per-actuator diagnostics.
"""

from environments.dibothrosuchus_elaphros.anatomical.env import DibothrosuchusElaphrosAnatomicalEnv
from environments.shared.tests.actuator_bounds_helpers import (
    ActuatorBoundsContract,
    ActuatorBoundsTable,
    Ceiling,
    Excitation,
)

LEGS = ("fr", "fl", "rr", "rl")
STANCE_JOINTS = ("hip_pitch", "knee", "ankle")
TABLE = ActuatorBoundsTable(
    env_factory=DibothrosuchusElaphrosAnatomicalEnv,
    gait_headroom=frozenset(f"{leg}_{joint}_act" for leg in LEGS for joint in STANCE_JOINTS),
    spike_cap=0.7,
    ratio_tolerance=0.02,
    resizing_note="If this changed intentionally, document the new sizing and update the expected ratio.",
    excitations=(
        # A diagonal-pair trot at 2.5 Hz measures 0% clipping on every actuator with the committed sizing.
        Excitation(
            "trot",
            tuple(Ceiling(joint, 0.10, tuple(f"{leg}_{joint}_act" for leg in LEGS)) for joint in STANCE_JOINTS),
        ),
        # The sprint-like regime that caught the velociraptor knee at its original sizing.
        Excitation("sprint", (Ceiling("any position actuator", 0.05),), hz=4.0, amplitude=1.0),
    ),
)


class TestActuatorBounds(ActuatorBoundsContract):
    TABLE = TABLE

"""Plant-characterization tests for the T-Rex's bounded actuators.

The July 2026 hardening sized every position actuator's ``forcerange`` at
~0.8x kp against settling under the XML home-keyframe controls only. Under
gait-like excitation that clipped 44-50% of hip-pitch, 10-14% of knee, and ~31% of ankle torque —
the same plant defect that collapsed velociraptor stage-2 twice (see
docs/investigations/STAGE2_RECOMMENDATIONS.md). Hip pitch, knee, and
ankle were re-sized to 1.5x kp, which measures <1% gait-cycle clipping
and ~0 pelvis-z divergence from an unbounded plant. The home-equilibrium
repair later raised their gains to 1200/1500/900 while preserving that
1.5x headroom. These tests pin that contract before the next T-Rex run
trains against the plant.

Run ``environments/shared/scripts/actuator_saturation_report.py trex``
for the full per-actuator numbers on the current model.
"""

from environments.shared.tests.actuator_bounds_helpers import (
    ActuatorBoundsContract,
    ActuatorBoundsTable,
    Ceiling,
    Excitation,
)
from environments.tyrannosaurus_rex.anatomical.env import TyrannosaurusRexAnatomicalEnv

LEGS = ("r", "l")
TABLE = ActuatorBoundsTable(
    env_factory=TyrannosaurusRexAnatomicalEnv,
    # The settle and the gait run without reset noise.
    measure_env_factory=lambda: TyrannosaurusRexAnatomicalEnv(reset_noise_scale=0.0),
    gait_headroom=frozenset(f"{s}_{j}_act" for s in LEGS for j in ("hip_pitch", "knee", "ankle")),
    spike_cap=0.8,  # the July 2026 hardening's sizing
    ratio_tolerance=0.05,
    excitations=(
        # At 0.8x kp the caps clipped hips 44-50%, knees 10-14% and ankles ~31% of this 2.5 Hz gait; at 1.5x kp < 1%.
        Excitation(
            "gait",
            (
                Ceiling("hip", 0.10, tuple(f"{s}_hip_pitch_act" for s in LEGS)),
                Ceiling("knee", 0.05, tuple(f"{s}_knee_act" for s in LEGS)),
                Ceiling("ankle", 0.05, tuple(f"{s}_ankle_act" for s in LEGS)),
            ),
        ),
    ),
)


class TestActuatorBounds(ActuatorBoundsContract):
    TABLE = TABLE

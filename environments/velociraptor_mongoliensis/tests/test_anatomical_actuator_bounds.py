"""Plant-characterization tests for the raptor's bounded actuators.

Commit 156a933 added ``forcerange`` (~0.8x kp) to every position actuator
and switched to the implicitfast integrator, verifying only settling under
the XML home-keyframe controls. That sizing clipped 34-40% of hip-pitch and
22-25% of ankle torque during a moderate gait cycle and broke stage-2 locomotion twice
(runs 20260709_185946 and 20260711_165924, bitwise-identical collapses).
The hip-pitch and ankle caps were re-sized to 1.5x kp, which measures 0%
gait-cycle clipping and zero pelvis-z divergence from an unbounded plant
under identical commands (see docs/investigations/STAGE2_RECOMMENDATIONS.md
R2). These tests pin the resulting contract:

* the home-control no-saturation claim stays true (regression guard),
* every position actuator keeps a symmetric forcerange at its documented
  kp ratio (0.8x default, 1.5x for the gait-critical hip pitch/ankle), and
* the dynamic regime stays unclipped: gait-like excitation must not
  saturate the leg actuators, so the force caps bound impact/reset spikes
  rather than learnable gaits.

The life-size plant of physics r5 (the maintainer's decision of 2026-11-08)
keeps both ratios on its 17 position servos: the legs at kp 180 / 120 / 216 /
120 (hip pitch, hip roll, knee, ankle; forcerange 270 / 96 / 324 / 180), the
neck, head, tail and the bounded sickle claw (kp 5, 4 N.m; r4's claw was an
unbounded motor) at 0.8x.  Physics r7, the adult's proportions, keeps the gains
and the caps.  Measured on r5 and again on r7 by these tests' own protocols: 0.0%
clipping on every actuator under the home controls (1000 steps), the moderate
gait (2000 steps) and the sprint excitation (3.5 Hz, full amplitude).

Run ``environments/velociraptor_mongoliensis/scripts/actuator_saturation_report.py``
for the full per-actuator numbers on the current model.
"""

from environments.shared.tests.actuator_bounds_helpers import (
    ActuatorBoundsContract,
    ActuatorBoundsTable,
    Ceiling,
    Excitation,
)
from environments.velociraptor_mongoliensis.anatomical.env import VelociraptorMongoliensisAnatomicalEnv

#: Hip pitch, knee and ankle carry gait headroom (1.5x kp) so the caps only bind on impact/reset spikes; the knee
#: joined after measuring 0% clip at the moderate 2.5 Hz/0.8-amplitude regime but 30-46% at sprint-like excitation
#: (3-4 Hz, full amplitude) while still capped at 0.8x kp.  The rest keep commit 156a933's 0.8x spike cap.
LEGS = ("r", "l")
TABLE = ActuatorBoundsTable(
    env_factory=VelociraptorMongoliensisAnatomicalEnv,
    gait_headroom=frozenset(f"{s}_{j}_act" for s in LEGS for j in ("hip_pitch", "knee", "ankle")),
    spike_cap=0.8,
    ratio_tolerance=0.05,
    excitations=(
        # The 0.8x-kp caps clipped hips 34-40% and ankles 22-25% of this moderate gait and collapsed stage 2 twice;
        # at 1.5x kp it measures 0.0% on r4 and on the life-size r5 and r7 plants.  The ceilings keep margin for jitter.
        Excitation(
            "gait",
            (
                Ceiling("hip", 0.10, tuple(f"{s}_hip_pitch_act" for s in LEGS)),
                Ceiling("ankle", 0.05, tuple(f"{s}_ankle_act" for s in LEGS)),
            ),
        ),
        # The knee's sprint headroom: at 0.8x kp (+-145 on kp 180) 30-46% here; at 1.5x kp 0.0% (hips and ankles,
        # ~11% / ~2% on r4, also measure 0.0% on r5 and r7, so only the knee is pinned).
        Excitation("sprint", (Ceiling("knee", 0.05, tuple(f"{s}_knee_act" for s in LEGS)),), hz=3.5, amplitude=1.0),
    ),
)


class TestActuatorBounds(ActuatorBoundsContract):
    TABLE = TABLE


class TestWrapperScriptArgv:
    """Regression (B18): velociraptor wrapper prepends --model-id unless user already passed --model-id or --help."""

    def test_default_model_id_prepended_and_explicit_flags_preserved(self):
        from environments.velociraptor_mongoliensis.scripts.actuator_saturation_report import _argv_with_default_model

        assert _argv_with_default_model([]) == ["--model-id", "velociraptor_mongoliensis", "anatomical"]
        assert _argv_with_default_model(["--hz", "1.5"]) == [
            "--model-id",
            "velociraptor_mongoliensis",
            "anatomical",
            "--hz",
            "1.5",
        ]
        assert _argv_with_default_model(["--model-id", "tyrannosaurus_rex", "anatomical"]) == [
            "--model-id",
            "tyrannosaurus_rex",
            "anatomical",
        ]
        assert _argv_with_default_model(["--help"]) == ["--help"]
        assert _argv_with_default_model(["-h"]) == ["-h"]

"""Operating fin, servo and buoyancy parameters for Nanaimoteuthis."""

from pathlib import Path

import mujoco

MODEL_PATH = Path(__file__).with_name("model.xml")
NET_WEIGHT_FRACTION = 0.0005
FIN_COEFFICIENTS = (0.5, 0.25, 0.5, 1.0, 0.0)
# Stiffness and damping of the fin servos. The rule: when the fins change, multiply them, and in model.xml the damping
# and the force limit of each fin joint, by the new inertia about the hinge in water over the old one. The servos then
# answer as before. The gains 26800/1133 for flap and 5560/262 for pitch, joint damping 22 and 12 and the limit of
# 1800 N m belonged to the body of commit 5394b859, with 121.6 and 14.53 kg m2 about its hinges in water. The present
# fins have 137.9 and 13.27, so the factors are 1.134 and 0.913. test_swimmer_hydrodynamics.py measures them again.
GAINS = {"flap": (30400.0, 1285.0), "pitch": (5080.0, 239.0)}


def load_swimmer() -> mujoco.MjModel:
    """Apply the operating parameters to the neutral reference used by the archived experiments."""
    # Add the single home pose after XML expansion. A key in the source XML
    # is duplicated by MuJoCo's <replicate> for the arm crown.
    spec = mujoco.MjSpec.from_file(str(MODEL_PATH))
    spec.add_key(name="home")
    model = spec.compile()
    # The articulated fin swimmer benefits from sparse fluid derivatives even below MuJoCo’s auto cutoff.
    model.opt.jacobian = mujoco.mjtJacobian.mjJAC_SPARSE
    # Coincident centres of buoyancy and mass on each link. No passive righting torque.
    model.body_gravcomp[1:] = 1 - NET_WEIGHT_FRACTION
    for side in ("left", "right"):
        model.geom_fluid[model.geom(f"{side}_blade").id, 1:6] = FIN_COEFFICIENTS
        for axis, (kp, kv) in GAINS.items():
            actuator = model.actuator(f"{side}_{axis}_target")
            actuator.gainprm[0] = kp
            actuator.biasprm[1:3] = -kp, -kv
    return model

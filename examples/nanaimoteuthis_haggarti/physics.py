"""Operating fin, servo and buoyancy parameters for Nanaimoteuthis."""

from pathlib import Path

import mujoco

MODEL_PATH = Path(__file__).with_name("model.xml")
NET_WEIGHT_FRACTION = 0.0005
FIN_COEFFICIENTS = (0.5, 0.25, 0.5, 1.0, 0.0)
# Scale the position servos by the increase in hinge inertia in water.
GAINS = {"flap": (26800.0, 1133.0), "pitch": (5560.0, 262.0)}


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

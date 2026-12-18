"""The direct joint transmissions used by the episode ledger and the excursion report."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


def is_angular_position_control(model: Any, index: int, joint_id: int) -> bool:
    """Whether actuator control values are directly interpretable as radians.

    A joint transmission alone is not enough: a geared motor (the Velociraptor's
    claws before its physics r5) takes ``ctrl=1`` as a dimensionless motor command
    rather than a one-radian target.  Restrict degree fields to the canonical direct,
    unit-gear hinge position servo compiled by MuJoCo's ``<position>`` shortcut.
    Anything else keeps normalized and native-control statistics only.
    """
    import mujoco

    gain = float(model.actuator_gainprm[index, 0])
    bias = np.asarray(model.actuator_biasprm[index], dtype=np.float64)
    gear = np.asarray(model.actuator_gear[index], dtype=np.float64)
    return bool(
        int(model.actuator_trntype[index]) == int(mujoco.mjtTrn.mjTRN_JOINT)
        and int(model.jnt_type[joint_id]) == int(mujoco.mjtJoint.mjJNT_HINGE)
        and int(model.actuator_gaintype[index]) == int(mujoco.mjtGain.mjGAIN_FIXED)
        and int(model.actuator_biastype[index]) == int(mujoco.mjtBias.mjBIAS_AFFINE)
        and np.isfinite(gain)
        and gain > 0.0
        and np.isclose(bias[0], 0.0)
        and np.isclose(bias[1], -gain)
        and np.isclose(gear[0], 1.0)
        and np.allclose(gear[1:], 0.0)
    )


@dataclass(frozen=True, eq=False)
class JointDrives:
    """In actuator order, joint ids (-1 for non-joint transmissions) and signed torque multipliers."""

    joints: tuple[int, ...]
    hinge_gears: np.ndarray

    @classmethod
    def from_model(cls, model: Any) -> JointDrives:
        """Only a single direct hinge drive with no joint-level modifications has an unambiguous torque.

        MuJoCo limits actuator_force before transmission. A joint-level clamp or gravity compensation
        can then change qfrc_actuator independently of that force. Leave these torques unavailable.
        """
        import mujoco

        direct = (mujoco.mjtTrn.mjTRN_JOINT, mujoco.mjtTrn.mjTRN_JOINTINPARENT)
        joints = tuple(
            int(model.actuator_trnid[i, 0]) if model.actuator_trntype[i] in direct else -1 for i in range(model.nu)
        )
        gears = np.full(model.nu, np.nan)
        for i, joint in enumerate(joints):
            if (
                joint >= 0
                and model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_HINGE
                and joints.count(joint) == 1
                and not model.jnt_actfrclimited[joint]
                and not model.jnt_actgravcomp[joint]
            ):
                gears[i] = model.actuator_gear[i, 0]
        return cls(joints, gears)

    def torque_nm(self, actuator_force: np.ndarray) -> np.ndarray:
        """Delivered hinge torque at each sample. The last axis is in actuator order."""
        torque: np.ndarray = np.asarray(actuator_force, dtype=np.float64) * self.hinge_gears
        return torque

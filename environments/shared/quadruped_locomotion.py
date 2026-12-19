"""Shared locomotion reward for Brachiosaurus and Dibothrosuchus."""

from __future__ import annotations

import numpy as np

from .base_env import BaseDinoEnv


class QuadrupedLocomotionEnv(BaseDinoEnv):
    """Reward diagonal footfalls, stability and progress along the forward reference."""

    TARGET_TORSO_HEIGHT_M: float
    REPORT_TORSO_HEIGHT = False

    torso_id: int
    tail_tip_site_id: int
    gait_stability_weight: float
    tail_stability_weight: float
    posture_weight: float
    height_weight: float
    gait_symmetry_weight: float
    spin_penalty_weight: float

    def _get_reward_info(self, action: np.ndarray) -> tuple[float, dict[str, float]]:
        info: dict[str, float] = {}
        torso_pos = self.data.xpos[self.torso_id]
        forward_ref = self._forward_reference_2d()
        velocity = self.data.qvel[:2]

        forward, backward, drift = self._progress_terms(info, velocity, forward_ref, torso_pos[:2])
        alive = self._reward_alive()
        info["reward_alive"] = alive
        energy = self._reward_energy(action)
        info["reward_energy"] = energy

        gait, info["gait_instability"] = self._compute_angular_velocity_penalty(
            self.gait_stability_weight, max_angvel=5.0
        )
        info["reward_gait"] = gait
        tail, info["tail_instability"] = self._compute_tail_stability(self.tail_tip_site_id, self.tail_stability_weight)
        info["reward_tail"] = tail

        torso_quat = self.data.sensordata[self._sensor_quat_start : self._sensor_quat_start + 4]
        posture, info["tilt_angle"] = self._compute_posture_reward(torso_quat, self.posture_weight)
        info["reward_posture"] = posture
        nosedive = self._nosedive_term(info, torso_quat)

        clearance = self._clearance(torso_pos)
        if self.REPORT_TORSO_HEIGHT:
            info["torso_height"] = clearance
        info["pelvis_height"] = clearance
        min_z = self.healthy_z_range[0]
        height_fraction = float(np.clip((clearance - min_z) / (self.TARGET_TORSO_HEIGHT_M - min_z), 0.0, 1.0))
        height = self.height_weight * height_fraction
        info["reward_height"] = height

        fr, fl, rr, rl = map(float, self._aggregated_foot_contact_forces())
        info["r_foot_contact"] = fr
        info["l_foot_contact"] = fl
        info["rr_foot_contact"] = rr
        info["rl_foot_contact"] = rl
        symmetry, info["alternation_ratio"] = self._compute_quadruped_gait_symmetry(
            fr, fl, rr, rl, self.gait_symmetry_weight
        )
        info["reward_gait_symmetry"] = symmetry

        smoothness, info["action_delta"] = self._reward_action_smoothness(action)
        info["reward_smoothness"] = smoothness
        heading, lateral = self._heading_terms(info, torso_quat, forward_ref, velocity)
        info.update(self._root_gyro_info())
        spin, info["spin_instability"] = self._compute_angular_velocity_penalty(self.spin_penalty_weight)
        info["reward_spin"] = spin
        speed, idle = self._speed_terms(info, velocity)

        # Preserve the original addition order for bitwise reproducibility.
        total = (
            forward
            + backward
            + drift
            + alive
            + energy
            + gait
            + tail
            + posture
            + nosedive
            + height
            + symmetry
            + smoothness
            + heading
            + lateral
            + spin
            + speed
            + idle
        )
        info["reward_total"] = total
        return total, info

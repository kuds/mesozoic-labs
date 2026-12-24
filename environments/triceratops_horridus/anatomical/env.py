"""SB3/Gymnasium environment for the full-size, free-root Triceratops reference animal."""

import numpy as np

from environments.shared.direction_commands import DirectionCommandConfig
from environments.triceratops_horridus.anatomical import MODEL_PATH
from environments.triceratops_horridus.base_env import TriceratopsHorridusEnv

# Policy channel order, shared with the other quadrupeds (FR, FL, RR, RL).
FEET = ("right_fore", "left_fore", "right_hind", "left_hind")


class TriceratopsHorridusAnatomicalEnv(TriceratopsHorridusEnv):
    """Drive all 26 torque motors. The sixteen leg motors include the wrists and ankles."""

    embodiment = "anatomical"
    MODEL_PATH = MODEL_PATH
    FOOT_SUPPORT = {
        "support": ("{foot}_pad_1", "{foot}_pad_2", "{foot}_pad_3"),
        # Three distinct ellipsoid pads support each foot; no one pad defines its sole.
        "sole": None,
        "foot_site": "{foot}_sole",
    }
    REWARD_PROBE = (0.2,)
    _camera_track_body = "trunk"
    _camera_distance = 8.2
    _camera_azimuth = 90
    _camera_elevation = -12

    # Adult stages use the canonical plant and a noiseless command/observation
    # interface. The robot's hardware-delay and domain-randomization options
    # are not training parameters of this torque-driven animal.
    OPT_IN_TASK_KWARGS = ()

    def __init__(
        self,
        render_mode: str | None = None,
        *,
        frame_skip: int = 5,
        timestep: float = 0.002,
        max_episode_steps: int = 1000,
        forward_vel_weight: float = 0.0,
        backward_vel_penalty_weight: float = 0.0,
        forward_vel_max: float = 0.30,
        alive_bonus: float = 1.0,
        energy_penalty_weight: float = 0.01,
        fall_penalty: float = -50.0,
        posture_weight: float = 1.0,
        height_weight: float = 0.5,
        height_tolerance: float = 0.18,
        drift_penalty_weight: float = 0.0,
        heading_weight: float = 0.0,
        lateral_penalty_weight: float = 0.0,
        spin_penalty_weight: float = 0.0,
        smoothness_weight: float = 0.0,
        gait_symmetry_weight: float = 0.0,
        # The trunk frame stands 1.66 m up. The range reaches 0.83 m below that and 0.77 m above it.
        healthy_z_range: tuple[float, float] = (0.83, 2.43),
        max_tilt_angle: float = 0.611,
        reset_noise_scale: float = 0.02,
        perturbation_capture_velocity_multiple: float = 0.0,
        perturbation_interval: float = 2.0,
        perturbation_jitter: float = 0.5,
        perturbation_duration: float = 0.2,
        perturbation_direction: str = "uniform_horizontal",
        command_mode: str = "none",
        command_config: DirectionCommandConfig | None = None,
    ) -> None:
        super().__init__(
            render_mode=render_mode,
            frame_skip=frame_skip,
            timestep=timestep,
            max_episode_steps=max_episode_steps,
            forward_vel_weight=forward_vel_weight,
            backward_vel_penalty_weight=backward_vel_penalty_weight,
            forward_vel_max=forward_vel_max,
            alive_bonus=alive_bonus,
            energy_penalty_weight=energy_penalty_weight,
            fall_penalty=fall_penalty,
            posture_weight=posture_weight,
            height_weight=height_weight,
            height_tolerance=height_tolerance,
            drift_penalty_weight=drift_penalty_weight,
            heading_weight=heading_weight,
            lateral_penalty_weight=lateral_penalty_weight,
            spin_penalty_weight=spin_penalty_weight,
            smoothness_weight=smoothness_weight,
            gait_symmetry_weight=gait_symmetry_weight,
            healthy_z_range=healthy_z_range,
            max_tilt_angle=max_tilt_angle,
            reset_noise_scale=reset_noise_scale,
            perturbation_capture_velocity_multiple=perturbation_capture_velocity_multiple,
            perturbation_interval=perturbation_interval,
            perturbation_jitter=perturbation_jitter,
            perturbation_duration=perturbation_duration,
            perturbation_direction=perturbation_direction,
            command_mode=command_mode,
            command_config=command_config,
        )
        # The logs name the head and the tail when they touch the ground, and call every other part "body_contact".
        parts = {"head": ("skull", "dentary"), "tail": ("caudals_1", "caudals_2", "caudals_3")}
        body_of = {geom: self.model.body(self.model.geom_bodyid[geom]).name for geom in self._body_ground_geoms}
        self._ground_geom_categories = {
            part: {geom for geom, body in body_of.items() if body in bodies} for part, bodies in parts.items()
        }

    def _cache_ids(self) -> None:
        self._cache_home_keyframe("Adult Triceratops horridus")
        self.torso_id = self.model.body("trunk").id
        self.floor_geom_id = self.model.geom("ground").id
        self._sensor_quat_start = int(self.model.sensor("trunk_orientation").adr[0])
        self._sensor_gyro_start = int(self.model.sensor("trunk_angular_velocity").adr[0])
        self._sensor_accel_start = int(self.model.sensor("trunk_specific_force").adr[0])
        self._foot_sensor_groups = tuple((int(self.model.sensor(foot + "_sole_force").adr[0]),) for foot in FEET)
        self.target_standing_z = float(self.model.key_qpos[self._reset_keyframe_id, 2])
        self.body_mass = float(self.model.body_subtreemass[self.torso_id])
        self._contact_threshold = 0.02 * self.body_mass * abs(float(self.model.opt.gravity[2]))
        self._init_quadruped_gait_state(contact_threshold=self._contact_threshold)
        self._pad_ids = np.array([self.model.geom("{}_pad_{}".format(foot, i)).id for foot in FEET for i in (1, 2, 3)])
        self._body_ground_geoms = set(self._root_subtree_geoms()) - set(self._pad_ids)

    def _randomized_friction_geoms(self) -> np.ndarray:
        return self._pad_ids

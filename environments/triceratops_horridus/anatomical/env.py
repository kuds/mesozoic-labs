"""SB3/Gymnasium environment for the full-size, free-root Triceratops reference animal."""

from functools import partialmethod

import numpy as np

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

    # Reuse the species task and its inspectable keyword signature. The reference
    # controller writes motor inputs at 100 Hz and the MJCF steps at 500 Hz.
    __init__ = partialmethod(
        TriceratopsHorridusEnv.__init__,
        frame_skip=5,
        timestep=0.002,
        height_tolerance=0.18,
        healthy_z_range=(1.0, 2.6),
        forward_vel_max=0.30,
    )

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

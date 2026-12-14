"""Registered Gymnasium environment for the anatomical Allosaurus fragilis."""

from environments.allosaurus_fragilis.base_env import AllosaurusFragilisEnv
from environments.shared.model_id import ModelId
from environments.shared.paths import ENVIRONMENTS_ROOT


class AllosaurusFragilisAnatomicalEnv(AllosaurusFragilisEnv):
    embodiment = "anatomical"
    MODEL_PATH = ModelId("allosaurus_fragilis", embodiment).asset_path(ENVIRONMENTS_ROOT)
    FOOT_SUPPORT = {
        "support": ("{s}_pad", "{s}_pad_d2", "{s}_pad_d3", "{s}_pad_d4"),
        "sole": "{s}_pad",
        "foot_site": "{s}_foot",
    }
    # Zero residuals topple before the default 2 s and 6 s probes. Keep
    # the first 0.1 s and 0.4 s instead, well before the fall. On Locomote
    # these reset seeds give a cruise and a stand. Neither is a steady pose.
    POLICY_PROBE_BANK = (
        ("statue_early", 22042, 0.0, 9),
        ("statue", 22042, 0.0, 39),
        ("statue_early", 22050, 0.0, 9),
        ("statue", 22050, 0.0, 39),
    )
    #: The digest snapshot's reward probe: the roll's action-noise amplitude,
    #: then the success probe's effector.  The success probe moves the free
    #: root COURSE_LENGTH_M along the spawn heading and takes one zero-action
    #: step, which completes the course on the locomote stage only (until
    #: policy interface r2 it moved the mocap target onto the pelvis).
    REWARD_PROBE = (0.02, "root_displacement", "COURSE_LENGTH_M")

"""Straight, slow reference walk for the anatomical Velociraptor on level ground.

Construct ReferenceWalk after env.reset(). Pass action(env.data, env.dt) to
env.step(). Only a private kinematics workspace receives prescribed positions.
The live root, passive digits and all floor contacts evolve in MuJoCo.
Run the species' audit_motion module with --mode walk to replay and measure it.

The constants are those of physics r5 and r6 scaled to the smaller body of physics r7, so that both walk alike for their
size. Lengths are multiplied by the ratio of the two hip heights, s = 0.4419 / 0.5489 = 0.805, durations by sqrt(s), and
the gains of the virtual springs and dampers that steer the trunk by 1 / s and 1 / sqrt(s).
"""

from environments.shared.gait.biped_walk import BipedReferenceWalk

PERIOD = 0.63
STRIDE = 0.145
STANCE_FRACTION = 0.65
SWING_HEIGHT = 0.026
LATERAL_SWAY = 0.0225
WALKING_CROUCH = 0.0097
MEDIAL_STEP = 0.016
# Not scaled, which would give 0.72 s. It sets the moment of the stride at which walk_stop_walk orders its stop, and it
# was chosen on eight seeds. With 0.80 s the animal walks, stops and walks again on all eight, and on 111 of 120 others.
# With 0.72 s it falls on all eight, on 6 of them after a complete stop. Over ten moments of the stride it stays up
# through the stop in 33 of 60 trials. In the first 20 of these it did so in 12, with 0.72 s in 11: this setting picks a
# good moment for the stop and makes the walk itself no steadier.
START = 0.80
SETTLE = 0.90


class ReferenceWalk(BipedReferenceWalk):
    """Straight gait for the raptor's two weight-bearing digits."""

    period = PERIOD
    stride = STRIDE
    stance_fraction = STANCE_FRACTION
    swing_height = SWING_HEIGHT
    lateral_sway = LATERAL_SWAY
    walking_crouch = WALKING_CROUCH
    medial_step = MEDIAL_STEP
    start = START
    settle = SETTLE
    pad_suffix = "mtp_pad"
    # Bounds of the center of pressure under one foot, from its pad: s times those of r5, and forward the same share
    # (0.84) of the distance to the end of digit III's contact, which is longer for this body's size.
    cop_min = (-0.008, -0.008)
    cop_max = (0.100, 0.008)
    velocity_lead = 0.049
    angular_stiffness = 174.0
    angular_damping = 13.4
    lateral_stiffness = 31.0
    lateral_damping = 7.8
    fore_stiffness = 12.4
    fore_damping = 5.6
    vertical_stiffness = 68.0
    vertical_damping = 11.1

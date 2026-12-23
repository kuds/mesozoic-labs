"""The Velociraptor's stance quality, tracked through full standing episodes (``com_stance_helpers``).

The static-balance tests check the home keyframe and that the neutral stance survives.  These track the whole-body
centre of mass through the full standing episode and fail on a stance that stands but is a poor one: off its support
(to the nearest edge, sideways or fore-aft), leaning or drifting sideways, off its fore-aft posture, sagging, turning
or twisting on its feet (in the window or from the spawn), or swaying and rocking.  The pelvis's natural pitch
(0.13 deg nose-down on the level-trunk plant since physics r5; 20 deg on r4) is the statue's own reference.

Measured on physics r7 (2026-12-23, MuJoCo 3.10.0, the tests' own sampler; window 2-10 s; com_stance_calibration
--write --allow-loosen).  The adult's proportions bring the feet closer together: the settled statue's centre of mass
stays 52.4 mm inside its nearest support edge, the one behind (60.1 mm on r6), and 88.5 mm inside the nearest side
(109.4 mm).  The scripted 1 deg hip-roll lean reaches 4.1x a lean bar (r6 4.3x), the 0.05 m g w yaw torque 31.8x the
pivot bar (r6 30.6x) and the 0.5 % m g fore-aft rock at 0.75 Hz 4.0x a sway bar (7.5x on r6, whose own rocking mode
was at that frequency; r7's is at 1.07 Hz), all standing the full horizon.  What the noisy-spawn bars allow (80 spawns
at reset noise 0.02): the body ends turned up to 4.0 deg from its spawn (seed 140; r6 4.2), and the spread widths,
twice the calibration spawns' worst, admit 1.7 deg of turn inside the window and 26 mm of foot travel from the spawn.
"""

import pytest

from environments.shared.model_id import ModelId
from environments.shared.tests.com_stance_helpers import ComStanceQualityBase, TargetMissed


class TestComStanceQuality(ComStanceQualityBase):
    model_id = ModelId("velociraptor_mongoliensis", "anatomical")
    species_label = "Velociraptor"
    physics_revision = 7
    window_start_s = 2.0
    # The noise-free statue's window values, physics r7, mujoco 3.10.0, read on 2026-12-23 with
    # com_stance_calibration and rounded to 0.01 mm and 1e-4 deg and of the load (under 1 % of a width).
    reference = {
        "com_margin_min_m": 0.05244,
        "xcom_margin_min_m": 0.05244,
        "com_margin_lateral_min_m": 0.08847,
        "xcom_margin_lateral_min_m": 0.08847,
        "com_margin_fore_aft_min_m": 0.05244,
        "xcom_margin_fore_aft_min_m": 0.05244,
        "com_fore_aft_mean_m": 0.05247,
        "com_fore_aft_drift_m": 0.0,
        "root_pitch_mean_deg": -0.1307,
        "com_height_mean_m": 0.41613,
        "com_height_drift_m": 0.0,
        "foot_turn_max_deg": 0.0,
        "foot_turn_from_spawn_max_deg": 0.0,
        "foot_splay_change_max_deg": 0.0,
        "foot_travel_max_m": 0.0,
        "foot_travel_from_spawn_max_m": 1e-05,
        "com_speed_rms_mps": 1e-05,
        "com_speed_end_rms_mps": 0.0,
        "com_fore_aft_sd_m": 0.0,
        "com_height_sd_m": 0.0,
        "root_pitch_sd_deg": 0.0002,
    }
    # Twice the worst of calibration seeds 0-29 at reset noise 0.02, never under twice the floor (SI, deg).
    # Held-out seeds 100-149: none breaks a width; the largest use is 0.57 (foot_turn_from_spawn_max_deg, seed 140).
    spread_width = {
        "com_margin_min_m": 0.0017,
        "xcom_margin_min_m": 0.0017,
        "com_margin_lateral_min_m": 0.013,
        "xcom_margin_lateral_min_m": 0.013,
        "com_margin_fore_aft_min_m": 0.0017,
        "xcom_margin_fore_aft_min_m": 0.0017,
        "com_lateral_mean_m": 0.001,
        "root_roll_mean_deg": 0.1,
        "left_load_share_mean": 0.01,
        "lightest_foot_share_min": 0.016,
        "com_lateral_drift_m": 0.001,
        "root_roll_drift_deg": 0.12,
        "com_fore_aft_mean_m": 0.0011,
        "com_fore_aft_drift_m": 0.0011,
        "root_pitch_mean_deg": 0.17,
        "com_height_mean_m": 0.001,
        "com_height_drift_m": 0.001,
        "root_turn_deg": 1.7,
        "root_turn_end_deg": 0.1,
        "root_turn_from_spawn_deg": 7.1,
        "root_minus_feet_yaw_from_spawn_deg": 0.1,
        "foot_turn_max_deg": 1.7,
        "foot_turn_from_spawn_max_deg": 7.1,
        "foot_splay_change_max_deg": 0.1,
        "foot_travel_max_m": 0.0077,
        "foot_travel_from_spawn_max_m": 0.026,
        "com_speed_rms_mps": 0.001,
        "com_speed_end_rms_mps": 0.001,
        "com_lateral_sd_m": 0.001,
        "com_fore_aft_sd_m": 0.001,
        "com_height_sd_m": 0.001,
        "root_roll_sd_deg": 0.1,
        "root_pitch_sd_deg": 0.1,
        "root_yaw_sd_deg": 0.23,
    }
    # Held-out seeds: the largest turn from the spawn (-4.00 deg) and the largest lateral offset (-0.105 mm) among
    # those holding every width; they use 0.57 and 0.50 of a width.
    noisy_seeds = (140, 147)

    @pytest.mark.xfail(
        strict=True,
        raises=TargetMissed,
        reason=(
            "physics r7 (2026-12-23): the turn read at the episode's end (the yaw at its end less at the spawn): "
            "root_turn_from_spawn_deg seed 140 -4.00 deg (53 of the 80 spawns at reset noise 0.02 miss; worst "
            "4.00 deg, seed 140; median 1.34 deg; r5 55 of 80, worst 4.25 deg). Target: "
            "|root_turn_from_spawn_deg| <= 1.00 deg. Strict: "
            "when a model change meets it this passes and so fails; run com_stance_calibration, check the 80 spawns, "
            "then drop the mark (the target becomes a real bar)"
        ),
    )
    def test_target_turn_from_spawn(self, statue):
        """Absolute target: the body ends the episode turned under 1 deg from its spawn."""
        self.check_target(statue, "turn_from_spawn")

    def test_target_settled_by_2s(self, statue):
        """Absolute target: the stance has settled by 2 s.

        A real bar since physics r7 (2026-12-23), where the statue and all 80 spawns at reset noise 0.02 meet it. On r5
        and r6 one of the 80, the noisy seed 140, took 3 s, and the target was a strict expected failure.
        """
        self.check_target(statue, "settled_by_2s")

    @pytest.mark.xfail(
        strict=True,
        raises=TargetMissed,
        reason=(
            "physics r7 (2026-12-23): foot_travel_max_m (63 of the 80 spawns at reset noise 0.02 miss; worst 4.80 mm, "
            "seed 6; median 1.86 mm; r5 59 of 80, worst 5.51 mm). Target: "
            "|foot_travel_max_m| <= 1.14 mm: the slide of a 1 deg turn about the feet's centre, the farthest foot "
            "standing 65.5 mm from it (r5 84.6 mm, 1.48 mm). On r4 the foot "
            "site under-read the toes' slip: on the 14 measured spawns whose site moves over 1 mm, a point of the "
            "sole under the most loaded contact slips a median 1.4x as far (0.72-2.34x; seed 110: site 2.21 mm, sole "
            "4.30 mm), so the slip was larger than it read. Strict: when a model change meets it this passes and so "
            "fails; run com_stance_calibration, check the 80 spawns, then drop the mark (the target becomes a real "
            "bar)"
        ),
    )
    def test_target_foot_slip_after_landing(self, statue):
        """Absolute target: from 1 s no foot slips farther than a 1 deg turn about the feet's centre slides it."""
        self.check_target(statue, "foot_slip_after_landing")

"""The Compsognathus's stance quality, anatomical and robot, tracked through full standing episodes.

``test_balance.py`` checks the home keyframe's support and that small reset errors recover.  These run each model's
env for 20 seconds (2,000 anatomical steps or 1,000 robot steps) and track the whole-body centre of mass
(``com_stance_helpers``), failing on a stance that stands but is a poor one: off its support (to the nearest edge,
sideways or fore-aft), leaning or drifting sideways, off its fore-aft posture, sagging, turning or twisting on its
feet (in the window or from the spawn), or swaying and rocking.

On the robot, the same reduction (``gait.stance_track``) can later read the hardware, key by key as its sensors
allow: the CoM against the feet (lean, fore-aft, height, their drifts and spreads) from joint encoders and forward
kinematics; roll and pitch and their spreads from the pelvis IMU (``sensors.onboard_readings``); the twist over the
feet from forward kinematics; the load shares and the loaded support polygon only with foot force pads, which have
not been selected, though the load split is the strongest lean signal here (the 1 deg lean moves the CoM 0.57 mm,
under its 1 mm bar, but splits the load 64/36); the world yaw, the turn from the spawn and the foot travel only with
a world pose estimate.  ``imu_lean_keys`` holds the scripted lean to its bar on the IMU's roll alone.

The anatomical r3 sampler ran on 2026-11-19 and the robot r1 sampler on 2026-10-28, both using MuJoCo 3.10.0; on
2026-11-23 the anatomical r4 and robot r2 plants, whose only change was the removal of the prey mocap body, re-read
every pin, target count and scripted ratio below unchanged.
Both models stood for the full scripted episodes. The 1 deg hip-roll command exceeded a lean bar by 17.2x on the
anatomical model (window 3–20 s) and 13.8x on the robot (window 2–20 s, IMU roll alone 4.8x). The yaw torque
of 0.05 m g w exceeded the pivot bar by 17.3x and 8.6x respectively. A 4 % body-weight fore-aft force at 0.75 Hz
exceeded a sway bar by 12.1x and 4.5x. In 80 noisy spawns per model, the spread bars admitted turns of up to
5.8 deg on the anatomical model and 3.2 deg on the robot, almost all before the window.
Ten of the robot's 280 measured spawns (held-out seeds 111 and 143, and 8 of seeds 200-399) end in a poor stance the bars fail: the robot buzzes on its feet and creeps backwards for the whole
episode, 58 mm over 18 s on nine of them and 79 mm on seed 111
(``test_known_poor_spawn_seed111_stays_within_the_calibrated_spread``, a strict expected failure).
"""

import pytest

from environments.shared.model_id import ModelId
from environments.shared.tests.com_stance_helpers import ComStanceQualityBase, TargetMissed


class TestAnatomicalComStanceQuality(ComStanceQualityBase):
    model_id = ModelId("compsognathus_longipes", "anatomical")
    species_label = "Compsognathus"
    physics_revision = 4
    horizon_steps = 2000  # Keep the original 20-second calibration duration at 100 Hz.
    window_start_s = 3.0
    # The noise-free statue's window values, physics r3, mujoco 3.10.0, read on 2026-11-19 with
    # com_stance_calibration and rounded to 0.01 mm and 1e-4 deg and of the load (under 1 % of a width).
    # Re-read on physics r4 (the prey mocap body removed, the dynamics bit-identical) on 2026-11-23: every
    # pin, target count and scripted ratio equal (the calibration's ratchet found nothing to change).
    reference = {
        "com_margin_min_m": 0.03044,
        "xcom_margin_min_m": 0.03044,
        "com_margin_lateral_min_m": 0.05305,
        "xcom_margin_lateral_min_m": 0.05305,
        "com_margin_fore_aft_min_m": 0.03044,
        "xcom_margin_fore_aft_min_m": 0.03044,
        "com_fore_aft_mean_m": -0.00145,
        "com_fore_aft_drift_m": 0.0,
        "root_pitch_mean_deg": -0.0357,
        "com_height_mean_m": 0.23437,
        "com_height_drift_m": 0.0,
        "foot_turn_max_deg": 0.0,
        "foot_turn_from_spawn_max_deg": 0.0,
        "foot_splay_change_max_deg": 0.0,
        "foot_travel_max_m": 0.0,
        "foot_travel_from_spawn_max_m": 0.0,
        "com_speed_rms_mps": 1e-05,
        "com_speed_end_rms_mps": 0.0,
        "com_fore_aft_sd_m": 0.0,
        "com_height_sd_m": 0.0,
        "root_pitch_sd_deg": 0.0004,
    }
    # Twice the worst of calibration seeds 0-29 at reset noise 0.02, never under twice the floor (SI, deg).
    # Held-out seeds 100-149: none breaks a width; the largest use is 0.61 (foot_turn_max_deg, seed 145).
    spread_width = {
        "com_margin_min_m": 0.001,
        "xcom_margin_min_m": 0.001,
        "com_margin_lateral_min_m": 0.031,
        "xcom_margin_lateral_min_m": 0.031,
        "com_margin_fore_aft_min_m": 0.001,
        "xcom_margin_fore_aft_min_m": 0.001,
        "com_lateral_mean_m": 0.001,
        "root_roll_mean_deg": 0.1,
        "left_load_share_mean": 0.01,
        "lightest_foot_share_min": 0.02,
        "com_lateral_drift_m": 0.001,
        "root_roll_drift_deg": 0.1,
        "com_fore_aft_mean_m": 0.001,
        "com_fore_aft_drift_m": 0.001,
        "root_pitch_mean_deg": 0.1,
        "com_height_mean_m": 0.001,
        "com_height_drift_m": 0.001,
        "root_turn_deg": 0.59,
        "root_turn_end_deg": 0.1,
        "root_turn_from_spawn_deg": 9.8,
        "root_minus_feet_yaw_from_spawn_deg": 0.1,
        "foot_turn_max_deg": 0.59,
        "foot_turn_from_spawn_max_deg": 9.8,
        "foot_splay_change_max_deg": 0.1,
        "foot_travel_max_m": 0.0021,
        "foot_travel_from_spawn_max_m": 0.012,
        "com_speed_rms_mps": 0.001,
        "com_speed_end_rms_mps": 0.001,
        "com_lateral_sd_m": 0.001,
        "com_fore_aft_sd_m": 0.001,
        "com_height_sd_m": 0.001,
        "root_roll_sd_deg": 0.1,
        "root_pitch_sd_deg": 0.1,
        "root_yaw_sd_deg": 0.1,
    }
    # Held-out seeds: the largest turn from the spawn (5.83 deg) and the largest lateral offset (-0.005 mm) among
    # those holding every width; they use 0.60 and 0.61 of a width.
    noisy_seeds = (112, 145)
    # At 4 % of body weight the scripted rock exceeds the revised speed bar by 12.12x.
    rock_force_bw = 0.04

    # Seed 24 has the largest foot slip, a target met by both held-out test seeds.
    target_seeds = (24,)

    @pytest.mark.xfail(
        strict=True,
        raises=TargetMissed,
        reason=(
            "Physics r3 (2026-11-19) and r4: 63 of 80 noisy spawns exceeded the 1 deg turn target. "
            "Worst 5.83 deg (seed 112), median 2.09 deg. All 80 stood for 20 s."
        ),
    )
    def test_target_turn_from_spawn(self, statue):
        """Absolute target: the body ends the episode turned under 1 deg from its spawn."""
        self.check_target(statue, "turn_from_spawn")

    @pytest.mark.xfail(
        strict=True,
        raises=TargetMissed,
        reason=(
            "Physics r3 (2026-11-19) and r4: 17 of 80 noisy spawns settled at 3 s, including test seed 112. "
            "The target and 80-spawn median are 2 s."
        ),
    )
    def test_target_settled_by_2s(self, statue):
        """Absolute target: the stance has settled by 2 s."""
        self.check_target(statue, "settled_by_2s")

    @pytest.mark.xfail(
        strict=True,
        raises=TargetMissed,
        reason=(
            "Physics r3 (2026-11-19) and r4: 36 of 80 noisy spawns exceeded the 1 mm slip target. "
            "Worst 2.295 mm (seed 24), median 0.965 mm. A 1 deg turn at the 37 mm foot radius "
            "slides the foot 0.646 mm, so the existing 1 mm floor governs."
        ),
    )
    def test_target_foot_slip_after_landing(self, statue):
        """Absolute target: from 1 s no foot slips farther than a 1 deg turn about the feet's centre slides it."""
        self.check_target(statue, "foot_slip_after_landing")


class TestRobotComStanceQuality(ComStanceQualityBase):
    model_id = ModelId("compsognathus_longipes", "robot")
    species_label = "Compsognathus robot"
    physics_revision = 2
    window_start_s = 2.0
    # The noise-free statue's window values, physics r1, mujoco 3.10.0, read on 2026-10-28 with
    # com_stance_calibration and rounded to 0.01 mm and 1e-4 deg and of the load (under 1 % of a width).
    # Re-read on physics r2 (the prey mocap body removed, the dynamics bit-identical) on 2026-11-23: every
    # pin, target count and scripted ratio equal (the calibration's ratchet found nothing to change).
    reference = {
        "com_margin_min_m": 0.03492,
        "xcom_margin_min_m": 0.03492,
        "com_margin_lateral_min_m": 0.11,
        "xcom_margin_lateral_min_m": 0.11,
        "com_margin_fore_aft_min_m": 0.03492,
        "xcom_margin_fore_aft_min_m": 0.03492,
        "com_fore_aft_mean_m": 0.01508,
        "com_fore_aft_drift_m": 0.0,
        "root_pitch_mean_deg": -0.0138,
        "com_height_mean_m": 0.19639,
        "com_height_drift_m": 0.0,
        "foot_turn_max_deg": 0.0,
        "foot_turn_from_spawn_max_deg": 0.0002,
        "foot_splay_change_max_deg": 0.0002,
        "foot_travel_max_m": 0.0,
        "foot_travel_from_spawn_max_m": 0.0,
        "com_speed_rms_mps": 0.0,
        "com_speed_end_rms_mps": 0.0,
        "com_fore_aft_sd_m": 0.0,
        "com_height_sd_m": 0.0,
        "root_pitch_sd_deg": 0.0,
    }
    # Twice the worst of calibration seeds 0-29 at reset noise 0.02, never under twice the floor (SI, deg).
    # Held-out seeds 100-149: 2 break a width (111, 143: see known_poor_spawns); the largest
    # use among the rest is 0.64 (foot_travel_max_m, seed 141).
    spread_width = {
        "com_margin_min_m": 0.001,
        "xcom_margin_min_m": 0.001,
        "com_margin_lateral_min_m": 0.0017,
        "xcom_margin_lateral_min_m": 0.0017,
        "com_margin_fore_aft_min_m": 0.001,
        "xcom_margin_fore_aft_min_m": 0.001,
        "com_lateral_mean_m": 0.001,
        "root_roll_mean_deg": 0.1,
        "left_load_share_mean": 0.01,
        "lightest_foot_share_min": 0.01,
        "com_lateral_drift_m": 0.001,
        "root_roll_drift_deg": 0.1,
        "com_fore_aft_mean_m": 0.001,
        "com_fore_aft_drift_m": 0.001,
        "root_pitch_mean_deg": 0.1,
        "com_height_mean_m": 0.001,
        "com_height_drift_m": 0.001,
        "root_turn_deg": 0.1,
        "root_turn_end_deg": 0.1,
        "root_turn_from_spawn_deg": 6.5,
        "root_minus_feet_yaw_from_spawn_deg": 1.9,
        "foot_turn_max_deg": 0.23,
        "foot_turn_from_spawn_max_deg": 8.5,
        "foot_splay_change_max_deg": 2.1,
        "foot_travel_max_m": 0.0017,
        "foot_travel_from_spawn_max_m": 0.013,
        "com_speed_rms_mps": 0.001,
        "com_speed_end_rms_mps": 0.001,
        "com_lateral_sd_m": 0.001,
        "com_fore_aft_sd_m": 0.001,
        "com_height_sd_m": 0.001,
        "root_roll_sd_deg": 0.1,
        "root_pitch_sd_deg": 0.1,
        "root_yaw_sd_deg": 0.1,
    }
    # Held-out seeds: the largest turn from the spawn (1.92 deg) and the largest lateral offset
    # (-0.001 mm) among those holding every width; they use 0.64 and 0.49 of a width.
    noisy_seeds = (141, 102)
    # A 0.5 % m g push barely moves this small, stiff stance (0.56x): the rock is 4 % of the weight.
    rock_force_bw = 0.04
    # Without foot force pads the robot reads its lean from the pelvis IMU's roll alone.
    imu_lean_keys = ("root_roll_mean_deg",)

    # Spawns the absolute targets read besides noisy_seeds: of the 80 spawns, the worst that misses a target both test
    # seeds meet (measured 2026-10-29): 111 (still_from_3s, settled_by_2s).
    target_seeds = (111,)

    @pytest.mark.xfail(
        strict=True,
        reason=(
            "a known poor stance on physics r1 (2026-10-28) and r2: after this spawn at reset noise 0.02 the robot "
            "buzzes on its feet (floor load 0-22 N, under 5 % of its weight on 33 window samples) and creeps 79 mm back"
            " over 2-20 s, 4.4 mm/s, turning 2.4 deg; 9 more of 280 spawns creep about 58 mm at 3.2 mm/s (seeds 143, "
            "218, 249, 251, 271, 304, 330, 388, 390). Strict: when a plant change stops it, this passes and fails, so "
            "move the seed to noisy_seeds"
        ),
    )
    def test_known_poor_spawn_seed111_stays_within_the_calibrated_spread(self):
        """Held-out seed 111 breaks the spread bars today: kept as a reproducer of the robot's creep."""
        self.check_noisy_spawn(111)

    @pytest.mark.xfail(
        strict=True,
        raises=TargetMissed,
        reason=(
            "physics r1 (2026-10-29) and r2: the turn read at the episode's end (the yaw at its end less at the spawn):"
            " root_turn_from_spawn_deg seed 141 1.92 deg, seed 102 1.47 deg, seed 111 3.85 deg (23 of the 80 spawns at "
            "reset noise 0.02 miss; worst 3.85 deg, seed 111; median 0.66 deg). Target: |root_turn_from_spawn_deg| <= "
            "1.00 deg. Strict: when a model change meets it this passes and so fails; run com_stance_calibration, check"
            " the 80 spawns, then drop the mark (the target becomes a real bar)"
        ),
    )
    def test_target_turn_from_spawn(self, statue):
        """Absolute target: the body ends the episode turned under 1 deg from its spawn."""
        self.check_target(statue, "turn_from_spawn")

    @pytest.mark.xfail(
        strict=True,
        raises=TargetMissed,
        reason=(
            "physics r1 (2026-10-29) and r2: the worst whole second's CoM speed RMS from 3 s and the fore-aft spread "
            "from 3 s: com_speed_worst_second_rms_mps seed 111 4.46 mm/s (2 of the 80 spawns at reset noise 0.02 miss; "
            "worst 4.46 mm/s, seed 111; median 0.01 mm/s). Target: |com_speed_worst_second_rms_mps| <= 1.00 mm/s, "
            "|com_fore_aft_sd_m| <= 1.00 mm. Strict: when a model change meets it this passes and so fails; run "
            "com_stance_calibration, check the 80 spawns, then drop the mark (the target becomes a real bar)"
        ),
    )
    def test_target_still_from_3s(self, statue):
        """Absolute target: no rocking after 3 s (every second under 1 mm/s RMS, under 1 mm fore-aft)."""
        self.check_target(statue, "still_from_3s")

    @pytest.mark.xfail(
        strict=True,
        raises=TargetMissed,
        reason=(
            "physics r1 (2026-10-29) and r2: settle_s seed 111 never (2 of the 80 spawns at reset noise 0.02 miss; "
            "worst never, seed 111; median 2 s). Target: |settle_s| <= 2 s. Strict: when a model change meets it this "
            "passes and so fails; run com_stance_calibration, check the 80 spawns, then drop the mark (the target "
            "becomes a real bar)"
        ),
    )
    def test_target_settled_by_2s(self, statue):
        """Absolute target: the stance has settled by 2 s."""
        self.check_target(statue, "settled_by_2s")

    @pytest.mark.xfail(
        strict=True,
        raises=TargetMissed,
        reason=(
            "physics r1 (2026-10-29) and r2: foot_travel_max_m seed 141 1.81 mm, seed 111 85.49 mm (8 of the 80 spawns "
            "at reset noise 0.02 miss; worst 85.49 mm, seed 111; median 0.69 mm). Target: |foot_travel_max_m| <= 1.13 "
            "mm: the slide of a 1 deg turn about the feet's centre, the farthest foot standing 65.0 mm from it. Strict:"
            " when a model change meets it this passes and so fails; run com_stance_calibration, check the 80 spawns, "
            "then drop the mark (the target becomes a real bar)"
        ),
    )
    def test_target_foot_slip_after_landing(self, statue):
        """Absolute target: from 1 s no foot slips farther than a 1 deg turn about the feet's centre slides it."""
        self.check_target(statue, "foot_slip_after_landing")

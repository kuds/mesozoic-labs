"""The T. rex's stance quality, tracked through full standing episodes (``com_stance_helpers``).

The static-balance tests check the home keyframe and that the neutral stance survives.  These track the whole-body
centre of mass through the full standing episode and fail on a stance that stands but is a poor one: off its support
(to the nearest edge, sideways or fore-aft), leaning or drifting sideways, off its fore-aft posture, sagging, turning
or twisting on its feet (in the window or from the spawn), or swaying and rocking.

On physics r13 (2026-12-22, MuJoCo 3.10.0) the noise-free statue settles by 2 s, and the slowest noisy spawn by 7 s. So
the episode runs 2,000 steps (20 s) and the window starts at 7 s. All 80 noisy spawns stand for the full 20 s. The
settled statue's centre of mass stays 53.5 mm inside its nearest support edge, the one behind (58.5 mm on r12). The
worst spawn turns 4.49 deg from its initial heading. Four strict expected failures track the targets that remain, for
turn, rocking, settling and foot slip after landing.
"""

import pytest

from environments.shared.model_id import ModelId
from environments.shared.tests.com_stance_helpers import ComStanceQualityBase, TargetMissed


class TestComStanceQuality(ComStanceQualityBase):
    model_id = ModelId("tyrannosaurus_rex", "anatomical")
    # The static-balance tests' constructor.
    env_kwargs = {"reset_noise_scale": 0.0, "nosedive_termination_threshold": 0.35}
    species_label = "T. rex"
    physics_revision = 13
    # The settle (7 s) leaves under 5 s of the env's 1,000 steps: twice that, so the window is
    # the stance it settles into.
    horizon_steps = 2000
    window_start_s = 7.0
    # The noise-free statue's window values, physics r13, MuJoCo 3.10.0, read on 2026-12-22 with
    # com_stance_calibration and rounded to 0.01 mm and 1e-4 deg and of the load (under 1 % of a width).
    # The adult's proportions move them: a lower centre of mass (866 -> 569 mm) between narrower feet,
    # level where r12 stood 0.70 deg nose-down, and 11 mm ahead of the feet's centre where r12 stood
    # 31 mm behind it. The statue's feet creep up to 0.7 mm in the window, which r12's did not.
    reference = {
        "com_margin_min_m": 0.05347,
        "xcom_margin_min_m": 0.05347,
        "com_margin_lateral_min_m": 0.14535,
        "xcom_margin_lateral_min_m": 0.14535,
        "com_margin_fore_aft_min_m": 0.05347,
        "xcom_margin_fore_aft_min_m": 0.05347,
        "com_fore_aft_mean_m": 0.01148,
        "com_fore_aft_drift_m": -2e-05,
        "root_pitch_mean_deg": 0.0473,
        "com_height_mean_m": 0.56868,
        "com_height_drift_m": -2e-05,
        "foot_turn_max_deg": 0.0039,
        "foot_turn_from_spawn_max_deg": 0.0141,
        "foot_splay_change_max_deg": 0.0141,
        "foot_travel_max_m": 0.00072,
        "foot_travel_from_spawn_max_m": 0.00264,
        "com_speed_rms_mps": 1e-05,
        "com_speed_end_rms_mps": 0.0,
        "com_fore_aft_sd_m": 0.0,
        "com_height_sd_m": 0.0,
        "root_pitch_sd_deg": 0.0006,
    }
    # The calibration's rule on r13's 30 spawns; the 50 held-out spawns use at most 0.75 of a width.
    # Ten widths tighten, the lateral margins the most (39 -> 5.1 mm). The two margins that count the
    # centre of mass's speed widen from 1.0 to 1.1 mm.
    spread_width = {
        "com_margin_min_m": 0.001,
        "xcom_margin_min_m": 0.0011,
        "com_margin_lateral_min_m": 0.0051,
        "xcom_margin_lateral_min_m": 0.0051,
        "com_margin_fore_aft_min_m": 0.001,
        "xcom_margin_fore_aft_min_m": 0.0011,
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
        "root_turn_deg": 0.13,
        "root_turn_end_deg": 0.1,
        "root_turn_from_spawn_deg": 7.9,
        "root_minus_feet_yaw_from_spawn_deg": 0.12,
        "foot_turn_max_deg": 0.14,
        "foot_turn_from_spawn_max_deg": 7.9,
        "foot_splay_change_max_deg": 0.1,
        "foot_travel_max_m": 0.0045,
        "foot_travel_from_spawn_max_m": 0.03,
        "com_speed_rms_mps": 0.001,
        "com_speed_end_rms_mps": 0.001,
        "com_lateral_sd_m": 0.001,
        "com_fore_aft_sd_m": 0.001,
        "com_height_sd_m": 0.001,
        "root_roll_sd_deg": 0.1,
        "root_pitch_sd_deg": 0.1,
        "root_yaw_sd_deg": 0.1,
    }
    # The held-out seeds with the greatest turn from spawn and lateral offset, respectively.
    noisy_seeds = (102, 107)

    @pytest.mark.xfail(
        strict=True,
        raises=TargetMissed,
        reason="r13, 2026-12-22: 51 of 80 noisy spawns exceed the 1 deg turn target. Worst 4.49 deg, median 1.38 deg.",
    )
    def test_target_turn_from_spawn(self, statue):
        """Absolute target: the body ends the episode turned under 1 deg from its spawn."""
        self.check_target(statue, "turn_from_spawn")

    @pytest.mark.xfail(
        strict=True,
        raises=TargetMissed,
        reason="r13, 2026-12-22: 58 of 80 noisy spawns exceed the 1 mm/s worst-second RMS target from 3 s. Worst 5.25 mm/s, median 1.44 mm/s. The statue meets it.",
    )
    def test_target_still_from_3s(self, statue):
        """Absolute target: no rocking after 3 s (every second under 1 mm/s RMS, under 1 mm fore-aft)."""
        self.check_target(statue, "still_from_3s")

    @pytest.mark.xfail(
        strict=True,
        raises=TargetMissed,
        reason="r13, 2026-12-22: 70 of 80 noisy spawns take longer than 2 s to settle. Median 4 s, worst 7 s. The statue meets it.",
    )
    def test_target_settled_by_2s(self, statue):
        """Absolute target: the stance has settled by 2 s."""
        self.check_target(statue, "settled_by_2s")

    @pytest.mark.xfail(
        strict=True,
        raises=TargetMissed,
        reason="r13, 2026-12-22: 67 of 80 noisy spawns exceed the 1.64 mm foot-slip target after landing. Worst 9.65 mm, median 4.21 mm. The statue slips 2.20 mm.",
    )
    def test_target_foot_slip_after_landing(self, statue):
        """Absolute target: from 1 s no foot slips farther than a 1 deg turn about the feet's centre slides it."""
        self.check_target(statue, "foot_slip_after_landing")

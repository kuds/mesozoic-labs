"""Zero-command regressions on the free-root T. rex with its real contact recorder."""

import pytest

from environments.shared.config import load_stage_config
from environments.shared.curriculum.command_tracking_gate import thresholds_from_curriculum
from environments.shared.gait.morphology import Morphology
from environments.shared.gait.recorder import SubstepContactRecorder
from environments.tyrannosaurus_rex.anatomical.env import TyrannosaurusRexAnatomicalEnv
from environments.tyrannosaurus_rex.scripts.stand_challenge import MODEL, trial


@pytest.fixture(scope="module")
def measure():
    stage = load_stage_config(MODEL, "locomote")
    bars = thresholds_from_curriculum(stage["curriculum_kwargs"])
    with TyrannosaurusRexAnatomicalEnv(**stage["env_kwargs"]) as env:
        recorder = SubstepContactRecorder(env, Morphology.from_env(env, MODEL)).attach()
        try:
            yield lambda seed, script, yaw=0: trial(env, recorder, bars, seed=seed, script=script, yaw=yaw)
        finally:
            recorder.detach()


def test_creeping_can_pass_the_speed_test_without_a_debounced_touchdown(measure):
    row = measure(60130, "creep")
    assert row["before"] == "pass" and row["hold"] > 0.75
    assert row["net_m"] > 0.11 and row["touchdowns_per_foot_s"] == 0
    assert "max_stand_displacement_m" in row["after"]


def test_intermittent_lifts_that_keep_both_drift_and_support_in_bounds_still_fail(measure):
    row = measure(60160, "intermittent")
    assert row["before"] == "pass"
    assert row["bilateral"] > 0.98 and row["net_m"] < 0.03
    assert row["touchdowns_per_foot_s"] == pytest.approx(4 / 18)
    assert row["after"] == "max_stand_touchdown_rate"


def test_a_brief_right_then_left_reseat_remains_a_valid_stop(measure):
    row = measure(60128, "adjust_pair")
    assert row["touchdowns_per_foot_s"] == pytest.approx(2 / 18)
    assert row["before"] == row["after"] == "pass"


def test_marching_can_remain_close_to_the_origin_but_misses_bilateral_support(measure):
    row = measure(60128, "march", yaw=90)
    assert row["before"] == "pass" and row["net_m"] < 0.08
    assert row["bilateral"] < 0.95 and row["touchdowns_per_foot_s"] > 0.5
    assert set(row["after"].split("|")) == {"min_stand_all_limb_support_fraction", "max_stand_touchdown_rate"}

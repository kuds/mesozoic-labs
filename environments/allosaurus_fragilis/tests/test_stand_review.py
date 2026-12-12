"""Score real Allosaurus stand trials with and without the optional limits."""

from dataclasses import replace

import numpy as np
import pytest

from environments.allosaurus_fragilis.scripts.review_stand import MODEL, SPLITS, probe, score, stand_seeds
from environments.shared.config import load_stage_config
from environments.shared.curriculum.command_tracking_gate import reason_key, thresholds_from_curriculum
from environments.shared.species_registry import env_class


def test_live_zero_pays_hold_drift_on_the_same_motion():
    hold = load_stage_config(MODEL, "hold")
    walk = load_stage_config(MODEL, "locomote")
    with env_class(MODEL)(**hold["env_kwargs"]) as balance, env_class(MODEL)(**walk["env_kwargs"]) as live:
        balance.reset(seed=51000)
        live.reset(seed=51000)
        assert not live._command.any()
        for _ in range(30):
            action = np.zeros(balance.action_space.shape, dtype=np.float32)
            _, reference, terminated, _, hold_info = balance.step(action)
            _, reward, live_terminated, _, info = live.step(action)
            assert not terminated and not live_terminated
            assert info["reward_drift"] == pytest.approx(-0.4 * info["drift_distance"])
            assert info["reward_drift"] == hold_info["reward_drift"]
            assert reward == pytest.approx(reference + info["reward_tracking"])
        assert info["drift_distance"] > 0
        # The stand override must not leak into the next cruise.
        live.reset(seed=3042)
        assert live._command.any()
        _, _, _, _, info = live.step(action)
        assert info["drift_distance"] > 0 and info["reward_drift"] == 0


def test_stand_calibration_and_test_starts_are_disjoint():
    command = load_stage_config(MODEL, "locomote")["env_kwargs"]["command_config"]
    calibration, test = (stand_seeds(command, *split) for split in SPLITS.values())
    assert not set(calibration).intersection(test)
    assert calibration[0] == 51000 and test[0] == 61008


def test_slow_creep_passed_the_pelvis_test_and_fails_only_displacement():
    stage = load_stage_config(MODEL, "locomote")
    episode = probe(stage, 51000, "creep")
    thresholds = thresholds_from_curriculum(stage["curriculum_kwargs"])
    assert episode.full_horizon and episode.stand_hold_fraction > 0.85
    gait = dict(episode.gait_metrics)
    assert gait["window_displacement_m"] > 0.11
    assert gait["touchdown_rate"] == pytest.approx(4 / (2 * 29))
    scores = score(episode, thresholds)
    assert not scores["original_failures"]
    assert [reason_key(s) for s in scores["configured_failures"]] == ["max_stand_displacement_m"]

    # Isolate the other two tests on a controlled replay. With four
    # touchdowns, losing a second of double support must still fail.
    gait["window_displacement_m"] = 0.01
    for support, count, expected in [
        (0.99, 4, []),
        (28 / 29, 4, ["min_stand_all_limb_support_fraction"]),
        (0.99, 6, ["max_stand_touchdown_rate"]),
    ]:
        gait.update(all_limb_support_fraction=support, touchdown_rate=count / (2 * 29))
        row = replace(episode, gait_metrics=tuple(gait.items()))
        failures = score(row, thresholds)["configured_failures"]
        assert [reason_key(s) for s in failures] == expected

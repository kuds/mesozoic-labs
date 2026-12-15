"""Cross-check the incentive and transition diagnostics against real Locomote steps."""

from contextlib import closing

import numpy as np
import pytest

from environments.allosaurus_fragilis.scripts import review_incentives as probe
from environments.allosaurus_fragilis.scripts import walk_stop_walk
from environments.shared.config import build_env


def test_ramp_endpoints_and_paired_rescoring():
    with (
        closing(build_env(probe.MODEL, "locomote", max_episode_steps=180)) as baseline,
        closing(
            build_env(probe.MODEL, "locomote", tracking_progress_fraction=probe.FRACTION, max_episode_steps=180)
        ) as trial,
    ):
        grid = list(probe.requests(trial.command_config))
        assert trial._progress_speeds.maxlen == 131
        assert len(grid) == 18
        assert {heading for _, _, heading in grid} == {0, -0.26, 0.26}
        assert {(steps, speed) for steps, speed, heading in grid if not heading} == {
            (0, 0.04375),
            (0, 0.0875),
            (1_000_000, 0.109375),
            (1_000_000, 0.21875),
            (2_000_000, 0.175),
            (2_000_000, 0.35),
        }
        cache = {}
        for steps, speed, offset in grid[:3]:
            row = probe._trial(trial, 57141, steps, speed, offset, "balance", cache)
            baseline.reset(seed=57141)
            baseline.set_direction(baseline._heading() + offset, speed)
            (actions,) = cache.values()
            rewards = [baseline.step(a)[1] for a in actions]
            assert row["baseline_total"] == pytest.approx(sum(rewards))
            assert len(rewards) == 180


def test_weak_initiation_and_nonwalking_counterexamples():
    with closing(build_env(probe.MODEL, "locomote", tracking_progress_fraction=probe.FRACTION)) as trial:
        low = probe.counterexamples(trial, 0.04375)
        high = probe.counterexamples(trial, 0.35)
        assert low["still"]["base_tracking"] > 1.8
        assert high["initiate"]["base"] - high["still"]["base"] < 1e-6
        assert high["initiate"]["trial"] - high["still"]["trial"] > 0.01
        for rows in (low, high):
            assert rows["overshoot"]["trial"] == pytest.approx(rows["still"]["trial"])
            assert rows["backward"]["trial"] <= rows["still"]["trial"]
            for case in ("forward_slide", "hop"):
                assert rows[case]["base_tracking"] == pytest.approx(2.5)
                assert rows[case]["trial_tracking"] == pytest.approx(2.5)
            assert rows["hop"]["trial"] < rows["forward_slide"]["trial"]
            assert rows["lateral_slide"]["trial"] > rows["lateral_slide"]["base"]


def test_early_fall_preserves_unobserved_requests():
    # Action zero is a standing statue since physics r3 (configs/plant_versions.toml
    # note 28), so the fall comes from a constant +1, which drives every servo to its
    # upper joint limit and drops the animal well before the stop request.
    with closing(build_env(probe.MODEL, "locomote")) as env:
        collapse = np.ones(env.action_space.shape, dtype=np.float32)
        run = walk_stop_walk.run(env, 57041, 0.345, "checkpoint", lambda obs: collapse)
    assert run["fell"] and not run["sequence_observed"]
    walk, stop, restart = run["segments"]
    assert not walk["complete"]
    for segment in (stop, restart):
        assert segment["observed_s"] == 0
        assert segment["first_dwell_start_s"] is None
        assert "after_settle" not in segment


def test_brake_records_steady_stance_and_reports_late_acquisition():
    with closing(build_env(probe.MODEL, "locomote", max_episode_steps=1600)) as env:
        run = walk_stop_walk.run(env, 57041, 0.345, "switch")
    assert run["full_horizon"] and not run["sequence_observed"]
    walk, stop, restart = run["segments"]
    assert walk["first_dwell_start_s"] > walk["allowance_s"]
    assert walk["pelvis_tracking_acquired_s"] is None
    assert stop["target_mps"] == 0
    assert stop["after_settle"]["displacement_m"] < 0.02
    assert stop["after_settle"]["all_limb_support_fraction"] >= 0.97
    assert restart["after_settle"]["forward_mps"] > 0.20
    assert min(restart["after_settle"]["touchdowns"].values()) > 0

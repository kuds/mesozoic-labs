"""Tests for the ``hold_quality/v1`` advancement gate.

The measured anchors these assert against, all at reset noise 0.05 and all
using ``derive_stance_info``'s 0.1 N contact threshold:

* the zero-action statue -- 119/120 = 99.17% full-horizon pooled over three
  independent 40-seed blocks (40/40, 40/40, 39/40), unsupported duty 0.000,
  reward 3271.8;
* run ``20260801_021545``'s best checkpoint, re-rolled on the current plant
  and reward over 40 episodes -- full-horizon 40/40, reward **2133.4**,
  unsupported duty **0.319**.

Both were re-measured against this implementation rather than carried over.
Two earlier figures for the checkpoint are superseded: 0.284 duty (8-episode
sample) and 2347.67 reward (evaluation mean under the pre-section-14 reward).

The gate exists to pass the first and reject the second.  The old
``reward_and_length/v1`` configuration passed both.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from environments.shared.config import load_all_stages
from environments.shared.curriculum.stance_gate import (
    STANCE_GATE_KIND,
    StanceGateThresholds,
    StancePanel,
    evaluate_stance_gate,
    mean_upper_confidence_bound,
    one_sided_t95,
    stance_panel_from_episode_duties,
)
from environments.shared.model_id import ModelId

HORIZON = 1000
SETTLE = 200

#: The adopted T-Rex 1a thresholds.
TYRANNOSAURUS_REX_1A = StanceGateThresholds(
    min_full_horizon_fraction=0.95,
    max_unsupported_duty=0.02,
    max_unsupported_duty_ucb=0.02,
    settle_steps=SETTLE,
    min_eval_episodes=40,
    min_avg_reward=1950.0,
)


def _episode(duty: float, length: int = HORIZON) -> np.ndarray:
    """A per-step unsupported trace whose post-settle duty is ``duty``."""
    flags = np.zeros(length)
    measurable = max(0, length - SETTLE)
    flags[SETTLE : SETTLE + int(round(duty * measurable))] = 1.0
    return flags


def _duty(flags: np.ndarray, settle_steps: int = SETTLE) -> float | None:
    """A trace's post-settle unsupported duty; ``None`` when it has no tail past the window."""
    if flags.size <= settle_steps:
        return None
    return float(flags[settle_steps:].mean())


def _panel(duty, reward, *, n=40, full_fraction=1.0, jitter=0.0, seed=0):
    rng = np.random.default_rng(seed)
    n_full = int(round(n * full_fraction))
    lengths = [HORIZON] * n_full + [400] * (n - n_full)
    traces = [_episode(max(0.0, duty + (rng.normal(0, jitter) if jitter else 0.0)), L) for L in lengths]
    return stance_panel_from_episode_duties(
        episode_lengths=lengths,
        episode_duties=[_duty(trace) for trace in traces],
        episode_rewards=[reward] * n,
        horizon=HORIZON,
    )


class TestDiscrimination:
    """The gate must separate the two policies the reward gate could not."""

    def test_statue_passes(self):
        passed, failures = evaluate_stance_gate(_panel(0.000, 3271.8), TYRANNOSAURUS_REX_1A)
        assert passed, failures

    def test_statue_passes_with_its_measured_one_in_120_nosedive(self):
        # 39/40 = 0.975 full-horizon still clears the 0.95 floor, which is the
        # point of gating on a fraction rather than demanding a clean sweep.
        passed, failures = evaluate_stance_gate(_panel(0.000, 3250.0, full_fraction=39 / 40), TYRANNOSAURUS_REX_1A)
        assert passed, failures

    def test_chatterer_fails_on_duty(self):
        """Run 20260801_021545's best model: passed the old gate, must fail this one."""
        panel = _panel(0.319, 2133.4)
        passed, failures = evaluate_stance_gate(panel, TYRANNOSAURUS_REX_1A)
        assert not passed
        assert any("mean_unsupported_duty" in f for f in failures)
        assert any("unsupported_duty_ucb" in f for f in failures)
        # It cleared the retired reward criterion, which is exactly why the
        # gate had to stop being about reward.
        assert panel.mean_reward > TYRANNOSAURUS_REX_1A.min_avg_reward
        assert panel.full_horizon_fraction >= TYRANNOSAURUS_REX_1A.min_full_horizon_fraction

    def test_quiet_active_policy_passes(self):
        passed, failures = evaluate_stance_gate(_panel(0.005, 3100.0, jitter=0.004, seed=3), TYRANNOSAURUS_REX_1A)
        assert passed, failures

    def test_reward_rail_rejects_a_policy_that_threw_away_the_return(self):
        passed, failures = evaluate_stance_gate(_panel(0.001, 1200.0), TYRANNOSAURUS_REX_1A)
        assert not passed
        assert any("rail" in f for f in failures)

    def test_falling_policy_fails_on_horizon(self):
        passed, failures = evaluate_stance_gate(_panel(0.000, 3000.0, full_fraction=0.5), TYRANNOSAURUS_REX_1A)
        assert not passed
        assert any("full_horizon_fraction" in f for f in failures)


#: The Compsognathus hold stage that keeps hold_quality/v1: the robot's.  The anatomical hold stage moved to
#: hold_quality/v2 with its physics r2 (decision D-D26) and to the six-heading certificate
#: hold_quality_heading/v1 with D-D32; test_compsognathus_longipes_stance_gate_config.py pins it.
V1_COMPSOGNATHUS_LONGIPES = [ModelId("compsognathus_longipes", "robot")]


@pytest.mark.parametrize("model_id", V1_COMPSOGNATHUS_LONGIPES, ids=lambda m: f"{m.species}-{m.embodiment}")
@pytest.mark.parametrize("reward, expected_pass", [(1500.0, False), (1799.0, False), (1800.0, True)])
def test_compsognathus_longipes_configured_reward_rail(model_id, reward, expected_pass):
    """Good support cannot bypass the configured 60% standing reward floor."""
    config = load_all_stages(model_id)[1]
    thresholds = StanceGateThresholds.from_curriculum(config["curriculum_kwargs"])
    horizon = config["env_kwargs"]["max_episode_steps"]
    panel = stance_panel_from_episode_duties(
        episode_lengths=[horizon] * 40,
        episode_duties=[0.005] * 40,
        episode_rewards=[reward] * 40,
        horizon=horizon,
    )
    passed, failures = evaluate_stance_gate(panel, thresholds)
    assert passed is expected_pass, failures
    if not expected_pass:
        assert len(failures) == 1
        assert "mean_reward" in failures[0] and "(rail)" in failures[0]


#: The trex hold stage's hold_quality/v1 block as it stood until trex physics r8 moved the stage to
#: hold_quality/v2 (decision D-D24): the source of truth the compsognathus pair's v1 blocks copied
#: (the anatomical hold stage left v1 too, with D-D26; the robot's block still copies it).
TYRANNOSAURUS_REX_STANCE_V1_CURRICULUM = {
    "gate_schema_version": 1,
    "gate_kind": "hold_quality/v1",
    "min_full_horizon_fraction": 0.95,
    "max_unsupported_duty": 0.02,
    "max_unsupported_duty_ucb": 0.02,
    "settle_steps": 200,
    "min_eval_episodes": 40,
    "min_avg_reward": 2100.0,
    "required_consecutive": 3,
}


@pytest.mark.parametrize("model_id", V1_COMPSOGNATHUS_LONGIPES, ids=lambda m: f"{m.species}-{m.embodiment}")
def test_compsognathus_longipes_mechanical_gate_matches_tyrannosaurus_rex(model_id):
    """T-Rex's last v1 block is the source of truth; only the species reward rail differs.

    The trex hold stage itself left v1 with physics r8 and the anatomical compsognathus hold stage with its
    physics r2 (both declare the six-heading certificate since D-D32); the robot keeps v1 until its own
    adoption of hold_quality/v2, so it is held to the block it copied, not to trex's current one.
    """
    assert (
        load_all_stages(ModelId("tyrannosaurus_rex", "anatomical"))[1]["curriculum_kwargs"]["gate_kind"]
        == "hold_quality_heading/v1"
    )
    assert (
        load_all_stages(ModelId("compsognathus_longipes", "anatomical"))[1]["curriculum_kwargs"]["gate_kind"]
        == "hold_quality_heading/v1"
    )
    config = load_all_stages(model_id)[1]
    assert config["curriculum_kwargs"]["gate_kind"] == TYRANNOSAURUS_REX_STANCE_V1_CURRICULUM["gate_kind"]
    assert StanceGateThresholds.from_curriculum(config["curriculum_kwargs"]) == replace(
        StanceGateThresholds.from_curriculum(TYRANNOSAURUS_REX_STANCE_V1_CURRICULUM), min_avg_reward=1800.0
    )


@pytest.mark.parametrize("model_id", V1_COMPSOGNATHUS_LONGIPES, ids=lambda m: f"{m.species}-{m.embodiment}")
@pytest.mark.parametrize(
    "n_full, duties, failed_criterion",
    [
        pytest.param(38, [0.0] * 40, None, id="survival-boundary-passes"),
        pytest.param(40, [0.02] * 40, None, id="duty-boundary-passes"),
        pytest.param(37, [0.0] * 40, "full_horizon_fraction", id="old-survival-pass-rejected"),
        pytest.param(40, [0.021] * 40, "mean_unsupported_duty", id="old-duty-pass-rejected"),
        pytest.param(40, [0.0, 0.038] * 20, "unsupported_duty_ucb", id="uncertainty-rejected"),
        pytest.param(20, [0.0] * 20, "n_episodes", id="old-panel-size-rejected"),
    ],
)
def test_compsognathus_longipes_configured_mechanical_gate(model_id, n_full, duties, failed_criterion):
    """High reward cannot bypass the adopted T-Rex mechanical criteria."""
    config = load_all_stages(model_id)[1]
    thresholds = StanceGateThresholds.from_curriculum(config["curriculum_kwargs"])
    horizon = config["env_kwargs"]["max_episode_steps"]
    panel = stance_panel_from_episode_duties(
        episode_lengths=[horizon] * n_full + [horizon - 1] * (len(duties) - n_full),
        episode_duties=duties,
        episode_rewards=[3000.0] * len(duties),
        horizon=horizon,
    )
    passed, failures = evaluate_stance_gate(panel, thresholds)
    assert passed is (failed_criterion is None), failures
    if failed_criterion is not None:
        assert any(failure.startswith(failed_criterion + " ") for failure in failures)
    if failed_criterion == "unsupported_duty_ucb":
        assert panel.mean_unsupported_duty < thresholds.max_unsupported_duty
        assert len(failures) == 1


@pytest.mark.parametrize("model_id", V1_COMPSOGNATHUS_LONGIPES, ids=lambda m: f"{m.species}-{m.embodiment}")
def test_compsognathus_longipes_configured_settling_window(model_id):
    config = load_all_stages(model_id)[1]
    thresholds = StanceGateThresholds.from_curriculum(config["curriculum_kwargs"])
    horizon = config["env_kwargs"]["max_episode_steps"]
    # Reset corrections throughout the first 20% must not count as stance duty.
    flags = np.zeros(horizon)
    flags[: horizon // 5] = 1.0
    panel = stance_panel_from_episode_duties(
        episode_lengths=[horizon] * 40,
        episode_duties=[_duty(flags, thresholds.settle_steps)] * 40,
        episode_rewards=[3000.0] * 40,
        horizon=horizon,
    )
    assert panel.mean_unsupported_duty == 0.0
    passed, failures = evaluate_stance_gate(panel, thresholds)
    assert passed, failures


class TestFailedEpisodesAreExcludedFromDuty:
    """Decided 2026-08-01: failures do not contribute duty."""

    def test_short_episode_duty_is_not_counted(self):
        # One clean full-horizon episode and one that fell at step 400 while
        # airborne throughout its measurable tail. Scoring the failure would
        # drag the mean to ~0.5; excluding it leaves the survivor's 0.0.
        lengths = [HORIZON, 400]
        traces = [_episode(0.0, HORIZON), _episode(1.0, 400)]
        panel = stance_panel_from_episode_duties(
            episode_lengths=lengths,
            episode_duties=[_duty(t) for t in traces],
            episode_rewards=[3271.8, 900.0],
            horizon=HORIZON,
        )
        assert panel.n_duty_episodes == 1
        assert panel.mean_unsupported_duty == pytest.approx(0.0)
        assert panel.full_horizon_fraction == pytest.approx(0.5)

    def test_panel_with_no_survivors_fails_closed(self):
        panel = _panel(0.0, 3000.0, full_fraction=0.0)
        assert panel.n_duty_episodes == 0
        assert panel.mean_unsupported_duty == math.inf
        passed, failures = evaluate_stance_gate(panel, TYRANNOSAURUS_REX_1A)
        assert not passed
        assert any("no full-horizon episode" in f for f in failures)

    def test_unmeasurable_duty_is_dropped_not_zeroed(self):
        """A NaN duty must not be read as a perfect 0.0."""
        panel = stance_panel_from_episode_duties(
            episode_lengths=[HORIZON, HORIZON],
            episode_duties=[float("nan"), 0.5],
            episode_rewards=[3000.0, 3000.0],
            horizon=HORIZON,
        )
        assert panel.n_duty_episodes == 1
        assert panel.mean_unsupported_duty == pytest.approx(0.5)


class TestConfidenceBound:
    def test_bound_is_an_upper_bound(self):
        """Direction matters: STAGE1_SPLIT_PLAN 2.3 says LCB, which is a slip.

        Duty must stay BELOW a ceiling, so the conservative bound is the upper
        one. A lower bound would pass a policy whose mean already exceeded the
        ceiling whenever the panel was noisy, inverting the gate.
        """
        values = [0.01, 0.02, 0.03, 0.04, 0.05]
        assert mean_upper_confidence_bound(values) > float(np.mean(values))

    def test_bound_subsumes_the_screening_ceiling(self):
        panel = _panel(0.019, 3000.0, jitter=0.01, seed=11)
        assert panel.unsupported_duty_ucb >= panel.mean_unsupported_duty

    def test_noise_can_fail_a_panel_whose_raw_mean_passes(self):
        """The bound is load-bearing, not decorative.

        Duties alternating 0.008/0.028 have mean 0.018 -- inside the 0.02
        screening ceiling -- but a spread wide enough that the 95% bound lands
        above it. The screening check alone would advance this panel.
        """
        duties = [0.008, 0.028] * 20
        panel = stance_panel_from_episode_duties(
            episode_lengths=[HORIZON] * 40,
            episode_duties=duties,
            episode_rewards=[3000.0] * 40,
            horizon=HORIZON,
        )
        assert panel.mean_unsupported_duty == pytest.approx(0.018)
        assert panel.mean_unsupported_duty <= TYRANNOSAURUS_REX_1A.max_unsupported_duty
        assert panel.unsupported_duty_ucb > TYRANNOSAURUS_REX_1A.max_unsupported_duty_ucb
        passed, failures = evaluate_stance_gate(panel, TYRANNOSAURUS_REX_1A)
        assert not passed
        assert any("unsupported_duty_ucb" in f for f in failures)
        assert not any("mean_unsupported_duty" in f for f in failures)

    def test_zero_variance_panel_returns_the_sample_mean(self):
        assert mean_upper_confidence_bound([0.0] * 40) == pytest.approx(0.0)

    def test_single_observation_fails_closed(self):
        assert mean_upper_confidence_bound([0.0]) == math.inf

    def test_t_quantile_matches_scipy(self):
        stats = pytest.importorskip("scipy.stats")
        for dof in (1, 2, 5, 7, 11, 20, 29, 39, 49, 99, 250, 1000):
            assert one_sided_t95(dof) == pytest.approx(float(stats.t.ppf(0.95, dof)), abs=2e-4)

    def test_bound_matches_scipy_at_the_operating_point(self):
        stats = pytest.importorskip("scipy.stats")
        rng = np.random.default_rng(0)
        sample = np.abs(rng.normal(0.01, 0.008, 40))
        expected = sample.mean() + stats.t.ppf(0.95, 39) * sample.std(ddof=1) / math.sqrt(40)
        # abs, not rel: the table carries the quantile to 5 decimals, which is
        # three orders of magnitude below the 0.02 ceiling it is compared to.
        assert mean_upper_confidence_bound(sample) == pytest.approx(float(expected), abs=1e-6)


class TestUnderPoweredPanel:
    def test_thirty_episodes_cannot_certify_a_forty_episode_bound(self):
        passed, failures = evaluate_stance_gate(_panel(0.000, 3271.8, n=30), TYRANNOSAURUS_REX_1A)
        assert not passed
        assert any("n_episodes" in f for f in failures)


class TestFailsClosedOnBrokenInput:
    """Adversarial: every one of these passed the gate before it was hardened.

    NaN loses every comparison, so an unchecked NaN cleared whichever
    criterion it reached. Positional misalignment let a 5-episode sample be
    certified while the panel reported 40. A negative duty sailed under every
    ceiling.
    """

    @pytest.mark.parametrize(
        "field,label",
        [
            ("mean_reward", "mean_reward"),
            ("mean_unsupported_duty", "mean_unsupported_duty"),
            ("unsupported_duty_ucb", "unsupported_duty_ucb"),
            ("full_horizon_fraction", "full_horizon_fraction"),
        ],
    )
    def test_nan_in_any_criterion_fails_closed(self, field, label):
        clean = {
            "n_episodes": 40,
            "full_horizon_fraction": 1.0,
            "mean_reward": 3271.8,
            "n_duty_episodes": 40,
            "mean_unsupported_duty": 0.0,
            "unsupported_duty_ucb": 0.0,
        }
        panel = StancePanel(**{**clean, field: float("nan")})
        passed, failures = evaluate_stance_gate(panel, TYRANNOSAURUS_REX_1A)
        assert not passed
        assert any(label in f and "NaN" in f for f in failures)

    def test_misaligned_inputs_raise_rather_than_truncate(self):
        with pytest.raises(ValueError, match="positionally aligned"):
            stance_panel_from_episode_duties(
                episode_lengths=[HORIZON] * 40,
                episode_duties=[0.0] * 5,
                episode_rewards=[3271.8] * 40,
                horizon=HORIZON,
            )

    @pytest.mark.parametrize(
        "field,value",
        [
            ("mean_reward", math.inf),
            ("full_horizon_fraction", math.inf),
            ("mean_unsupported_duty", -math.inf),
            ("unsupported_duty_ucb", -math.inf),
            ("n_episodes", math.inf),
            ("n_duty_episodes", math.inf),
        ],
    )
    def test_infinity_cannot_clear_a_floor_or_ceiling(self, field, value):
        panel = replace(_panel(0.01, 3000.0), **{field: value})
        passed, failures = evaluate_stance_gate(panel, TYRANNOSAURUS_REX_1A)
        assert not passed
        assert any(field in failure for failure in failures)

    def test_short_duty_sample_cannot_certify_a_full_panel(self):
        # Reports 40 episodes but only 5 supplied a duty: the bound would rest
        # on 5 while the panel-size check passed on the 40.
        panel = StancePanel(
            n_episodes=40,
            full_horizon_fraction=1.0,
            mean_reward=3271.8,
            n_duty_episodes=5,
            mean_unsupported_duty=0.0,
            unsupported_duty_ucb=0.0,
        )
        passed, failures = evaluate_stance_gate(panel, TYRANNOSAURUS_REX_1A)
        assert not passed
        assert any("n_duty_episodes" in f for f in failures)

    def test_the_legitimate_short_sample_still_passes(self):
        """38/40 survivors is exactly the survival floor, and must not trip it."""
        panel = stance_panel_from_episode_duties(
            episode_lengths=[HORIZON] * 38 + [400.0] * 2,
            episode_duties=[0.0] * 38 + [float("nan")] * 2,
            episode_rewards=[3271.8] * 40,
            horizon=HORIZON,
        )
        assert panel.n_duty_episodes == 38
        passed, failures = evaluate_stance_gate(panel, TYRANNOSAURUS_REX_1A)
        assert passed, failures

    def test_out_of_range_duty_fails_closed(self):
        panel = stance_panel_from_episode_duties(
            episode_lengths=[HORIZON] * 40,
            episode_duties=[-1.0] * 40,
            episode_rewards=[3271.8] * 40,
            horizon=HORIZON,
        )
        passed, failures = evaluate_stance_gate(panel, TYRANNOSAURUS_REX_1A)
        assert not passed
        assert any("outside [0, 1]" in f for f in failures)


class TestManagerReachesThePanelVerdict:
    """The SB3 manager must reach the hold gate's verdict from the same panel."""

    @pytest.mark.parametrize(
        "changes",
        [
            {"n_duty_episodes": 38.5},
            {"n_duty_episodes": 41},
            {"n_duty_episodes": math.inf},
            {"full_horizon_fraction": True},
            {"mean_unsupported_duty": False},
            {"full_horizon_fraction": 1.2},
            {"full_horizon_fraction": 0.95, "n_duty_episodes": 39},
            {"unsupported_duty_ucb": 0.005},
        ],
    )
    def test_inconsistent_panels_fail_in_training_and_on_replay(self, changes):
        from environments.shared.curriculum.manager import CurriculumManager
        from environments.shared.reporting.gates import evaluate_recorded_gate

        model = ModelId("allosaurus_fragilis", "anatomical")
        cfg = load_all_stages(model)[1]["curriculum_kwargs"]
        thresholds = replace(StanceGateThresholds.from_curriculum(cfg), required_consecutive=1)
        settings = dict(vars(thresholds), gate_kind=STANCE_GATE_KIND)
        manager = CurriculumManager(model, stage_thresholds={1: settings})
        panel = replace(_panel(0.01, 2000.0), **changes)
        assert not evaluate_stance_gate(panel, thresholds)[0]
        assert not manager.should_advance([2000.0] * 40, [HORIZON] * 40, stance_panel=panel)
        assert evaluate_recorded_gate(settings, manager.summary()["eval_history"][1]) is False

    @pytest.mark.parametrize(
        "duty,reward,expected",
        [(0.000, 3271.8, True), (0.319, 2133.4, False), (0.005, 3100.0, True)],
    )
    def test_the_manager_verdict_matches_the_panel(self, duty, reward, expected):
        from environments.shared.curriculum.manager import CurriculumManager

        panel = _panel(duty, reward)

        thresholds = {
            "gate_kind": STANCE_GATE_KIND,
            "min_full_horizon_fraction": TYRANNOSAURUS_REX_1A.min_full_horizon_fraction,
            "max_unsupported_duty": TYRANNOSAURUS_REX_1A.max_unsupported_duty,
            "max_unsupported_duty_ucb": TYRANNOSAURUS_REX_1A.max_unsupported_duty_ucb,
            "settle_steps": TYRANNOSAURUS_REX_1A.settle_steps,
            "min_eval_episodes": TYRANNOSAURUS_REX_1A.min_eval_episodes,
            "min_avg_reward": TYRANNOSAURUS_REX_1A.min_avg_reward,
            "required_consecutive": 1,
        }
        manager = CurriculumManager(
            model_id=ModelId("tyrannosaurus_rex", "anatomical"), stage_thresholds={1: thresholds}
        )
        sb3_verdict = manager.should_advance(
            [panel.mean_reward] * panel.n_episodes,
            [float(HORIZON)] * panel.n_episodes,
            stance_panel=panel,
        )

        assert sb3_verdict is expected


class TestManagerFailsClosedWithoutAPanel:
    def test_declaring_the_kind_without_a_panel_refuses_to_advance(self):
        from environments.shared.curriculum.manager import CurriculumManager

        manager = CurriculumManager(
            model_id=ModelId("tyrannosaurus_rex", "anatomical"),
            stage_thresholds={
                1: {
                    "gate_kind": STANCE_GATE_KIND,
                    "min_full_horizon_fraction": 0.95,
                    "max_unsupported_duty": 0.02,
                    "max_unsupported_duty_ucb": 0.02,
                    "min_eval_episodes": 40,
                    "required_consecutive": 1,
                }
            },
        )
        assert manager.should_advance([3271.8] * 40, [1000.0] * 40) is False
        # A larger panel's duties cannot certify this evaluation either.
        other = _panel(0.0, 3271.8, n=41)
        assert not manager.should_advance([3271.8] * 40, [1000.0] * 40, stance_panel=other)
        assert "n_duty_episodes" not in manager.summary()["eval_history"][1][-1]

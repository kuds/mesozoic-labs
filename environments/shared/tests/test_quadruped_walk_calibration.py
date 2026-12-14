"""Common collapse checks for the two walks recalibrated after removing the diagonal reward.

The zero-action panel uses seeds 3042–3081 (37 cruise episodes and three stands).
The evaluation mix uses the first ten stand seeds from 3042. ReferenceWalk returns
come from the first 20 cruise episodes both at the controller's own speed along
the spawn heading and under the configured commands. See each locomote.toml.
"""

import math
from dataclasses import dataclass

import numpy as np
import pytest

from environments.shared.config import load_stage_config
from environments.shared.constants import DEFAULT_EVAL_FREQ
from environments.shared.curriculum.command_evaluation import command_evaluation_plan
from environments.shared.curriculum.early_stopping import collapse_settings_from_config
from environments.shared.model_id import ModelId
from environments.shared.tests import test_curriculum_early_stopping as history
from environments.shared.train_base import _eval_episodes_for_stage, eval_env_seed

_run = history.TestDibothrosuchusElaphrosAndBrachiosaurusAltithoraxWarmups
EVAL_EPISODES = 30


@dataclass(frozen=True)
class Calibration:
    species: str
    # Each pair gives a mean and population standard deviation.
    cruise: tuple[float, float]
    stand: tuple[float, float]
    three_stand_mean: float
    matched: tuple[float, float]
    configured_mean: float
    warmup: int

    def standing_return(self, stands):
        return self.cruise[0] + (self.stand[0] - self.cruise[0]) * stands / EVAL_EPISODES

    def sample(self, rng, probability, *, walking=False):
        """Resample the number of stands and both families, a stress test beyond a run's fixed draw."""
        stands = rng.binomial(EVAL_EPISODES, probability)
        cruise = self.matched if walking else self.cruise
        rewards = np.concatenate(
            [rng.normal(*self.stand, size=stands), rng.normal(*cruise, size=EVAL_EPISODES - stands)]
        )
        return float(rewards.mean())


@pytest.fixture(
    params=[
        Calibration(
            "brachiosaurus_altithorax",
            cruise=(19.34, 9.37),
            stand=(4149.84, 28.83),
            three_stand_mean=4147.17,
            matched=(2282.02, 18.31),
            configured_mean=536.23,
            warmup=3_000_000,
        ),
        Calibration(
            "dibothrosuchus_elaphros",
            cruise=(154.04, 2.71),
            stand=(4977.44, 6.88),
            three_stand_mean=4979.78,
            matched=(2763.86, 17.85),
            configured_mean=406.76,
            warmup=2_800_000,
        ),
    ],
    ids=lambda panel: panel.species,
)
def panel(request):
    return request.param


@pytest.fixture
def stage(panel):
    return load_stage_config(ModelId(panel.species, "anatomical"), "locomote")


@pytest.fixture
def settings(stage):
    return collapse_settings_from_config(dict(stage["curriculum_kwargs"]))


def test_floor_uses_the_stationary_baseline_and_the_midpoint_between_nine_and_ten_stands(panel, stage, settings):
    curriculum = stage["curriculum_kwargs"]
    assert _eval_episodes_for_stage(stage) == EVAL_EPISODES
    assert "collapse_peak_floor" not in curriculum
    baseline = round((37 * panel.cruise[0] + 3 * panel.three_stand_mean) / 40, 1)
    low, high = panel.standing_return(9), panel.standing_return(10)
    fraction = round((low + high) / (2 * baseline), 2)
    assert curriculum["collapse_peak_floor_reference"] == baseline
    assert curriculum["collapse_peak_floor_fraction"] == fraction
    assert settings["peak_floor"] == pytest.approx(fraction * baseline)
    assert panel.cruise[0] < low < settings["peak_floor"] < high


def test_warmup_covers_stage_entry_and_cruise_ramp(panel, stage, settings):
    curriculum = stage["curriculum_kwargs"]
    ramp = stage["env_kwargs"]["command_config"].cruise_ramp_timesteps
    assert ramp == 2_000_000 and "ramp_timesteps" not in curriculum
    assert settings["peak_warmup_timesteps"] == curriculum["warmup_timesteps"] + ramp == panel.warmup
    assert panel.warmup <= 0.25 * curriculum["timesteps"]


def test_probability_of_arming_from_stationary_evaluations(stage, settings):
    """A fixed evaluation seed gives a run ten or more stands about 0.97% of the time.

    If the count were redrawn at each evaluation, bound the probability that
    the median ever reaches the floor over the windows at the current cadence.
    """
    p = stage["env_kwargs"]["command_config"].stop_probability
    tail = sum(
        math.comb(EVAL_EPISODES, k) * p**k * (1 - p) ** (EVAL_EPISODES - k) for k in range(10, EVAL_EPISODES + 1)
    )
    window = settings["smoothing_window"]
    median_tail = sum(
        math.comb(window, m) * tail**m * (1 - tail) ** (window - m) for m in range(window // 2 + 1, window + 1)
    )
    eligible = (stage["curriculum_kwargs"]["timesteps"] - settings["peak_warmup_timesteps"]) // DEFAULT_EVAL_FREQ + 1
    windows = eligible - window + 1
    assert tail == pytest.approx(0.0097, abs=0.0001)
    assert windows > 0 and windows * median_tail < 0.002


@pytest.mark.parametrize("stands", [4, 9, 10])
def test_fixed_stand_count_arms_only_at_ten_and_never_stops_a_level_run(panel, stage, settings, stands):
    plan = command_evaluation_plan(stage["env_kwargs"]["command_config"], eval_env_seed(42), EVAL_EPISODES)
    assert plan.family_counts()["stand"] == 4
    trace = [panel.standing_return(stands)] * (stage["curriculum_kwargs"]["timesteps"] // _run.TRACE_SPACING)
    for config in (settings, {**settings, "peak_warmup_timesteps": 0}):
        stopped_at, cb = _run._drive(trace, config)
        assert stopped_at is None
        assert cb._peak_score == pytest.approx(trace[0])
        assert (cb._peak_score >= settings["peak_floor"]) == (stands >= 10)


def test_resampled_stationary_runs_stay_below_the_floor(panel, stage, settings):
    p = stage["env_kwargs"]["command_config"].stop_probability
    count = stage["curriculum_kwargs"]["timesteps"] // _run.TRACE_SPACING
    rng = np.random.default_rng(3042)
    for _ in range(20):
        trace = [panel.sample(rng, p) for _ in range(count)]
        for config in (settings, {**settings, "peak_warmup_timesteps": 0}):
            stopped_at, cb = _run._drive(trace, config)
            assert stopped_at is None and cb._peak_score < settings["peak_floor"]


def test_replay_the_historical_standing_plateau_and_fall_at_current_rewards(panel, stage, settings):
    """Rescale run 20260923_020654 by its original standing peak, then compare stopping decisions."""
    p = stage["env_kwargs"]["command_config"].stop_probability
    rng = np.random.default_rng(20261124)
    old = {**settings, "peak_floor": 100.0}
    for _ in range(10):
        trace = [panel.sample(rng, p) * value / 2246.9 for value in _run.LOCOMOTION_20260923]
        for config in (settings, {**settings, "peak_warmup_timesteps": 0}):
            stopped_at, cb = _run._drive(trace, config)
            assert stopped_at is None and cb._peak_score < settings["peak_floor"]
        historical = {**old, "peak_warmup_timesteps": 0, **_run.HISTORICAL_COUNTS}
        assert _run._drive(trace, historical, cadence=_run.TRACE_SPACING)[0] == 1_450_000
        assert _run._drive(trace, old)[0] is None


def test_matched_walk_clears_the_floor_and_a_subsequent_collapse_stops(panel, stage, settings):
    """Use 3M standing steps, 3M walking and 1M fallen at the recorded trace spacing."""
    p = stage["env_kwargs"]["command_config"].stop_probability
    floor = settings["peak_floor"]
    matched = (1 - p) * panel.matched[0] + p * panel.stand[0]
    configured = (1 - p) * panel.configured_mean + p * panel.stand[0]
    assert configured < panel.standing_return(9) < floor < panel.standing_return(10) < matched
    assert matched > 1.1 * floor and min(panel.matched[0], panel.stand[0]) > floor
    assert panel.cruise[0] < (floor - p * panel.stand[0]) / (1 - p) < panel.matched[0]
    rng = np.random.default_rng(2042)
    standing = [panel.sample(rng, p) for _ in range(60)]
    walking = [panel.sample(rng, p, walking=True) for _ in range(60)]
    fallen = [value * _run.LOCOMOTION_20260923[-1] / 2246.9 for value in walking[:20]]
    stopped_at, cb = _run._drive(standing + walking + fallen, settings)
    assert stopped_at is not None and stopped_at > 6_000_000
    assert cb._peak_score > floor


def test_return_to_standing_after_a_matched_walk(panel, stage, settings):
    """Replay the same command mix before and after the walker stops moving (D-D66)."""
    command = stage["env_kwargs"]["command_config"]
    default_count = command_evaluation_plan(command, eval_env_seed(42), EVAL_EPISODES).family_counts()["stand"]
    last_stop = 10 if panel.species == "brachiosaurus_altithorax" else 9
    assert settings["drop_fraction"] == 0.5 and settings["patience"] == 10
    for stands in (default_count, last_stop, last_stop + 1):
        walking = panel.matched[0] + (panel.stand[0] - panel.matched[0]) * stands / EVAL_EPISODES
        stationary = panel.standing_return(stands)
        assert (stationary < 0.5 * walking) == (stands <= last_stop)
        trace = [walking] * 80 + [stationary] * 24
        stopped_at, cb = _run._drive(trace, settings)
        assert cb._peak_score == pytest.approx(walking)
        assert stopped_at == (5_000_000 if stands <= last_stop else None)

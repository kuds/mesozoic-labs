"""Shared helpers for per-species actuator force-bound tests.

The July 2026 model hardening added ``forcerange`` caps sized against
settling under the XML home-keyframe controls only; under gait-like
excitation the caps clipped a large fraction of leg torque and collapsed velociraptor stage-2 twice
(docs/investigations/STAGE2_RECOMMENDATIONS.md). Gait-critical actuators
now carry 1.5x-kp headroom on every species, and each species pins that
contract with a test built on these helpers:

* scripted gait excitation (alternating legs for bipeds, diagonal-pair
  trot for quadrupeds), and
* per-actuator clip-fraction measurement under home-control and gait regimes.

Each species states its contract as data (:class:`ActuatorBoundsTable`:
which actuators carry gait headroom, the spike-cap sizing of the rest, and
the ceilings each excitation must stay under) and inherits the tests from
:class:`ActuatorBoundsContract`, so the four species run one implementation.

Run ``environments/shared/scripts/actuator_saturation_report.py`` for the
full per-actuator numbers on any species' current model.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, ClassVar

import mujoco
import numpy as np
import pytest

from environments.shared.actuator_bounds import (
    CLIP_EPS,
    GAIT_AMPLITUDE,
    GAIT_HZ,
    clip_fraction,
    gait_commands,
    measure_clip_fractions,
    position_actuator_ids,
)

__all__ = [
    "ActuatorBoundsContract",
    "ActuatorBoundsTable",
    "CLIP_EPS",
    "Ceiling",
    "Excitation",
    "GAIT_AMPLITUDE",
    "GAIT_HZ",
    "PositionActuatorConfigurationBase",
    "clip_fraction",
    "gait_commands",
    "measure_clip_fractions",
    "position_actuator_ids",
]


class PositionActuatorConfigurationBase:
    """Shared configuration contract for bounded position servos."""

    def test_position_actuators_have_enabled_force_and_control_limits(self, model):
        ids = position_actuator_ids(model)
        assert ids, "model has no position actuators"
        for actuator_id in ids:
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator_id)
            assert model.actuator_forcelimited[actuator_id] == 1, f"{name} does not enforce its forcerange"
            assert model.actuator_ctrllimited[actuator_id] == 1, f"{name} does not enforce its ctrlrange"

    def test_home_keyframe_controls_are_finite_and_in_range(self, model):
        home_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
        assert home_id >= 0, "model has no named home keyframe"
        ids = position_actuator_ids(model)
        controls = model.key_ctrl[home_id, ids]
        ranges = model.actuator_ctrlrange[ids]
        assert np.all(np.isfinite(controls)), "home keyframe contains a non-finite position control"
        assert np.all(controls >= ranges[:, 0]), "home keyframe control falls below an actuator ctrlrange"
        assert np.all(controls <= ranges[:, 1]), "home keyframe control exceeds an actuator ctrlrange"


#: The force cap of a gait-critical actuator, as a multiple of its kp (every species).
GAIT_HEADROOM_RATIO = 1.5
#: Settling under the home-keyframe controls may not hold any position actuator at its cap this often.
HOME_CONTROL_CEILING = 0.01
LOST_HEADROOM = "plant lost gait headroom, stage 2 will clip"


@dataclass(frozen=True)
class Ceiling:
    """The worst clip fraction of *actuators* (every position actuator when ``None``) stays below *below*."""

    label: str
    below: float
    actuators: tuple[str, ...] | None = None


@dataclass(frozen=True)
class Excitation:
    """One scripted excitation (:func:`measure_clip_fractions` ``mode="gait"``) and the ceilings it must meet."""

    name: str
    ceilings: tuple[Ceiling, ...]
    hz: float = GAIT_HZ
    amplitude: float = GAIT_AMPLITUDE
    steps: int = 2000


@dataclass(frozen=True)
class ActuatorBoundsTable:
    """One species' force-bound contract, as data.

    ``gait_headroom``: the actuators whose ``forcerange`` is
    :data:`GAIT_HEADROOM_RATIO` x kp; every one must exist.  ``spike_cap``:
    every other position actuator's ratio, a single value (within
    ``ratio_tolerance``) or a ``(low, high)`` band.  ``env_factory`` builds the
    plant the configuration tests read; ``measure_env_factory`` (default the
    same) the one the home-control settle and the excitations run on.
    """

    env_factory: Callable[[], Any]
    gait_headroom: frozenset[str]
    spike_cap: float | tuple[float, float]
    ratio_tolerance: float
    excitations: tuple[Excitation, ...]
    measure_env_factory: Callable[[], Any] | None = None
    home_steps: int = 1000
    resizing_note: str = (
        "If this changed intentionally, update the ratios here and the saturation numbers in "
        "docs/investigations/STAGE2_RECOMMENDATIONS.md."
    )


class ActuatorBoundsContract(PositionActuatorConfigurationBase):
    """The force-bound tests every species runs, read from its :attr:`TABLE` (pytest collects the subclass)."""

    TABLE: ClassVar[ActuatorBoundsTable]

    @classmethod
    def pytest_generate_tests(cls, metafunc: Any) -> None:
        if "excitation" in metafunc.fixturenames:
            excitations = metafunc.cls.TABLE.excitations
            metafunc.parametrize("excitation", excitations, ids=[e.name for e in excitations])

    @pytest.fixture(scope="class")
    @classmethod
    def model(cls):
        env = cls.TABLE.env_factory()
        try:
            yield env.model
        finally:
            env.close()

    def test_integrator_is_implicitfast(self, model):
        assert model.opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST

    def test_all_position_actuators_have_forcerange(self, model):
        for i in position_actuator_ids(model):
            fr = model.actuator_forcerange[i]
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
            assert fr[1] > 0, f"{name} has no forcerange upper bound"
            assert fr[0] == -fr[1], f"{name} forcerange is not symmetric"

    def test_every_gait_headroom_actuator_exists(self, model):
        names = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in position_actuator_ids(model)}
        missing = self.TABLE.gait_headroom - names
        assert not missing, f"gait-critical actuator set drifted: missing={sorted(missing)}"

    def test_forcerange_matches_documented_sizing(self, model):
        """Gait-critical actuators carry 1.5x-kp headroom; every other one stays a spike cap."""
        table = self.TABLE
        for i in position_actuator_ids(model):
            kp = model.actuator_gainprm[i, 0]
            fr = model.actuator_forcerange[i, 1]
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
            ratio = fr / kp
            if name in table.gait_headroom or isinstance(table.spike_cap, (int, float)):
                expected = GAIT_HEADROOM_RATIO if name in table.gait_headroom else float(table.spike_cap)
                assert ratio == pytest.approx(expected, abs=table.ratio_tolerance), (
                    f"{name}: forcerange/kp = {ratio:.2f}, expected ~{expected}. {table.resizing_note}"
                )
            else:
                lo, hi = table.spike_cap
                assert lo <= ratio <= hi, (
                    f"{name}: forcerange/kp = {ratio:.2f}, outside the documented spike-cap band [{lo}, {hi}]."
                )

    def test_no_saturation_during_home_control_settle(self):
        """Settling under XML home-keyframe controls never clips forces."""
        env = (self.TABLE.measure_env_factory or self.TABLE.env_factory)()
        try:
            frac = measure_clip_fractions(env, mode="home_control", steps=self.TABLE.home_steps)
            worst = max(frac[i] for i in position_actuator_ids(env.model))
            assert worst < HOME_CONTROL_CEILING, (
                f"home-control settle saturates a position actuator {worst:.1%} of the time"
            )
        finally:
            env.close()

    def test_excitation_stays_unclipped(self, excitation):
        """Guards the gait headroom the locomote stage depends on (each species' history: its module docstring)."""
        env = (self.TABLE.measure_env_factory or self.TABLE.env_factory)()
        try:
            model = env.model
            frac = measure_clip_fractions(
                env, mode="gait", steps=excitation.steps, hz=excitation.hz, amplitude=excitation.amplitude
            )
            for ceiling in excitation.ceilings:
                if ceiling.actuators is None:
                    worst = max(frac[i] for i in position_actuator_ids(model))
                else:
                    worst = max(clip_fraction(frac, model, name) for name in ceiling.actuators)
                assert worst < ceiling.below, (
                    f"{excitation.name}: {ceiling.label} saturation {worst:.1%} — {LOST_HEADROOM}"
                )
        finally:
            env.close()

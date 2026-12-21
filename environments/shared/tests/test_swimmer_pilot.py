"""Keep the Hold pilot's one-factor comparisons isolated from each other."""

import numpy as np
import pytest

from docs.investigations.swimmer_hydrodynamics_2026_12.compare_hold import environment
from examples.keuppia_levante.validate_jet import NormalizedLift
from examples.nanaimoteuthis_haggarti.hold import fin_targets


@pytest.mark.parametrize("dt", [0.002, 0.001])
def test_fin_timing_changes_only_the_active_stroke(dt, monkeypatch):
    with (
        environment("phase", timestep_s=dt) as phase,
        environment("held", timestep_s=dt, on_episode=lambda _: None) as held,
    ):
        for env in (phase, held):
            env.reset(seed=9001)
            env.step(np.zeros(4))
        np.testing.assert_array_equal(phase.data.qpos, held.data.qpos)
        assert "target_timing" not in held.motion.report
        targets = []
        advance = held.solver.step

        def capture(data):
            targets.append(data.ctrl.copy())
            advance(data)

        monkeypatch.setattr(held.solver, "step", capture)
        action = [0.8, 0.3, -0.7, 0.4]
        phase.step(action)
        held.step(action)
        schedule = fin_targets(action, 1, round(phase.decision_dt / dt))
        np.testing.assert_array_equal(targets, np.broadcast_to(schedule[0], schedule.shape))
        np.testing.assert_array_equal(phase.data.ctrl, schedule[-1])
        assert not np.allclose(phase.data.qpos, held.data.qpos)


def test_jet_variants_change_only_lift_or_the_force_origins():
    with environment("native") as native, environment("normalized") as lift, environment("nozzle") as nozzle:
        assert isinstance(lift.solver, NormalizedLift)
        assert not any(isinstance(env.solver, NormalizedLift) for env in (native, nozzle))
        np.testing.assert_array_equal(native.model.site_pos, lift.model.site_pos)
        expected = native.model.site_pos.copy()
        for name in ("jet_lateral", "jet_vertical"):
            expected[native.model.site(name).id] = native.model.site("jet_forward").pos
        assert not np.array_equal(expected, native.model.site_pos)
        np.testing.assert_array_equal(nozzle.model.site_pos, expected)
        for env in (native, lift, nozzle):
            env.reset(seed=8006)
            env.step([0, 1, 1, 0])
        for env in (lift, nozzle):
            np.testing.assert_array_equal(native.data.ctrl, env.data.ctrl)
            assert not np.allclose(native.data.qvel, env.data.qvel)

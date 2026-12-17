"""Check each registered policy's action mapping against its XML and plant contract."""

import numpy as np
import pytest

from environments.shared.plant_contract.policy_layer import _action_mapping_contract
from environments.shared.species_names import model_ids
from environments.shared.species_registry import env_class


@pytest.fixture(scope="module", params=model_ids(), ids=str)
def env(request):
    with env_class(request.param)() as instance:
        yield instance


def test_zero_commands_home_and_clipped_actions_reach_both_limits(env):
    action = np.zeros(env.action_space.shape, dtype=env.action_space.dtype)
    np.testing.assert_array_equal(env._scale_action(action), env.model.key("home").ctrl)
    low, high = env.model.actuator_ctrlrange.T
    for value, limit in ((-2, low), (-1, low), (1, high), (2, high)):
        action.fill(value)
        np.testing.assert_allclose(env._scale_action(action), limit, rtol=0, atol=1e-15)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_each_control_interpolates_independently_on_both_sides_of_home(env, dtype):
    mapping = _action_mapping_contract(env.model, env)
    assert isinstance(mapping, dict)
    home = env.model.key("home").ctrl
    limits = env.model.actuator_ctrlrange
    # A slope of one leaves a linear actuator's residual unchanged.
    slope = mapping.get("residual_shaping", {}).get("linear_slope", 1.0)
    levels = np.array([-1.5, -0.875, -0.25, 0.0, 0.125, 0.625, 1.5], dtype=dtype)
    for offset in range(len(levels)):
        # Every actuator receives every level, with mixed signs in each policy output.
        action = levels[(np.arange(env.model.nu) + offset) % len(levels)]
        before = action.copy()
        x = action.astype(np.float64).clip(-1, 1)
        residual = x * (slope + (1 - slope) * x**2)
        expected = [
            np.interp(value, (-1, 0, 1), (low, center, high))
            for value, center, (low, high) in zip(residual, home, limits, strict=True)
        ]
        np.testing.assert_allclose(env._scale_action(action), expected, rtol=0, atol=2 * np.finfo(dtype).eps)
        np.testing.assert_array_equal(action, before)

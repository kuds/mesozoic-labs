import contextlib
import copy
import math
import pickle
import sys
import types

import mujoco
import numpy as np
import pytest

from environments.brachiosaurus_altithorax.anatomical.env import BrachiosaurusAltithoraxAnatomicalEnv
from environments.dibothrosuchus_elaphros.anatomical.env import DibothrosuchusElaphrosAnatomicalEnv
from environments.shared import reward_functions as rf
from environments.shared.base_env import BaseDinoEnv
from environments.shared.species_names import model_ids
from environments.tyrannosaurus_rex.anatomical.env import TyrannosaurusRexAnatomicalEnv
from environments.velociraptor_mongoliensis.anatomical.env import VelociraptorMongoliensisAnatomicalEnv


def test_base_env_lifecycle():
    env = VelociraptorMongoliensisAnatomicalEnv(render_mode="rgb_array")

    # Test reset
    obs, info = env.reset(seed=42)
    assert isinstance(obs, np.ndarray)
    assert isinstance(info, dict)

    # Test step
    action = env.action_space.sample()
    obs, reward, term, trunc, info = env.step(action)

    assert isinstance(obs, np.ndarray)
    assert isinstance(reward, float)
    assert isinstance(term, bool)
    assert isinstance(trunc, bool)
    assert isinstance(info, dict)

    # Test render (may fail in headless environments without GPU/OpenGL)
    try:
        frame = env.render()
        assert frame is not None
        assert isinstance(frame, np.ndarray)
    except Exception:  # noqa: BLE001
        # Rendering requires a valid OpenGL context which may not be
        # available in CI or headless environments.
        pass

    # Test close
    env.close()


def test_human_render_loads_the_viewer_itself(monkeypatch):
    """`import mujoco` does not load `mujoco.viewer`, so human rendering must.

    The submodule is removed from `mujoco` and a fake stands in for it in
    `sys.modules`: code that reaches `mujoco.viewer` as an attribute fails as
    the eval CLI did, and the lazy import finds the fake instead of opening a
    window. The fake camera records every attribute assigned on it while the
    viewer's lock is not held, since the real viewer's render thread reads the
    camera on every frame.
    """
    launches = []

    class LockCheckedCamera:
        def __init__(self, viewer):
            object.__setattr__(self, "_viewer", viewer)
            object.__setattr__(self, "_cam", mujoco.MjvCamera())
            object.__setattr__(self, "unlocked_writes", [])

        def __getattr__(self, name):
            return getattr(self._cam, name)

        def __setattr__(self, name, value):
            if not self._viewer.locked:
                self.unlocked_writes.append(name)
            setattr(self._cam, name, value)

    class FakeViewer:
        def __init__(self):
            self.locked = False
            self.cam = LockCheckedCamera(self)
            self.syncs = 0
            self.closed = False

        @contextlib.contextmanager
        def lock(self):
            self.locked = True
            try:
                yield
            finally:
                self.locked = False

        def sync(self):
            self.syncs += 1

        def close(self):
            self.closed = True

    viewer = FakeViewer()

    def launch_passive(model, data):
        launches.append((model, data))
        return viewer

    monkeypatch.delattr(mujoco, "viewer", raising=False)
    monkeypatch.setitem(sys.modules, "mujoco.viewer", types.SimpleNamespace(launch_passive=launch_passive))

    env = VelociraptorMongoliensisAnatomicalEnv(render_mode="human")
    env.reset(seed=0)
    for _ in range(2):
        env.step(np.zeros(env.action_space.shape, dtype=np.float32))

    assert launches == [(env.model, env.data)], "the viewer launches once, on the first step"
    assert viewer.syncs == 2
    expected = env._make_camera()
    for field in ("type", "trackbodyid", "distance", "azimuth", "elevation"):
        assert getattr(viewer.cam, field) == getattr(expected, field), field
    assert viewer.cam.unlocked_writes == [], "the camera is aimed under the viewer's lock"
    env.close()
    assert viewer.closed and env._viewer is None


def test_rgb_array_render_does_not_depend_on_the_human_branch(monkeypatch):
    """Guards the lazy viewer import: a bare `import mujoco.viewer` inside
    `render` would make `mujoco` local to it and break this branch."""

    class FakeRenderer:
        def __init__(self, model, height, width):
            self.shape = (height, width, 3)

        def update_scene(self, data, camera):
            self.camera = camera

        def render(self):
            return np.zeros(self.shape, dtype=np.uint8)

        def close(self):
            pass

    monkeypatch.setattr(mujoco, "Renderer", FakeRenderer)
    env = VelociraptorMongoliensisAnatomicalEnv(render_mode="rgb_array")
    env.reset(seed=0)
    frame = env.render()
    assert frame.shape == (480, 640, 3)
    env.close()


def test_base_env_scale_action():
    env = VelociraptorMongoliensisAnatomicalEnv()

    # Test action scaling
    action = np.zeros(env.action_space.shape, dtype=np.float32)
    scaled = env._scale_action(action)
    assert scaled.shape == action.shape

    env.close()


# ── _quat_to_tilt ────────────────────────────────────────────────────────


class TestQuatToTilt:
    """Test the quaternion-to-tilt-angle static method on BaseDinoEnv."""

    def test_upright_quaternion_is_zero_tilt(self):
        """Identity quaternion (w=1, x=0, y=0, z=0) means perfectly upright."""
        tilt = BaseDinoEnv._quat_to_tilt(np.array([1.0, 0.0, 0.0, 0.0]))
        assert tilt == pytest.approx(0.0, abs=1e-6)

    def test_90_degree_pitch(self):
        """Quaternion representing 90-degree pitch forward around Y axis."""
        # q = [cos(45°), 0, sin(45°), 0] = [0.7071, 0, 0.7071, 0]
        angle = np.pi / 2
        quat = np.array([np.cos(angle / 2), 0.0, np.sin(angle / 2), 0.0])
        tilt = BaseDinoEnv._quat_to_tilt(quat)
        assert tilt == pytest.approx(np.pi / 2, abs=0.01)

    def test_90_degree_roll(self):
        """Quaternion representing 90-degree roll around X axis."""
        angle = np.pi / 2
        quat = np.array([np.cos(angle / 2), np.sin(angle / 2), 0.0, 0.0])
        tilt = BaseDinoEnv._quat_to_tilt(quat)
        assert tilt == pytest.approx(np.pi / 2, abs=0.01)

    def test_upside_down(self):
        """180-degree flip: body Z-axis points downward."""
        # Rotation of pi around X axis: q = [0, 1, 0, 0]
        quat = np.array([0.0, 1.0, 0.0, 0.0])
        tilt = BaseDinoEnv._quat_to_tilt(quat)
        assert tilt == pytest.approx(np.pi, abs=0.01)

    def test_small_tilt(self):
        """A small tilt angle should be close to the rotation angle."""
        angle = 0.1  # ~5.7 degrees
        quat = np.array([np.cos(angle / 2), np.sin(angle / 2), 0.0, 0.0])
        tilt = BaseDinoEnv._quat_to_tilt(quat)
        assert tilt == pytest.approx(angle, abs=0.01)

    def test_yaw_only_is_zero_tilt(self):
        """Pure yaw rotation (around Z) should produce zero tilt."""
        angle = np.pi / 4
        quat = np.array([np.cos(angle / 2), 0.0, 0.0, np.sin(angle / 2)])
        tilt = BaseDinoEnv._quat_to_tilt(quat)
        assert tilt == pytest.approx(0.0, abs=1e-6)

    def test_return_type_is_float(self):
        quat = np.array([1.0, 0.0, 0.0, 0.0])
        assert isinstance(BaseDinoEnv._quat_to_tilt(quat), float)


# ── set_reward_weight ─────────────────────────────────────────────────────


class TestSetRewardWeight:
    """Test dynamic reward weight mutation via set_reward_weight()."""

    @pytest.fixture
    def env(self):
        e = VelociraptorMongoliensisAnatomicalEnv()
        yield e
        e.close()

    def test_set_existing_weight(self, env):
        env.set_reward_weight("forward_vel_weight", 2.5)
        assert env.forward_vel_weight == 2.5

    def test_set_alive_bonus(self, env):
        env.set_reward_weight("alive_bonus", 0.0)
        assert env.alive_bonus == 0.0

    def test_nonexistent_attribute_raises(self, env):
        with pytest.raises(AttributeError, match="has no attribute"):
            env.set_reward_weight("nonexistent_weight", 1.0)

    def test_set_to_zero(self, env):
        env.set_reward_weight("energy_penalty_weight", 0.0)
        assert env.energy_penalty_weight == 0.0

    def test_set_negative_value(self, env):
        env.set_reward_weight("forward_vel_weight", -1.0)
        assert env.forward_vel_weight == -1.0


# ── truncation ────────────────────────────────────────────────────────────


class TestTruncation:
    """Test episode truncation at max steps."""

    def test_truncates_at_max_steps(self):
        env = VelociraptorMongoliensisAnatomicalEnv(max_episode_steps=5)
        env.reset(seed=42)
        for _ in range(5):
            action = np.zeros(env.action_space.shape, dtype=np.float32)
            _, _, terminated, truncated, _ = env.step(action)
            if terminated:
                break
        # If not already terminated, the 5th step should truncate
        if not terminated:
            assert truncated
        env.close()

    def test_not_truncated_before_max_steps(self):
        env = VelociraptorMongoliensisAnatomicalEnv(max_episode_steps=1000)
        env.reset(seed=42)
        action = np.zeros(env.action_space.shape, dtype=np.float32)
        _, _, _, truncated, _ = env.step(action)
        assert not truncated
        env.close()


# ── action scaling ────────────────────────────────────────────────────────


class TestActionScaling:
    """Test ``BaseDinoEnv``'s shared midpoint action mapping.

    This used to exercise the mapping through ``BrachiosaurusAltithoraxAnatomicalEnv``, which was the
    last species inheriting it.  Brachiosaurus moved to the home-keyframe
    residual mapping (plant_versions note 7), so **no species overrides
    ``_scale_action`` with the base implementation any more** and there is no
    env to reach it through.  The base implementation is still live code --
    it is what a newly added species gets before it authors a home keyframe,
    and it is the mapping the plant contract records as
    ``clip[-1,1]-then-affine-to-ordered-ctrlrange/v1`` -- so it is called
    explicitly here rather than deleted along with its last caller.
    """

    @pytest.fixture
    def env(self):
        e = BrachiosaurusAltithoraxAnatomicalEnv()
        yield e
        e.close()

    @staticmethod
    def _base_scale(env, action):
        """Invoke the base mapping, bypassing the species override."""
        return BaseDinoEnv._scale_action(env, action)

    def test_zero_action_maps_to_midpoint(self, env):
        action = np.zeros(env.action_space.shape, dtype=np.float32)
        scaled = self._base_scale(env, action)
        ctrl_range = env.model.actuator_ctrlrange
        midpoint = (ctrl_range[:, 0] + ctrl_range[:, 1]) / 2
        np.testing.assert_allclose(scaled, midpoint, atol=1e-6)

    def test_plus_one_maps_to_max(self, env):
        action = np.ones(env.action_space.shape, dtype=np.float32)
        scaled = self._base_scale(env, action)
        ctrl_max = env.model.actuator_ctrlrange[:, 1]
        np.testing.assert_allclose(scaled, ctrl_max, atol=1e-6)

    def test_minus_one_maps_to_min(self, env):
        action = -np.ones(env.action_space.shape, dtype=np.float32)
        scaled = self._base_scale(env, action)
        ctrl_min = env.model.actuator_ctrlrange[:, 0]
        np.testing.assert_allclose(scaled, ctrl_min, atol=1e-6)

    def test_species_override_preserves_the_endpoints(self, env):
        """The residual override must keep -1/+1 at the actuator limits.

        Only the ZERO point moves between the two mappings; if an override
        ever narrowed the reachable control range, the policy would silently
        lose authority at the extremes.
        """
        ctrl_range = env.model.actuator_ctrlrange
        for action, expected in (
            (np.ones(env.action_space.shape, dtype=np.float32), ctrl_range[:, 1]),
            (-np.ones(env.action_space.shape, dtype=np.float32), ctrl_range[:, 0]),
        ):
            np.testing.assert_allclose(env._scale_action(action), expected, atol=1e-6)


# ── distance tracking ────────────────────────────────────────────────────


class TestDistanceTracking:
    """Test cumulative XY distance traveled tracking."""

    @pytest.fixture
    def env(self):
        e = VelociraptorMongoliensisAnatomicalEnv(max_episode_steps=100)
        yield e
        e.close()

    def test_distance_starts_at_zero(self, env):
        env.reset(seed=42)
        action = np.zeros(env.action_space.shape, dtype=np.float32)
        _, _, _, _, info = env.step(action)
        # First step distance should be very small (near zero with zero action)
        assert "distance_traveled" in info
        assert info["distance_traveled"] >= 0.0

    def test_distance_is_non_negative(self, env):
        env.reset(seed=42)
        action = env.action_space.sample()
        for _ in range(10):
            _, _, terminated, _, info = env.step(action)
            assert info["distance_traveled"] >= 0.0
            if terminated:
                break

    def test_distance_is_monotonically_increasing(self, env):
        env.reset(seed=42)
        action = env.action_space.sample()
        prev_dist = 0.0
        for _ in range(10):
            _, _, terminated, _, info = env.step(action)
            assert info["distance_traveled"] >= prev_dist
            prev_dist = info["distance_traveled"]
            if terminated:
                break

    def test_distance_resets_on_reset(self, env):
        env.reset(seed=42)
        action = env.action_space.sample()
        for _ in range(5):
            _, _, terminated, _, _ = env.step(action)
            if terminated:
                break
        env.reset(seed=42)
        action = np.zeros(env.action_space.shape, dtype=np.float32)
        _, _, _, _, info = env.step(action)
        # After reset, distance should be near zero again
        assert info["distance_traveled"] < 0.1


# ── gait symmetry ────────────────────────────────────────────────────────


class TestGaitSymmetry:
    """Test the shared gait symmetry helper on BaseDinoEnv."""

    @pytest.fixture
    def env(self):
        e = VelociraptorMongoliensisAnatomicalEnv(gait_symmetry_weight=1.0)
        e.reset(seed=42)
        yield e
        e.close()

    def test_no_touchdowns_gives_zero(self, env):
        """With no foot contacts, alternation ratio should be 0."""
        reward, ratio = env._compute_gait_symmetry(0.0, 0.0, 1.0)
        assert ratio == 0.0
        assert reward == 0.0

    def test_single_touchdown_gives_zero(self, env):
        """A single touchdown cannot produce alternation."""
        # First call: no contact
        env._compute_gait_symmetry(0.0, 0.0, 1.0)
        # Second call: right foot lands (off→on)
        reward, ratio = env._compute_gait_symmetry(1.0, 0.0, 1.0)
        assert ratio == 0.0

    def test_perfect_alternation(self, env):
        """L→R→L should produce alternation_ratio = 1.0."""
        # Start: no contact
        env._compute_gait_symmetry(0.0, 0.0, 1.0)
        # Left touchdown
        env._compute_gait_symmetry(0.0, 1.0, 1.0)
        # Left lifts, right lands
        env._compute_gait_symmetry(1.0, 0.0, 1.0)
        # Right lifts, left lands
        reward, ratio = env._compute_gait_symmetry(0.0, 1.0, 1.0)
        assert ratio == pytest.approx(1.0)
        assert reward == pytest.approx(1.0)

    def test_same_foot_repeated(self, env):
        """R→R→R (same foot) should produce alternation_ratio = 0.0."""
        # Start: no contact
        env._compute_gait_symmetry(0.0, 0.0, 1.0)
        # Right touchdown
        env._compute_gait_symmetry(1.0, 0.0, 1.0)
        # Right lifts
        env._compute_gait_symmetry(0.0, 0.0, 1.0)
        # Right lands again
        env._compute_gait_symmetry(1.0, 0.0, 1.0)
        # Right lifts
        env._compute_gait_symmetry(0.0, 0.0, 1.0)
        # Right lands again
        reward, ratio = env._compute_gait_symmetry(1.0, 0.0, 1.0)
        assert ratio == pytest.approx(0.0)
        assert reward == pytest.approx(0.0)

    def test_weight_scales_reward(self, env):
        """Reward should scale linearly with weight."""
        # Perfect alternation
        env._compute_gait_symmetry(0.0, 0.0, 1.0)
        env._compute_gait_symmetry(0.0, 1.0, 1.0)
        env._compute_gait_symmetry(1.0, 0.0, 1.0)
        _, ratio = env._compute_gait_symmetry(0.0, 1.0, 1.0)
        # Reset and redo with weight=0.5
        env._reset_gait_state()
        env._compute_gait_symmetry(0.0, 0.0, 0.5)
        env._compute_gait_symmetry(0.0, 1.0, 0.5)
        env._compute_gait_symmetry(1.0, 0.0, 0.5)
        reward, _ = env._compute_gait_symmetry(0.0, 1.0, 0.5)
        assert reward == pytest.approx(0.5 * ratio)

    def test_reset_clears_state(self, env):
        """After _reset_gait_state, history should be empty."""
        env._compute_gait_symmetry(0.0, 1.0, 1.0)
        env._compute_gait_symmetry(1.0, 0.0, 1.0)
        env._reset_gait_state()
        reward, ratio = env._compute_gait_symmetry(0.0, 0.0, 1.0)
        assert ratio == 0.0

    def test_tyrannosaurus_rex_uses_shared_helper(self):
        """TyrannosaurusRexAnatomicalEnv should use the shared gait symmetry (not the old buggy version)."""
        from environments.tyrannosaurus_rex.anatomical.env import TyrannosaurusRexAnatomicalEnv

        env = TyrannosaurusRexAnatomicalEnv(gait_symmetry_weight=1.0)
        env.reset(seed=42)
        # Verify gait state was initialised
        assert hasattr(env, "_touchdown_sequence")
        assert env._touchdown_sequence == []
        env.close()


class TestQuadrupedGaitSymmetry:
    """Test the quadrupedal diagonal pair gait symmetry helper."""

    @pytest.fixture
    def env(self):
        from environments.brachiosaurus_altithorax.anatomical.env import BrachiosaurusAltithoraxAnatomicalEnv

        e = BrachiosaurusAltithoraxAnatomicalEnv(gait_symmetry_weight=1.0)
        e.reset(seed=42)
        yield e
        e.close()

    def test_no_touchdowns_gives_zero(self, env):
        """With no foot contacts, alternation ratio should be 0."""
        reward, ratio = env._compute_quadruped_gait_symmetry(0.0, 0.0, 0.0, 0.0, 1.0)
        assert ratio == 0.0
        assert reward == 0.0

    def test_single_diagonal_touchdown_gives_zero(self, env):
        """A single diagonal touchdown cannot produce alternation."""
        env._compute_quadruped_gait_symmetry(0.0, 0.0, 0.0, 0.0, 1.0)
        # Diagonal A (FR + RL) lands
        reward, ratio = env._compute_quadruped_gait_symmetry(1.0, 0.0, 0.0, 1.0, 1.0)
        assert ratio == 0.0

    def test_perfect_diagonal_alternation(self, env):
        """A→B→A should produce alternation_ratio = 1.0."""
        # Start: no contact
        env._compute_quadruped_gait_symmetry(0.0, 0.0, 0.0, 0.0, 1.0)
        # Diagonal A: FR + RL land
        env._compute_quadruped_gait_symmetry(1.0, 0.0, 0.0, 1.0, 1.0)
        # All off
        env._compute_quadruped_gait_symmetry(0.0, 0.0, 0.0, 0.0, 1.0)
        # Diagonal B: FL + RR land
        env._compute_quadruped_gait_symmetry(0.0, 1.0, 1.0, 0.0, 1.0)
        # All off
        env._compute_quadruped_gait_symmetry(0.0, 0.0, 0.0, 0.0, 1.0)
        # Diagonal A again
        reward, ratio = env._compute_quadruped_gait_symmetry(1.0, 0.0, 0.0, 1.0, 1.0)
        assert ratio == pytest.approx(1.0)
        assert reward == pytest.approx(1.0)

    def test_same_diagonal_repeated(self, env):
        """A→A→A (same diagonal) should produce alternation_ratio = 0.0."""
        env._compute_quadruped_gait_symmetry(0.0, 0.0, 0.0, 0.0, 1.0)
        # Diagonal A lands
        env._compute_quadruped_gait_symmetry(1.0, 0.0, 0.0, 1.0, 1.0)
        env._compute_quadruped_gait_symmetry(0.0, 0.0, 0.0, 0.0, 1.0)
        # Diagonal A again
        env._compute_quadruped_gait_symmetry(1.0, 0.0, 0.0, 1.0, 1.0)
        env._compute_quadruped_gait_symmetry(0.0, 0.0, 0.0, 0.0, 1.0)
        # Diagonal A again
        reward, ratio = env._compute_quadruped_gait_symmetry(1.0, 0.0, 0.0, 1.0, 1.0)
        assert ratio == pytest.approx(0.0)
        assert reward == pytest.approx(0.0)

    def test_partial_diagonal_triggers_pair(self, env):
        """A single foot from a diagonal pair should trigger that pair."""
        env._compute_quadruped_gait_symmetry(0.0, 0.0, 0.0, 0.0, 1.0)
        # Only FR lands (partial diagonal A)
        env._compute_quadruped_gait_symmetry(1.0, 0.0, 0.0, 0.0, 1.0)
        env._compute_quadruped_gait_symmetry(0.0, 0.0, 0.0, 0.0, 1.0)
        # Only FL lands (partial diagonal B)
        reward, ratio = env._compute_quadruped_gait_symmetry(0.0, 1.0, 0.0, 0.0, 1.0)
        assert ratio == pytest.approx(1.0)

    def test_weight_scales_reward(self, env):
        """Reward should scale linearly with weight."""
        env._compute_quadruped_gait_symmetry(0.0, 0.0, 0.0, 0.0, 1.0)
        env._compute_quadruped_gait_symmetry(1.0, 0.0, 0.0, 1.0, 1.0)
        env._compute_quadruped_gait_symmetry(0.0, 0.0, 0.0, 0.0, 1.0)
        _, ratio = env._compute_quadruped_gait_symmetry(0.0, 1.0, 1.0, 0.0, 1.0)
        # Reset and redo with weight=0.5
        env._reset_quadruped_gait_state()
        env._compute_quadruped_gait_symmetry(0.0, 0.0, 0.0, 0.0, 0.5)
        env._compute_quadruped_gait_symmetry(1.0, 0.0, 0.0, 1.0, 0.5)
        env._compute_quadruped_gait_symmetry(0.0, 0.0, 0.0, 0.0, 0.5)
        reward, _ = env._compute_quadruped_gait_symmetry(0.0, 1.0, 1.0, 0.0, 0.5)
        assert reward == pytest.approx(0.5 * ratio)

    def test_reset_clears_state(self, env):
        """After _reset_quadruped_gait_state, history should be empty."""
        env._compute_quadruped_gait_symmetry(1.0, 0.0, 0.0, 1.0, 1.0)
        env._compute_quadruped_gait_symmetry(0.0, 1.0, 1.0, 0.0, 1.0)
        env._reset_quadruped_gait_state()
        reward, ratio = env._compute_quadruped_gait_symmetry(0.0, 0.0, 0.0, 0.0, 1.0)
        assert ratio == 0.0

    def test_brachiosaurus_altithorax_uses_quadruped_helper(self, env):
        """BrachiosaurusAltithoraxAnatomicalEnv should use quadrupedal gait state."""
        assert hasattr(env, "_quad_touchdown_sequence")
        assert env._quad_touchdown_sequence == []

    def test_brachiosaurus_altithorax_info_has_all_foot_contacts(self, env):
        """BrachiosaurusAltithoraxAnatomicalEnv step info should include all 4 foot contacts."""
        action = env.action_space.sample()
        _, _, _, _, info = env.step(action)
        assert "r_foot_contact" in info
        assert "l_foot_contact" in info
        assert "rr_foot_contact" in info
        assert "rl_foot_contact" in info


class TestIsSuccessInfo:
    """info["is_success"] is reported at episode end (SB3 EvalCallback
    consumes it to record per-episode success rates in evaluations.npz)."""

    def test_truncated_episode_reports_is_success_false(self):
        env = VelociraptorMongoliensisAnatomicalEnv(max_episode_steps=3)
        try:
            env.reset(seed=42)
            action = np.zeros(env.action_space.shape, dtype=np.float32)
            for _ in range(3):
                _, _, terminated, truncated, info = env.step(action)
                if terminated or truncated:
                    break
            assert terminated or truncated
            assert info["is_success"] is False
        finally:
            env.close()

    def test_mid_episode_steps_omit_is_success(self):
        env = VelociraptorMongoliensisAnatomicalEnv(max_episode_steps=1000)
        try:
            env.reset(seed=42)
            action = np.zeros(env.action_space.shape, dtype=np.float32)
            _, _, terminated, truncated, info = env.step(action)
            if not (terminated or truncated):
                assert "is_success" not in info
        finally:
            env.close()


class TestScaleActionClipping:
    """_scale_action clips out-of-range actions before mapping to ctrl."""

    def test_out_of_range_action_clipped_to_ctrl_range(self):
        env = VelociraptorMongoliensisAnatomicalEnv()
        try:
            big = np.full(env.action_space.shape, 5.0, dtype=np.float32)
            scaled = env._scale_action(big)
            ctrl_max = env.model.actuator_ctrlrange[:, 1]
            np.testing.assert_allclose(scaled, ctrl_max, atol=1e-6)
        finally:
            env.close()


class TestResetStaysHealthy:
    """Reset must never generate an already-terminal state.

    An episode that ends on step 1 whatever the action is not a policy failure,
    and counting it as one puts an unreachable ceiling on any reliability gate.
    The root-height jitter used to be the reset's only unbounded term; ground
    settling made it inert by placing the root from the sampled joint pose,
    and the target-free revision removed the channel outright (draw, knob and
    bound; see TestResetDrawsOnlyTheJointJitter).  These tests pin the
    outcome: every spawn is inside ``healthy_z_range``.
    """

    @pytest.mark.parametrize("env_cls", [VelociraptorMongoliensisAnatomicalEnv, BrachiosaurusAltithoraxAnatomicalEnv])
    def test_reset_never_spawns_outside_the_healthy_range(self, env_cls):
        env = env_cls(reset_noise_scale=0.5)
        try:
            low, high = env.healthy_z_range
            for seed in range(200):
                env.reset(seed=seed)
                root_z = float(env.data.qpos[2])
                assert low < root_z < high, f"seed {seed} spawned at {root_z:.4f}, outside [{low}, {high}]"
        finally:
            env.close()

    def test_zero_noise_still_gives_a_deterministic_reset(self):
        env = VelociraptorMongoliensisAnatomicalEnv(reset_noise_scale=0.0)
        try:
            env.reset(seed=1)
            first = env.data.qpos.copy()
            env.reset(seed=999)
            np.testing.assert_allclose(env.data.qpos, first)
        finally:
            env.close()


class TestResetDrawsOnlyTheJointJitter:
    """The reset's random stream holds the joint jitter and the velocity jitter, and nothing else.

    The root-height draw (kept, state-inert, for stream compatibility since
    ground settling) and every scene-target spawn draw left in the target-free
    revision, so with perturbation off and command_mode "none" a seeded reset
    consumes exactly ``uniform(size=nq - 7)`` then ``uniform(size=nv)``.  The
    height knob that fed the removed draw is refused.
    """

    @pytest.mark.parametrize("model_id", model_ids(), ids=str)
    def test_a_seeded_reset_consumes_exactly_the_two_jitter_draws(self, model_id):
        from gymnasium.utils import seeding

        from environments.shared.species_registry import env_class

        env = env_class(model_id)()
        try:
            env.reset(seed=3)
            expected, _ = seeding.np_random(3)
            expected.uniform(-env.reset_noise_scale, env.reset_noise_scale, size=env.model.nq - 7)
            expected.uniform(-env.reset_noise_scale, env.reset_noise_scale, size=env.model.nv)
            assert env.np_random.bit_generator.state == expected.bit_generator.state
        finally:
            env.close()

    @pytest.mark.parametrize("env_cls", [VelociraptorMongoliensisAnatomicalEnv, DibothrosuchusElaphrosAnatomicalEnv])
    def test_the_height_knob_is_refused(self, env_cls):
        with pytest.raises(TypeError, match="reset_height_noise_scale"):
            env_cls(reset_height_noise_scale=0.0)


class TestTheReferenceHeadingIsTheSpawnHeading:
    """reset() takes the episode's anchors from the spawn itself (the target-free revision, decision D-D59).

    ``_reference_heading_2d`` is the unit horizontal forward of the spawn's
    root quaternion and ``_initial_pos_2d`` its planar position; before that
    revision the hunt species' reference was the bearing to the target they
    spawned.  Every model's home keyframe faces world +x, so the keyframe is
    turned and moved here: the reference turns with it, both anchors are
    re-derived at each reset (nothing survives from the episode before), and
    stepping leaves them fixed for the episode.
    """

    #: (reset seed, keyframe yaw in degrees, keyframe planar position)
    SPAWNS = ((3043, 30.0, (1.5, -2.0)), (3044, -135.0, (0.0, 0.0)), (3045, 180.0, (-3.0, 0.25)))

    @pytest.mark.parametrize("model_id", model_ids(), ids=str)
    def test_a_turned_spawn_turns_the_reference_heading(self, model_id):
        from environments.shared.species_registry import env_class

        env = env_class(model_id)()
        try:
            key = int(getattr(env, "_reset_keyframe_id", 0))
            home = env.model.key_qpos[key].copy()
            np.testing.assert_array_equal(env._quat_to_forward_2d(home[3:7]), [1.0, 0.0])
            env.reset(seed=3042)
            np.testing.assert_array_equal(env._reference_heading_2d, [1.0, 0.0])
            zero = np.zeros(env.action_space.shape, dtype=np.float32)
            for seed, yaw_deg, position in self.SPAWNS:
                yaw = math.radians(yaw_deg)
                turned = np.empty(4)
                mujoco.mju_mulQuat(turned, np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]), home[3:7])
                env.model.key_qpos[key, 3:7] = turned
                env.model.key_qpos[key, 0:2] = position
                env.reset(seed=seed)
                reference = env._reference_heading_2d.copy()
                assert reference.dtype == np.float64 and reference.shape == (2,)
                np.testing.assert_allclose(reference, [math.cos(yaw), math.sin(yaw)], rtol=0, atol=1e-12)
                np.testing.assert_array_equal(reference, env._quat_to_forward_2d(env.data.qpos[3:7]))
                np.testing.assert_array_equal(env._initial_pos_2d, position)
                np.testing.assert_array_equal(env._initial_pos_2d, env.data.qpos[0:2])
                for _ in range(3):
                    env.step(zero)
                np.testing.assert_array_equal(env._reference_heading_2d, reference)
                np.testing.assert_array_equal(env._initial_pos_2d, position)
        finally:
            env.close()


class TestLowestGroundClearanceDataArgument:
    """The probe must measure the ``MjData`` it is handed, not ``self.data``.

    The parameter used to be accepted and silently ignored — the probe always
    read ``self.data``, and ``home_ground_clearance`` had to swap ``self.data``
    out to use a scratch buffer.  A caller passing a scratch pose would get
    the live pose's clearance with no error.
    """

    def test_probe_reads_the_passed_data(self):
        import mujoco

        env = VelociraptorMongoliensisAnatomicalEnv(reset_noise_scale=0.0)
        try:
            env.reset(seed=0)
            mujoco.mj_forward(env.model, env.data)
            settled = env.lowest_ground_clearance()

            # Home pose lowered by 0.1 m: over a plane floor the clearance
            # must drop by exactly the shift.
            buried = mujoco.MjData(env.model)
            mujoco.mj_resetDataKeyframe(env.model, buried, int(getattr(env, "_reset_keyframe_id", 0)))
            buried.qpos[2] -= 0.1
            mujoco.mj_forward(env.model, buried)
            probed = env.lowest_ground_clearance(buried)

            assert probed == pytest.approx(env.home_ground_clearance() - 0.1, abs=1e-9), (
                f"clearance({probed:.4f}) should reflect the buried scratch pose, "
                f"not the settled live pose ({settled:.4f})"
            )
            # And the live probe is unaffected by having probed other data.
            assert env.lowest_ground_clearance() == settled
        finally:
            env.close()

    def test_home_clearance_no_longer_depends_on_live_state(self):
        env = VelociraptorMongoliensisAnatomicalEnv(reset_noise_scale=0.1)
        try:
            env.reset(seed=5)
            home_after_reset = env.home_ground_clearance()
            fresh = VelociraptorMongoliensisAnatomicalEnv(reset_noise_scale=0.1)
            try:
                assert home_after_reset == fresh.home_ground_clearance()
            finally:
                fresh.close()
        finally:
            env.close()


class TestRewardTermHelpers:
    """The reward-term helpers' contract with the species' reward chains.

    ``_progress_terms``, ``_nosedive_term``, ``_heading_terms`` and ``_speed_terms`` record their
    info keys in a fixed order, pass the pure functions' NumPy scalars through unconverted and
    return their terms unsummed, in the order every dual species destructures them into its
    left-associated ``+`` chain.  The digest golden rounds rewards and gives float and np.float64
    one shape, so it sees neither a swapped pair (heading and lateral sit next to each other in
    every chain, and swapping them moves some step rewards by an ulp) nor a ``float()`` wrap.

    The species defaults leave most of these weights at 0.0, which makes the terms -0.0 and a swap
    invisible, so every weight is set nonzero and the speed threshold is put under the idle one.
    The state then makes every term nonzero and distinct: a planar velocity of speed 0.03 pointing
    backward along the reference, a body yawed off the reference and pitched nose-down, and a root
    displaced from its spawn point.
    """

    WEIGHTS = {
        "forward_vel_weight": 1.5,
        "forward_vel_max": 2.0,
        "backward_vel_penalty_weight": 0.7,
        "drift_penalty_weight": 0.4,
        "nosedive_weight": 0.9,
        "heading_weight": 0.3,
        "lateral_penalty_weight": 0.6,
        "speed_penalty_weight": 0.5,
        "speed_penalty_threshold": 0.01,
        "idle_penalty_weight": 0.35,
        "idle_velocity_threshold": 0.05,
    }

    @staticmethod
    def _assert_recorded(info, expected):
        assert list(info) == [key for key, _ in expected]
        for key, value in expected:
            assert type(value) is np.float64, key
            assert type(info[key]) is np.float64, f"{key} was converted to {type(info[key]).__name__}"
            assert info[key] == value, key

    @pytest.mark.parametrize(
        "env_cls",
        [
            TyrannosaurusRexAnatomicalEnv,
            VelociraptorMongoliensisAnatomicalEnv,
            BrachiosaurusAltithoraxAnatomicalEnv,
            DibothrosuchusElaphrosAnatomicalEnv,
        ],
    )
    def test_terms_are_recorded_unconverted_and_returned_in_chain_order(self, env_cls):
        env = env_cls(reset_noise_scale=0.0, **self.WEIGHTS)
        try:
            env.reset(seed=0)
            # Yawed 0.4 rad about z, then pitched 0.6 rad nose-down about the body's y.
            half_yaw, half_pitch = 0.2, 0.3
            quat = np.array(
                [
                    math.cos(half_yaw) * math.cos(half_pitch),
                    -math.sin(half_yaw) * math.sin(half_pitch),
                    math.cos(half_yaw) * math.sin(half_pitch),
                    math.sin(half_yaw) * math.cos(half_pitch),
                ]
            )
            forward_ref_2d = np.array([0.6, 0.8])
            vel_2d = np.array([-0.024, -0.018])
            root_pos_2d = env._initial_pos_2d + np.array([0.3, -0.4])

            reward_forward, forward_vel = rf.reward_forward_velocity(
                vel_2d, forward_ref_2d, env.forward_vel_max, env.forward_vel_weight
            )
            reward_backward, backward_vel = rf.reward_backward_penalty(
                forward_vel, env.forward_vel_max, env.backward_vel_penalty_weight
            )
            reward_drift, drift_distance = rf.reward_drift_penalty(
                root_pos_2d, env._initial_pos_2d, env.drift_penalty_weight
            )
            reward_nosedive, forward_z = rf.reward_nosedive(quat, env.nosedive_weight, env._natural_forward_z)
            body_forward_2d = np.asarray(rf.quat_to_forward_2d(quat))
            reward_heading, heading_alignment = rf.reward_heading_alignment(
                body_forward_2d, forward_ref_2d, env.heading_weight
            )
            reward_lateral, lateral_vel = rf.reward_lateral_velocity_penalty(
                vel_2d, body_forward_2d, env.lateral_penalty_weight
            )
            reward_speed, abs_speed = rf.reward_speed_penalty(
                vel_2d, env.speed_penalty_weight, env.speed_penalty_threshold
            )
            reward_idle, _ = rf.reward_idle_penalty(vel_2d, env.idle_penalty_weight, env.idle_velocity_threshold)
            terms = (
                reward_forward,
                reward_backward,
                reward_drift,
                reward_nosedive,
                reward_heading,
                reward_lateral,
                reward_speed,
                reward_idle,
            )
            assert all(term != 0.0 for term in terms), terms
            assert len(set(terms)) == len(terms), terms

            info = {}
            returned = env._progress_terms(info, vel_2d, forward_ref_2d, root_pos_2d)
            self._assert_recorded(
                info,
                [
                    ("forward_vel", forward_vel),
                    ("reward_forward", reward_forward),
                    ("backward_vel", backward_vel),
                    ("reward_backward", reward_backward),
                    ("drift_distance", drift_distance),
                    ("reward_drift", reward_drift),
                ],
            )
            assert returned == (info["reward_forward"], info["reward_backward"], info["reward_drift"])

            info = {}
            returned = env._nosedive_term(info, quat)
            self._assert_recorded(info, [("forward_z", forward_z), ("reward_nosedive", reward_nosedive)])
            assert returned == info["reward_nosedive"]

            info = {}
            returned = env._heading_terms(info, quat, forward_ref_2d, vel_2d)
            self._assert_recorded(
                info,
                [
                    ("heading_alignment", heading_alignment),
                    ("reward_heading", reward_heading),
                    ("lateral_vel", lateral_vel),
                    ("reward_lateral", reward_lateral),
                ],
            )
            assert returned == (info["reward_heading"], info["reward_lateral"])

            info = {}
            returned = env._speed_terms(info, vel_2d)
            self._assert_recorded(
                info, [("abs_speed", abs_speed), ("reward_speed", reward_speed), ("reward_idle", reward_idle)]
            )
            assert returned == (info["reward_speed"], info["reward_idle"])
        finally:
            env.close()


class TestContactGeom:
    """``_contact_geom``: the contact query behind the floor scan, its only caller since the hunt's bite, strike and
    snap checks were deleted (decision D-D59).

    It scans ``data.contact`` in order and returns the geom of *geoms* from the first contact that
    pairs one of them with *other_geom*, from either side of the pair, or None.  The first match
    decides which body part a categorised floor contact reports.
    """

    @staticmethod
    def _query(pairs, geoms, other_geom):
        contacts = [types.SimpleNamespace(geom1=geom1, geom2=geom2) for geom1, geom2 in pairs]
        holder = types.SimpleNamespace(data=types.SimpleNamespace(ncon=len(contacts), contact=contacts))
        return BaseDinoEnv._contact_geom(holder, geoms, other_geom)

    def test_no_contact_is_none(self):
        assert self._query([], {3, 4}, 0) is None

    def test_contacts_without_the_other_geom_are_none(self):
        assert self._query([(3, 4), (5, 3), (7, 8)], {3, 4}, 0) is None

    def test_contacts_with_the_other_geom_but_not_the_geoms_are_none(self):
        assert self._query([(0, 5), (6, 0)], {3, 4}, 0) is None

    def test_first_matching_contact_wins_from_either_side(self):
        assert self._query([(5, 9), (0, 4), (3, 0)], {3, 4}, 0) == 4
        assert self._query([(5, 9), (3, 0), (0, 4)], {3, 4}, 0) == 3

    def test_a_live_airborne_body_has_no_floor_contact(self):
        env = VelociraptorMongoliensisAnatomicalEnv(reset_noise_scale=0.0)
        try:
            env.reset(seed=0)
            env.data.qpos[2] += 1.0
            mujoco.mj_forward(env.model, env.data)
            assert env._contact_geom(set(range(env.model.ngeom)), env.floor_geom_id) is None
        finally:
            env.close()

    def test_a_live_standing_body_reports_its_first_floor_contact(self):
        env = VelociraptorMongoliensisAnatomicalEnv(reset_noise_scale=0.0)
        try:
            env.reset(seed=0)
            mujoco.mj_forward(env.model, env.data)
            floor = env.floor_geom_id
            pairs = [(int(env.data.contact[i].geom1), int(env.data.contact[i].geom2)) for i in range(env.data.ncon)]
            touching = [geom1 if geom2 == floor else geom2 for geom1, geom2 in pairs if floor in (geom1, geom2)]
            assert touching, "the settled Velociraptor should stand on the floor"
            assert env._contact_geom(set(touching), floor) == touching[0]
            assert env._contact_geom(set(touching), -2) is None
        finally:
            env.close()


class TestFootFloorContactForces:
    """``_foot_floor_contact_forces``: per channel, its geoms' normal force against the floor and nothing else.

    The Compsognathus robot's foot observation since its policy interface r4
    (the target-free revision): its soles collide with each other, and a touch
    sensor counts that force, so a sole resting on the other foot read as
    support.  Here a 1 kg box rests on a 2 kg box on the floor, each box under
    a touch site: the lower box's channel reads the stack's whole weight from
    the floor, the upper box's reads nothing (it touches only the lower box),
    where the touch sensors read the box-on-box force on both.
    """

    XML = """
    <mujoco>
      <option timestep="0.002" cone="elliptic"/>
      <worldbody>
        <geom name="floor" type="plane" size="5 5 0.1"/>
        <body name="lower" pos="0 0 0.05">
          <freejoint/>
          <geom name="lower" type="box" size="0.1 0.1 0.05" mass="2"/>
          <site name="lower_touch" type="box" size="0.11 0.11 0.06"/>
        </body>
        <body name="upper" pos="0 0 0.15">
          <freejoint/>
          <geom name="upper" type="box" size="0.05 0.05 0.05" mass="1"/>
          <site name="upper_touch" type="box" size="0.06 0.06 0.06"/>
        </body>
      </worldbody>
      <sensor>
        <touch name="lower_touch" site="lower_touch"/>
        <touch name="upper_touch" site="upper_touch"/>
      </sensor>
    </mujoco>
    """

    @classmethod
    def _stack(cls, groups):
        model = mujoco.MjModel.from_xml_string(cls.XML)
        data = mujoco.MjData(model)
        holder = types.SimpleNamespace(
            model=model,
            data=data,
            floor_geom_id=model.geom("floor").id,
            _foot_observation_floor_geoms=tuple(tuple(model.geom(name).id for name in group) for group in groups),
        )
        return holder, model, data

    def test_no_channel_groups_is_refused(self):
        holder, _, _ = self._stack([["lower"]])
        holder._foot_observation_floor_geoms = None
        with pytest.raises(ValueError, match="needs _foot_observation_floor_geoms"):
            BaseDinoEnv._foot_floor_contact_forces(holder)

    def test_no_contact_reads_zero_on_every_channel(self):
        holder, _, data = self._stack([["lower"], ["upper"]])
        assert data.ncon == 0
        assert BaseDinoEnv._foot_floor_contact_forces(holder) == (0.0, 0.0)

    def test_a_geom_resting_on_another_reads_nothing(self):
        holder, model, data = self._stack([["lower"], ["upper"]])
        for _ in range(1000):
            mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
        pairs = {
            tuple(sorted((model.geom(int(contact.geom1)).name, model.geom(int(contact.geom2)).name)))
            for contact in data.contact[: data.ncon]
        }
        assert pairs == {("floor", "lower"), ("lower", "upper")}
        weight = -float(model.opt.gravity[2])
        lower, upper = BaseDinoEnv._foot_floor_contact_forces(holder)
        assert upper == 0.0
        assert lower == pytest.approx(3.0 * weight, rel=1e-6)
        lower_touch, upper_touch = data.sensordata
        assert upper_touch == pytest.approx(1.0 * weight, rel=1e-6)
        assert lower_touch == pytest.approx(lower + upper_touch, rel=1e-9)
        # A channel of both geoms reads the floor contacts of either: the stack's weight once.
        both, _, _ = self._stack([["lower", "upper"]])
        both.model, both.data = model, data
        assert BaseDinoEnv._foot_floor_contact_forces(both) == (lower,)


class TestRootTermination:
    """``_root_termination``: the height/tilt(/nosedive) opening every dual species' termination shares.

    The digest harness hashes the order of info keys, so the order is part of the contract: the
    height key, ``tilt_angle``, ``forward_z`` only when a nosedive threshold is given, then
    ``termination_reason`` only on termination.
    """

    @pytest.fixture
    def env(self):
        e = VelociraptorMongoliensisAnatomicalEnv(reset_noise_scale=0.0)
        e.reset(seed=0)
        yield e
        e.close()

    def test_healthy_with_a_threshold_records_height_tilt_then_forward_z(self, env):
        terminated, info = env._root_termination(env.pelvis_id, "pelvis_height", 0.5)
        assert not terminated
        assert list(info) == ["pelvis_height", "tilt_angle", "forward_z"]

    def test_healthy_without_a_threshold_records_no_forward_z(self, env):
        terminated, info = env._root_termination(env.pelvis_id, "some_height")
        assert not terminated
        assert list(info) == ["some_height", "tilt_angle"]

    def test_a_height_failure_ends_before_the_nosedive_check(self, env):
        env.data.qpos[2] = env.healthy_z_range[0] - 0.1
        mujoco.mj_forward(env.model, env.data)
        terminated, info = env._root_termination(env.pelvis_id, "pelvis_height", 0.5)
        assert terminated
        assert info["termination_reason"] == "fallen"
        assert list(info) == ["pelvis_height", "tilt_angle", "termination_reason"]

    @pytest.mark.parametrize(
        "module, class_name, prefix",
        [
            (
                "environments.tyrannosaurus_rex.anatomical.env",
                "TyrannosaurusRexAnatomicalEnv",
                ["pelvis_height", "tilt_angle", "forward_z"],
            ),
            (
                "environments.velociraptor_mongoliensis.anatomical.env",
                "VelociraptorMongoliensisAnatomicalEnv",
                ["pelvis_height", "tilt_angle", "forward_z"],
            ),
            (
                "environments.brachiosaurus_altithorax.anatomical.env",
                "BrachiosaurusAltithoraxAnatomicalEnv",
                ["torso_height", "tilt_angle"],
            ),
            (
                "environments.dibothrosuchus_elaphros.anatomical.env",
                "DibothrosuchusElaphrosAnatomicalEnv",
                ["torso_height", "tilt_angle", "forward_z"],
            ),
        ],
    )
    def test_each_species_termination_opens_with_the_prefix(self, module, class_name, prefix):
        import importlib

        env = getattr(importlib.import_module(module), class_name)(reset_noise_scale=0.0)
        try:
            env.reset(seed=0)
            terminated, info = env._is_terminated()
            assert not terminated, info
            assert list(info)[: len(prefix)] == prefix
            if "forward_z" not in prefix:
                assert "forward_z" not in info
        finally:
            env.close()

    @pytest.mark.parametrize("env_cls", [TyrannosaurusRexAnatomicalEnv, DibothrosuchusElaphrosAnatomicalEnv])
    @pytest.mark.parametrize(
        "offset, reason", [pytest.param(-0.01, "nosedive", id="just_past"), pytest.param(0.01, None, id="just_short")]
    )
    def test_the_nosedive_threshold_is_the_species_knob(self, env_cls, offset, reason):
        """T-Rex and Dibothrosuchus pass ``nosedive_termination_threshold`` to the prefix.

        The digest probes that reach ``nosedive`` end there under the knob and a nearby literal
        alike, so they cannot tell the two apart.  A non-default knob of 0.3 is pinned from
        both sides instead: the root is lifted 0.1 above its settled height (inside
        ``healthy_z_range``) and pitched nose-down about +y to 0.01 past or 0.01 short of
        ``_natural_forward_z - 0.3``; the tilt then stays well inside ``max_tilt_angle``.
        """
        env = env_cls(reset_noise_scale=0.0, nosedive_termination_threshold=0.3)
        try:
            env.reset(seed=0)
            forward_z = env._natural_forward_z - 0.3 + offset
            pitch = math.asin(-forward_z)
            env.data.qpos[2] += 0.1
            env.data.qpos[3:7] = (math.cos(pitch / 2.0), 0.0, math.sin(pitch / 2.0), 0.0)
            env.data.qvel[:] = 0.0
            mujoco.mj_forward(env.model, env.data)
            terminated, info = env._is_terminated()

            assert info["forward_z"] == pytest.approx(forward_z, abs=1e-9)
            assert info["tilt_angle"] < env.max_tilt_angle
            assert info.get("termination_reason") == reason, info
            assert terminated == (reason is not None)
        finally:
            env.close()


class TestCacheHomeKeyframe:
    """``_cache_home_keyframe``: the ``home`` keyframe lookup the trex, velociraptor, brachiosaurus and
    dibothrosuchus ``_cache_ids`` share."""

    _XML = """
    <mujoco>
      <worldbody>
        <body name="b"><joint name="j" type="hinge"/><geom size="0.1"/></body>
      </worldbody>
      <actuator><motor joint="j"/></actuator>
      <keyframe>{keys}</keyframe>
    </mujoco>
    """

    @classmethod
    def _holder(cls, keys):
        return types.SimpleNamespace(model=mujoco.MjModel.from_xml_string(cls._XML.format(keys=keys)))

    def test_a_model_without_home_is_refused_with_the_species_label(self):
        holder = self._holder('<key name="other" ctrl="0.5"/>')
        with pytest.raises(ValueError, match="^Velociraptor model must define a named 'home' keyframe$"):
            BaseDinoEnv._cache_home_keyframe(holder, "Velociraptor")

    def test_home_is_the_reset_keyframe_and_its_controls_are_a_copy(self):
        holder = self._holder('<key name="other" ctrl="0.5"/><key name="home" ctrl="0.25"/>')
        BaseDinoEnv._cache_home_keyframe(holder, "Test")
        assert holder.home_keyframe_id == holder._reset_keyframe_id == 1
        np.testing.assert_array_equal(holder._home_ctrl, [0.25])
        holder._home_ctrl[0] = 9.0
        assert holder.model.key_ctrl[1, 0] == 0.25
        # Re-callable, as the behavior env's model swap requires.
        BaseDinoEnv._cache_home_keyframe(holder, "Test")
        np.testing.assert_array_equal(holder._home_ctrl, [0.25])


#: One hold env per model, every registered plant: the substep foot-force block and the species
#: substep hook live in the shared step loop.
_SUBSTEP_MODELS = model_ids()


@pytest.mark.parametrize("model_id", _SUBSTEP_MODELS, ids=lambda m: f"{m.species}-{m.embodiment}")
def test_the_substep_force_block_and_hook_leave_every_model_bit_identical(model_id):
    """The block is the MIN's own rows, and a hook that reads the state cannot move a trajectory.

    ``BaseDinoEnv.step`` keeps every substep's per-foot force beside the
    running MIN (the compsognathus hold stage's MEAN, impact and airborne terms
    read it) and calls ``_accumulate_substep`` after each substep.  Rolled
    with a hook that reads contacts and forces on every substep, each
    species reproduces the default env's observations, rewards, info and
    state bit for bit, and the block's column minimum is the MIN aggregate.
    """
    from environments.shared.config import load_stage_config
    from environments.shared.species_registry import get_species_config

    env_class = get_species_config(model_id).env_class
    kwargs = load_stage_config(model_id, "hold")["env_kwargs"]
    plain = env_class(**kwargs)
    probed = env_class(**kwargs)
    calls: list[int] = []
    species_hook = probed._accumulate_substep  # the species' own accumulator (compsognathus), chained

    def reading_hook(substep: int) -> None:
        calls.append(substep)
        species_hook(substep)
        probed._foot_contact_forces()
        _ = probed.data.contact.geom.copy(), probed.data.efc_force.copy()

    probed._accumulate_substep = reading_hook
    rng = np.random.default_rng(5)
    plain.reset(seed=11)
    probed.reset(seed=11)
    for _ in range(25):
        action = np.clip(0.2 * rng.standard_normal(plain.action_space.shape), -1.0, 1.0)
        a = plain.step(action)
        b = probed.step(action)
        np.testing.assert_array_equal(a[0], b[0])
        assert a[1:4] == b[1:4]
        assert set(a[4]) == set(b[4]) and all(
            np.array_equal(a[4][key], b[4][key], equal_nan=isinstance(a[4][key], float)) for key in a[4]
        )
        np.testing.assert_array_equal(plain.data.qpos, probed.data.qpos)
        np.testing.assert_array_equal(plain.data.qvel, probed.data.qvel)
        block = plain._substep_foot_force_block()
        assert block.shape == (plain.frame_skip, len(plain._foot_sensor_groups))
        if plain._foot_sensor_groups:
            assert tuple(float(value) for value in block.min(axis=0)) == plain._aggregated_foot_contact_forces()
        if a[2] or a[3]:
            break
    assert calls[: probed.frame_skip] == list(range(probed.frame_skip))
    # A copy: editing it leaves the step's record alone.
    block[:] = -1.0
    assert (plain._substep_foot_force_block() >= 0.0).all()
    # Outside a step the block falls back to the instantaneous read, like the MIN: after a reset, where only
    # the step tag tells the last episode's block from this one's, and after an explicit invalidation.
    plain.reset(seed=12)
    assert plain._substep_foot_force_block().shape == (1, len(plain._foot_sensor_groups))
    np.testing.assert_array_equal(plain._substep_foot_force_block()[0], plain._foot_contact_forces())
    plain.step(np.zeros(plain.action_space.shape))
    plain._invalidate_substep_aggregates()
    np.testing.assert_array_equal(plain._substep_foot_force_block()[0], plain._foot_contact_forces())
    plain.close()
    probed.close()


def _stance_env(model_id):
    from environments.shared.config import load_stage_config
    from environments.shared.species_registry import get_species_config

    return get_species_config(model_id).env_class(**load_stage_config(model_id, "hold")["env_kwargs"])


def _np_isin_first_strike(env, ground_geoms: np.ndarray) -> int | None:
    """The floor-strike scan as it was written with np.isin: the first contact of a ground geom with the floor."""
    pairs = env.data.contact.geom
    if not len(pairs):
        return None
    g1, g2 = pairs[:, 0], pairs[:, 1]
    floor = env.floor_geom_id
    hits = np.flatnonzero(((g2 == floor) & np.isin(g1, ground_geoms)) | ((g1 == floor) & np.isin(g2, ground_geoms)))
    if not hits.size:
        return None
    first = int(hits[0])
    return int(g1[first] if g2[first] == floor else g2[first])


@pytest.mark.parametrize("model_id", _SUBSTEP_MODELS, ids=lambda m: f"{m.species}-{m.embodiment}")
def test_the_ground_geom_table_is_np_isin_on_every_id_a_contact_carries(model_id):
    """``table[g]`` is ``np.isin(g, ground)`` for g in -1 (a flex contact) .. ngeom - 1, whatever the array holds."""
    env = _stance_env(model_id)
    env.reset(seed=0)
    env.step(np.zeros(env.action_space.shape))
    ground = env._ground_geom_array
    assert ground is not None and ground.size  # every model terminates on a ground strike
    ids = np.arange(-1, env.model.ngeom)
    table = env._ground_geom_table(ground)
    assert table.shape == (env.model.ngeom + 1,) and table.dtype == bool
    np.testing.assert_array_equal(table[ids], np.isin(ids, ground))
    assert not table[-1]  # no model lists -1, so a flex contact never reads as a ground geom
    # Ids no contact can carry are left out, as np.isin never matched them; a listed -1 reads the trailing slot.
    odd = np.array([-7, -1, 0, env.model.ngeom - 1, env.model.ngeom, env.model.ngeom + 5], dtype=np.int64)
    np.testing.assert_array_equal(env._ground_geom_table(odd)[ids], np.isin(ids, odd))
    env.close()


def test_the_ground_geom_table_is_cached_per_array_and_model():
    """One table per ground-geom array and model; the array is made read-only, so a write into it raises."""
    env = TyrannosaurusRexAnatomicalEnv()
    env.reset(seed=0)
    env.step(np.zeros(env.action_space.shape))
    ground = env._ground_geom_array
    table = env._ground_geom_table(ground)
    assert env._ground_geom_table(ground) is table
    # The table is keyed on the array object, so an in-place edit raises rather than leaving it stale.
    with pytest.raises(ValueError, match="read-only"):
        ground[0] = ground[0]
    # A new array object (the behavior env's model swap resets the array) builds a new table.
    env._ground_geom_array = None
    env.step(np.zeros(env.action_space.shape))
    assert env._ground_geom_array is not ground
    rebuilt = env._ground_geom_table(env._ground_geom_array)
    assert rebuilt is not table
    np.testing.assert_array_equal(rebuilt, table)
    # So does a new model under the same array.
    model = env.model
    try:
        env.model = mujoco.MjModel.from_xml_path(str(env.MODEL_PATH))
        assert env._ground_geom_table(env._ground_geom_array) is not rebuilt
    finally:
        env.model = model
    env.close()


@pytest.mark.parametrize("clone", ["deepcopy", "pickle-4"])
def test_a_cloned_envs_ground_geom_table_follows_its_own_array(clone):
    """A copy of a stepped env gets the array back writeable; its next step locks it and rebuilds the table from it."""
    env = TyrannosaurusRexAnatomicalEnv()
    env.reset(seed=0)
    env.step(np.zeros(env.action_space.shape))
    copied = copy.deepcopy(env) if clone == "deepcopy" else pickle.loads(pickle.dumps(env, protocol=4))
    ground = copied._ground_geom_array
    assert ground.flags.writeable and copied._ground_geom_lookup[0] is ground  # the copy's cache still names it
    listed = set(ground.tolist())
    ground[0] = next(g for g in range(copied.model.ngeom) if g not in listed and g != copied.floor_geom_id)
    copied.step(np.zeros(copied.action_space.shape))
    ids = np.arange(-1, copied.model.ngeom)
    np.testing.assert_array_equal(copied._ground_geom_lookup[2][ids], np.isin(ids, ground))
    with pytest.raises(ValueError, match="read-only"):
        ground[0] = ground[0]
    copied.close()
    env.close()


@pytest.mark.parametrize("model_id", _SUBSTEP_MODELS, ids=lambda m: f"{m.species}-{m.embodiment}")
def test_the_floor_strike_latch_is_the_np_isin_scans_on_every_model(model_id):
    """Laid on its side, every model strikes the floor, and the step latches the geom the np.isin scan finds first.

    The probe hook runs after each substep's physics, before the step's own
    scan, and computes the np.isin reading of the same contacts; the latch
    keeps the first substep's strike.
    """
    env = _stance_env(model_id)
    env.reset(seed=1)
    ground = np.fromiter(sorted(env._body_ground_geoms), dtype=np.int64)
    readings: list[int | None] = []
    env._substep_probe_hook = lambda: readings.append(_np_isin_first_strike(env, ground))
    # A quarter turn about the spawn heading puts the animal on its side above the floor.
    half = np.pi / 4
    axis = np.append(env._reference_heading_2d, 0.0)
    roll = np.concatenate(([np.cos(half)], np.sin(half) * axis))
    quat = np.empty(4)
    mujoco.mju_mulQuat(quat, roll, env.data.qpos[3:7].copy())
    env.data.qpos[3:7] = quat
    mujoco.mj_forward(env.model, env.data)
    env._invalidate_substep_aggregates()
    struck = 0
    for _ in range(80):  # the tallest models (trex, brachiosaurus, allosaurus) land after 41-56 steps
        readings.clear()
        env.step(np.zeros(env.action_space.shape))
        assert len(readings) == env.frame_skip
        expected = next((geom for geom in readings if geom is not None), None)
        assert env._substep_floor_hit_geom == expected
        struck += expected is not None
    assert struck  # the comparison saw real strikes, not only empty scans
    env.close()

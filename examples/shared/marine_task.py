"""Shared Gymnasium episode accounting for the two experimental control tasks."""

from collections import deque

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces


class MarinePilotEnv(gym.Env):
    """One bounded action per decision toward a signed goal, judged over the episode's final second.

    A subclass names its goal option (``goal_key``) and bound (``goal_limit``), builds its model, and
    implements ``_reset_task``, ``_advance``, ``_measure``, ``_reward``, ``_successful`` and the
    ``scripted_action`` baseline. A subclass whose episodes start from a perturbed state also names that
    perturbation's option (``start_key``) and bound (``start_limit``), and ``_reset_task`` applies
    ``self.start``. Reset draws the goal and then the start uniformly within their bounds from
    ``self.np_random``, even when the options pin them (a pinned value replaces its draw), so a seed fixes the
    whole episode and a pinned goal leaves the seed's start unchanged.
    """

    metadata = {"render_modes": []}
    goal_key: str
    goal_limit: float
    start_key: str | None = None
    start_limit: float = 0.0

    def __init__(self, model: mujoco.MjModel, obs_size: int, decision_dt: float, duration: float):
        self.model = model
        self.data = mujoco.MjData(model)
        self.decision_dt = decision_dt
        self.substeps = round(decision_dt / model.opt.timestep)
        self.max_steps = round(duration / decision_dt)
        self.recent_errors: deque[float] = deque(maxlen=round(1 / decision_dt))
        self.action_space = spaces.Box(-1.0, 1.0, (1,), np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (obs_size,), np.float32)
        self._active = False

    def _option(self, options, key: str, limit: float) -> float:
        # Draw even when the option pins the value, so a seed gives the same start whichever goal is pinned.
        value = self.np_random.uniform(-limit, limit)
        if options and key in options:
            value = float(options[key])
        if not np.isfinite(value) or abs(value) > limit:
            raise ValueError(f"{key} must be finite and within ±{limit}")
        return value

    def scripted_action(self) -> np.ndarray:
        """The hand-written controller's action for the current state: the baseline a policy must match."""
        raise NotImplementedError

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._active = False
        self.steps = 0
        self.action = 0.0
        self.recent_errors.clear()
        keys = [self.goal_key] if self.start_key is None else [self.goal_key, self.start_key]
        if options and set(options) - set(keys):
            raise ValueError(f"Expected only {' and '.join(keys)} in reset options")
        self.goal = self._option(options, self.goal_key, self.goal_limit)
        self.start = 0.0 if self.start_key is None else self._option(options, self.start_key, self.start_limit)
        mujoco.mj_resetData(self.model, self.data)
        self._reset_task()
        self.last_obs, self.last_info, _ = self._measure()
        self._active = True
        return self.last_obs.copy(), {**self.last_info, "physics_failure": False, "is_success": False}

    def step(self, action):
        if not self._active:
            raise gym.error.ResetNeeded("Call reset() before starting a new episode")
        value = np.asarray(action)
        if value.shape != (1,) or not np.isfinite(value).all() or np.abs(value[0]) > 1:
            raise ValueError("Action must be one finite value within [-1, 1]")
        self.action = float(value[0])
        self.steps += 1
        expected_time = self.data.time + self.decision_dt
        self._advance()
        mujoco.mj_forward(self.model, self.data)
        failed = bool(
            self.data.warning.number.any()
            or abs(self.data.time - expected_time) > 1e-8
            or not np.isfinite(self.data.qpos).all()
            or not np.isfinite(self.data.qvel).all()
        )
        if not failed:
            obs, info, error = self._measure()
            failed = not np.isfinite(obs).all()
        if failed:
            self._active = False
            return (
                self.last_obs.copy(),
                -10.0,
                True,
                False,
                {**self.last_info, "physics_failure": True, "is_success": False},
            )

        self.last_obs, self.last_info = obs, info
        self.recent_errors.append(abs(error))
        truncated = self.steps == self.max_steps
        self._active = not truncated
        info["hold_error"] = float(np.mean(self.recent_errors))
        info["is_success"] = bool(truncated and self._successful(info))
        info["physics_failure"] = False
        return obs.copy(), float(self._reward(info)), False, truncated, info.copy()

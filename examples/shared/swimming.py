"""Command-conditioned free swimming for both marine animals. See SWIMMING.md for the screens."""

from collections import deque
from collections.abc import Callable
from math import atan2, cos, degrees, hypot, radians, sin

import gymnasium as gym
import mujoco
import numpy as np

from environments.shared.direction_commands import DirectionCommandConfig, DirectionCommandController
from environments.shared.heading_observation import projected_gravity, world_to_heading
from examples.nanaimoteuthis_haggarti.hold import DECISION_S, DEPTH_M, DRIFT_M, TILT_DEG, _phase, _start, fin_targets
from examples.nanaimoteuthis_haggarti.motion import physics_fault
from examples.nanaimoteuthis_haggarti.physics import AddedMass, load_swimmer

SPECIES = ("nanaimoteuthis_haggarti", "keuppia_levante")
BEHAVIORS = ("hold", "locomote", "follow_direction", "recover")
# The second command slot is now vertical speed for follow_direction. An older
# horizontal policy has the same input width but was never trained on this task.
FOLLOW_COMMAND_SCHEMA = "marine.follow_direction/v2"


def _fin_action(model, data, action, step):
    data.ctrl[:] = fin_targets(action, step)


def _jet_start(data, seed):
    rng = np.random.default_rng(seed)
    # Randomize the whole swimmer's bearing, never the relative angles of its arms by that turn.
    yaw = rng.uniform(-np.pi, np.pi)
    data.qpos[3:7] = (cos(yaw / 2), 0, 0, sin(yaw / 2))
    data.qpos[7:] += rng.uniform(-0.02, 0.02, len(data.qpos) - 7)
    data.qvel[:3] = rng.uniform(-0.002, 0.002, 3)
    data.qvel[3:6] = rng.uniform(-0.01, 0.01, 3)


class SwimmingEnv(gym.Env):
    """Hold station, regain station after a push or swim towards a commanded world bearing.

    Heading is an offset from the initial bearing. In follow_direction, elevation
    is measured above horizontal (positive up) and speed is along the 3D ray.
    The world direction stays fixed even as the animal turns and pitches.
    """

    metadata = {"render_modes": []}
    decision_dt = DECISION_S

    def __init__(
        self,
        species: str,
        behavior: str,
        *,
        timestep_s: float = 0.004,
        on_episode: Callable[[dict], None] | None = None,
        record_forces: bool = False,
    ):
        if species not in SPECIES or behavior not in BEHAVIORS:
            raise ValueError(f"Unknown marine model or behavior: {species}/{behavior}")
        if timestep_s not in (0.004, 0.001):
            raise ValueError("Use the 4 ms operating timestep or the 1 ms reference")
        if record_forces and on_episode is None:
            raise ValueError("Force recording requires an episode recorder")
        self.species, self.behavior = species, behavior
        self.follow = behavior == "follow_direction"
        self.on_episode, self.record_forces = on_episode, record_forces
        self.horizon_s = 120.0 if behavior == "hold" else 40.0
        self.max_steps = round(self.horizon_s / DECISION_S)
        if species == "nanaimoteuthis_haggarti":
            self.model = load_swimmer()
            self.action_names = ("left_flap", "left_pitch", "right_flap", "right_pitch")
            self._apply, self._start = _fin_action, _start
            self.depth, self.drift, self.cruise = DEPTH_M, DRIFT_M, 0.27
        else:
            from examples.keuppia_levante import swim

            self.model = swim.load_swimmer()
            self.action_names = swim.ACTION_NAMES
            self._apply, self._start = swim.apply_action, _jet_start
            self.depth, self.drift, self.cruise = 0.05, 0.2, 0.04

        self.model.opt.timestep = timestep_s
        self.solver = AddedMass(self.model, record_forces=record_forces)
        self.data = mujoco.MjData(self.model)
        self.mantle = self.data.body("mantle")
        self.substeps = round(DECISION_S / timestep_s)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (4,), np.float32)
        # Hinge state, four inertial triples, two phase values, three offsets, three commands.
        size = self.model.nq - 7 + self.model.nv - 6 + 20
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (size,), np.float32)
        self.controller = DirectionCommandController(
            DirectionCommandConfig(
                cruise_speed=self.cruise, speed_scale=self.cruise, yaw_rate_max=0.03, yaw_rate_scale=0.03
            )
        )
        self._active = False

    def _command(self, options):
        # A separate stream gives the same command at either integration step and for either animal.
        rng = np.random.default_rng([self.seed_used, 1])
        sign = -1 if rng.random() < 0.5 else 1
        self.push = sign * mujoco.mj_getTotalmass(self.model) * self.depth * 0.36 if self.behavior == "recover" else 0.0
        if self.behavior in ("hold", "recover"):
            if options:
                raise ValueError("Station keeping always uses the zero command")
            return 0.0, 0.0, 0.0
        allowed = {"target_heading_deg", "target_speed_m_s"}
        if self.follow:
            allowed.add("target_elevation_deg")
        if set(options) - allowed:
            raise ValueError(f"Expected only {', '.join(sorted(allowed))} for {self.behavior}")
        heading = sign * (rng.uniform(5, 12) if self.follow else degrees(rng.uniform(0, 0.1)))
        speed = rng.uniform(0.5, 1.0) * self.cruise
        elevation = 0.0
        if self.follow:
            # Independent of left/right. Keep the original heading and speed draws.
            climb = (-1 if rng.random() < 0.5 else 1) * rng.uniform(5, 12)
            elevation = float(options.get("target_elevation_deg", climb))
            if not -15 <= elevation <= 15:
                raise ValueError("Use an elevation within ±15 degrees")
        elif not options and rng.random() < 0.15:
            return 0.0, 0.0, 0.0
        heading = float(options.get("target_heading_deg", heading))
        speed = float(options.get("target_speed_m_s", speed))
        if not -15 <= heading <= 15 or not 0 <= speed <= self.cruise:
            raise ValueError(f"Use a heading within ±15 degrees and a speed in [0, {self.cruise}] m/s")
        if speed == 0 and (self.follow or options.get("target_heading_deg", 0) != 0):
            raise ValueError("A direction command needs positive speed")
        return heading if speed else 0.0, speed, elevation

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._active = False
        self.seed_used = int(seed) if seed is not None else int(self.np_random.integers(2**32))
        self.turn, self.speed, self.elevation = self._command(options or {})
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key("home").id)
        self._start(self.data, self.seed_used)
        self.solver.forward(self.data)
        self.origin = self.mantle.subtree_com.copy()
        bearing = self._bearing()
        target = bearing + radians(self.turn)
        # Horizontal bearing, its left normal and world up. A climb commands
        # translation, not a particular pitch of the mantle.
        self.axes = np.array([[cos(target), sin(target)], [-sin(target), cos(target)]])
        angle = radians(self.elevation)
        self.direction = np.array([cos(angle) * cos(target), cos(angle) * sin(target), sin(angle)])
        self.horizontal = self.speed * cos(angle)
        self.vertical = self.speed * sin(angle)
        self.controller.reset(np.random.default_rng([self.seed_used, 2]), bearing)
        self.controller.set_target(target, self.horizontal)
        self.steps = 0
        self.path: deque[np.ndarray] = deque(maxlen=round(2.0 / DECISION_S) + 1)
        self.first_failure: str | None = None
        self.first_failure_s: float | None = None
        self.peak_vertical = self.peak_vertical_error = self.peak_tilt = self.peak_drift = 0.0
        self.actions: list[list[float]] = []
        self.samples: list[dict] = []
        self.last_obs, self.last_info = self._measure()
        if self.on_episode is not None:
            self.samples.append(self.last_info.copy())
        self._active = True
        return self.last_obs.copy(), self.last_info.copy()

    def _bearing(self):
        return atan2(self.mantle.xmat[3], self.mantle.xmat[0])

    def _observation(self, command, vertical_error):
        rotation = self.mantle.xmat.reshape(3, 3)
        heading = world_to_heading(rotation)
        offset = heading @ (self.mantle.subtree_com - self.origin)
        acceleration = rotation @ self.data.sensor("mantle_accel").data + self.model.opt.gravity
        phase = _phase(self.steps)
        return np.concatenate(
            (
                self.data.qpos[7:],
                self.data.qvel[6:],
                projected_gravity(rotation),
                self.data.sensor("mantle_gyro").data,
                heading @ self.data.qvel[:3],
                heading @ acceleration,
                [sin(phase), cos(phase), vertical_error, offset[0], offset[1]],
                command,
            )
        ).astype(np.float32)

    def _measure(self):
        t = self.steps * DECISION_S
        state = self.controller.update(t, self._bearing())
        offset = self.mantle.subtree_com - self.origin
        self.path.append(offset)
        # Whole-body translation over a stroke rejects oscillations at the mantle or funnel.
        elapsed = max(1, len(self.path) - 1) * DECISION_S
        velocity = (self.path[-1] - self.path[0]) / elapsed
        horizontal, lateral = map(float, self.axes @ velocity[:2])
        vertical = float(velocity[2])
        speed = float(self.direction @ velocity)
        error = degrees(state.heading_error)
        z = float(offset[2])
        # A successful ascent may cross many station-keeping depth limits.
        # Grade the error against the requested track, never against spawn.
        vertical_error = z - self.vertical * t
        tilt = degrees(np.arccos(np.clip(self.mantle.xmat[8], -1, 1)))
        drift = hypot(*offset[:2])
        self.peak_vertical = max(self.peak_vertical, abs(z))
        self.peak_vertical_error = max(self.peak_vertical_error, abs(vertical_error))
        self.peak_tilt = max(self.peak_tilt, tilt)
        self.peak_drift = max(self.peak_drift, drift)
        violations = {"depth": abs(vertical_error) > self.depth, "tilt": tilt > TILT_DEG}
        if self.speed:
            violations.update(
                heading=abs(error) > 3,
                speed=abs(speed - self.speed) > 0.2 * self.speed,
                lateral=abs(lateral) > 0.2 * self.speed,
            )
            if self.follow:
                # Even the shallowest sampled climb needs sin(5°) ≈ 8.7% of target speed.
                # A 20% tolerance here would give a level swimmer a pass.
                violations["vertical_speed"] = abs(vertical - self.vertical) > 0.05 * self.speed
        else:
            violations["drift"] = drift > self.drift
        # Protect trim even while accelerating. Only recovery allows a temporary excursion.
        scored = t >= 10 if self.speed else not (self.push and 2 < t < 10)
        fall = abs(vertical_error) > 4 * self.depth or tilt > 60
        for reason, missed in violations.items():
            if missed and self.first_failure is None and (scored or fall or self.speed and reason in ("depth", "tilt")):
                self.first_failure, self.first_failure_s = reason, t
        # A shortened diagnostic trial cannot count as a successful full screen.
        if self.first_failure is None and self.steps == self.max_steps and t < self.horizon_s:
            self.first_failure, self.first_failure_s = "incomplete", t
        info = dict(
            seed=self.seed_used,
            time_s=t,
            target_heading_deg=self.turn,
            target_speed_m_s=self.speed,
            heading_error_deg=error,
            speed_m_s=speed,
            lateral_speed_m_s=lateral,
            vertical_m=z,
            tilt_deg=tilt,
            drift_m=drift,
            peak_vertical_m=self.peak_vertical,
            peak_tilt_deg=self.peak_tilt,
            peak_drift_m=self.peak_drift,
            scored=scored,
            within_limits=not any(violations.values()),
            first_failure=self.first_failure,
            first_failure_s=self.first_failure_s,
            physics_failure=False,
            is_success=self.steps == self.max_steps and self.first_failure is None,
        )
        command = state.normalized
        if self.follow:
            # Horizontal lateral targets are always zero. Use that input for
            # world-up speed only on this versioned task, retaining Hold's width.
            command = (command[0], self.vertical / self.cruise, command[2])
            info.update(
                command_schema=FOLLOW_COMMAND_SCHEMA,
                target_elevation_deg=self.elevation,
                target_horizontal_speed_m_s=self.horizontal,
                target_vertical_speed_m_s=self.vertical,
                horizontal_speed_m_s=horizontal,
                vertical_speed_m_s=vertical,
                velocity_error_m_s=hypot(horizontal - self.horizontal, lateral, vertical - self.vertical),
                x_m=float(offset[0]),
                y_m=float(offset[1]),
                target_x_m=float(self.direction[0]) * self.speed * t,
                target_y_m=float(self.direction[1]) * self.speed * t,
                target_vertical_m=self.vertical * t,
                vertical_error_m=vertical_error,
                peak_vertical_error_m=self.peak_vertical_error,
            )
        return self._observation(command, vertical_error), info

    def _advance(self):
        dt = self.model.opt.timestep
        water = np.zeros(3)
        work = 0.0
        # The push lasts exactly one second, with no direct edit to position or velocity.
        applied = self.mantle.xfrc_applied[2]
        if 2 <= self.steps * DECISION_S < 3:
            self.mantle.xfrc_applied[2] += self.push
        try:
            for i in range(self.substeps):
                self.solver.step(self.data)
                t = (self.steps * self.substeps + i + 1) * dt
                fault = physics_fault(self.data, t)
                if fault:
                    return fault, t, {}
                if self.record_forces:
                    water += self.data.qfrc_fluid[:3] + self.solver.acceleration_reaction(self.data)
                    work += float(np.maximum(0, self.data.actuator_force * self.data.actuator_velocity).sum()) * dt
        finally:
            self.mantle.xfrc_applied[2] = applied
        self.solver.forward(self.data)
        forces = {}
        if self.record_forces:
            water /= self.substeps
            forces = dict(
                water_vertical_N=float(water[2]),
                water_forward_N=float(self.direction @ water),
                positive_actuator_work_J=work,
            )
        end = (self.steps + 1) * DECISION_S
        return physics_fault(self.data, end), end, forces

    def _reward(self, info, terminated):
        moving = self.speed > 0
        speed_error = (
            info["velocity_error_m_s"]
            if self.follow
            else hypot(info["speed_m_s"] - self.speed, info["lateral_speed_m_s"])
        )
        depth_error = info.get("vertical_error_m", info["vertical_m"])
        return dict(
            depth=(0.23 if moving else 0.45) / (1 + (2 * depth_error / self.depth) ** 2),
            tilt=(0.16 if moving else 0.30) / (1 + (2 * info["tilt_deg"] / TILT_DEG) ** 2),
            drift=0.0 if moving else 0.15 / (1 + (2 * info["drift_m"] / self.drift) ** 2),
            speed=0.31 / (1 + (speed_error / (0.5 * self.speed)) ** 2) if moving else 0.0,
            heading=0.20 / (1 + (info["heading_error_deg"] / 5) ** 2) if moving else 0.0,
            within_limits=0.1 * info["within_limits"],
            termination=-5.0 * terminated,
        )

    def step(self, action):
        if not self._active:
            raise gym.error.ResetNeeded("Call reset() before starting a swim episode")
        self._apply(self.model, self.data, action, self.steps)
        if self.on_episode is not None:
            self.actions.append(np.asarray(action, dtype=float).tolist())
        fault, t, forces = self._advance()
        self.steps += 1
        if not fault:
            obs, info = self._measure()
            if not np.isfinite(obs).all():
                fault = "nonfinite_observation"
        if fault:
            if self.first_failure is None:
                self.first_failure, self.first_failure_s = fault, t
            info = dict(
                self.last_info,
                physics_failure=True,
                within_limits=False,
                is_success=False,
                first_failure=self.first_failure,
                first_failure_s=self.first_failure_s,
            )
            terms = dict(depth=0.0, tilt=0.0, drift=0.0, speed=0.0, heading=0.0, within_limits=0.0, termination=-10.0)
            terminated = True
        else:
            self.last_obs, self.last_info = obs, info
            if self.on_episode is not None:
                self.samples.append({**info, **forces})
            terminated = abs(info.get("vertical_error_m", info["vertical_m"])) > 4 * self.depth or info["tilt_deg"] > 60
            terms = self._reward(info, terminated)
        info["reward_terms"] = terms
        truncated = not terminated and self.steps == self.max_steps
        self._active = not (terminated or truncated)
        if not self._active and self.on_episode is not None:
            self.on_episode(
                dict(
                    **info,
                    species=self.species,
                    behavior=self.behavior,
                    actions=self.actions,
                    samples=self.samples,
                    action_names=list(self.action_names),
                    timestep_s=float(self.model.opt.timestep),
                    decision_s=DECISION_S,
                    passed=info["is_success"],
                    terminated=terminated,
                    truncated=truncated,
                    duration_s=info["time_s"],
                    horizon_s=self.horizon_s,
                    max_steps=self.max_steps,
                    push_vertical_N=self.push,
                    record_forces=self.record_forces,
                )
            )
        return self.last_obs.copy(), sum(terms.values()), terminated, truncated, info.copy()

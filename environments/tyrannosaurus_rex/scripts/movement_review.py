"""Compare action scripts or evaluate a saved policy on the T. rex Locomote task. Print diagnostic measurements only.

All dynamics, including braking, are ordinary Gym steps. To compare requests on *identical*
trajectories we change only the command and rescore the tracking term for moving episodes.
The scripts are blind to the policy observation and the other heading-dependent weights are zero.
The separate transition episodes use live set_direction calls with no state or window resets.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from contextlib import ExitStack

import numpy as np

from environments.shared.config import build_env
from environments.shared.curriculum.command_tracking_gate import (
    DWELL_S,
    SPEED_SETTLE_S,
    STAND_SETTLE_S,
    speed_along_heading,
)
from environments.shared.direction_commands import (
    TRACKING_WINDOW_CHANNELS,
    DirectionCommandController,
    TrackingWindow,
    gaussian_tracking_reward,
    tracking_window_sample,
    tracking_window_steps,
    windowed_tracking_metrics,
    wrap_angle,
)
from environments.shared.gait.events import down_mask
from environments.shared.gait.morphology import Morphology
from environments.shared.gait.recorder import SubstepContactRecorder
from environments.shared.model_id import ModelId
from environments.shared.plant_contract import current_plant_identity
from environments.shared.policy_loading import load_sb3_checkpoint
from environments.shared.scripts import walk_stop_walk
from environments.shared.task_fingerprint import stage_task_fingerprint, validate_model_task
from environments.tyrannosaurus_rex.base_env import progress_quality
from environments.tyrannosaurus_rex.scripts.reference_walk import ReferenceWalk

MODEL = ModelId("tyrannosaurus_rex", "anatomical")
SPEED = round(ReferenceWalk.stride / ReferenceWalk.period, 3)
BRAKE_S = ReferenceWalk.settle + ReferenceWalk.start + 3 * ReferenceWalk.period
RESTART_S = 6.40
LATE_RESTART_S = 6.60
PERTURB_S = 3.0


class _Brake(ReferenceWalk):
    """At the end of three strides, shorten the next steps and finish in double support."""

    braking = False
    duration = 0.85  # strides

    def _speed(self, cycles):
        if not self.braking:
            return super()._speed(cycles)
        return self.stride / self.period * np.clip(1 - (cycles - 3) / self.duration, 0, 1)

    def _distance(self, cycles):
        if not self.braking:
            return super()._distance(cycles)
        # Integrate the linear slowdown for root and landing targets. Leave previous landings alone.
        elapsed = np.clip(cycles - 3, 0, self.duration)
        new = super()._distance(3) + self.stride * elapsed * (1 - 0.5 * elapsed / self.duration)
        return np.where(cycles < 3, super()._distance(cycles), new)

    def _targets(self, time):
        if not self.braking:
            return super()._targets(time)
        phase = (time - self.start) / self.period - 3
        blend = np.clip((1.05 - phase) / 0.55, 0, 1)
        self.lateral_sway = ReferenceWalk.lateral_sway * blend
        self.rocker_radius = ReferenceWalk.rocker_radius * blend
        targets = super()._targets(min(time, self.start + 4.075 * self.period))
        self.sole_pitch *= blend
        return targets


class _Restart(ReferenceWalk):
    """The braked animal is already crouching, so skip the initial lowering and settle."""

    settle = 0.0

    def _targets(self, time):
        feet, root, velocity, lateral, active = super()._targets(time)
        root[2] = self.key.qpos[2] - self.walking_crouch
        return feet, root, velocity, lateral, active


class _Reverse(ReferenceWalk):
    stride = -0.30

    def _foot_pitch(self, phase, cycles):
        return np.zeros_like(phase)


class _Slide(ReferenceWalk):
    """Scrub the planted targets fore and aft by 7 cm at 5 Hz."""

    def _targets(self, time):
        feet, root, velocity, lateral, active = super()._targets(time)
        elapsed = time + self.settle - PERTURB_S
        if elapsed >= 0:
            feet[:, 0] += 0.07 * np.sin(2 * np.pi * 5 * elapsed)
        return feet, root, velocity, lateral, active


def roll(env, seed, control, *, speed=SPEED, heading=0.0, restart_s=None, predict=None):
    """Roll once. An abrupt release and a stride-aware brake are separate controls."""
    if control not in {"zero", "reference", "scaled", "slide", "reverse", "hop", "brake", "release", "policy"}:
        raise ValueError(f"Unknown control: {control}")
    if (predict is not None) != (control == "policy"):
        raise ValueError("Only policy mode takes a predictor")
    env.reset(seed=seed)
    obs = env.set_direction(heading, speed)
    walker = {"brake": _Brake, "slide": _Slide, "reverse": _Reverse}.get(control, ReferenceWalk)(env)
    if control == "scaled":
        walker.stride = speed * walker.period
    knees = [env.model.actuator(f"{side}_knee_act").id for side in ("r", "l")]
    stop = round(BRAKE_S / env.dt)
    restart = round(restart_s / env.dt) if restart_s is not None else None
    recorder = SubstepContactRecorder(env, Morphology.from_env(env, MODEL)).record_slip()
    rows = []
    with recorder:
        for step in range(env.max_episode_steps):
            if restart is not None and step == stop:
                obs = env.set_direction(heading, 0.0)
                if isinstance(walker, _Brake):
                    walker.braking = True
            if step == restart:
                obs = env.set_direction(heading, speed)
                if control in ("brake", "release"):
                    walker = _Restart(env) if control == "brake" else ReferenceWalk(env)
            if predict is not None:
                action = predict(obs)
            elif control == "zero" or (restart is not None and control == "release" and stop <= step < restart):
                action = np.zeros(env.model.nu)
            else:
                action = walker.action(env.data, env.dt)
            if control == "hop" and step * env.dt >= PERTURB_S:
                action[knees] += 0.4 * np.sin(2 * np.pi * 5 * step * env.dt)
                action = np.clip(action, -1, 1)
            obs, reward, terminated, truncated, info = env.step(action)
            recorder.end_step(action, reward)
            rows.append(info)
            if terminated or truncated:
                break
        trace = recorder.end_episode(
            terminated=terminated, truncated=truncated, termination_reason=info.get("termination_reason", "")
        )
    return trace, rows


def tracking_reward(velocity_error, yaw_rate_error, command_speed, parameters, fraction):
    """Reprice one sample without touching live state. A stop uses only its instantaneous errors."""
    yaw_sigma = parameters["yaw_rate_sigma"]
    weight = parameters["weight"]
    gaussian = weight * gaussian_tracking_reward(
        velocity_error, yaw_rate_error, velocity_sigma=parameters["velocity_sigma"], yaw_rate_sigma=yaw_sigma
    )
    if not fraction or command_speed <= 0:
        return gaussian
    progress = weight * progress_quality(velocity_error, yaw_rate_error, command_speed, yaw_sigma)
    return gaussian + fraction * (progress - gaussian)


def score(env, trial, trace, rows, request=None):
    """Score another moving (heading, speed) or keep the original live requests, including stops."""
    command = DirectionCommandController(env.command_config)
    command.reset(np.random.default_rng(0), 0.0)
    if request is not None:
        if any(
            (env.forward_vel_weight, env.backward_vel_penalty_weight, env.heading_weight, env.lateral_penalty_weight)
        ):
            raise ValueError("The moving reward has additional heading terms. Roll every request directly.")
        command.set_target(*request)
    window = TrackingWindow(tracking_window_steps(env.command_config.tracking_window_s, env.dt))
    heading = 0.0  # the committed +x spawn
    base_parameters = env.command_config.tracking_parameters()
    trial_parameters = trial.command_config.tracking_parameters()
    scores = []
    for step, row in enumerate(rows):
        if request is not None:
            if not row["tracking_heading_active"] or request[1] <= 0:
                raise ValueError("Only rescore moving requests, never the stand block")
            state = command.update(step * env.dt, heading)
            row = {
                **row,
                **state.as_info(),
                "actual_heading": row["actual_heading"],
                "tracking_error_heading": abs(wrap_angle(request[0] - row["actual_heading"])),
            }
        heading = row["actual_heading"]
        means = window.push(tracking_window_sample(row))
        metrics = windowed_tracking_metrics(row, means, **env.tracking_tolerances)
        speed = means[TRACKING_WINDOW_CHANNELS.index("command_v_x")] if row["tracking_heading_active"] else 0.0
        errors = (metrics["tracking_error_v"], metrics["tracking_error_yaw"], speed)
        tracking = tracking_reward(*errors, base_parameters, env.tracking_progress_fraction)
        if request is None and abs(tracking - row["reward_tracking"]) > 1e-10:
            raise RuntimeError("Tracking replay diverged from the simulator")
        other = trace.reward[step] - row["reward_tracking"]
        scores.append(
            (
                other + tracking,
                other + tracking_reward(*errors, trial_parameters, trial.tracking_progress_fraction),
                tracking,
                speed_along_heading(row),
                metrics["tracking_in_tolerance"],
            )
        )
    return np.array(scores)


def summarize(trace, scores, speed, *, start=0.0, end=None, settle=None):
    """Measure a command event, separating acquisition from the fixed post-settle window."""
    dt = trace.dt
    lo, hi = round(start / dt), min(trace.length, round(end / dt)) if end else trace.length
    if settle is None:
        settle = SPEED_SETTLE_S if speed else STAND_SETTLE_S
    late = lo + round(settle / dt)
    base, trial, tracking, along, flags = scores.T
    dwell = round(DWELL_S / dt)
    acquired = np.flatnonzero(np.convolve(flags[lo:hi], np.ones(dwell), "valid") == dwell) if hi - lo >= dwell else []
    result = dict(
        steps=hi - lo,
        fall=trace.termination_reason if hi == trace.length and trace.terminated else "",
        return_base=base[lo:hi].sum(),
        return_trial=trial[lo:hi].sum(),
        initial_base=base[lo : min(late, hi)].mean() if lo < min(late, hi) else None,
        initial_trial=trial[lo : min(late, hi)].mean() if lo < min(late, hi) else None,
        acquire_s=(acquired[0] + 1) * dt if len(acquired) else None,
    )
    if late >= hi:
        return {
            **result,
            **dict.fromkeys(
                (
                    "tracking",
                    "in_tolerance",
                    "speed_ratio",
                    "displacement_m",
                    "bilateral",
                    "flight",
                    "slip_mps",
                    "peak_bw",
                )
            ),
        }
    window = slice(late, hi)
    down = down_mask(trace.leg_down_frac[window])
    before = trace.root_pos[late - 1, :2] if late else trace.spawn_root_pos[:2]
    result.update(
        tracking=tracking[window].mean(),
        in_tolerance=flags[window].mean(),
        speed_ratio=along[window].mean() / speed if speed else None,
        displacement_m=np.linalg.norm(trace.root_pos[hi - 1, :2] - before),
        bilateral=down.all(axis=1).mean(),
        flight=(~down.any(axis=1)).mean(),
        slip_mps=np.nanmean(trace.leg_slip_speed[window]),
        peak_bw=trace.total_floor_max[window].max() / trace.body_weight_n,
    )
    return result


def measurements(env, trial, seed):
    """Each section reuses exactly the same reset seed and noise scale."""
    cmd = env.command_config
    fractions = (cmd.cruise_ramp_start_fraction, (1 + cmd.cruise_ramp_start_fraction) / 2, 1.0)
    speeds = sorted({v for f in fractions for v in cmd.ramped(f).speed_range} | {SPEED, np.mean(cmd.speed_range)})
    for control in ("zero", "reference", "scaled", "reverse", "slide", "hop"):
        for target in speeds if control == "scaled" else [SPEED]:
            trace, rows = roll(env, seed, control, speed=target)
            live = score(env, trial, trace, rows)
            for v in speeds if control in ("zero", "reference") else [target]:
                for h in (
                    (0.0, -cmd.initial_heading_offset_max, cmd.initial_heading_offset_max)
                    if control in ("zero", "reference")
                    else (0.0,)
                ):
                    scores = live if v == target and h == 0 else score(env, trial, trace, rows, (h, v))
                    yield dict(control=control, event="cruise", speed=v, heading=h, **summarize(trace, scores, v))
            if control in ("reference", "slide", "hop"):
                yield dict(
                    control=control,
                    event="after_3s",
                    speed=target,
                    heading=0.0,
                    **summarize(trace, live, target, start=PERTURB_S, settle=0.0),
                )
    yield from transitions(env, trial, seed, RESTART_S)


def transitions(env, trial, seed, restart_s, predict=None):
    """Measure a fixed stop and restart schedule with the same controls on each start."""
    for control in ("policy",) if predict is not None else ("zero", "reference", "release", "brake"):
        trace, rows = roll(env, seed, control, restart_s=restart_s, predict=predict)
        scores = score(env, trial, trace, rows)
        for name, start, end, v in (
            ("start", 0.0, BRAKE_S, SPEED),
            ("stop", BRAKE_S, restart_s, 0.0),
            ("restart", restart_s, None, SPEED),
        ):
            if start >= trace.length * env.dt:
                break
            yield dict(
                control=control, event=name, speed=v, heading=0.0, **summarize(trace, scores, v, start=start, end=end)
            )


def replay_deadlines(env, seed, trace):
    """Judge the later brake trace with the shared event deadlines, including late and missed phases."""
    actions = iter(trace.action)
    return walk_stop_walk.run(
        env,
        seed,
        SPEED,
        "switch",
        None,
        model=MODEL,
        phases=walk_stop_walk.phase_schedule(BRAKE_S, LATE_RESTART_S),
        controller=lambda *_: actions.__next__,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--later-restart",
        action="store_true",
        help="Repeat just the transitions on fresh starts, restarting after another 0.2 s.",
    )
    parser.add_argument(
        "--checkpoint",
        help="Instead of scripts, run a stock Locomote checkpoint with its matching normalization sidecar.",
    )
    parser.add_argument(
        "--deadlines",
        action="store_true",
        help="Print JSON with the shared phase deadlines for the 6.60 s restart brake script.",
    )
    args = parser.parse_args()
    if args.deadlines and args.checkpoint:
        parser.error("--deadlines replays the brake script only")
    first_seed = 91021 if args.later_restart or args.deadlines else 91011
    with ExitStack() as stack:
        env = stack.enter_context(build_env(MODEL, "locomote"))
        noise = env.reset_noise_scale
        if args.deadlines:
            results = []
            for seed in range(first_seed, first_seed + 4):
                env.reset_noise_scale = 0.0 if seed == first_seed else noise
                trace, _ = roll(env, seed, "brake", restart_s=LATE_RESTART_S)
                results.append(dict(noise=env.reset_noise_scale, **replay_deadlines(env, seed, trace)))
            print(json.dumps(results, indent=2, allow_nan=False))
            return
        trial = stack.enter_context(build_env(MODEL, "locomote", tracking_progress_fraction=0.25))
        if args.checkpoint:
            identity = current_plant_identity(MODEL)
            actor, stats, _ = load_sb3_checkpoint(
                args.checkpoint, None, lambda: build_env(MODEL, "locomote"), plant_identity=identity
            )
            stack.callback(stats.close)
            validate_model_task(
                actor, stage_task_fingerprint(MODEL, "locomote", plant_identity=identity), mode="resume_same_stage"
            )

            def predict(obs):
                return actor.predict(stats.normalize_obs(obs), deterministic=True)[0]

        writer = None
        for seed in range(first_seed, first_seed + 4):
            env.reset_noise_scale = 0.0 if seed == first_seed else noise
            if args.checkpoint or args.later_restart:
                restart = LATE_RESTART_S if args.later_restart else RESTART_S
                records = transitions(env, trial, seed, restart, predict if args.checkpoint else None)
            else:
                records = measurements(env, trial, seed)
            for row in records:
                entry = dict(seed=seed, noise=env.reset_noise_scale, **row)
                if writer is None:
                    writer = csv.DictWriter(sys.stdout, fieldnames=list(entry), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(
                    {key: round(float(val), 8) if isinstance(val, float) else val for key, val in entry.items()}
                )


if __name__ == "__main__":
    main()

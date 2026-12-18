"""Run the Allosaurus scripted locomote controls, outside the certification pipeline.

    python -m environments.allosaurus_fragilis.scripts.review_walk --output /tmp/walk

The default runs all three cases. Only the matched case narrows the commands.
ReferenceWalk uses privileged simulator state and cannot steer to an offset.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from environments.allosaurus_fragilis.scripts.reference_walk import PERIOD, START, ReferenceWalk
from environments.shared import species_registry
from environments.shared.behavior_evaluation import settling_allowance_s
from environments.shared.command_tracking_panel import roll_command_panel, zero_action_predict
from environments.shared.config import load_stage_config
from environments.shared.curriculum.command_tracking_gate import (
    CRUISE_FAMILY,
    STAND_CRITERIA,
    evaluate_command_tracking_gate,
    sample_in_tolerance,
    summarize_command_panel,
    thresholds_from_curriculum,
)
from environments.shared.direction_commands import (
    TRACKING_WINDOW_CHANNELS,
    TrackingWindow,
    tracking_window_sample,
    tracking_window_steps,
)
from environments.shared.file_io import atomic_write_json
from environments.shared.model_id import ModelId
from environments.shared.scripts.walk_stop_walk import first_dwell_step

MODEL = ModelId("allosaurus_fragilis", "anatomical")
CASES = ("configured", "matched", "zero")


def _stage(case):
    stage = load_stage_config(MODEL, "locomote")
    if case == "matched":
        kwargs = stage["env_kwargs"]
        kwargs["command_config"] = replace(
            kwargs["command_config"], speed_range=(0.345, 0.345), initial_heading_offset_max=0.0
        )
    return stage


def roll_scripted(stage, factory, *, plan=None, keep_steps=False):
    """Bind factory(env).action(data) to the panel, rebuilding it at each reset."""
    # As in test_locomotion_walk, capture the runner's own env for the inverse
    # dynamics controller. Scope this binding to a single, serial diagnostic.
    env_class = species_registry.env_class(MODEL)

    class Script:
        def build(self, **kwargs):
            self.env = env_class(**kwargs)
            return self.env

        def reset(self):
            self.walk = factory(self.env)

        def __call__(self, obs):
            return self.walk.action(self.env.data)

    script = Script()
    with patch.object(species_registry, "env_class", return_value=script.build):
        return roll_command_panel(MODEL, stage, predict=script, plan=plan, keep_steps=keep_steps)


def _reference(env):
    return ReferenceWalk(env.model, env.data, walking=bool(np.any(env._command)))


def original_stand_thresholds(thresholds):
    """The original stand classifier, for paired comparisons only."""
    return replace(thresholds, **{key: None for key, _, _ in STAND_CRITERIA})


def _roll(stage, case):
    if case == "zero":
        return roll_command_panel(MODEL, stage, predict=zero_action_predict(10), keep_steps=True)
    return roll_scripted(stage, _reference, keep_steps=True)


def _startup(episode, rows):
    """Separate initial velocity, heading and yaw errors behind ``heading_settle``.

    Samples are timestamped at step end. The gate compares the *start* of
    the first good step of a one-second dwell against the deadline.
    """
    dt, measurement = episode.dt, episode.measurement
    deadline = settling_allowance_s(
        episode.initial_heading_error_rad, measurement.yaw_rate_max, measurement.tracking_window_s
    )
    tolerance = measurement.tolerance("velocity_tolerance")
    series = {
        name: np.array([row[name] for row in rows])
        for name in (
            "time_s",
            "command_v_x",
            "actual_v_x",
            "actual_v_y",
            "heading_error_rad",
            "tracking_error_v",
            "tracking_error_yaw",
        )
    }
    t = series["time_s"]
    vx = series["actual_v_x"]
    n = tracking_window_steps(measurement.tracking_window_s, dt)
    stride = round(PERIOD / dt)
    flags = np.array([sample_in_tolerance(row, measurement) for row in rows])
    total = np.r_[0, np.cumsum(vx)]
    window = TrackingWindow(max(n, 1))
    forward = TRACKING_WINDOW_CHANNELS.index("actual_v_x")
    series["trailing_v_x"] = np.array([window.push(tracking_window_sample(row))[forward] for row in rows])
    series["in_tolerance"] = flags

    def first(mask, offset=0.0):
        indices = np.flatnonzero(mask)
        return float(t[indices[0]] + offset) if indices.size else None

    # A centred one-stride mean is for attribution only. It uses future
    # samples and must never be passed to the online reward or the gate.
    centred = (total[stride:] - total[:-stride]) / stride
    acquired = first_dwell_step(flags, dt)
    timing = {
        "seed": episode.seed,
        "deadline_s": deadline,
        "centred_stride_in_band_s": first(np.abs(centred - episode.desired_speed) <= tolerance, (stride - 1) * dt / 2),
        "trailing_forward_in_band_s": first(np.abs(series["trailing_v_x"] - episode.desired_speed) <= tolerance),
        "first_good_sample_s": first(flags),
        "first_dwell_start_s": float(t[acquired] - dt) if acquired is not None else None,
        "peak_heading_error_rad": float(np.max(np.abs(series["heading_error_rad"]))),
        "peak_yaw_rate_error_rad_s": float(np.max(series["tracking_error_yaw"])),
        "velocity_error_at_deadline_mps": next(
            (r["tracking_error_v"] for r in rows if r["time_s"] + 1e-9 >= deadline), None
        ),
    }
    return timing, series


def _plot(path, episode, timing, series):
    from matplotlib.figure import Figure

    figure = Figure(figsize=(9, 5), layout="constrained")
    speed, heading = figure.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": (2, 1)})
    figure.suptitle(f"Allosaurus · matched straight reference · seed {episode.seed}")
    t = series["time_s"]
    m = episode.measurement
    v, tol = episode.desired_speed, m.tolerance("velocity_tolerance")
    speed.axhspan(v - tol, v + tol, color="#d7eee3", label="Forward tolerance band")
    speed.plot(t, series["command_v_x"], color="#08735b", label="Command")
    speed.plot(t, series["actual_v_x"], color="#6c9bcc", label="Actual")
    speed.plot(t, series["trailing_v_x"], color="#173b62", label=f"{m.tracking_window_s:g} s trailing mean")
    speed.set_ylabel("Forward velocity (m/s)")
    heading.plot(t, np.degrees(series["heading_error_rad"]), color="#173b62")
    heading.set(xlim=(0, 5), xlabel="Seconds since reset", ylabel="Heading error (°)")
    for ax in (speed, heading):
        ax.axvline(START, color="#827959", ls=":", label="Stride start")
        ax.axvline(timing["deadline_s"], color="#ac392b", ls="--", label=f"Deadline {timing['deadline_s']:.2f} s")
        ax.grid(axis="y", alpha=0.2)
    speed.legend(ncol=3, loc="lower right", fontsize=9)
    figure.savefig(path, dpi=150)


def _write(output, stage, case, panel, *, compare_original_stand=False):
    command = stage["env_kwargs"]["command_config"]
    thresholds = thresholds_from_curriculum(stage["curriculum_kwargs"])
    result = evaluate_command_tracking_gate(panel.episodes, thresholds, command_config=command)
    report = {
        "control": case,
        "command": asdict(command),
        "curriculum": stage["curriculum_kwargs"],
        "plan": panel.plan.as_dict(),
        "gate": result.as_dict(),
        "reasons": result.episode_reasons,
        "summary": summarize_command_panel(panel.episodes, thresholds=thresholds),
        "episodes": [episode.as_dict() for episode in panel.episodes],
        "course_events_s": [[r["time_s"] for r in rows if r["course_complete"]] for rows in panel.steps],
    }
    if compare_original_stand:
        # Report the original classifier on identical episodes. Leave the
        # active gate, trajectories, thresholds and stage files untouched.
        report["original_stand_comparison"] = evaluate_command_tracking_gate(
            panel.episodes, original_stand_thresholds(thresholds), command_config=command
        ).as_dict()
    if case == "matched":
        startup = []
        for episode, rows in zip(panel.episodes, panel.steps, strict=True):
            if episode.family == CRUISE_FAMILY:
                timing, series = _startup(episode, rows)
                if not startup:
                    with (output / "startup.csv").open("w", newline="") as file:
                        writer = csv.writer(file)
                        writer.writerow(series)
                        writer.writerows(zip(*series.values(), strict=True))
                    _plot(output / "startup.png", episode, timing, series)
                startup.append(timing)
        report["startup"] = startup
    atomic_write_json(output / f"{case}.json", report, allow_nan=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument(
        "--compare-original-stand",
        action="store_true",
        help="Also score the same episodes before optional stand checks",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for case in (args.case,) if args.case else CASES:
        stage = _stage(case)
        _write(args.output, stage, case, _roll(stage, case), compare_original_stand=args.compare_original_stand)


if __name__ == "__main__":
    main()

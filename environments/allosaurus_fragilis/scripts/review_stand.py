"""Probe Locomote's stand classifier with scripted movements on matched noisy resets.

Run from the repository root with
`python -m environments.allosaurus_fragilis.scripts.review_stand > stands.jsonl`.
Each output line includes the complete, replayable CommandTrackingEpisode.
This stand-only experiment cannot certify a policy.
"""

from __future__ import annotations

import json
from itertools import islice

import numpy as np

from environments.allosaurus_fragilis.scripts.reference_walk import ReferenceWalk, _smoothstep
from environments.allosaurus_fragilis.scripts.review_walk import MODEL, original_stand_thresholds, roll_scripted
from environments.shared.command_tracking_panel import CommandPanelPlan, reset_command_family
from environments.shared.config import load_stage_config
from environments.shared.curriculum.command_tracking_gate import (
    STAND_FAMILY,
    WALK_PROFILE,
    classify_stand_episode,
    thresholds_from_curriculum,
)

# A single adjustment per foot and a response to a push are positive
# controls. "boundary" probes four deliberate steps under one pad radius.
CASES = {
    "push": {},
    "correction": dict(interval=3, pairs=1),
    "creep": dict(interval=3, pairs=2, stride=0.06),
    "intermittent": dict(interval=5),
    "march": dict(interval=3),
    "boundary": dict(interval=3, pairs=2, stride=0.03),
}
SPLITS = {"calibration": (51000, 3), "test": (61000, 10)}


class PushedBalance(ReferenceWalk):
    """Apply a brief horizontal force while the unmodified controller balances."""

    def action(self, data):
        elapsed = round(data.time - self.start, 6)
        force = 0.05 * self.mass * abs(self.model.opt.gravity[2]) if 4 <= elapsed < 4.12 else 0.0
        data.xfrc_applied[self.pelvis, :3] = force * self.course[0]
        return super().action(data)


class FootShifts(ReferenceWalk):
    """Change only foot targets and load transfer in the balance controller."""

    def __init__(self, env, *, interval, pairs=None, stride=0.0, duration=0.13):
        self.interval = interval
        self.period = 2 * interval
        self.pairs = pairs
        self.stride = stride
        self.duration = duration
        super().__init__(env.model, env.data, walking=False)

    def _foot_path(self, time):
        # Start after the settle and dwell. Transfer weight over 150 ms
        # on each side of a swing with a 25 mm peak target height.
        starts = time[..., None] - 2.5 - np.array([0, self.interval])
        if self.pairs is not None:
            starts = np.minimum(starts, self.pairs * self.period - 0.5)
        cycles = np.floor((starts + 0.15) / self.period)
        phase = starts - cycles * self.period
        swing = np.clip(phase / self.duration, 0, 1)
        shift = _smoothstep((phase + 0.15) / 0.15) - _smoothstep((phase - self.duration) / 0.15)
        shares = 0.5 * (1 - shift + shift[..., ::-1])
        feet = np.broadcast_to(self.home, phase.shape + (3,)).copy()
        progress = self.stride * np.maximum(0, cycles + _smoothstep(swing))
        feet += progress[..., None] * self.course[0]
        feet[..., 2] += 0.025 * 16 * (swing * (1 - swing)) ** 2
        return feet, shares, swing

    def _targets(self, time):
        # The reference recycles one second of its preview after 15 s.
        # Repeating in-place shifts need a full right/left cycle instead.
        if time >= 15 and self.pairs is None:
            time -= int((time - 5) / self.period) * self.period
        return super()._targets(time)


def stand_seeds(command, start, size):
    """Take the first natural stand draws in this split, without changing the command stream."""
    draws = (seed for seed in range(start, start + 1000) if reset_command_family(command, seed) == STAND_FAMILY)
    seeds = tuple(islice(draws, size))
    if len(seeds) < size:
        raise ValueError("insufficient natural stand draws in this split")
    return seeds


def probe(stage, seed, case):
    plan = CommandPanelPlan(WALK_PROFILE, seed, (seed,), (STAND_FAMILY,), 1)

    def controller(env):
        if case == "push":
            return PushedBalance(env.model, env.data, walking=False)
        return FootShifts(env, **CASES[case])

    rollout = roll_scripted(stage, controller, plan=plan)
    return rollout.episodes[0]


def score(episode, thresholds):
    """Isolate the optional stand limits by judging the same trajectory twice."""
    if episode.family != STAND_FAMILY:
        raise ValueError("a stand episode is required")
    original = original_stand_thresholds(thresholds)
    return {
        "original_failures": classify_stand_episode(episode, original),
        "configured_failures": classify_stand_episode(episode, thresholds),
    }


def main():
    stage = load_stage_config(MODEL, "locomote")
    thresholds = thresholds_from_curriculum(stage["curriculum_kwargs"])
    for split, (start, size) in SPLITS.items():
        for seed in stand_seeds(stage["env_kwargs"]["command_config"], start, size):
            for case in CASES:
                episode = probe(stage, seed, case)
                row = {"split": split, "case": case, "episode": episode.as_dict(), **score(episode, thresholds)}
                print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

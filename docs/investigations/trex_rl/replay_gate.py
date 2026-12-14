"""Replay six command_panel/v2 records from 64e46dac, including one intentionally short cruise family.

Run from the repository root with the project installed. The default reads the fixture.
To regenerate the fixture independently, use the original sources ahead of the editable install.

    python docs/investigations/trex_rl/replay_gate.py
    old=$(mktemp -d)
    git archive 64e46dac configs environments pyproject.toml | tar -x -C "$old"
    PYTHONPATH="$old" python docs/investigations/trex_rl/replay_gate.py --record > "$old/replay.json"
    diff docs/investigations/trex_rl/replay.json "$old/replay.json"

The challenge scripts supply only the actions. The checkout named by PYTHONPATH supplies
the plant, config, command sampler, recorder, reducer and judge. No learned policy enters.
"""

import argparse
import json
import runpy
from dataclasses import replace
from pathlib import Path

from environments.shared.command_tracking_panel import plan_command_panel, roll_command_panel
from environments.shared.config import load_stage_config
from environments.shared.curriculum.command_tracking_gate import (
    CommandTrackingEpisode,
    WalkThresholds,
    evaluate_command_tracking_gate,
    reason_key,
    thresholds_from_curriculum,
)
from environments.shared.curriculum.gate_schema import gate_config_sha256, gate_config_view
from environments.shared.model_id import ModelId
from environments.shared.species_registry import env_class

MODEL = ModelId("tyrannosaurus_rex", "anatomical")
SOURCE_GATE = "sha256:21c9a5fd67484881b656c8e1a8d178496cd5e90f656411f13f72c8c177782b74"


def score(rows, curriculum, command):
    result = evaluate_command_tracking_gate(rows, thresholds_from_curriculum(curriculum), command_config=command)
    return {
        "gate_sha256": gate_config_sha256(gate_config_view(curriculum)),
        "result": result.as_dict(),
        "reasons": [list(reasons) for reasons in result.episode_reasons],
    }


def record(stage, curriculum, command):
    if gate_config_sha256(gate_config_view(curriculum)) != SOURCE_GATE:
        raise ValueError("Use the recorded revision to generate the original evidence")
    thresholds = thresholds_from_curriculum(curriculum)
    assert isinstance(thresholds, WalkThresholds)
    plan = plan_command_panel(replace(thresholds, min_cruise_episodes=1), command, seed_start=51900)
    stands = iter(("zero", "adjust_pair", "creep", "march", "intermittent"))
    names = [next(stands) if family == "stand" else "zero" for family in plan.families]
    script = Path(__file__).resolve().parents[3] / "environments/tyrannosaurus_rex/scripts/stand_challenge.py"
    actions = runpy.run_path(str(script))["stand_actions"]
    # The open-loop pulses need only the template's actuator layout and control interval.
    with env_class(MODEL)(**stage["env_kwargs"]) as template:

        class Control:
            scripts = iter(names)

            def reset(self):
                self.actions = actions(template, next(self.scripts))

            def __call__(self, obs):
                return next(self.actions)

        panel = roll_command_panel(MODEL, stage, predict=Control(), thresholds=thresholds, plan=plan)
    return {
        "scripts": names,
        "curriculum": curriculum,
        "rows": [e.as_dict() for e in panel.episodes],
        **score(panel.episodes, curriculum, command),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    stage = load_stage_config(MODEL, "locomote")
    curriculum = stage["curriculum_kwargs"]
    command = stage["env_kwargs"]["command_config"]
    if parser.parse_args().record:
        print(json.dumps(record(stage, curriculum, command), allow_nan=False, indent=2))
        return
    old = json.loads(Path(__file__).with_name("replay.json").read_text())
    rows = [CommandTrackingEpisode.from_dict(row) for row in old["rows"]]
    assert [row.as_dict() for row in rows] == old["rows"]
    replay = score(rows, old["curriculum"], command)
    assert replay["gate_sha256"] == SOURCE_GATE
    assert all(old[key] == value for key, value in replay.items())
    current = score(rows, curriculum, command)
    assert current["result"]["families"][0] == old["result"]["families"][0]
    print("Recorded gate replayed exactly.", SOURCE_GATE)
    print("Current gate", current["gate_sha256"])
    for row, name, before, after in zip(rows, old["scripts"], old["reasons"], current["reasons"], strict=True):
        print(row.seed, row.family, name, list(map(reason_key, before)), "->", list(map(reason_key, after)))


if __name__ == "__main__":
    main()

"""Smoke test of the plant-level actuator saturation report on every manifest model.

Report-only: no pass/fail ceiling on any model's saturation (the per-species
``test_anatomical_actuator_bounds.py`` modules pin the four models that have
one). This checks that the report runs on all nine models, prints one row per
actuator, phases every leg from the model's morphology, and stays reachable
by the paths the docs cite.
"""

from __future__ import annotations

import re
import subprocess
import sys

import mujoco
import numpy as np
import pytest

from environments.shared.actuator_bounds import env_leg_phases, gait_commands, leg_phases
from environments.shared.paths import ENVIRONMENTS_ROOT, REPOSITORY_ROOT
from environments.shared.scripts import actuator_saturation_report as report
from environments.shared.species_names import model_ids
from environments.shared.species_registry import env_class

ROW = re.compile(r"^(\S+)\s+(servo|motor)\s")


def test_the_default_panel_is_every_manifest_model():
    assert report.DEFAULT_MODEL_IDS == model_ids()
    assert len(report.DEFAULT_MODEL_IDS) == 9


def test_the_report_prints_a_row_per_actuator_for_every_model(capsys):
    report.main(["--seconds", "0.05"])
    out = capsys.readouterr().out
    sections = out.strip().split("\n\n")
    assert len(sections) == len(model_ids())
    for model_id, section in zip(model_ids(), sections):
        lines = section.splitlines()
        assert lines[0].startswith(f"{model_id} actuator saturation over 0.05 s")
        model = mujoco.MjModel.from_xml_path(str(model_id.asset_path(ENVIRONMENTS_ROOT)))
        rows = [match.group(1) for line in lines if (match := ROW.match(line))]
        names = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(model.nu)}
        assert sorted(rows) == sorted(names), model_id
        assert lines[-1].startswith("root-z RMS divergence"), model_id


def test_the_duration_is_in_seconds_whatever_the_timestep():
    robot = next(m for m in model_ids() if m.species == "triceratops_horridus" and m.embodiment == "robot")
    result = report.measure(robot, seconds=0.02)
    assert result.model.opt.timestep == pytest.approx(0.001)
    assert result.steps == 20


def test_torque_motor_and_randomization_notes(capsys):
    tri = [m for m in model_ids() if m.species == "triceratops_horridus"]
    for model_id in tri:
        report.report(model_id, seconds=0.01)
    out = capsys.readouterr().out
    assert "torque motor(s)" in out and "normalized-torque saturation" in out
    assert "randomize_actuator_force_limit_scale = [0.85, 1.0]" in out
    assert "randomize_actuator_kp_scale = [0.9, 1.1]" in out


@pytest.mark.parametrize("model_id", model_ids(), ids=str)
def test_every_leg_actuator_is_phased_from_the_morphology(model_id):
    env = env_class(model_id)()
    try:
        phases = env_leg_phases(env, model_id)
        model = env.unwrapped.model
        legs = np.isfinite(phases)
        assert legs.any()
        assert set(np.unique(phases[legs]).tolist()) == {0.0, float(np.pi)}
        # The excitation only reads the phases: a leg runs the full sinusoid, anything else 0.4 of it.
        ctrl = gait_commands(model, 0, phases)
        assert ctrl.shape == (model.nu,)
        assert np.array_equal(leg_phases(model, _morphology(env, model_id)), phases, equal_nan=True)
    finally:
        env.close()


def _morphology(env, model_id):
    from environments.shared.gait.morphology import Morphology

    return Morphology.from_env(env, model_id)


@pytest.mark.parametrize(
    "command",
    [
        [sys.executable, "environments/shared/scripts/actuator_saturation_report.py", "--help"],
        [sys.executable, "-m", "environments.shared.scripts.actuator_saturation_report", "--help"],
        [sys.executable, "environments/velociraptor_mongoliensis/scripts/actuator_saturation_report.py", "--help"],
    ],
    ids=["path", "module", "velociraptor-wrapper"],
)
def test_the_documented_entry_points_run(command):
    done = subprocess.run(command, cwd=REPOSITORY_ROOT, capture_output=True, text=True, timeout=300, check=False)
    assert done.returncode == 0, done.stderr
    assert "--model-id" in done.stdout and "--seconds" in done.stdout


def test_model_abbreviates_to_model_id():
    """``--model`` stays an unambiguous abbreviation of ``--model-id`` (no option of that name is added)."""
    from environments.shared.species_names import parsed_model_ids

    parser = report.build_parser()
    args = parser.parse_args(["--model", "tyrannosaurus_rex", "anatomical"])
    assert [str(m) for m in parsed_model_ids(parser, args)] == ["tyrannosaurus_rex/anatomical"]

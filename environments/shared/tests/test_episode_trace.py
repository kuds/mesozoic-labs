"""The per-step episode trace (``reporting/episode_trace.py``, ``scripts/episode_trace_report.py``): report-only.

The property that matters most is that the default trace IS the stance
judge's rollout: the same command at every step, the same rewards and
lengths, for the v1 and v2 panels and the heading certificate's 0 degree
cell.  The rest checks what the columns and the summary mean, the two
probes (the stochastic draw and the hold), and the refusals.  The rollouts
use the tiny real T. rex checkpoint of :mod:`.episode_trace_helpers`.

The balance columns and fields (the fall trace) are checked against the
fields they were appended after (pinned, values included), against an
independent re-roll of the Velociraptor's zero-action statue read straight
off ``mjData``, against the training ledger's frame code, and on synthetic
reads for their signs and NaN rules; a failure in them costs their values,
never the trace.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from .episode_trace_helpers import (
    BIASED_ACTUATOR,
    HORIZON,
    SETTLE_STEPS,
    TYRANNOSAURUS_REX,
    tiny_checkpoint,
)

pytest.importorskip("mujoco")
pytest.importorskip("stable_baselines3")

from environments.shared.gait.constants import SATURATION_ABS  # noqa: E402
from environments.shared.reporting import episode_trace  # noqa: E402
from environments.shared.reporting.episode_trace import (  # noqa: E402
    TRACE_SCHEMA,
    TRACE_SUMMARY_JSON,
    ActuatorHold,
    EpisodeTraceError,
    build_episode_trace,
    refuse_run_directory_output,
    render_episode_trace,
    write_episode_trace,
)

SEEDS = (3042, 3043)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    return tiny_checkpoint(tmp_path_factory.mktemp("episode-trace"))


@pytest.fixture(scope="module")
def deterministic(checkpoint):
    return build_episode_trace(
        TYRANNOSAURUS_REX,
        1,
        stage_config=checkpoint.stage_config,
        model_path=str(checkpoint.model),
        vecnorm_path=str(checkpoint.vecnorm),
        seeds=SEEDS,
    )


def _judge_commands(checkpoint, **panel_kwargs):
    """The stance report's ``run_panel`` on the same checkpoint and seeds, with every command it sent recorded."""
    from environments.shared.plant_contract import current_plant_identity
    from environments.shared.reporting import stance_report
    from environments.shared.species_registry import env_class

    env_kwargs = checkpoint.stage_config["env_kwargs"]
    cls = env_class(TYRANNOSAURUS_REX)
    identity = current_plant_identity(TYRANNOSAURUS_REX)
    predict, _note = stance_report._load_policy(
        str(checkpoint.model), str(checkpoint.vecnorm), lambda: cls(**env_kwargs), plant_identity=identity
    )
    sent: list[np.ndarray] = []

    def recording(obs):
        action = predict(obs)
        sent.append(np.asarray(action, dtype=np.float64).ravel().copy())
        return action

    result = stance_report.run_panel(
        TYRANNOSAURUS_REX,
        predict=recording,
        episodes=len(SEEDS),
        seed=SEEDS[0],
        settle_steps=SETTLE_STEPS,
        horizon=HORIZON,
        env_kwargs=env_kwargs,
        plant_identity=identity,
        **panel_kwargs,
    )
    return result, np.stack(sent)


@pytest.mark.parametrize("panel", ["v1", "heading_zero"])
def test_the_deterministic_trace_is_the_judges_rollout_step_for_step(checkpoint, deterministic, panel):
    from environments.shared.reporting.stance_report import SpawnYaw

    kwargs = {} if panel == "v1" else {"floor_truth": True, "spawn_yaw": SpawnYaw(0.0, whole_scene=True)}
    result, sent = _judge_commands(checkpoint, **kwargs)
    report, traces = deterministic
    traced = np.concatenate([trace.values["command"] for trace in traces])
    np.testing.assert_array_equal(traced, sent)
    assert [trace.length for trace in traces] == [int(length) for length in result["lengths"]]
    assert [trace.episode_return for trace in traces] == [float(reward) for reward in result["rewards"]]
    assert [episode["return"] for episode in report["episodes"]] == [float(reward) for reward in result["rewards"]]
    assert report["seeds"] == list(SEEDS) and report["deterministic"] is True and report["holds"] == []


def test_the_columns_are_the_raw_mean_the_clipped_command_and_the_plants_response(checkpoint, deterministic):
    from environments.shared.gait.balance_telemetry import actuator_force_limits
    from environments.shared.species_registry import env_class

    report, traces = deterministic
    names = report["actuator_names"]
    tail = names.index(BIASED_ACTUATOR)
    env = env_class(TYRANNOSAURUS_REX)(**checkpoint.stage_config["env_kwargs"])
    try:
        plant = env.unwrapped.model
        scaled_one = float(env.unwrapped._scale_action(np.ones(plant.nu))[tail])
        limits = actuator_force_limits(plant)
    finally:
        env.close()
    for trace in traces:
        values = trace.values
        # predict(deterministic=True) is the Gaussian mean clipped to the bound, bit for bit.
        np.testing.assert_array_equal(values["command"], np.clip(values["raw_mean"], -1.0, 1.0))
        assert np.all(values["raw_mean"][:, tail] > 1.0) and np.all(values["command"][:, tail] == 1.0)
        assert np.all(values["ctrl"][:, tail] == scaled_one)
        assert np.all(np.isnan(values["sample"]))
        force = values["force"][:, tail]
        side = np.where(force >= 0.0, limits[tail, 1], -limits[tail, 0])
        np.testing.assert_allclose(values["force_frac"][:, tail], np.abs(force) / side)
        assert np.all(np.isfinite(values["joint_pos"])) and np.all(np.isfinite(values["joint_vel"]))


def test_the_summary_reads_the_gates_window_and_saturation(deterministic):
    from environments.shared.gait.stance_metrics import _saturation_metrics

    report, traces = deterministic
    assert report["schema"] == TRACE_SCHEMA
    assert report["settle_steps"] == SETTLE_STEPS and report["saturation_abs"] == SATURATION_ABS
    for episode, trace in zip(report["episodes"], traces):
        assert episode["length"] == HORIZON and episode["window_steps"] == HORIZON - SETTLE_STEPS
        gate = _saturation_metrics(trace.values["command"][SETTLE_STEPS:])
        assert episode["max_actuator_saturation_fraction"] == gate["max_actuator_saturation_fraction"] == 1.0
        assert episode["mean_actuator_saturation_fraction"] == gate["mean_actuator_saturation_fraction"]
        tail = episode["actuators"][BIASED_ACTUATOR]
        assert tail["saturated_fraction"] == tail["near_saturated_fraction"] == 1.0
        assert tail["raw_mean_beyond_bound_fraction"] == 1.0
        assert tail["command_window_mean"] == 1.0 and tail["raw_mean_window_mean"] > 1.0
        column = trace.values["raw_mean"][:, tail["index"]]
        assert tail["raw_mean_max"] == pytest.approx(column[SETTLE_STEPS:].max())
        assert tail["raw_mean_min"] == pytest.approx(column[SETTLE_STEPS:].min())
        assert tail["raw_mean_episode_max"] == pytest.approx(column.max())
        assert tail["raw_mean_episode_min"] == pytest.approx(column.min())
        assert tail["first_saturated_step"] == 0 and tail["first_saturated_window_step"] == SETTLE_STEPS
        assert 0.0 < tail["force_frac_window_mean"] <= tail["force_frac_window_max"] < 1.0


def test_the_raw_means_extremes_are_the_windows_and_the_reset_transient_is_kept_apart():
    """A raw mean that peaks before the window opens moves the episode's extremes, not the window's."""
    settle, length = 4, 10
    raw = np.full((length, 1), 1.02)
    raw[1, 0], raw[2, 0], raw[7, 0] = 1.30, -0.40, 1.05
    values = {name: np.zeros((length, 1)) for name in episode_trace.TRACE_FIELDS}
    values["raw_mean"], values["command"] = raw, np.clip(raw, -1.0, 1.0)
    trace = episode_trace.EpisodeTrace(seed=0, reward=np.zeros(length), values=values)
    entry = episode_trace.summarize_episode(trace, names=["a"], settle_steps=settle, horizon=length, selected=[0])
    actuator = entry["actuators"]["a"]
    assert actuator["raw_mean_max"] == 1.05 and actuator["raw_mean_min"] == 1.02
    assert actuator["raw_mean_episode_max"] == 1.30 and actuator["raw_mean_episode_min"] == -0.40
    short = episode_trace.summarize_episode(trace, names=["a"], settle_steps=length, horizon=length, selected=[0])
    assert short["actuators"]["a"]["raw_mean_max"] is None and short["actuators"]["a"]["raw_mean_min"] is None
    assert short["actuators"]["a"]["raw_mean_episode_max"] == 1.30


def test_a_hold_replaces_the_command_and_keeps_the_policys_raw_mean(checkpoint, deterministic):
    report, traces = build_episode_trace(
        TYRANNOSAURUS_REX,
        1,
        stage_config=checkpoint.stage_config,
        model_path=str(checkpoint.model),
        vecnorm_path=str(checkpoint.vecnorm),
        seeds=SEEDS[:1],
        actuators=["tail_3"],
        holds=[ActuatorHold.parse(f"{BIASED_ACTUATOR}=0")],
    )
    tail = report["actuator_names"].index(BIASED_ACTUATOR)
    values = traces[0].values
    assert np.all(values["command"][:, tail] == 0.0) and np.all(values["raw_mean"][:, tail] > 1.0)
    # The other actuators still follow the policy: their commands are its clipped mean.
    others = [index for index in range(values["command"].shape[1]) if index != tail]
    np.testing.assert_array_equal(values["command"][:, others], np.clip(values["raw_mean"][:, others], -1.0, 1.0))
    assert report["holds"] == [{"actuator": BIASED_ACTUATOR, "value": 0.0}]
    assert report["traced_actuators"] == [BIASED_ACTUATOR]
    summary = report["episodes"][0]["actuators"][BIASED_ACTUATOR]
    assert summary["saturated_fraction"] == 0.0 and summary["first_saturated_step"] is None
    assert summary["raw_mean_beyond_bound_fraction"] == 1.0
    assert "held" in render_episode_trace(report)


def test_the_stochastic_trace_draws_the_policys_own_noise_from_its_seed(checkpoint):
    from environments.shared.policy_loading import load_sb3_model

    def run():
        return build_episode_trace(
            TYRANNOSAURUS_REX,
            1,
            stage_config=checkpoint.stage_config,
            model_path=str(checkpoint.model),
            vecnorm_path=str(checkpoint.vecnorm),
            seeds=SEEDS,
            stochastic_seed=SEEDS[0],
        )

    report, traces = run()
    _again, repeated = run()
    sigma = np.exp(load_sb3_model(str(checkpoint.model), device="cpu").policy.log_std.detach().numpy().astype(float))
    assert report["deterministic"] is False and report["stochastic_seed"] == SEEDS[0]
    for index, (trace, twin) in enumerate(zip(traces, repeated)):
        np.testing.assert_array_equal(trace.values["command"], twin.values["command"])
        rng = np.random.default_rng(SEEDS[0] + index)
        z = np.stack([rng.standard_normal(sigma.shape[0]) for _ in range(trace.length)])
        expected = trace.values["raw_mean"] + sigma * z
        np.testing.assert_array_equal(trace.values["sample"], expected)
        np.testing.assert_array_equal(trace.values["command"], np.clip(expected, -1.0, 1.0))


def test_policy_raw_mean_is_predicts_mean_before_the_clip_and_draws_nothing(checkpoint):
    """``stance_diagnostics.policy_raw_mean``, the pass the trace and the replay's stance CSV share."""
    import torch

    from environments.shared.policy_loading import load_sb3_model
    from environments.shared.stance_diagnostics import policy_raw_mean

    model = load_sb3_model(str(checkpoint.model), device="cpu")
    obs = np.random.default_rng(1).normal(size=model.observation_space.shape).astype(np.float32)
    action, _ = model.predict(obs, deterministic=True)
    stored = dict(vars(model.policy.action_dist))
    torch_state, numpy_state = torch.get_rng_state(), np.random.get_state()
    raw = policy_raw_mean(model, obs)
    assert raw is not None and raw.dtype == np.float64 and raw.shape == action.shape
    np.testing.assert_array_equal(np.clip(raw, -1.0, 1.0), action.astype(np.float64))
    assert raw.max() > 1.0  # the biased tail actuator, beyond the bound the command is clipped to
    assert torch.equal(torch.get_rng_state(), torch_state)
    assert np.array_equal(np.random.get_state()[1], numpy_state[1])
    assert vars(model.policy.action_dist) == stored


def test_the_writer_puts_one_csv_per_episode_and_a_strict_json_summary(deterministic, tmp_path):
    report, traces = deterministic
    written = write_episode_trace(tmp_path, report, traces)
    assert set(written) == {"episode_trace_seed3042.csv", "episode_trace_seed3043.csv", TRACE_SUMMARY_JSON}
    summary = json.loads((tmp_path / TRACE_SUMMARY_JSON).read_text(), parse_constant=lambda name: pytest.fail(name))
    assert summary["episodes"][0]["actuators"][BIASED_ACTUATOR]["saturated_fraction"] == 1.0
    with (tmp_path / "episode_trace_seed3042.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == HORIZON
    assert [row["step"] for row in rows[:2]] == ["0", "1"]
    assert rows[SETTLE_STEPS - 1]["in_window"] == "0" and rows[SETTLE_STEPS]["in_window"] == "1"
    header = list(rows[0])
    for field in ("raw_mean", "command", "ctrl", "joint_pos", "joint_vel", "force", "force_frac"):
        assert f"{BIASED_ACTUATOR}_{field}" in header
    assert not any(name.endswith("_sample") for name in header)
    assert float(rows[0][f"{BIASED_ACTUATOR}_command"]) == 1.0
    tail = report["actuator_names"].index(BIASED_ACTUATOR)
    assert float(rows[0][f"{BIASED_ACTUATOR}_raw_mean"]) == traces[0].values["raw_mean"][0, tail]


def test_the_refusals(checkpoint, tmp_path):
    run = tmp_path / "run"
    (run / "01_stance" / "models").mkdir(parents=True)
    (run / "provenance.json").write_text("{}")
    model = run / "01_stance" / "models" / "model.zip"
    with pytest.raises(EpisodeTraceError, match="inside the run directory"):
        refuse_run_directory_output(run / "trace", [model, None])
    refuse_run_directory_output(tmp_path / "elsewhere", [model])

    def build(**overrides):
        kwargs = {
            "stage_config": checkpoint.stage_config,
            "model_path": str(checkpoint.model),
            "vecnorm_path": str(checkpoint.vecnorm),
            "seeds": SEEDS[:1],
        }
        kwargs.update(overrides)
        return build_episode_trace(TYRANNOSAURUS_REX, 1, **kwargs)

    with pytest.raises(EpisodeTraceError, match="no VecNormalize statistics"):
        build(vecnorm_path=None)
    with pytest.raises(EpisodeTraceError, match="no actuator name contains"):
        build(actuators=["wing"])
    with pytest.raises(EpisodeTraceError, match="names no actuator"):
        build(holds=[ActuatorHold("tail_9_pitch_act", 0.0)])
    with pytest.raises(EpisodeTraceError, match="outside the action bound"):
        build(holds=[ActuatorHold(BIASED_ACTUATOR, 1.5)])
    with pytest.raises(EpisodeTraceError, match="twice"):
        build(holds=[ActuatorHold(BIASED_ACTUATOR, 0.0), ActuatorHold(BIASED_ACTUATOR, 0.5)])
    with pytest.raises(ValueError, match="at least one"):
        build(seeds=())
    for text in ("tail_3_pitch_act", "=0", "tail_3_pitch_act=x", "tail_3_pitch_act=nan"):
        with pytest.raises(ValueError):
            ActuatorHold.parse(text)
    assert ActuatorHold.parse(" tail_3_pitch_act = -0.5") == ActuatorHold("tail_3_pitch_act", -0.5)


def test_an_unnormalized_trace_is_allowed_only_explicitly_and_recorded(checkpoint):
    report, traces = build_episode_trace(
        TYRANNOSAURUS_REX,
        1,
        stage_config=checkpoint.stage_config,
        model_path=str(checkpoint.model),
        vecnorm_path=None,
        seeds=SEEDS[:1],
        allow_unnormalized=True,
    )
    assert report["normalization"] == {"mode": "none"} and report["vecnorm"] is None
    assert traces[0].length == HORIZON


class TestScript:
    """The CLI: its seeds, its refusals as exits, and what it writes."""

    @staticmethod
    def _main(argv, monkeypatch, checkpoint):
        import environments.shared.config as config_module
        from environments.shared.scripts import episode_trace_report

        monkeypatch.setattr(config_module, "load_stage_config", lambda *args, **kwargs: checkpoint.stage_config)
        base = ["--species", "tyrannosaurus_rex", "--embodiment", "anatomical", "--model", str(checkpoint.model)]
        return episode_trace_report.main([*base, *argv])

    def test_it_traces_and_writes(self, checkpoint, monkeypatch, tmp_path, capsys):
        out = tmp_path / "out"
        argv = ["--vecnorm", str(checkpoint.vecnorm), "--seeds", "3043", "--actuators", "tail_3", "--out-dir", str(out)]
        assert self._main(argv, monkeypatch, checkpoint) == 0
        printed = capsys.readouterr().out
        assert "Episode trace" in printed and BIASED_ACTUATOR in printed and "written:" in printed
        summary = json.loads((out / TRACE_SUMMARY_JSON).read_text())
        assert summary["seeds"] == [3043] and summary["traced_actuators"] == [BIASED_ACTUATOR]
        assert (out / "episode_trace_seed3043.csv").is_file()

    def test_it_refuses_an_output_inside_the_run(self, checkpoint, monkeypatch, tmp_path):
        (tmp_path / "provenance.json").write_text("{}")
        vecnorm = tmp_path / "models" / "model_vecnorm.pkl"
        argv = ["--vecnorm", str(vecnorm), "--out-dir", str(tmp_path / "trace")]
        with pytest.raises(SystemExit, match="inside the run directory"):
            self._main(argv, monkeypatch, checkpoint)
        assert not (tmp_path / "trace").exists()

    @pytest.mark.parametrize(
        "argv",
        [["--seeds", "3042,x"], ["--seeds", ","], ["--seeds", "3042,3042"], ["--episodes", "0"], ["--hold", "tail"]],
    )
    def test_usage_errors(self, checkpoint, monkeypatch, argv):
        with pytest.raises(SystemExit) as excinfo:
            self._main(["--vecnorm", str(checkpoint.vecnorm), *argv], monkeypatch, checkpoint)
        assert excinfo.value.code == 2

    def test_seeds_default_to_consecutive_ones_from_seed(self):
        import argparse

        from environments.shared.scripts.episode_trace_report import _seeds

        parser = argparse.ArgumentParser()
        assert _seeds(parser, argparse.Namespace(seeds=None, seed=7, episodes=3)) == [7, 8, 9]
        assert _seeds(parser, argparse.Namespace(seeds="5, 3", seed=7, episodes=3)) == [5, 3]


def test_the_module_is_not_reexported_from_the_reporting_package():
    import environments.shared.reporting as reporting

    assert not hasattr(reporting, "build_episode_trace")
    assert Path(episode_trace.__file__).name == "episode_trace.py"


# --------------------------------------------------------------------------- the balance columns (the fall trace)

#: The summary's fields and the CSV's leading columns as they were before the balance ones were appended: pinned.
PINNED_REPORT_FIELDS = (
    "schema",
    "species",
    "embodiment",
    "stage",
    "gate_kind",
    "checkpoint",
    "vecnorm",
    "normalization",
    "checkpoint_plant_validated",
    "deterministic",
    "stochastic_seed",
    "holds",
    "seeds",
    "settle_steps",
    "horizon",
    "control_dt",
    "saturation_abs",
    "near_saturation_abs",
    "actuator_names",
    "traced_actuators",
    "episodes",
)
PINNED_EPISODE_FIELDS = (
    "seed",
    "length",
    "return",
    "reached_horizon",
    "terminated",
    "truncated",
    "termination_reason",
    "window_steps",
    "max_actuator_saturation_fraction",
    "mean_actuator_saturation_fraction",
    "actuators",
)
PINNED_ACTUATOR_FIELDS = (
    "index",
    "command_window_mean",
    "raw_mean_window_mean",
    "saturated_fraction",
    "near_saturated_fraction",
    "raw_mean_beyond_bound_fraction",
    "raw_mean_max",
    "raw_mean_min",
    "raw_mean_episode_max",
    "raw_mean_episode_min",
    "first_saturated_step",
    "first_saturated_window_step",
    "ctrl_window_mean",
    "joint_pos_window_mean",
    "force_frac_window_mean",
    "force_frac_window_max",
)
PINNED_ACTUATOR_COLUMNS = ("raw_mean", "command", "ctrl", "joint_pos", "joint_vel", "force", "force_frac")
APPENDED_REPORT_FIELDS = ("zero_action", "body_weight_n", "foot_labels", "leg_error_joints", "leg_error_onset_deg")
LEG_HINGES = tuple(f"{side}_{joint}" for side in ("r", "l") for joint in ("hip_pitch", "hip_roll", "knee", "ankle"))
EXPECTED_BALANCE_COLUMNS = (
    "root_pitch_deg",
    "root_roll_deg",
    "com_fore_aft_m",
    "com_lateral_m",
    "com_lateral_vel_mps",
    "r_load_bw",
    "l_load_bw",
    "r_touch_share_pad",
    "l_touch_share_pad",
    *(f"{hinge}_error_deg" for hinge in LEG_HINGES),
)
VELOCIRAPTOR_MONGOLIENSIS_SEEDS = (3063, 3069)


def _velociraptor_mongoliensis():
    from environments.shared.model_id import ModelId

    return ModelId("velociraptor_mongoliensis", "anatomical")


def _short_config(model_id):
    """*model_id*'s stance stage config at :data:`HORIZON` steps with a :data:`SETTLE_STEPS` window."""
    from environments.shared.config import load_stage_config

    config = load_stage_config(model_id, 1)
    config["env_kwargs"] = {**config["env_kwargs"], "max_episode_steps": HORIZON}
    config["curriculum_kwargs"] = {**config["curriculum_kwargs"], "settle_steps": SETTLE_STEPS}
    return config


@pytest.fixture(scope="module")
def velociraptor_mongoliensis_statue():
    config = _short_config(_velociraptor_mongoliensis())
    report, traces = build_episode_trace(
        _velociraptor_mongoliensis(), 1, stage_config=config, seeds=VELOCIRAPTOR_MONGOLIENSIS_SEEDS, zero_action=True
    )
    return config, report, traces


def _cell(value: float) -> str:
    return repr(float(value)) if np.isfinite(value) else ""


def test_the_existing_fields_and_columns_are_pinned_and_the_balance_ones_appended(deterministic, tmp_path):
    report, traces = deterministic
    assert tuple(report) == PINNED_REPORT_FIELDS + APPENDED_REPORT_FIELDS
    assert report["zero_action"] is False and report["checkpoint_plant_validated"] is True
    assert report["foot_labels"] == ["r", "l"] and report["leg_error_joints"] == list(LEG_HINGES)
    assert report["leg_error_onset_deg"] == episode_trace.LEG_ERROR_ONSET_DEG == 6.0
    for episode in report["episodes"]:
        assert tuple(episode) == PINNED_EPISODE_FIELDS + episode_trace.EPISODE_BALANCE_FIELDS
        assert all(tuple(entry) == PINNED_ACTUATOR_FIELDS for entry in episode["actuators"].values())
    write_episode_trace(tmp_path, report, traces)
    names = report["actuator_names"]
    leading = ["step", "time_s", "in_window", "reward"] + [f"{a}_{f}" for a in names for f in PINNED_ACTUATOR_COLUMNS]
    for trace in traces:
        with (tmp_path / f"episode_trace_seed{trace.seed}.csv").open(newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader)
            rows = list(reader)
        assert header == leading + list(EXPECTED_BALANCE_COLUMNS)
        assert tuple(trace.balance) == EXPECTED_BALANCE_COLUMNS
        # Every leading cell is the value it held before the balance columns existed: the trace's own, unchanged.
        for step, row in enumerate(rows):
            assert row[:4] == [
                str(step),
                repr((step + 1) * report["control_dt"]),
                str(int(step >= SETTLE_STEPS)),
                repr(float(trace.reward[step])),
            ]
            expected = [_cell(trace.values[f][step, i]) for i in range(len(names)) for f in PINNED_ACTUATOR_COLUMNS]
            assert row[4 : len(leading)] == expected
            assert row[len(leading) :] == [_cell(trace.balance[name][step]) for name in EXPECTED_BALANCE_COLUMNS]


def _independent_statue(config, seed):
    """Re-roll the statue of *seed* on a fresh env and read every balance quantity straight off ``mjData``."""
    import math

    import mujoco

    from environments.shared.species_registry import env_class

    env = env_class(_velociraptor_mongoliensis())(**config["env_kwargs"])
    try:
        model, data = env.unwrapped.model, env.unwrapped.data
        root = model.body("pelvis").id
        sites = [model.site("r_foot").id, model.site("l_foot").id]
        sensors = {
            side: [model.sensor(f"{side}_{name}_touch").id for name in ("foot", "toe_d3", "toe_d4")]
            for side in ("r", "l")
        }
        home = model.key_qpos[model.key("home").id]
        hinges = {hinge: model.joint(hinge).qposadr[0] for hinge in LEG_HINGES}
        weight = float(model.body_subtreemass[root]) * 9.81
        env.reset(seed=seed)
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, data.xquat[root])
        forward = rotation.reshape(3, 3)[:2, 0] / np.linalg.norm(rotation.reshape(3, 3)[:2, 0])
        spawn = (float(data.qvel[0:2] @ forward), float(data.qvel[0:2] @ np.array([-forward[1], forward[0]])))
        rows, reads, rewards = [], [], []
        previous = None
        terminated = truncated = False
        while not (terminated or truncated):
            _obs, reward, terminated, truncated, _info = env.step(np.zeros(model.nu, dtype=np.float32))
            rewards.append(reward)
            mujoco.mju_quat2Mat(rotation, data.xquat[root])
            matrix = rotation.reshape(3, 3)
            forward = matrix[:2, 0] / np.linalg.norm(matrix[:2, 0])
            left = np.array([-forward[1], forward[0]])
            com = np.array(data.subtree_com[root])
            offset = (com - data.site_xpos[sites].mean(axis=0))[:2]
            row = {
                "root_pitch_deg": math.degrees(math.asin(matrix[2, 0])),
                "root_roll_deg": math.degrees(math.asin(matrix[2, 1])),
                "com_fore_aft_m": float(offset @ forward),
                "com_lateral_m": float(offset @ left),
                "com_lateral_vel_mps": np.nan if previous is None else float((com - previous)[:2] @ left / 0.01),
            }
            for side, ids in sensors.items():
                touch = [float(data.sensordata[model.sensor_adr[i]]) for i in ids]
                row[f"{side}_load_bw"] = sum(touch) / weight
                row[f"{side}_touch_share_pad"] = touch[0] / sum(touch) if sum(touch) > 0 else np.nan
            for hinge, address in hinges.items():
                row[f"{hinge}_error_deg"] = math.degrees(data.qpos[address] - home[address])
            rows.append(row)
            reads.append((com, np.array(data.xquat[root]), np.array(data.site_xpos[sites])))
            previous = com
    finally:
        env.close()
    return rows, reads, spawn, rewards


def test_the_balance_columns_read_the_velociraptor_mongoliensis_statue_as_mjdata_holds_it(
    velociraptor_mongoliensis_statue,
):
    from environments.shared.rollout_ledger import side_columns

    config, report, traces = velociraptor_mongoliensis_statue
    assert report["zero_action"] is True and report["foot_labels"] == ["r", "l"]
    assert report["leg_error_joints"] == list(LEG_HINGES)
    assert report["body_weight_n"] == pytest.approx(15.0 * 9.81)
    for trace, episode in zip(traces, report["episodes"]):
        rows, reads, spawn, rewards = _independent_statue(config, trace.seed)
        assert trace.length == len(rows) == HORIZON and trace.reward.tolist() == rewards
        assert tuple(trace.balance) == EXPECTED_BALANCE_COLUMNS
        for name in EXPECTED_BALANCE_COLUMNS:
            np.testing.assert_allclose(trace.balance[name], [row[name] for row in rows], rtol=1e-12, atol=1e-12)
        assert np.isnan(trace.balance["com_lateral_vel_mps"][0])
        # Past the settle the statue stands on both feet: the loads sum to about one body weight.
        late = slice(SETTLE_STEPS, None)
        load = trace.balance["r_load_bw"][late] + trace.balance["l_load_bw"][late]
        assert np.all(np.abs(load - 1.0) < 0.2)
        shares = np.concatenate([trace.balance["r_touch_share_pad"], trace.balance["l_touch_share_pad"]])
        assert np.all((shares[np.isfinite(shares)] >= 0.0) & (shares[np.isfinite(shares)] <= 1.0))
        assert episode["spawn_root_vel_fore_aft_mps"] == pytest.approx(spawn[0], abs=1e-15)
        assert episode["spawn_root_vel_lateral_mps"] == pytest.approx(spawn[1], abs=1e-15)
        # The training ledger's frame code reads the same roll and lateral CoM off the same mjData reads.
        com, quat, feet = (np.stack([read[k] for read in reads[:-1]]) for k in range(3))
        ledger = side_columns(com, quat, feet, settle_steps=SETTLE_STEPS)
        assert ledger["root_roll_last_deg"] == pytest.approx(trace.balance["root_roll_deg"][-2], abs=1e-12)
        assert ledger["com_lateral_last_m"] == pytest.approx(trace.balance["com_lateral_m"][-2], abs=1e-12)
        window = slice(SETTLE_STEPS, -1)
        assert ledger["root_roll_mean_deg"] == pytest.approx(trace.balance["root_roll_deg"][window].mean(), abs=1e-12)
        assert ledger["com_lateral_mean_m"] == pytest.approx(trace.balance["com_lateral_m"][window].mean(), abs=1e-12)
        # The statue rides its reset out: no leg hinge reaches 6 degrees from home.
        assert episode["leg_error_onset_step"] is None and episode["leg_error_onset_joint"] is None
        assert np.all(np.isnan(trace.values["raw_mean"])) and np.all(trace.values["command"] == 0.0)
    # The investigation's traced falls began from resets that left the body drifting left on 3063 and 3069 at 0.034
    # and 0.031 m/s (VELOCIRAPTOR_STANCE_DRIFT_2026_11.md, the early ends): the same reading, the same sign.
    lateral = [round(episode["spawn_root_vel_lateral_mps"], 3) for episode in report["episodes"]]
    assert lateral == [0.034, 0.031]


def test_the_zero_action_trace_is_the_statue_panels_rollout(velociraptor_mongoliensis_statue):
    from environments.shared.plant_contract import current_plant_identity
    from environments.shared.reporting import stance_report
    from environments.shared.species_registry import env_class

    config, report, traces = velociraptor_mongoliensis_statue
    env_kwargs = config["env_kwargs"]
    result = stance_report.run_panel(
        _velociraptor_mongoliensis(),
        predict=stance_report._zero_action_predict(env_class(_velociraptor_mongoliensis()), env_kwargs),
        episodes=1,
        seed=VELOCIRAPTOR_MONGOLIENSIS_SEEDS[0],
        settle_steps=SETTLE_STEPS,
        horizon=HORIZON,
        env_kwargs=env_kwargs,
        plant_identity=current_plant_identity(_velociraptor_mongoliensis()),
    )
    # run_panel rolls consecutive seeds from its first; the fixture's first is the same episode.
    assert traces[0].length == int(result["lengths"][0])
    assert traces[0].episode_return == float(result["rewards"][0])
    assert report["checkpoint"] is None and report["vecnorm"] is None
    assert report["normalization"] == {"mode": "none"} and report["checkpoint_plant_validated"] is None
    assert report["deterministic"] is True and report["holds"] == []
    assert "the statue" in render_episode_trace(report)


def _synthetic_layout(**overrides):
    from environments.shared.rollout_ledger import FootTouch, TouchLayout

    kwargs = {
        "root_body": 1,
        "root_dof": 0,
        "labels": ("r", "l"),
        "sites": (0, 1),
        "load_addresses": ((0, 1), (2, 3)),
        "touch": TouchLayout(
            feet=(FootTouch("r", ("pad", "toe_d3"), (0, 1)), FootTouch("l", ("pad", "toe_d3"), (2, 3)))
        ),
        "body_weight_n": 100.0,
        "control_dt": 0.01,
        "joints": ("r_knee",),
        "joint_qpos": (7,),
        "joint_home": (0.1,),
    }
    kwargs.update(overrides)
    return episode_trace.BalanceLayout(**kwargs)


def _quat(axis, degrees):
    half = np.radians(degrees) / 2.0
    return np.array([np.cos(half), *(np.sin(half) * np.asarray(axis, dtype=float))])


def _compose(a, b):
    """The quaternion product ``a * b`` (wxyz): rotate by *b*, then by *a*."""
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )


def test_the_balance_series_signs_units_and_nan_rules():
    """Synthetic reads: a root yawed to face +y, rolled left side up, then pitched nose up."""
    layout = _synthetic_layout()
    yaw = _quat([0, 0, 1], 90.0)
    rolled = _compose(yaw, _quat([1, 0, 0], 10.0))  # about the body's forward axis: its left side rises
    pitched = _compose(yaw, _quat([0, 1, 0], -5.0))  # about the body's left axis, negative: the nose rises
    feet = [0.0, 0.0, 0.0, 0.2, 0.0, 0.0]  # the feet's mean reference site at (0.1, 0, 0)
    sensors = ([30.0, 20.0, 0.0, 0.0], [0.0, 10.0, 25.0, 25.0])  # r pad, r digit, l pad, l digit
    reads = np.array(
        [
            # CoM at x = 0.0: 0.1 toward -x, the animal's left when it faces +y; 0.05 ahead (+y).  The touch
            # sensors are read twice, as the feet's loads and as the touch layout's pad and digits.
            [0.0, 0.05, 0.9, *rolled, *feet, *sensors[0], *sensors[0], 0.1 + np.radians(3.0)],
            [-0.002, 0.05, 0.9, *pitched, *feet, *sensors[1], *sensors[1], 0.1 - np.radians(7.0)],
        ]
    )
    assert reads.shape[1] == layout.width
    series = layout.series(reads)
    assert tuple(series) == layout.columns == episode_trace.balance_columns(["r", "l"], ["r_knee"])
    np.testing.assert_allclose(series["root_roll_deg"], [10.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(series["root_pitch_deg"], [0.0, 5.0], atol=1e-9)
    np.testing.assert_allclose(series["com_lateral_m"], [0.1, 0.102], atol=1e-12)
    np.testing.assert_allclose(series["com_fore_aft_m"], [0.05, 0.05], atol=1e-12)
    # The CoM moved 0.002 m toward -x, the animal's left, in one 0.01 s control step; step 0 has no earlier reading.
    assert np.isnan(series["com_lateral_vel_mps"][0]) and series["com_lateral_vel_mps"][1] == pytest.approx(0.2)
    np.testing.assert_allclose(series["r_load_bw"], [0.5, 0.1])
    np.testing.assert_allclose(series["l_load_bw"], [0.0, 0.5])
    np.testing.assert_allclose(series["r_touch_share_pad"], [0.6, 0.0])
    # An unloaded foot has no pad share.
    assert np.isnan(series["l_touch_share_pad"][0]) and series["l_touch_share_pad"][1] == 0.5
    np.testing.assert_allclose(series["r_knee_error_deg"], [3.0, -7.0])
    # A foot without a touch sensor reads NaN load, and a foot the touch layout leaves out NaN pad share.
    from environments.shared.rollout_ledger import TouchLayout

    bare = _synthetic_layout(load_addresses=((0, 1), ()), touch=TouchLayout(feet=()))
    # The left foot's two load reads and the four touch-layout reads go.
    series = bare.series(np.delete(reads, range(15, 21), axis=1))
    assert np.all(np.isnan(series["l_load_bw"])) and np.all(np.isnan(series["r_touch_share_pad"]))
    np.testing.assert_allclose(series["r_load_bw"], [0.5, 0.1])


def test_the_onset_is_the_first_step_a_leg_hinge_passes_six_degrees():
    length = 6
    balance = {
        "root_roll_deg": np.full(length, -20.0),  # not a hinge: never an onset
        "r_knee_error_deg": np.array([0.0, 6.0, np.nan, 5.0, 7.0, 9.0]),  # exactly 6 does not pass; NaN never does
        "l_ankle_error_deg": np.array([0.0, -6.0, 1.0, -5.9, -6.5, 0.0]),
    }
    trace = episode_trace.EpisodeTrace(seed=0, reward=np.zeros(length), balance=balance)
    assert episode_trace.leg_error_onset(trace) == (4, "r_knee")
    balance["l_ankle_error_deg"][4] = -7.5  # the larger |error| names the hinge
    assert episode_trace.leg_error_onset(trace) == (4, "l_ankle")
    balance["r_knee_error_deg"][4:] = 0.0
    balance["l_ankle_error_deg"][4] = 0.0
    assert episode_trace.leg_error_onset(trace) == (None, None)
    assert episode_trace.leg_error_onset(episode_trace.EpisodeTrace(seed=0, reward=np.zeros(length))) == (None, None)
    values = {name: np.zeros((length, 1)) for name in episode_trace.TRACE_FIELDS}
    unbalanced = episode_trace.EpisodeTrace(seed=0, reward=np.zeros(length), values=values)
    summary = episode_trace.summarize_episode(unbalanced, names=["a"], settle_steps=2, horizon=length, selected=[0])
    assert tuple(summary) == PINNED_EPISODE_FIELDS + episode_trace.EPISODE_BALANCE_FIELDS
    assert all(summary[key] is None for key in episode_trace.EPISODE_BALANCE_FIELDS)


def test_a_balance_failure_costs_its_values_never_the_trace(checkpoint, deterministic, monkeypatch, caplog):
    import logging

    _report, reference = deterministic

    def build():
        return build_episode_trace(
            TYRANNOSAURUS_REX,
            1,
            stage_config=checkpoint.stage_config,
            model_path=str(checkpoint.model),
            vecnorm_path=str(checkpoint.vecnorm),
            seeds=SEEDS,
        )

    def same_rollout(traces):
        for trace, twin in zip(traces, reference):
            assert trace.reward.tolist() == twin.reward.tolist()
            for name in episode_trace.TRACE_FIELDS:
                np.testing.assert_array_equal(trace.values[name], twin.values[name])

    calls = {"n": 0}
    original = episode_trace.BalanceLayout.read

    def flaky(self, data):
        calls["n"] += 1
        if calls["n"] >= 3:
            raise RuntimeError("unreadable")
        return original(self, data)

    with monkeypatch.context() as patch, caplog.at_level(logging.WARNING, logger=episode_trace.__name__):
        patch.setattr(episode_trace.BalanceLayout, "read", flaky)
        report, traces = build()
    same_rollout(traces)
    for trace, episode in zip(traces, report["episodes"]):
        assert tuple(trace.balance) == EXPECTED_BALANCE_COLUMNS
        assert all(np.all(np.isnan(values)) for values in trace.balance.values())
        assert episode["leg_error_onset_step"] is None and episode["spawn_root_vel_lateral_mps"] is not None
    assert sum("could not read a step's balance" in record.getMessage() for record in caplog.records) == 1
    caplog.clear()

    def no_layout(*_args, **_kwargs):
        raise RuntimeError("no morphology")

    with monkeypatch.context() as patch, caplog.at_level(logging.WARNING, logger=episode_trace.__name__):
        patch.setattr(episode_trace.BalanceLayout, "from_env", classmethod(no_layout))
        report, traces = build()
    same_rollout(traces)
    assert report["foot_labels"] == [] and report["leg_error_joints"] == [] and report["body_weight_n"] is None
    for trace, episode in zip(traces, report["episodes"]):
        assert tuple(trace.balance) == episode_trace.BALANCE_COLUMNS
        assert all(np.all(np.isnan(values)) for values in trace.balance.values())
        assert episode["spawn_root_vel_fore_aft_mps"] is None
    assert sum("has no balance layout" in record.getMessage() for record in caplog.records) == 1


def test_a_summary_written_before_the_balance_fields_still_renders(deterministic):
    """An ``episode_trace.json`` from before the balance fields (the pinned ones only) renders as it did."""
    import copy

    report = copy.deepcopy(deterministic[0])
    for key in APPENDED_REPORT_FIELDS:
        del report[key]
    for episode in report["episodes"]:
        for key in episode_trace.EPISODE_BALANCE_FIELDS:
            del episode[key]
    text = render_episode_trace(report)
    assert "spawn root velocity" not in text and "rollout        deterministic" in text
    assert "spawn root velocity" in render_episode_trace(deterministic[0])


def test_no_balance_name_collides_or_ends_in_a_foot_suffix(deterministic, velociraptor_mongoliensis_statue):
    from environments.shared.gait.balance_telemetry import FOOT_FORCE_FIELDS
    from environments.shared.gait.pad_telemetry import (
        FOOT_COP_EPISODE_FIELDS,
        PAD_EPISODE_FIELDS,
        RAIL_EPISODE_FIELDS,
    )
    from environments.shared.gait.posture_telemetry import HIP_ROLL_FIELDS
    from environments.shared.reporting.training_history import FOOT_SUFFIXES

    suffixes = {
        *FOOT_SUFFIXES,
        *HIP_ROLL_FIELDS,
        *PAD_EPISODE_FIELDS,
        *FOOT_COP_EPISODE_FIELDS,
        *(name for name, _key in RAIL_EPISODE_FIELDS),
        *FOOT_FORCE_FIELDS,
    }
    for report, traces in (deterministic, velociraptor_mongoliensis_statue[1:]):
        names = report["actuator_names"]
        existing = {"step", "time_s", "in_window", "reward"} | {
            f"{a}_{f}" for a in names for f in episode_trace.TRACE_FIELDS
        }
        balance = set(traces[0].balance)
        assert balance == set(EXPECTED_BALANCE_COLUMNS) and not balance & existing
        assert not any(name.endswith(field) for name in balance for field in episode_trace.TRACE_FIELDS)
        appended = balance | set(APPENDED_REPORT_FIELDS) | set(episode_trace.EPISODE_BALANCE_FIELDS)
        assert not any(name.endswith(f"_{suffix}") for name in appended for suffix in suffixes)


class TestZeroActionScript:
    """``--zero-action``: the statue, with none of a checkpoint's arguments."""

    @staticmethod
    def _main(argv, monkeypatch, checkpoint):
        import environments.shared.config as config_module
        from environments.shared.scripts import episode_trace_report

        monkeypatch.setattr(config_module, "load_stage_config", lambda *args, **kwargs: checkpoint.stage_config)
        return episode_trace_report.main(["--species", "tyrannosaurus_rex", "--embodiment", "anatomical", *argv])

    def test_it_traces_the_statue(self, checkpoint, monkeypatch, tmp_path, capsys):
        out = tmp_path / "statue"
        argv = ["--zero-action", "--seeds", "3042", "--hold", f"{BIASED_ACTUATOR}=0.5", "--out-dir", str(out)]
        assert self._main(argv, monkeypatch, checkpoint) == 0
        printed = capsys.readouterr().out
        assert "the statue" in printed and "spawn root velocity" in printed
        summary = json.loads((out / TRACE_SUMMARY_JSON).read_text())
        assert summary["zero_action"] is True and summary["checkpoint"] is None
        assert summary["holds"] == [{"actuator": BIASED_ACTUATOR, "value": 0.5}]
        with (out / "episode_trace_seed3042.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == HORIZON and all(row[f"{BIASED_ACTUATOR}_raw_mean"] == "" for row in rows)
        assert all(float(row[f"{BIASED_ACTUATOR}_command"]) == 0.5 for row in rows)
        assert all(float(row["r_hip_pitch_act_command"]) == 0.0 for row in rows)
        assert rows[0]["com_lateral_vel_mps"] == "" and rows[1]["com_lateral_vel_mps"] != ""

    def test_the_default_out_dir_names_the_statue(self, checkpoint, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        assert self._main(["--zero-action", "--seeds", "3043"], monkeypatch, checkpoint) == 0
        assert (tmp_path / "episode_trace_zero_action" / "episode_trace_seed3043.csv").is_file()

    @pytest.mark.parametrize(
        "argv",
        [
            [],
            ["--zero-action", "--model", "model.zip"],
            ["--zero-action", "--vecnorm", "model_vecnorm.pkl"],
            ["--zero-action", "--stochastic", "3042"],
            ["--zero-action", "--allow-unnormalized"],
            ["--zero-action", "--allow-legacy-plant"],
        ],
    )
    def test_usage_errors(self, checkpoint, monkeypatch, argv):
        with pytest.raises(SystemExit) as excinfo:
            self._main(argv, monkeypatch, checkpoint)
        assert excinfo.value.code == 2

    def test_the_library_refuses_a_statue_with_a_checkpoint(self, checkpoint):
        with pytest.raises(ValueError, match="no checkpoint"):
            build_episode_trace(
                TYRANNOSAURUS_REX, 1, stage_config=checkpoint.stage_config, model_path="x.zip", zero_action=True
            )
        with pytest.raises(ValueError, match="model_path"):
            build_episode_trace(TYRANNOSAURUS_REX, 1, stage_config=checkpoint.stage_config)

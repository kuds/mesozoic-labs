"""Tests for reporting-only stance diagnostics across body plans."""

import csv
import math

import numpy as np
import pytest

from environments.shared.model_id import ModelId
from environments.shared.species_names import model_entry, model_ids
from environments.shared.stance_diagnostics import (
    POLICY_COMMAND_SUFFIXES,
    STANCE_INFO_KEYS,
    ActuatorLayout,
    actuator_layout,
    capture_stance_snapshot,
    capture_tyrannosaurus_rex_stance_snapshot,
    derive_stance_info,
    has_stance_diagnostics,
    policy_command_columns,
    policy_raw_mean,
    write_stance_diagnostics_csv,
)


def test_derive_stance_info_reports_duty_load_share_and_asymmetry():
    result = derive_stance_info({"r_foot_contact": 75.0, "l_foot_contact": 25.0})

    assert tuple(result) == (
        "r_foot_contact_duty",
        "l_foot_contact_duty",
        "bilateral_support_duty",
        "single_support_duty",
        "unsupported_duty",
        "r_foot_load_share",
        "l_foot_load_share",
        "foot_load_imbalance",
        "foot_load_asymmetry",
        "foot_load_balance",
    )
    assert result["r_foot_contact_duty"] == 1.0
    assert result["l_foot_contact_duty"] == 1.0
    assert result["bilateral_support_duty"] == 1.0
    assert result["single_support_duty"] == 0.0
    assert result["r_foot_load_share"] == pytest.approx(0.75)
    assert result["l_foot_load_share"] == pytest.approx(0.25)
    assert result["foot_load_imbalance"] == pytest.approx(0.5)
    assert result["foot_load_asymmetry"] == pytest.approx(0.5)
    assert result["foot_load_balance"] == pytest.approx(0.5)


def test_derive_stance_info_distinguishes_single_and_unsupported_contact():
    single = derive_stance_info({"r_foot_contact": 1.0, "l_foot_contact": 0.0})
    unsupported = derive_stance_info({"r_foot_contact": 0.0, "l_foot_contact": 0.0})

    assert single["single_support_duty"] == 1.0
    assert single["bilateral_support_duty"] == 0.0
    assert unsupported["unsupported_duty"] == 1.0
    assert unsupported["foot_load_balance"] == 0.0


def _four_feet(fr, fl, rr, rl):
    return {"r_foot_contact": fr, "l_foot_contact": fl, "rr_foot_contact": rr, "rl_foot_contact": rl}


@pytest.mark.parametrize(
    "loads, sides, all_down",
    [
        ((0, 0, 0, 0), 0, False),
        ((0.1, 0, 0.1, 0), 0, False),  # Apply the threshold to each foot independently.
        ((0, 0, 0, 30), 1, False),
        ((10, 0, 20, 0), 1, False),
        ((0, 0, 10, 20), 2, False),
        ((10, 20, 0, 0), 2, False),
        ((10, 0, 0, 20), 2, False),
        ((10, 20, 30, 0), 2, False),
        ((10, 20, 30, 40), 2, True),
    ],
)
def test_four_foot_duties_count_loaded_sides_and_individual_feet(loads, sides, all_down):
    info = _four_feet(*loads)
    assert has_stance_diagnostics(info)
    result = derive_stance_info(info)
    assert result.keys() <= set(STANCE_INFO_KEYS)
    assert result["unsupported_duty"] == float(sides == 0)
    assert result["single_support_duty"] == float(sides == 1)
    assert result["bilateral_support_duty"] == float(sides == 2)
    assert result["all_feet_support_duty"] == float(all_down)
    assert "r_foot_load_share" not in result and "l_foot_contact_duty" not in result
    for label, load in zip(("fr", "fl", "rr", "rl"), loads):
        assert result[f"{label}_foot_contact_duty"] == float(load > 0.1)
        assert result[f"{label}_foot_load_share"] == pytest.approx(load / sum(loads) if sides else 0)
    fr, fl, rr, rl = loads
    imbalance = abs(fr + rr - fl - rl) / sum(loads) if sides else 1.0
    assert result["foot_load_imbalance"] == pytest.approx(imbalance)
    assert result["foot_load_balance"] == pytest.approx(1 - imbalance)


@pytest.mark.parametrize("missing", tuple(_four_feet(0, 0, 0, 0)))
def test_partial_quadruped_contacts_never_fall_back_to_a_biped(missing):
    info = _four_feet(1, 2, 3, 4)
    del info[missing]
    assert not has_stance_diagnostics(info)
    assert derive_stance_info(info) == {}
    assert "unsupported_duty" not in capture_stance_snapshot(object(), info, 1)


@pytest.mark.parametrize("invalid", [None, float("nan"), float("inf"), "unmeasured"])
def test_invalid_rear_touch_reading_leaves_support_unmeasured(invalid):
    assert derive_stance_info(_four_feet(1, 2, invalid, 4)) == {}


def test_snapshot_gracefully_records_info_without_mujoco_environment():
    row = capture_tyrannosaurus_rex_stance_snapshot(
        object(),
        {
            "r_foot_contact": 60.0,
            "l_foot_contact": 40.0,
            "drift_distance": 0.2,
            "pelvis_yaw_vel": -0.1,
        },
        step=7,
    )

    assert row["step"] == 7.0
    assert row["r_foot_load_share"] == pytest.approx(0.6)
    assert row["drift_distance"] == pytest.approx(0.2)
    assert row["pelvis_yaw_vel"] == pytest.approx(-0.1)


def test_snapshot_records_geometry_without_mutating_simulation_state():
    from environments.tyrannosaurus_rex.anatomical.env import TyrannosaurusRexAnatomicalEnv

    env = TyrannosaurusRexAnatomicalEnv(reset_noise_scale=0.0)
    try:
        env.reset(seed=0)
        _, _, _, _, info = env.step(np.zeros(env.action_space.shape, dtype=np.float32))
        before = {
            "qpos": env.data.qpos.copy(),
            "qvel": env.data.qvel.copy(),
            "act": env.data.act.copy(),
            "ctrl": env.data.ctrl.copy(),
            "time": float(env.data.time),
        }

        row = capture_tyrannosaurus_rex_stance_snapshot(env, info, step=1)

        right_foot = np.asarray(env.data.site_xpos[env.r_foot_site_id], dtype=float)
        left_foot = np.asarray(env.data.site_xpos[env.l_foot_site_id], dtype=float)
        pelvis = np.asarray(env.data.xpos[env.pelvis_id], dtype=float)
        support_midpoint = (right_foot + left_foot) / 2.0
        pelvis_support_offset = pelvis - support_midpoint

        assert [row[f"r_foot_{axis}"] for axis in "xyz"] == pytest.approx(right_foot)
        assert [row[f"l_foot_{axis}"] for axis in "xyz"] == pytest.approx(left_foot)
        assert row["stance_width"] == pytest.approx(env._stance_width(env.data))
        assert row["foot_fore_aft_offset"] == pytest.approx(env._foot_stagger())
        assert row["foot_fore_aft_separation"] == pytest.approx(abs(env._foot_stagger()))
        assert [row[f"support_midpoint_{axis}"] for axis in "xyz"] == pytest.approx(support_midpoint)
        assert [row[f"pelvis_support_offset_{axis}"] for axis in "xyz"] == pytest.approx(pelvis_support_offset)
        assert row["pelvis_support_offset_xy"] == pytest.approx(np.linalg.norm(pelvis_support_offset[:2]))
        assert row["hip_roll_home_error_rad"] == pytest.approx(
            np.mean(
                [
                    row["r_hip_roll_home_error_rad"],
                    row["l_hip_roll_home_error_rad"],
                ]
            )
        )

        np.testing.assert_array_equal(env.data.qpos, before["qpos"])
        np.testing.assert_array_equal(env.data.qvel, before["qvel"])
        np.testing.assert_array_equal(env.data.act, before["act"])
        np.testing.assert_array_equal(env.data.ctrl, before["ctrl"])
        assert env.data.time == before["time"]
    finally:
        env.close()


def test_write_stance_csv_unions_columns(tmp_path):
    path = tmp_path / "stance.csv"
    result = write_stance_diagnostics_csv(path, [{"step": 1, "a": 2.0}, {"step": 2, "b": 3.0}])

    assert result == path
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["a"] == "2.0"
    assert rows[1]["b"] == "3.0"


def test_write_stance_csv_skips_empty_rows(tmp_path):
    path = tmp_path / "stance.csv"

    assert write_stance_diagnostics_csv(path, []) is None
    assert not path.exists()


@pytest.mark.parametrize("model_id", model_ids(), ids=lambda m: f"{m.species}-{m.embodiment}")
def test_shared_replay_snapshot_preserves_each_model_state_and_measured_support(model_id):
    from environments.shared.config import load_stage_config
    from environments.shared.species_registry import get_species_config

    env = get_species_config(model_id).env_class(**load_stage_config(model_id, 1)["env_kwargs"])
    try:
        env.reset(seed=2043)
        _, _, _, _, info = env.step(np.zeros(env.action_space.shape))
        before = [value.copy() for value in (env.data.qpos, env.data.qvel, env.data.act, env.data.ctrl)]
        before_time = float(env.data.time)
        row = capture_stance_snapshot(env, info, 1, model_id=model_id)
        assert row["step"] == 1
        assert [row[f"root_{axis}"] for axis in "xyz"] == pytest.approx(env.data.xpos[env._root_body_id])
        assert all(np.isfinite(value) for value in row.values())
        if model_entry(model_id)["gait"] == "Quadrupedal":
            assert "unsupported_duty" not in info
            assert "all_feet_support_duty" in row
            assert derive_stance_info(info).items() <= row.items()
            assert "stance_width" not in row and "r_foot_x" not in row
            assert "r_foot_contact_duty" not in row
        if model_id == ModelId("tyrannosaurus_rex", "anatomical"):
            legacy = capture_tyrannosaurus_rex_stance_snapshot(env, info, 1)
            assert {key: row[key] for key in legacy} == legacy
        for actual, expected in zip((env.data.qpos, env.data.qvel, env.data.act, env.data.ctrl), before):
            np.testing.assert_array_equal(actual, expected)
        assert env.data.time == before_time
    finally:
        env.close()


@pytest.mark.parametrize(
    "model_id",
    [model for model in model_ids() if model_entry(model)["gait"] == "Bipedal"],
    ids=lambda m: f"{m.species}-{m.embodiment}",
)
def test_shared_replay_snapshot_measures_each_biped_at_its_own_feet_and_leg_joints(model_id):
    import mujoco

    from environments.shared.config import load_stage_config
    from environments.shared.gait.morphology import support_entry
    from environments.shared.species_registry import get_species_config

    env = get_species_config(model_id).env_class(**load_stage_config(model_id, 1)["env_kwargs"])
    try:
        env.reset(seed=2043)
        _, _, _, _, info = env.step(np.zeros(env.action_space.shape))
        row = capture_stance_snapshot(env, info, 1, model_id=model_id)

        expected = {"stance_width", "foot_fore_aft_offset", "pelvis_support_offset_xy", "leg_home_error_asymmetry_rad"}
        expected |= {f"{side}_foot_{axis}" for side in "rl" for axis in "xyz"}
        expected |= {f"support_midpoint_{axis}" for axis in "xyz"} | {f"pelvis_support_offset_{axis}" for axis in "xyz"}
        expected |= {f"{side}_leg_home_error_rad" for side in "rl"}
        joints = ("hip_pitch", "hip_roll", "knee", "ankle")
        expected |= {f"{side}_{joint}_home_error_rad" for side in "rl" for joint in joints}
        assert expected <= row.keys(), sorted(expected - row.keys())

        # Column sides map to the model's own names: the support registry's foot
        # site (the floor-truth recorder's reference point) and the joints
        # spelled as it spells the side (the robot's right_knee is r_knee).
        entry = support_entry(model_id)
        assert entry is not None
        foot_site = entry.foot_site
        assert foot_site is not None
        home = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_KEY, "home")
        for side, word in (("r", "right"), ("l", "left")):
            site = foot_site.format(s=side, side=word)
            assert [row[f"{side}_foot_{axis}"] for axis in "xyz"] == pytest.approx(env.data.site(site).xpos)
            knee = env.model.joint(f"{site.split('_', 1)[0]}_knee").qposadr[0]
            assert row[f"{side}_knee_home_error_rad"] == pytest.approx(
                abs(env.data.qpos[knee] - env.model.key_qpos[home, knee])
            )
        dx, dy = (row[f"r_foot_{axis}"] - row[f"l_foot_{axis}"] for axis in "xy")
        assert row["stance_width"] == pytest.approx(math.hypot(dx, dy))
        assert math.hypot(row["stance_lateral_width"], row["foot_fore_aft_offset"]) == pytest.approx(
            row["stance_width"]
        )
        if "stance_width" in info:
            assert row["stance_width"] == pytest.approx(info["stance_width"])
        assert ("leg_home_pose_error" in row) == ("leg_home_pose_error" in info)

        # Recompute site positions at the integrated qpos before comparing
        # it to the same pose turned 90 degrees about the vertical axis.
        mujoco.mj_forward(env.model, env.data)
        row = capture_stance_snapshot(env, info, 1, model_id=model_id)
        dx, dy = (row[f"r_foot_{axis}"] - row[f"l_foot_{axis}"] for axis in "xy")
        half = math.sqrt(0.5)
        yaw = np.array([half, 0.0, 0.0, half])
        mujoco.mju_mulQuat(env.data.qpos[3:7], yaw, env.data.qpos[3:7].copy())
        mujoco.mj_forward(env.model, env.data)
        turned = capture_stance_snapshot(env, info, 1, model_id=model_id)
        assert turned["r_foot_x"] - turned["l_foot_x"] == pytest.approx(-dy)
        assert turned["r_foot_y"] - turned["l_foot_y"] == pytest.approx(dx)
        for key in ("stance_width", "stance_lateral_width", "foot_fore_aft_offset", "foot_fore_aft_separation"):
            assert turned[key] == pytest.approx(row[key])
    finally:
        env.close()


@pytest.mark.parametrize("model_id", model_ids(), ids=lambda m: f"{m.species}-{m.embodiment}")
def test_the_command_columns_name_no_other_stance_column_and_read_only(model_id):
    """``<actuator>_command`` / ``_raw_mean`` / ``_joint_pos`` collide with no column the snapshot writes, on every model."""
    from environments.shared.config import load_stage_config
    from environments.shared.species_registry import get_species_config

    env = get_species_config(model_id).env_class(**load_stage_config(model_id, 1)["env_kwargs"])
    try:
        env.reset(seed=2043)
        action = np.linspace(-1.0, 1.0, env.action_space.shape[0])
        _, _, _, _, info = env.step(action)
        before = [value.copy() for value in (env.data.qpos, env.data.qvel, env.data.act, env.data.ctrl)]
        layout = actuator_layout(env)
        assert layout is not None and len(layout.names) == env.model.nu
        snapshot = capture_stance_snapshot(env, info, 1, model_id=model_id)
        columns = policy_command_columns(layout, env.data, action, raw_mean=action * 1.5)
        possible = {f"{name}_{suffix}" for name in layout.names for suffix in POLICY_COMMAND_SUFFIXES}
        assert set(columns) <= possible
        assert not possible & set(snapshot), sorted(possible & set(snapshot))
        for index, name in enumerate(layout.names):
            assert columns[f"{name}_command"] == action[index]
            assert columns[f"{name}_raw_mean"] == action[index] * 1.5
            if layout.qpos_index[index] >= 0:
                assert columns[f"{name}_joint_pos"] == env.data.qpos[layout.qpos_index[index]]
                joint = env.model.actuator_trnid[index, 0]
                assert layout.qpos_index[index] == env.model.jnt_qposadr[joint]
                assert layout.dof_index[index] == env.model.jnt_dofadr[joint]
            else:
                assert f"{name}_joint_pos" not in columns
        for actual, expected in zip((env.data.qpos, env.data.qvel, env.data.act, env.data.ctrl), before):
            np.testing.assert_array_equal(actual, expected)
    finally:
        env.close()


def test_the_command_columns_skip_what_they_cannot_read():
    layout = ActuatorLayout(("a_act", "b_act"), (0, -1), (0, -1))
    data = type("Data", (), {"qpos": np.array([0.25])})()
    assert policy_command_columns(layout, data, [0.5]) == {}
    row = policy_command_columns(layout, data, [0.5, -1.0], raw_mean=[1.0])
    assert row == {"a_act_command": 0.5, "a_act_joint_pos": 0.25, "b_act_command": -1.0}
    assert actuator_layout(object()) is None


def test_policy_raw_mean_is_none_without_a_diagonal_gaussian():
    """On a real policy it is predict's mean before the clip (``test_episode_trace.py``, which needs SB3)."""
    from unittest.mock import MagicMock

    assert policy_raw_mean(MagicMock(), np.zeros(3)) is None
    assert policy_raw_mean(object(), np.zeros(3)) is None


def _hold_env(model_id):
    from environments.shared.config import load_stage_config
    from environments.shared.species_registry import get_species_config

    return get_species_config(model_id).env_class(**load_stage_config(model_id, "hold")["env_kwargs"])


@pytest.mark.parametrize("model_id", model_ids(), ids=str)
def test_tilted_root_gyro_is_signed_and_spin_is_absolute_on_every_model(model_id):
    import mujoco

    from environments.shared.gait.balance_telemetry import heading_frames
    from environments.shared.metrics import LocomotionMetrics

    with _hold_env(model_id) as env:
        metrics = LocomotionMetrics(dt=env.dt)
        readings = []
        for spin in (-2.0, 2.0):
            env.reset(seed=3042)
            # Keep tilting the model from driving its feet through the plane.
            env.data.qpos[2] += 2.0
            env.data.qpos[3:7] = [math.cos(0.1), 0.0, -math.sin(0.1), 0.0]
            env.data.qvel[5] = spin
            mujoco.mj_forward(env.model, env.data)
            _, reward, _, _, info = env.step(np.zeros(env.model.nu))
            metrics.record_step(info, reward)
            gyro = env.data.sensordata[env._sensor_gyro_start : env._sensor_gyro_start + 3]
            assert gyro[2] * spin > 0
            readings.append(float(gyro[2]))
            row = capture_stance_snapshot(env, info, 1, model_id=model_id)
            assert row["pelvis_yaw_vel"] == row["root_gyro_z_rad_s"] == gyro[2]
            assert row["root_abs_gyro_z_rad_s"] == abs(gyro[2])
            assert row["root_gyro_norm_rad_s"] == pytest.approx(np.linalg.norm(gyro))
            _, pitch = heading_frames(env.data.xquat[env._root_body_id])
            assert row["root_pitch_deg"] == pytest.approx(pitch[0])
            assert row["land_diagnostics_revision"] == 2
            assert row["touch_min_window_s"] == env.dt and row["touch_min_substeps"] == env.frame_skip
            assert row["standard_touch_threshold_n"] == 0.1
        result = metrics.compute()
        assert result["mean_root_gyro_z_rad_s"] == pytest.approx(np.mean(readings))
        assert result["mean_root_abs_gyro_z_rad_s"] == pytest.approx(np.mean(np.abs(readings)))
        assert result["max_root_abs_gyro_z_rad_s"] == max(np.abs(readings))


@pytest.mark.parametrize("ground", [-0.2, 0.2])
def test_replay_nose_up_pitch_euler_roll_and_point_specific_clearance(monkeypatch, ground):
    import mujoco

    from environments.shared.gait.balance_telemetry import heading_frames

    with _hold_env(ModelId("tyrannosaurus_rex", "anatomical")) as env:
        env.reset(seed=3042)
        # Pitch about -Y followed by intrinsic roll about X.
        p, r = math.radians(25) / 2, math.radians(30) / 2
        env.data.qpos[3:7] = [
            math.cos(p) * math.cos(r),
            math.cos(p) * math.sin(r),
            -math.sin(p) * math.cos(r),
            math.sin(p) * math.sin(r),
        ]
        mujoco.mj_forward(env.model, env.data)
        monkeypatch.setattr(env, "_ground_height_at", lambda xy: ground + 0.01 * xy[0])
        _, info = env._get_reward_info(np.zeros(env.model.nu))
        row = capture_stance_snapshot(env, info, 1)
        _, pitch = heading_frames(env.data.xquat[env._root_body_id])
        assert row["root_pitch_deg"] == row["pelvis_pitch_deg"] == pytest.approx(25.0)
        assert row["root_pitch_deg"] == pytest.approx(pitch[0])
        assert row["root_euler_roll_deg"] == pytest.approx(30.0)
        assert row["root_left_axis_elevation_rad"] == pytest.approx(math.asin(math.cos(2 * p) * math.sin(2 * r)))
        assert row["head_tip_clearance"] == info["head_tip_z"]
        for name in ("root", "pelvis", "skull", "head_tip"):
            assert row[f"{name}_world_z_m"] == row[f"{name}_z"]
            assert row[f"{name}_clearance"] == pytest.approx(row[f"{name}_z"] - ground - 0.01 * row[f"{name}_x"])


@pytest.mark.parametrize("embodiment", ["anatomical", "robot"])
def test_compsognathus_longipes_distinguishes_reward_support_from_touch(monkeypatch, embodiment):

    with _hold_env(ModelId("compsognathus_longipes", embodiment)) as env:
        env.reset(seed=3042)
        threshold = env._contact_threshold
        for fraction, unsupported in ((0.5, 1), (0.55, 0)):
            loads = (threshold * fraction,) * 2
            monkeypatch.setattr(env, "_aggregated_foot_contact_forces", lambda: loads)
            if embodiment == "robot":
                # Give the soles the opposite result at the same strict threshold.
                ground = (threshold * (0.55 if unsupported else 0.5),) * 2
                monkeypatch.setattr(env, "_foot_floor_contact_forces", lambda: ground)
            _, info = env._get_reward_info(np.zeros(env.model.nu))
            assert info["touch_reward_sum_feet_n"] == sum(loads)
            assert info["touch_reward_threshold_n"] == threshold
            assert info["touch_reward_unsupported_duty"] == unsupported
            if embodiment == "robot":
                assert info["floor_reward_unsupported_duty"] == 1 - unsupported
                assert bool(info["reward_alive"]) == bool(unsupported)
            else:
                assert "floor_reward_unsupported_duty" not in info
                assert bool(info["reward_alive"]) == (unsupported == 0)


def test_allosaurus_partial_load_reaches_every_reader_with_both_definitions(monkeypatch):
    from environments.shared.diagnostics import with_stance_diagnostics
    from environments.shared.metrics import LocomotionMetrics

    with _hold_env(ModelId("allosaurus_fragilis", "anatomical")) as env:
        env.reset(seed=3042)
        monkeypatch.setattr(env, "_aggregated_foot_contact_forces", lambda: (0.0, 475.295))
        _, reward, _, _, info = env.step(np.zeros(env.model.nu))
        metrics = LocomotionMetrics(dt=env.dt)
        metrics.record_step(info, reward)
        generic = metrics.compute()
        panel = derive_stance_info(info)
        assert panel["unsupported_duty"] == 0
        for row in (with_stance_diagnostics(info), capture_stance_snapshot(env, info, 1)):
            assert row["touch_reward_threshold_n"] == env._contact_threshold
            assert row["touch_reward_unsupported_duty"] == 1
            assert row["standard_touch_threshold_n"] == 0.1
            assert row["standard_touch_unsupported_duty"] == 0
            for name in ("single_support_duty", "bilateral_support_duty", "unsupported_duty", "l_foot_contact_duty"):
                assert row[name] == row[f"standard_touch_{name}"] == panel[name]
                assert generic[f"mean_standard_touch_{name}"] == panel[name]
                assert generic[f"mean_touch_reward_{name}"] == row[f"touch_reward_{name}"]

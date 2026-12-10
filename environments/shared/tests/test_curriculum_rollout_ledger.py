"""The training-episode ledger (``rollout_ledger``): one row per training episode, report-only.

A real T. rex ``DummyVecEnv`` of two Monitor-wrapped envs is stepped by a
script (1,050 steps at a 300-step horizon; env 0 stands at zero action, env
1 is pushed over after its 230th step), and the callback's rows are checked
against reads taken directly from the same envs after every step, reduced
with the per-sample ``heading_observation`` helpers.  The column set is
checked on every manifest model (the touch shares on the T. rex's sole and
the Velociraptor's sole-less pad), and the failure paths on the same envs.
"""

from __future__ import annotations

import csv
import logging
import math
import types

import numpy as np
import pytest

from environments.shared.model_id import ModelId

TYRANNOSAURUS_REX = ModelId("tyrannosaurus_rex", "anatomical")
SETTLE = 200
HORIZON = 300
STEPS = 1050
PUSH_AFTER = 230

pytest.importorskip("stable_baselines3")
pytest.importorskip("mujoco")


def _vec_env(model_id=TYRANNOSAURUS_REX, n_envs=2, horizon=HORIZON, stage=None):
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    from environments.shared.config import load_all_stages
    from environments.shared.species_registry import get_species_config

    config = get_species_config(model_id)
    stages = load_all_stages(model_id)
    kwargs = dict(stages[stage if stage is not None else next(iter(stages))]["env_kwargs"])
    kwargs["max_episode_steps"] = horizon

    def make(rank):
        def init():
            env = Monitor(config.env_class(**kwargs))
            env.reset(seed=11 + rank)
            return env

        return init

    vec = VecNormalize(DummyVecEnv([make(rank) for rank in range(n_envs)]))
    vec.seed(11)
    vec.reset()
    return vec


def _callback(vec, tmp_path=None, *, model_id=TYRANNOSAURUS_REX, settle=SETTLE, flush=10**9, **kwargs):
    from stable_baselines3.common.logger import Logger

    from environments.shared.rollout_ledger import TrainingEpisodeLedgerCallback

    model = types.SimpleNamespace(get_env=lambda: vec, logger=Logger(None, []), num_timesteps=0)
    callback = TrainingEpisodeLedgerCallback(
        model_id=model_id, settle_steps=settle, ledger_dir=tmp_path, flush_every_calls=flush, **kwargs
    )
    callback.init_callback(model)
    return callback, model


def _direct_reads(unwrapped, layout):
    """The reads the ledger copies, taken directly from the env, per-sample (no vectorised frame)."""
    from environments.shared.heading_observation import body_to_world, world_to_heading

    data = unwrapped.data
    com = np.array(data.subtree_com[layout.root_body])
    rotation = body_to_world(np.array(data.xquat[layout.root_body]))
    forward = world_to_heading(rotation)[0, :2]
    left = np.array([-forward[1], forward[0]])
    feet = np.array(data.site_xpos[layout.sites]).mean(axis=0)
    return {
        "com_ahead": float(forward @ (com - feet)[:2]),
        "com_left": float(left @ (com - feet)[:2]),
        "pitch": math.degrees(math.asin(max(-1.0, min(1.0, rotation[2, 0])))),
        "roll": math.degrees(math.asin(max(-1.0, min(1.0, rotation[2, 1])))),
        "touch": np.array(data.sensordata[layout.touch_addresses]),
        "force": np.array(data.actuator_force),
    }


def _direct_spawn(unwrapped, root_body):
    """The root's horizontal velocity in its heading frame, read per sample from the env (the free joint's dofs 0-2)."""
    from environments.shared.heading_observation import body_to_world, world_to_heading

    model, data = unwrapped.model, unwrapped.data
    assert int(model.jnt_type[0]) == 0 and int(model.jnt_bodyid[0]) == root_body and int(model.jnt_dofadr[0]) == 0
    forward = world_to_heading(body_to_world(np.array(data.xquat[root_body])))[0, :2]
    velocity = np.array(data.qvel[0:2])
    return {
        "spawn_root_vel_fore_aft_mps": float(velocity @ forward),
        "spawn_root_vel_lateral_mps": float(velocity @ np.array([-forward[1], forward[0]])),
        "step_count": int(unwrapped._step_count),
    }


def _run(vec, callback, model, *, steps=STEPS, push_env=1, push_after=PUSH_AFTER, parallel=True):
    """Step *vec* with the callback attached; returns the per-env episodes of direct reads and their infos."""
    callback.on_training_start({}, {})
    nu = vec.action_space.shape[0]
    envs = vec.venv.envs
    layouts = callback._layouts
    current = [[] for _ in envs]
    finished: list[list[tuple[list, dict]]] = [[] for _ in envs]
    in_episode = [0] * len(envs)
    for _ in range(steps):
        actions = np.zeros((len(envs), nu), dtype=np.float32)
        if push_env is not None and in_episode[push_env] >= push_after:
            actions[push_env, :] = -1.0
        _obs, _rewards, dones, infos = vec.step(actions)
        model.num_timesteps += len(envs)
        callback.update_locals({"dones": dones, "infos": infos})
        assert callback.on_step() is True
        for index, done in enumerate(dones):
            if done:
                finished[index].append((current[index], infos[index]))
                current[index] = []
                in_episode[index] = 0
            else:
                in_episode[index] += 1
                if parallel:
                    current[index].append(_direct_reads(envs[index].unwrapped, layouts[index]))
    callback.on_rollout_end()
    callback.on_training_end()
    return finished


@pytest.fixture(scope="module")
def scripted(tmp_path_factory):
    directory = tmp_path_factory.mktemp("ledger")
    vec = _vec_env()
    try:
        callback, model = _callback(vec, directory, flush=500)
        finished = _run(vec, callback, model)
    finally:
        vec.close()
    with open(directory / "train_episodes.csv", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return callback, finished, rows


def _rows_of(rows, env):
    return [row for row in rows if int(row["env"]) == env]


class TestTheRows:
    def test_one_row_per_episode_with_monitors_length_return_and_the_cause(self, scripted):
        _callback_, finished, rows = scripted
        assert len(rows) == sum(len(episodes) for episodes in finished)
        causes = set()
        for env, episodes in enumerate(finished):
            mine = _rows_of(rows, env)
            assert len(mine) == len(episodes) >= 3
            for row, (_reads, info) in zip(mine, episodes):
                assert int(row["length"]) == info["episode"]["l"]
                assert float(row["return"]) == pytest.approx(info["episode"]["r"])
                expected = "truncated" if info.get("TimeLimit.truncated") else info.get("termination_reason")
                assert row["cause"] == expected
                causes.add(row["cause"])
        assert "truncated" in causes and len(causes) >= 2, causes
        assert all(row["cause"] == "truncated" for row in _rows_of(rows, 0))

    def test_the_posture_columns_match_direct_reads_reduced_per_sample(self, scripted):
        _callback_, finished, rows = scripted
        checked = 0
        for env, episodes in enumerate(finished):
            for row, (reads, _info) in zip(_rows_of(rows, env), episodes):
                window = reads[SETTLE:]
                assert len(reads) == int(row["length"]) - 1  # the terminal reading is not one of them
                assert float(row["com_fore_aft_last_m"]) == pytest.approx(reads[-1]["com_ahead"], abs=1e-12)
                assert float(row["root_pitch_last_deg"]) == pytest.approx(reads[-1]["pitch"], abs=1e-12)
                if not window:
                    assert math.isnan(float(row["com_fore_aft_mean_m"]))
                    assert math.isnan(float(row["root_pitch_mean_deg"]))
                    continue
                checked += 1
                assert float(row["com_fore_aft_mean_m"]) == pytest.approx(
                    np.mean([read["com_ahead"] for read in window]), abs=1e-12
                )
                assert float(row["root_pitch_mean_deg"]) == pytest.approx(
                    np.mean([read["pitch"] for read in window]), abs=1e-12
                )
        assert checked >= 4

    def test_the_last_reading_precedes_the_reset(self, scripted):
        """At ``done`` the env has reset: the row's last values are the pre-terminal state's, not the spawn's."""
        _callback_, finished, rows = scripted
        falls = [
            (row, reads) for row, (reads, _i) in zip(_rows_of(rows, 1), finished[1]) if row["cause"] != "truncated"
        ]
        assert falls
        for row, reads in falls:
            assert abs(float(row["root_pitch_last_deg"]) - reads[0]["pitch"]) > 1.0

    def test_the_fall_side_columns_match_direct_reads_reduced_per_sample(self, scripted):
        """Roll (+ left side up) and lateral CoM (+ left): the window means and the last pre-terminal reading."""
        _callback_, finished, rows = scripted
        checked = 0
        for env, episodes in enumerate(finished):
            for row, (reads, _info) in zip(_rows_of(rows, env), episodes):
                assert float(row["root_roll_last_deg"]) == pytest.approx(reads[-1]["roll"], abs=1e-12)
                assert float(row["com_lateral_last_m"]) == pytest.approx(reads[-1]["com_left"], abs=1e-12)
                window = reads[SETTLE:]
                if not window:
                    assert math.isnan(float(row["root_roll_mean_deg"]))
                    assert math.isnan(float(row["com_lateral_mean_m"]))
                    continue
                checked += 1
                assert float(row["root_roll_mean_deg"]) == pytest.approx(
                    np.mean([read["roll"] for read in window]), abs=1e-12
                )
                assert float(row["com_lateral_mean_m"]) == pytest.approx(
                    np.mean([read["com_left"] for read in window]), abs=1e-12
                )
        assert checked >= 4
        # Every fall of the pushed env has its last roll and lateral CoM, whatever its window.
        falls = [row for row in _rows_of(rows, 1) if row["cause"] != "truncated"]
        assert falls and all(
            math.isfinite(float(row[column]))
            for row in falls
            for column in ("root_roll_last_deg", "com_lateral_last_m")
        )

    def test_the_touch_shares_are_window_ratios_of_the_sensor_readings(self, scripted):
        callback, finished, rows = scripted
        touch = callback._layouts[0].touch
        assert [foot.label for foot in touch.feet] == ["r", "l"]
        for env, episodes in enumerate(finished):
            for row, (reads, _info) in zip(_rows_of(rows, env), episodes):
                window = reads[SETTLE:]
                if not window:
                    assert all(math.isnan(float(row[column])) for column in touch.columns)
                    continue
                sums = np.sum([read["touch"] for read in window], axis=0)
                offset = 0
                for foot in touch.feet:
                    foot_sums = sums[offset : offset + len(foot.addresses)]
                    offset += len(foot.addresses)
                    shares = [float(row[column]) for column in foot.columns]
                    expected = [*(foot_sums / foot_sums.sum()), foot_sums[1:].sum() / foot_sums.sum()]
                    assert shares == pytest.approx(expected, abs=1e-12)
                    pad, digits = shares[0], shares[-1]
                    assert pad + digits == pytest.approx(1.0, abs=1e-12)
                    assert digits == pytest.approx(sum(shares[1:-1]), abs=1e-12)

    def test_the_limited_force_fraction_is_the_evaluation_keys_definition(self, scripted):
        from environments.shared.gait.balance_telemetry import FORCE_LIMIT_FRACTION

        callback, finished, rows = scripted
        limits = callback._layouts[0].force_limits
        assert np.isfinite(limits).all()  # every T. rex actuator is force-limited
        checked = 0
        for env, episodes in enumerate(finished):
            for row, (reads, _info) in zip(_rows_of(rows, env), episodes):
                window = reads[SETTLE:]
                if not window:
                    continue
                at_limit = []
                for read in window:
                    force = read["force"]
                    limit = np.where(force >= 0.0, limits[:, 1], -limits[:, 0])
                    at_limit.append(bool(np.any(np.abs(force) / limit >= FORCE_LIMIT_FRACTION)))
                assert float(row["actuator_force_limited_fraction"]) == np.mean(at_limit)
                checked += 1
        assert checked >= 4

    def test_the_helper_counts_the_samples_at_either_limit(self):
        """``actuator_limited_fraction`` on synthetic forces (the scripted push falls before any limit binds)."""
        from environments.shared.gait.balance_telemetry import actuator_limited_fraction

        limits = np.array([[-10.0, 20.0], [-5.0, 5.0], [np.nan, np.nan]])
        force = np.array(
            [
                [19.9, 0.0, 1e9],  # 0.995 of the upper limit (the unlimited actuator never counts)
                [-9.8, 0.0, 0.0],  # 0.98 of the lower one: below
                [0.0, -4.95, 0.0],  # 0.99 of the lower one: at it
                [0.0, 0.0, 0.0],
            ]
        )
        assert actuator_limited_fraction(force, limits) == 0.5
        assert math.isnan(actuator_limited_fraction(force[:0], limits))
        assert math.isnan(actuator_limited_fraction(force, np.full((3, 2), np.nan)))

    def test_the_tensorboard_scalars_cover_the_rollouts_episodes(self, tmp_path):
        vec = _vec_env()
        try:
            callback, model = _callback(vec)
            records = []
            model.logger = types.SimpleNamespace(record=lambda *args, **kwargs: records.append((args, kwargs)))
            _run(vec, callback, model, steps=320, push_after=40, parallel=False)
        finally:
            vec.close()
        tags = {args[0]: (args[1], kwargs) for args, kwargs in records}
        assert {"rollout_balance/episodes", "rollout_balance/falls"} <= set(tags)
        assert tags["rollout_balance/episodes"][0] == len(callback.ledger)
        assert tags["rollout_balance/falls"][0] == sum(
            cause != "truncated" for cause in callback.ledger.column("cause")
        )
        assert "rollout_balance/com_fore_aft_last_falls_m" in tags
        assert all(kwargs == {"exclude": ("stdout", "log")} for _value, kwargs in tags.values())


VELOCIRAPTOR_MONGOLIENSIS = ModelId("velociraptor_mongoliensis", "anatomical")
#: Every manifest model's touch-share stems per foot: the T. rex's sole and digits II-IV, the Velociraptor's
#: metatarsal pad (no sole) and its hinged digits III and IV; no other model has a pad sensor beside a digit one.
TOUCH_STEMS = {
    TYRANNOSAURUS_REX: ("pad", "toe_d2", "toe_d3", "toe_d4", "digits"),
    VELOCIRAPTOR_MONGOLIENSIS: ("pad", "toe_d3", "toe_d4", "digits"),
    ModelId("compsognathus_longipes", "anatomical"): (),
    ModelId("compsognathus_longipes", "robot"): (),
    ModelId("dibothrosuchus_elaphros", "anatomical"): (),
    ModelId("brachiosaurus_altithorax", "anatomical"): (),
    ModelId("triceratops_horridus", "robot"): (),
    ModelId("allosaurus_fragilis", "anatomical"): (),
}


class TestTheColumnSet:
    def test_the_touch_stems_cover_every_manifest_model(self):
        """Every manifest model's layout (the Allosaurus's too: no force-limited actuator, so not run below)."""
        from environments.shared.species_names import model_ids

        assert set(TOUCH_STEMS) == set(model_ids())
        for model_id, stems in TOUCH_STEMS.items():
            layout, _names = _layout_of(model_id)
            expected = [f"{label}_touch_share_{stem}" for label in ("r", "l") for stem in stems]
            assert list(layout.touch.columns) == expected, model_id

    @pytest.mark.parametrize(
        "model_id",
        [
            TYRANNOSAURUS_REX,
            ModelId("compsognathus_longipes", "anatomical"),
            ModelId("compsognathus_longipes", "robot"),
            ModelId("dibothrosuchus_elaphros", "anatomical"),
            VELOCIRAPTOR_MONGOLIENSIS,
            ModelId("brachiosaurus_altithorax", "anatomical"),
            ModelId("triceratops_horridus", "robot"),
        ],
        ids=str,
    )
    def test_the_touch_shares_exist_on_the_tyrannosaurus_rex_and_the_velociraptor_mongoliensis(
        self, model_id, tmp_path
    ):
        from environments.shared.rollout_ledger import TRAIN_LEDGER_FIXED_COLUMNS, TRAIN_LEDGER_SIDE_COLUMNS

        vec = _vec_env(model_id, n_envs=1, horizon=6)
        try:
            callback, model = _callback(vec, tmp_path, model_id=model_id, settle=0)
            _run(vec, callback, model, steps=7, push_env=None, parallel=False)
        finally:
            vec.close()
        with open(tmp_path / "train_episodes.csv", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            header, rows = list(reader.fieldnames or []), list(reader)
        touch = [column for column in header if "_touch_share_" in column]
        if model_id == TYRANNOSAURUS_REX:
            assert touch == [
                f"{label}_touch_share_{stem}"
                for label in ("r", "l")
                for stem in ("pad", "toe_d2", "toe_d3", "toe_d4", "digits")
            ]
        else:
            assert touch == [f"{label}_touch_share_{stem}" for label in ("r", "l") for stem in TOUCH_STEMS[model_id]]
        # The fall-side, spawn and episode-index columns follow the touch shares on every model.
        assert header == [*TRAIN_LEDGER_FIXED_COLUMNS, *touch, *TRAIN_LEDGER_SIDE_COLUMNS]
        assert not [column for column in header if column.endswith("_digit_share")]  # a foot rail's suffix
        assert len(rows) == 1 and math.isfinite(float(rows[0]["actuator_force_limited_fraction"]))
        assert math.isfinite(float(rows[0]["com_fore_aft_mean_m"]))
        assert all(math.isfinite(float(rows[0][column])) for column in TRAIN_LEDGER_SIDE_COLUMNS)
        assert rows[0]["env_episode"] == "0"


def _layout_of(model_id):
    """The model's ``_EnvLayout`` (the callback's own description), and the touch sensors' names by address."""
    vec = _vec_env(model_id, n_envs=1, horizon=6)
    try:
        callback, _model = _callback(vec, model_id=model_id)
        env = vec.venv.envs[0].unwrapped
        layout = callback._layout_of(env)
        model = env.model
        names = {int(model.sensor_adr[sensor]): str(model.sensor(sensor).name) for sensor in range(model.nsensor)}
    finally:
        vec.close()
    return layout, names


def _legacy_touch_columns(readings, layout, *, settle_steps):
    """The touch-share reduction as it stood before sole-less feet had a layout, verbatim (the identity check)."""
    n_feet = len(layout.sites)
    start = 7 + 3 * n_feet
    touch = readings[:, start : start + len(layout.touch.addresses)]
    out = {}
    if readings.shape[0] > settle_steps:
        sums = touch[slice(int(settle_steps), None)].sum(axis=0)
        offset = 0
        for foot in layout.touch.feet:
            foot_sums = sums[offset : offset + len(foot.addresses)]
            offset += len(foot.addresses)
            total = float(foot_sums.sum())
            if total > 0.0:
                for column, value in zip(foot.columns, (*foot_sums, foot_sums[1:].sum())):
                    out[column] = float(value) / total
    return out


class TestTheTouchLayout:
    """Which sensor is a foot's pad and which a digit's, with a sole (the T. rex) and without one (the Velociraptor)."""

    def test_the_tyrannosaurus_rex_keeps_its_sensors_columns_and_values(self):
        from environments.shared.rollout_ledger import episode_columns

        layout, names = _layout_of(TYRANNOSAURUS_REX)
        touch = layout.touch
        assert [(foot.label, foot.stems) for foot in touch.feet] == [
            ("r", ("pad", "toe_d2", "toe_d3", "toe_d4")),
            ("l", ("pad", "toe_d2", "toe_d3", "toe_d4")),
        ]
        assert [names[address] for address in touch.addresses] == [
            f"{label}_{name}_touch" for label in ("r", "l") for name in ("foot", "toe_d2", "toe_d3", "toe_d4")
        ]
        # The reduction, now shared with the evaluation, gives the same floats bit for bit; a foot with no load in
        # its window reads NaN.
        rng = np.random.default_rng(3)
        readings = rng.uniform(0.0, 50.0, size=(40, layout.width))
        start = 7 + 3 * len(layout.sites)
        readings[:, start + 4 : start + 8] = 0.0  # the left foot's four sensors
        out = episode_columns(readings, layout, settle_steps=12)
        legacy = _legacy_touch_columns(readings, layout, settle_steps=12)
        assert set(legacy) == {column for column in touch.columns if column.startswith("r_")}
        assert all(out[column] == value for column, value in legacy.items())
        assert all(math.isnan(out[column]) for column in touch.columns if column.startswith("l_"))
        shares = touch.shares(readings[12:, start : start + 8].sum(axis=0))
        assert list(shares) == list(touch.columns)
        assert all(shares[column] == value for column, value in legacy.items())

    def test_a_sole_less_foot_takes_its_pad_and_digits_from_its_hinges(self):
        """The Velociraptor's morphology names no MTP joint (its rule needs a sole), so the layout finds the hinges.

        Digits III and IV are capsules on children of the metatarsus, each on one hinge; the metatarsal pad's sensor
        (``r_foot_touch``) sits on the metatarsus, the pad capsule's body.
        """
        from environments.shared.gait.morphology import Morphology

        layout, names = _layout_of(VELOCIRAPTOR_MONGOLIENSIS)
        touch = layout.touch
        assert [(foot.label, foot.stems) for foot in touch.feet] == [
            ("r", ("pad", "toe_d3", "toe_d4")),
            ("l", ("pad", "toe_d3", "toe_d4")),
        ]
        assert [names[address] for address in touch.addresses] == [
            f"{label}_{name}_touch" for label in ("r", "l") for name in ("foot", "toe_d3", "toe_d4")
        ]
        vec = _vec_env(VELOCIRAPTOR_MONGOLIENSIS, n_envs=1, horizon=6)
        try:
            morphology = Morphology.from_env(vec.venv.envs[0].unwrapped, VELOCIRAPTOR_MONGOLIENSIS)
        finally:
            vec.close()
        assert all(foot.sole_geom < 0 for foot in morphology.feet)
        assert set(morphology.support_geom_mtp) == {-1}
        assert morphology.support_geom_names[:3] == ("r_mtp_pad", "r_toe_d3_geom", "r_toe_d4_geom")

    def test_the_velociraptors_shares_are_window_ratios_of_its_sensor_readings(self, tmp_path):
        vec = _vec_env(VELOCIRAPTOR_MONGOLIENSIS, n_envs=1)
        try:
            callback, model = _callback(vec, tmp_path, model_id=VELOCIRAPTOR_MONGOLIENSIS)
            finished = _run(vec, callback, model, steps=2 * HORIZON + 1, push_env=None)
        finally:
            vec.close()
        touch = callback._layouts[0].touch
        assert touch.columns == tuple(
            f"{label}_touch_share_{stem}" for label in "rl" for stem in TOUCH_STEMS[VELOCIRAPTOR_MONGOLIENSIS]
        )
        rows = [
            {column: callback.ledger.column(column)[row] for column in touch.columns} for row in range(len(finished[0]))
        ]
        assert len(rows) == 2
        for row, (reads, info) in zip(rows, finished[0]):
            assert info.get("TimeLimit.truncated")  # the statue stands
            sums = np.sum([read["touch"] for read in reads[SETTLE:]], axis=0)
            offset = 0
            for foot in touch.feet:
                foot_sums = sums[offset : offset + len(foot.addresses)]
                offset += len(foot.addresses)
                expected = [*(foot_sums / foot_sums.sum()), foot_sums[1:].sum() / foot_sums.sum()]
                shares = [row[column] for column in foot.columns]
                assert shares == pytest.approx(expected, abs=1e-12)
                assert 0.0 < shares[0] < 1.0 and shares[0] + shares[-1] == pytest.approx(1.0, abs=1e-12)


def _quat(*, yaw_deg=0.0, roll_deg=0.0, pitch_deg=0.0):
    """wxyz of a yaw about world z, then a nose-up pitch, then a roll about the body's forward (x) axis."""
    import mujoco

    def about(axis, degrees):
        half = math.radians(degrees) / 2.0
        return np.array([math.cos(half), *(math.sin(half) * np.asarray(axis, dtype=np.float64))])

    turned, quat = np.zeros(4), np.zeros(4)
    mujoco.mju_mulQuat(turned, about((0.0, 0.0, 1.0), yaw_deg), about((0.0, -1.0, 0.0), pitch_deg))
    mujoco.mju_mulQuat(quat, turned, about((1.0, 0.0, 0.0), roll_deg))
    return quat


class TestTheFallSideAndSpawn:
    """The sign conventions on synthetic poses, and the spawn read where each reset leaves it on a real env."""

    def test_the_roll_is_left_side_up_and_the_lateral_offset_and_spawn_point_to_the_left(self):
        from environments.shared.heading_observation import body_to_world
        from environments.shared.rollout_ledger import SIDE_COLUMNS, side_columns, spawn_velocity

        # Facing world +y (yaw 90), so the animal's left is world -x; the left side raised 10 degrees.
        raised = _quat(yaw_deg=90.0, roll_deg=10.0)
        assert body_to_world(raised)[2, 1] > 0.0  # the body's leftward axis points up
        lowered = _quat(yaw_deg=90.0, roll_deg=-5.0)
        quats = np.array([raised] * 4 + [lowered])
        feet = np.tile(np.array([[0.1, 2.0, 0.0], [-0.1, 2.0, 0.0]]), (5, 1, 1))  # their mean at (0, 2)
        com = np.array([[-0.05, 2.03, 0.9]] * 4 + [[0.02, 1.9, 0.8]])  # 0.05 m to the left, then 0.02 m right
        out = side_columns(com, quats, feet, settle_steps=2)
        assert list(out) == list(SIDE_COLUMNS)
        assert out["root_roll_last_deg"] == pytest.approx(-5.0, abs=1e-9)
        assert out["root_roll_mean_deg"] == pytest.approx((10.0 + 10.0 - 5.0) / 3.0, abs=1e-9)
        assert out["com_lateral_last_m"] == pytest.approx(-0.02, abs=1e-12)
        assert out["com_lateral_mean_m"] == pytest.approx((0.05 + 0.05 - 0.02) / 3.0, abs=1e-12)
        # Facing world +x the left is world +y; an episode that ends inside the settle window has no mean.
        ahead = side_columns(np.array([[0.0, 2.04, 0.9]]), np.array([_quat(roll_deg=-7.0)]), feet[:1], settle_steps=2)
        assert ahead["root_roll_last_deg"] == pytest.approx(-7.0) and ahead["com_lateral_last_m"] == pytest.approx(0.04)
        assert math.isnan(ahead["root_roll_mean_deg"]) and math.isnan(ahead["com_lateral_mean_m"])
        empty = side_columns(np.zeros((0, 3)), np.zeros((0, 4)), feet[:0], settle_steps=0)
        assert all(math.isnan(value) for value in empty.values())
        # The spawn: world (-0.03, 0.02) is 0.02 m/s forward and 0.03 m/s to the left of an animal facing +y; the
        # vertical part, a nose-up pitch and a roll move neither (the heading frame is horizontal).
        pitched = _quat(yaw_deg=90.0, pitch_deg=20.0, roll_deg=-5.0)
        assert spawn_velocity(pitched, np.array([-0.03, 0.02, 0.5])) == pytest.approx(
            {"spawn_root_vel_fore_aft_mps": 0.02, "spawn_root_vel_lateral_mps": 0.03}, abs=1e-12
        )
        assert spawn_velocity(_quat(), np.array([0.01, -0.04])) == pytest.approx(
            {"spawn_root_vel_fore_aft_mps": 0.01, "spawn_root_vel_lateral_mps": -0.04}, abs=1e-12
        )

    def test_a_spawn_is_read_only_from_a_freshly_reset_env_with_a_free_root(self):
        from types import SimpleNamespace

        from environments.shared.rollout_ledger import read_spawn

        qvel = np.array([9.0, 0.03, -0.01, 0.2, 0.0, 0.0, 0.0])
        xquat = np.array([[1.0, 0.0, 0.0, 0.0], _quat(yaw_deg=180.0)])
        env = SimpleNamespace(_step_count=0, data=SimpleNamespace(qvel=qvel, xquat=xquat))
        before = (qvel.copy(), xquat.copy())
        # Body 1's free joint at dof 1: facing world -x, so world (0.03, -0.01) is 0.03 back and 0.01 m/s left.
        assert read_spawn(env, 1, 1) == pytest.approx(
            {"spawn_root_vel_fore_aft_mps": -0.03, "spawn_root_vel_lateral_mps": 0.01}, abs=1e-12
        )
        assert np.array_equal(qvel, before[0]) and np.array_equal(xquat, before[1])  # copies only
        for stale in (SimpleNamespace(_step_count=3, data=env.data), SimpleNamespace(data=env.data)):
            assert all(math.isnan(value) for value in read_spawn(stale, 1, 1).values())
        assert all(math.isnan(value) for value in read_spawn(env, 1, -1).values())  # no free joint

    def test_each_rows_spawn_is_the_state_its_reset_left_and_the_index_counts_the_envs_episodes(self, tmp_path):
        """The first episode's spawn is read at training start, every later one at the ``done`` that reset into it."""
        vec = _vec_env(horizon=40)
        try:
            callback, model = _callback(vec, tmp_path, settle=10)
            envs = vec.venv.envs
            root = callback._layout_of(envs[0]).root_body
            resets = [[_direct_spawn(env.unwrapped, root)] for env in envs]  # the state vec.reset() left
            for index, env in enumerate(envs):

                def recording(*args, _env=env, _index=index, _reset=env.reset, **kwargs):
                    out = _reset(*args, **kwargs)
                    resets[_index].append(_direct_spawn(_env.unwrapped, root))
                    return out

                env.reset = recording
            _run(vec, callback, model, steps=130, push_after=15, parallel=False)
        finally:
            vec.close()
        ledger = callback.ledger
        envs_of = ledger.column("env")
        for index in range(2):
            mine = [row for row, env in enumerate(envs_of) if env == index]
            assert len(mine) >= 3
            assert [ledger.column("env_episode")[row] for row in mine] == list(range(len(mine)))
            for episode, row in enumerate(mine):
                expected = resets[index][episode]
                assert expected["step_count"] == 0
                for column in ("spawn_root_vel_fore_aft_mps", "spawn_root_vel_lateral_mps"):
                    assert ledger.column(column)[row] == pytest.approx(expected[column], abs=1e-15)
        spawns = ledger.column("spawn_root_vel_lateral_mps")
        assert len(set(spawns)) == len(spawns) and all(value != 0.0 for value in spawns)  # each reset draws its own

    def test_learn_resets_the_envs_before_training_start_on_a_fresh_start_and_on_a_resume(self, tmp_path):
        """SB3's ``learn()`` resets in ``_setup_learn``, before ``on_training_start``; without a reset it reads NaN."""
        import torch
        from stable_baselines3 import PPO

        from environments.shared.rollout_ledger import SPAWN_COLUMNS, TrainingEpisodeLedgerCallback

        def ledger():
            return TrainingEpisodeLedgerCallback(
                model_id=TYRANNOSAURUS_REX, settle_steps=0, ledger_dir=None, flush_every_calls=10**9
            )

        def spawn_of(callback, row=0):
            return {column: callback.ledger.column(column)[row] for column in SPAWN_COLUMNS}

        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        vec = _vec_env(n_envs=1, horizon=20)
        try:
            env = vec.venv.envs[0]
            root = ledger()._layout_of(env).root_body
            resets: list[dict] = []
            reset = env.reset

            def recording(*args, **kwargs):
                out = reset(*args, **kwargs)
                resets.append(_direct_spawn(env.unwrapped, root))
                return out

            env.reset = recording
            model = PPO("MlpPolicy", vec, n_steps=32, batch_size=32, n_epochs=1, seed=0, device="cpu")
            fresh, count = ledger(), len(resets)
            model.learn(total_timesteps=32, callback=fresh)
            assert len(fresh.ledger) >= 1 and fresh.ledger.column("env_episode")[0] == 0
            assert spawn_of(fresh) == pytest.approx({key: resets[count][key] for key in SPAWN_COLUMNS}, abs=1e-15)
            model.save(tmp_path / "model.zip")
            loaded = PPO.load(tmp_path / "model.zip", env=vec, device="cpu")  # the trainer's resume load
            resumed, count = ledger(), len(resets)
            loaded.learn(total_timesteps=32, callback=resumed, reset_num_timesteps=False)
            assert spawn_of(resumed) == pytest.approx({key: resets[count][key] for key in SPAWN_COLUMNS}, abs=1e-15)
            # learn() again without a reset: the env is mid-episode, so its first row's spawn is unknown.
            assert env.unwrapped._step_count != 0
            again = ledger()
            loaded.learn(total_timesteps=32, callback=again, reset_num_timesteps=False)
            assert all(math.isnan(value) for value in spawn_of(again).values())
            assert len(again.ledger) >= 2 and all(math.isfinite(value) for value in spawn_of(again, 1).values())
        finally:
            vec.close()
            torch.set_num_threads(threads)


class TestFailuresCostTheTelemetryOnly:
    def test_a_raising_read_gives_that_envs_rows_nan_once_and_the_run_goes_on(self, tmp_path, caplog):
        vec = _vec_env()
        try:
            callback, model = _callback(vec, tmp_path, settle=0)
            original = callback._read

            def flaky(index):
                if index == 1:
                    raise RuntimeError("mjData read failed")
                original(index)

            callback._read = flaky
            with caplog.at_level(logging.WARNING, logger="environments.shared.rollout_ledger"):
                _run(vec, callback, model, steps=620, push_env=None, parallel=False)
        finally:
            vec.close()
        assert len([r for r in caplog.records if "could not read" in r.getMessage()]) == 1
        ledger = callback.ledger
        assert ledger.column("env") == [0, 1, 0, 1]
        com = ledger.column("com_fore_aft_mean_m")
        assert math.isfinite(com[0]) and math.isfinite(com[2])
        assert math.isnan(com[1]) and math.isnan(com[3])
        assert ledger.column("length") == [HORIZON] * 4 and ledger.column("cause") == ["truncated"] * 4

    def test_envs_in_other_processes_keep_the_outcome_columns(self, tmp_path, caplog):
        """A SubprocVecEnv's envs cannot be read: the rows keep the outcome and read NaN elsewhere, one warning."""
        from environments.shared.rollout_ledger import TRAIN_LEDGER_FIXED_COLUMNS, TRAIN_LEDGER_SIDE_COLUMNS

        vec = _vec_env(n_envs=1, horizon=5)
        try:
            stub = types.SimpleNamespace(num_envs=1)  # no envs, no venv: what _in_process_envs cannot see into
            callback, model = _callback(vec, tmp_path, settle=0)
            model.get_env = lambda: stub
            with caplog.at_level(logging.WARNING, logger="environments.shared.rollout_ledger"):
                callback.on_training_start({}, {})
                for _ in range(11):
                    _obs, _rewards, dones, infos = vec.step(np.zeros((1, vec.action_space.shape[0]), np.float32))
                    model.num_timesteps += 1
                    callback.update_locals({"dones": dones, "infos": infos})
                    callback.on_step()
                callback.on_training_end()
        finally:
            vec.close()
        assert len([r for r in caplog.records if "not in this process" in r.getMessage()]) == 1
        ledger = callback.ledger
        assert ledger.columns == (*TRAIN_LEDGER_FIXED_COLUMNS, *TRAIN_LEDGER_SIDE_COLUMNS)
        assert ledger.column("length") == [5, 5] and ledger.column("cause") == ["truncated", "truncated"]
        assert all(math.isnan(value) for value in ledger.column("com_fore_aft_mean_m"))
        # The fall side and the spawn read NaN too; the episode index needs no read.
        assert all(math.isnan(value) for column in TRAIN_LEDGER_SIDE_COLUMNS[:-1] for value in ledger.column(column))
        assert ledger.column("env_episode") == [0, 1]

    def test_a_raising_spawn_read_gives_nan_spawns_once_and_the_rows_go_on(self, tmp_path, caplog, monkeypatch):
        """The spawn is read apart from the episode's buffer (at training start and at each done): when it raises, the
        spawn columns read NaN with one warning, and the outcome, the measured columns and env_episode are kept."""
        from environments.shared import rollout_ledger
        from environments.shared.rollout_ledger import SIDE_COLUMNS, SPAWN_COLUMNS

        calls = []

        def boom(*_args, **_kwargs):
            calls.append(1)
            raise RuntimeError("spawn read failed")

        # _read_spawn looks read_spawn up in the module when it is called.
        monkeypatch.setattr(rollout_ledger, "read_spawn", boom)
        vec = _vec_env(n_envs=1, horizon=5)
        try:
            callback, model = _callback(vec, tmp_path, settle=0)
            with caplog.at_level(logging.WARNING, logger="environments.shared.rollout_ledger"):
                callback.on_training_start({}, {})
                for _ in range(11):
                    _obs, _rewards, dones, infos = vec.step(np.zeros((1, vec.action_space.shape[0]), np.float32))
                    model.num_timesteps += 1
                    callback.update_locals({"dones": dones, "infos": infos})
                    assert callback.on_step() is True
                callback.on_training_end()
        finally:
            vec.close()
        # One read at training start and one at each of the two dones, every one raising; a single warning.
        assert len(calls) == 3
        warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert len(warnings) == 1 and "could not read training env 0's spawn" in warnings[0].getMessage()
        ledger = callback.ledger
        assert ledger.column("length") == [5, 5] and ledger.column("cause") == ["truncated", "truncated"]
        assert ledger.column("env_episode") == [0, 1]
        assert all(math.isnan(value) for column in SPAWN_COLUMNS for value in ledger.column(column))
        assert all(math.isfinite(value) for value in ledger.column("com_fore_aft_mean_m"))
        assert all(math.isfinite(value) for column in SIDE_COLUMNS for value in ledger.column(column))
        assert all(math.isfinite(value) for value in ledger.column("r_touch_share_pad"))

    def test_it_writes_nothing_to_the_env_and_returns_true(self):
        vec = _vec_env(n_envs=1, horizon=50)
        try:
            env = vec.venv.envs[0].unwrapped
            callback, model = _callback(vec, settle=0)
            callback.on_training_start({}, {})
            before = (env.data.qpos.copy(), env.data.qvel.copy(), env.data.act.copy(), env.data.time)
            callback.update_locals({"dones": np.array([False]), "infos": [{}]})
            assert callback.on_step() is True
            after = (env.data.qpos.copy(), env.data.qvel.copy(), env.data.act.copy(), env.data.time)
        finally:
            vec.close()
        assert all(np.array_equal(a, b) for a, b in zip(before[:3], after[:3])) and before[3] == after[3]


class TestTheFileAndTheResume:
    def test_the_file_is_written_on_the_checkpoint_cadence_and_at_training_end(self, tmp_path, monkeypatch):
        from environments.shared import episode_ledger

        vec = _vec_env(n_envs=1, horizon=5)
        written = []
        try:
            callback, model = _callback(vec, tmp_path, settle=0, flush=7)
            original = episode_ledger.EpisodeLedger.write

            def spy(ledger):
                wrote = original(ledger)
                written.append((callback.n_calls, wrote))
                return wrote

            monkeypatch.setattr(episode_ledger.EpisodeLedger, "write", spy)
            _run(vec, callback, model, steps=30, push_env=None, parallel=False)
        finally:
            vec.close()
        assert [calls for calls, _wrote in written] == [7, 14, 21, 28, 30]
        assert all(wrote for _calls, wrote in written)  # an episode ended between every two writes
        with open(tmp_path / "train_episodes.csv", newline="", encoding="utf-8") as handle:
            assert len(list(csv.DictReader(handle))) == 6

    def test_a_resume_keeps_the_prior_rows_at_or_before_the_resumed_step(self, tmp_path):
        vec = _vec_env(n_envs=1, horizon=5)
        try:
            first, model = _callback(vec, tmp_path, settle=0)
            _run(vec, first, model, steps=20, push_env=None, parallel=False)
            assert first.ledger.column("timesteps") == [5, 10, 15, 20]
            second, model = _callback(vec, tmp_path, settle=0)
            assert second.seed_prior_record(tmp_path, max_timesteps=12) == 2
            model.num_timesteps = 12
            _run(vec, second, model, steps=5, push_env=None, parallel=False)
        finally:
            vec.close()
        with open(tmp_path / "train_episodes.csv", newline="", encoding="utf-8") as handle:
            assert [int(row["timesteps"]) for row in csv.DictReader(handle)] == [5, 10, 17]

    def test_a_velociraptor_mongoliensis_resume_from_a_file_without_touch_shares_keeps_its_rows(self, tmp_path):
        """A prior session's file from before the Velociraptor had touch shares seeds; its rows read empty there."""
        from environments.shared.rollout_ledger import TRAIN_LEDGER_FIXED_COLUMNS, TRAIN_LEDGER_SIDE_COLUMNS

        vec = _vec_env(VELOCIRAPTOR_MONGOLIENSIS, n_envs=1, horizon=5)
        try:
            first, model = _callback(vec, tmp_path, model_id=VELOCIRAPTOR_MONGOLIENSIS, settle=0)
            _run(vec, first, model, steps=20, push_env=None, parallel=False)
            path = tmp_path / "train_episodes.csv"
            with open(path, newline="", encoding="utf-8") as handle:
                prior = list(csv.DictReader(handle))
            with open(path, "w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(TRAIN_LEDGER_FIXED_COLUMNS), extrasaction="ignore")
                writer.writeheader()
                writer.writerows(prior)
            second, model = _callback(vec, tmp_path, model_id=VELOCIRAPTOR_MONGOLIENSIS, settle=0)
            assert second.seed_prior_record(tmp_path, max_timesteps=12) == 2
            model.num_timesteps = 12
            _run(vec, second, model, steps=5, push_env=None, parallel=False)
            summary = second.summary(timesteps=17)
        finally:
            vec.close()
        touch = second._layouts[0].touch.columns
        with open(path, newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            header, rows = list(reader.fieldnames or []), list(reader)
        assert header == [*TRAIN_LEDGER_FIXED_COLUMNS, *touch, *TRAIN_LEDGER_SIDE_COLUMNS] and len(touch) == 8
        assert [int(row["timesteps"]) for row in rows] == [5, 10, 17]
        assert [{column: row[column] for column in TRAIN_LEDGER_FIXED_COLUMNS} for row in rows[:2]] == [
            {column: row[column] for column in TRAIN_LEDGER_FIXED_COLUMNS} for row in prior[:2]
        ]
        assert all(row[column] == "" for row in rows[:2] for column in (*touch, *TRAIN_LEDGER_SIDE_COLUMNS))
        assert all(0.0 <= float(rows[2][column]) <= 1.0 for column in touch)
        assert summary["touch_shares"]["r"]["pad"] == float(rows[2]["r_touch_share_pad"])

    def test_the_summary_covers_its_window_and_the_session(self, scripted):
        callback, _finished, rows = scripted
        summary = callback.summary(timesteps=2 * STEPS)
        assert summary["episodes"] == len(rows) and summary["episodes_total"] == len(rows)
        falls = [row for row in rows if row["cause"] != "truncated"]
        assert summary["falls"] == summary["falls_total"] == len(falls) > 0
        assert summary["fall_fraction"] == pytest.approx(len(falls) / len(rows))
        assert summary["com_fore_aft_last_falls_m"] == pytest.approx(
            np.mean([float(row["com_fore_aft_last_m"]) for row in falls])
        )
        assert set(summary["touch_shares"]) == {"r", "l"}
        assert set(summary["touch_shares"]["r"]) == {"pad", "toe_d2", "toe_d3", "toe_d4", "digits"}
        later = callback.summary(timesteps=2 * STEPS + callback.window_timesteps)
        assert later["episodes"] == 0 and later["episodes_total"] == len(rows)


def _core_callbacks(tmp_path, monkeypatch, *, model_id, n_envs=4, save_freq=400):
    """``train_base._build_core_callbacks`` for the T. rex stance (its mkdtemp dirs kept in tmp_path)."""
    import tempfile

    from stable_baselines3.common.callbacks import CheckpointCallback
    from stable_baselines3.common.vec_env import DummyVecEnv

    from environments.shared.config import load_stage_config
    from environments.shared.train_base import _build_core_callbacks

    from .tiny_env_helpers import tiny_env_class

    scratch = tmp_path / "scratch"
    scratch.mkdir(exist_ok=True)
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    eval_env = DummyVecEnv([tiny_env_class()])
    try:
        callbacks, _, _ = _build_core_callbacks(
            {"CheckpointCallback": CheckpointCallback},
            eval_env,
            tmp_path / "models",
            tmp_path / "logs",
            1,
            n_envs,
            100,
            save_freq,
            0,
            load_stage_config(TYRANNOSAURUS_REX, "stance"),
            model_id=model_id,
            seed=42,  # a reseeded stance's evaluation needs the run's seed (decision D-D80 (3))
        )
    finally:
        eval_env.close()
    return callbacks


class TestTheTrainerWiring:
    def test_the_ledger_runs_after_the_checkpoint_and_diagnostics_callbacks_on_their_cadence(
        self, tmp_path, monkeypatch
    ):
        from stable_baselines3.common.callbacks import CheckpointCallback

        from environments.shared.diagnostics import DiagnosticsCallback
        from environments.shared.rollout_ledger import TrainingEpisodeLedgerCallback

        callbacks = _core_callbacks(tmp_path, monkeypatch, model_id=TYRANNOSAURUS_REX)
        kinds = [type(callback) for callback in callbacks]
        assert kinds.count(TrainingEpisodeLedgerCallback) == 1
        ledger = callbacks[kinds.index(TrainingEpisodeLedgerCallback)]
        assert kinds.index(CheckpointCallback) < kinds.index(DiagnosticsCallback) < kinds.index(type(ledger))
        assert ledger.flush_every_calls == callbacks[kinds.index(CheckpointCallback)].save_freq == 100
        assert ledger.settle_steps == 200 and ledger.model_id == TYRANNOSAURUS_REX
        assert ledger.ledger.path == tmp_path / "logs" / "train_episodes.csv"

    def test_without_a_model_there_is_no_ledger(self, tmp_path, monkeypatch):
        from environments.shared.rollout_ledger import TrainingEpisodeLedgerCallback, build_training_ledger_callback

        callbacks = _core_callbacks(tmp_path, monkeypatch, model_id=None)
        assert not [callback for callback in callbacks if isinstance(callback, TrainingEpisodeLedgerCallback)]
        assert (
            build_training_ledger_callback(
                model_id=TYRANNOSAURUS_REX, stage_config={}, log_dir=None, flush_every_calls=1
            )
            is None
        )

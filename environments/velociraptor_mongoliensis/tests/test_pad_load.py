"""The velociraptor's pad-load term (arm C of the 2026-11 stance investigation).

``docs/investigations/velociraptor_stance_2026_11/ARM_C_PLAN.md`` part 3
defines it: each foot's metatarsal-pad touch and whole-foot touch, each the
substep mean of a control step, averaged over ``pad_load_window_s`` from the
statue's nominal load at reset; the pad's share of the averaged load (0 on a
foot carrying ``pad_load_min_foot_force`` or less), charged outside
``[pad_load_share_lower, pad_load_share_upper]``; the reward ``-w`` times the
mean of the two feet's charges.  Off by default and carved out of the task
fingerprint while off, as the raptor's other opt-in stance terms are.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from environments.shared.config import build_env, load_stage_config
from environments.shared.model_id import ModelId
from environments.velociraptor_mongoliensis.anatomical.env import VelociraptorMongoliensisAnatomicalEnv

MODEL_ID = ModelId("velociraptor_mongoliensis", "anatomical")
#: The term's six kwargs and their constructor defaults (ARM_C_PLAN.md part 3's table).
DEFAULTS = {
    "pad_load_weight": 0.0,
    "pad_load_share_lower": 0.25,
    "pad_load_share_upper": 0.45,
    "pad_load_window_s": 0.5,
    "pad_load_min_foot_force": 14.7,
    "pad_load_nominal_share": 0.30,
}
#: Every info key the term emits while on.
ON_KEYS = ("r_pad_load_share", "l_pad_load_share", "pad_load_charge", "reward_pad_load")


def _stance_kwargs(**overrides):
    """The committed stance's ``[env]`` kwargs, with *overrides*."""
    kwargs = dict(load_stage_config(MODEL_ID, "stance")["env_kwargs"])
    kwargs.update(overrides)
    return kwargs


def _zero(env):
    return np.zeros(env.action_space.shape, dtype=np.float32)


def _ankle_hold(env, degrees: dict[str, float]) -> np.ndarray:
    """The constant action that holds each named ankle servo's target *degrees* from home (MuJoCo's sign)."""
    action = np.zeros(env.model.nu)
    for side, offset_deg in degrees.items():
        actuator = env.model.actuator(f"{side}_ankle_act").id
        home = env._home_ctrl[actuator]
        low, high = env.model.actuator_ctrlrange[actuator]
        offset = np.deg2rad(offset_deg)
        action[actuator] = offset / (home - low) if offset < 0.0 else offset / (high - home)
    return action.astype(np.float32)


def _episode_charge(env, seed: int, action: np.ndarray) -> float:
    """The term's charge over one episode from ``reset(seed=seed)`` under a constant *action* (positive)."""
    env.reset(seed=seed)
    total = 0.0
    while True:
        _, _, terminated, truncated, info = env.step(action)
        total -= info["reward_pad_load"]
        if terminated or truncated:
            return total


@pytest.fixture(scope="module")
def pinned_env():
    """The stance's [env] at w = 1, shared by the calibration pins."""
    env = VelociraptorMongoliensisAnatomicalEnv(**_stance_kwargs(pad_load_weight=1.0))
    yield env
    env.close()


class TestOff:
    """Off by default: no state it reads changes the reward, no info key, no task fingerprint."""

    def test_its_defaults_are_the_plans_and_switch_it_off(self):
        env = VelociraptorMongoliensisAnatomicalEnv()
        try:
            assert {name: getattr(env, name) for name in DEFAULTS} == DEFAULTS
            assert not env._pad_load_on and not env._pad_load_tracked()
        finally:
            env.close()

    def test_off_its_settings_are_inert_bit_for_bit_and_it_emits_no_info_key(self):
        """At weight 0 every other setting changes nothing: rewards, observations and infos are identical."""
        changed = {
            "pad_load_share_lower": 0.1,
            "pad_load_share_upper": 0.9,
            "pad_load_window_s": 0.05,
            "pad_load_min_foot_force": 60.0,
            "pad_load_nominal_share": 0.9,
        }
        envs = (
            VelociraptorMongoliensisAnatomicalEnv(**_stance_kwargs()),
            VelociraptorMongoliensisAnatomicalEnv(**_stance_kwargs(**changed)),
        )
        try:
            rng = np.random.default_rng(20261210)
            actions = rng.uniform(-0.3, 0.3, (300, envs[0].action_space.shape[0])).astype(np.float32)
            for seed in (3042, 3063):
                obs = [env.reset(seed=seed)[0] for env in envs]
                np.testing.assert_array_equal(obs[0], obs[1])
                for action in actions:
                    steps = [env.step(action) for env in envs]
                    (obs_a, reward_a, term_a, trunc_a, info_a), (obs_b, reward_b, term_b, trunc_b, info_b) = steps
                    assert obs_a.tobytes() == obs_b.tobytes()
                    assert (reward_a, term_a, trunc_a) == (reward_b, term_b, trunc_b)
                    assert info_a.keys() == info_b.keys()
                    assert all(repr(info_a[key]) == repr(info_b[key]) for key in info_a)
                    assert not set(ON_KEYS) & set(info_a)
                    if term_a or trunc_a:
                        break
            # Off, nothing records the substeps or moves the averages.
            for env in envs:
                assert env._pad_load_record_step == -1
                np.testing.assert_array_equal(env._pad_load_averages, env._pad_load_nominal)
        finally:
            for env in envs:
                env.close()

    def test_off_it_stays_out_of_every_task_fingerprint_and_on_every_kwarg_is_hashed(self):
        from environments.shared.task_fingerprint import stage_task_fingerprint

        def digest(**overrides):
            return stage_task_fingerprint(MODEL_ID, "stance", env_kwargs=_stance_kwargs(**overrides))["task_sha256"]

        entry = next(e for e in VelociraptorMongoliensisAnatomicalEnv.OPT_IN_TASK_KWARGS if e[0] == "pad_load_weight")
        assert entry == ("pad_load_weight", 0.0, tuple(DEFAULTS))
        # The arms' stance and the walk keep the digests they had before the term.
        for stage, prefix in (("stance", "sha256:04770e4f"), ("locomotion", "sha256:3c4857db")):
            fingerprint = stage_task_fingerprint(MODEL_ID, stage)
            assert not set(DEFAULTS) & set(fingerprint["env"]), stage
            assert fingerprint["task_sha256"].startswith(prefix), stage
        on = stage_task_fingerprint(MODEL_ID, "stance", env_kwargs=_stance_kwargs(pad_load_weight=1.2))
        assert {name: on["env"][name] for name in DEFAULTS} == {**DEFAULTS, "pad_load_weight": 1.2}
        assert on["task_sha256"] != digest()
        # A setting moves the task only with the term on.
        assert digest(pad_load_share_lower=0.2) == digest()
        assert digest(pad_load_weight=1.2, pad_load_share_lower=0.2) != on["task_sha256"]

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"pad_load_weight": -0.1}, "pad_load_weight"),
            ({"pad_load_weight": float("nan")}, "pad_load_weight"),
            ({"pad_load_weight": float("inf")}, "pad_load_weight"),
            ({"pad_load_share_lower": 0.0}, "pad_load_share_lower"),
            ({"pad_load_share_lower": 0.5}, "pad_load_share_lower"),
            ({"pad_load_share_upper": 1.0}, "pad_load_share_upper"),
            ({"pad_load_share_upper": float("nan")}, "pad_load_share_upper"),
            ({"pad_load_window_s": 0.005}, "pad_load_window_s"),
            ({"pad_load_window_s": float("inf")}, "pad_load_window_s"),
            ({"pad_load_window_s": float("nan")}, "pad_load_window_s"),
            ({"pad_load_min_foot_force": -1.0}, "pad_load_min_foot_force"),
            ({"pad_load_min_foot_force": float("nan")}, "pad_load_min_foot_force"),
            ({"pad_load_min_foot_force": float("inf")}, "pad_load_min_foot_force"),
            ({"pad_load_nominal_share": -0.1}, "pad_load_nominal_share"),
            ({"pad_load_nominal_share": 1.1}, "pad_load_nominal_share"),
            ({"pad_load_nominal_share": float("nan")}, "pad_load_nominal_share"),
        ],
    )
    def test_invalid_settings_fail_fast(self, kwargs, message):
        with pytest.raises(ValueError, match=message):
            VelociraptorMongoliensisAnatomicalEnv(**kwargs)

    def test_the_edges_of_the_valid_settings_are_accepted(self):
        """A band of one share, a window of one control step (alpha 1) and the share's own bounds build."""
        for kwargs in (
            {"pad_load_share_lower": 0.3, "pad_load_share_upper": 0.3},
            {"pad_load_window_s": 0.01},
            {"pad_load_min_foot_force": 0.0},
            {"pad_load_nominal_share": 0.0},
            {"pad_load_nominal_share": 1.0},
        ):
            env = VelociraptorMongoliensisAnatomicalEnv(pad_load_weight=1.0, **kwargs)
            try:
                if "pad_load_window_s" in kwargs:
                    assert env.dt == 0.01 and env._pad_load_alpha == 1.0
            finally:
                env.close()


class TestState:
    """The substep record, the averages and their reset."""

    def test_the_substep_record_holds_the_steps_own_five_substeps(self):
        env = VelociraptorMongoliensisAnatomicalEnv(**_stance_kwargs(pad_load_weight=1.0))
        try:
            assert env.frame_skip == 5
            env.reset(seed=3042)
            seen: list[tuple[list[float], tuple[float, ...]]] = []

            def probe():
                pads = [float(env.data.sensordata[env._sensor_r_foot]), float(env.data.sensordata[env._sensor_l_foot])]
                seen.append((pads, env._foot_contact_forces()))

            env._substep_probe_hook = probe
            rng = np.random.default_rng(7)
            for _ in range(40):
                seen.clear()
                before = env._pad_load_averages.copy()
                env.step(rng.uniform(-0.3, 0.3, env.action_space.shape).astype(np.float32))
                assert env._pad_load_record_step == env._step_count == env._substep_contact_step
                assert len(seen) == 5
                np.testing.assert_array_equal(env._pad_load_record[:, 0, :], [pads for pads, _ in seen])
                np.testing.assert_array_equal(env._pad_load_record[:, 1, :], [feet for _, feet in seen])
                # The whole-foot row is the foot-force block the support terms read, bit for bit.
                np.testing.assert_array_equal(env._pad_load_record[:, 1, :], env._substep_foot_force_block())
                # The averages advanced once, by the step's substep means.
                means = env._pad_load_record.mean(axis=0)
                np.testing.assert_array_equal(env._pad_load_averages, before + env._pad_load_alpha * (means - before))
        finally:
            env.close()

    def test_the_window_is_a_moving_average_of_alpha_dt_over_tau(self):
        env = VelociraptorMongoliensisAnatomicalEnv(pad_load_weight=1.0)
        try:
            assert env.dt == pytest.approx(0.01)
            assert env._pad_load_alpha == env.dt / 0.5
            assert env._pad_load_alpha == pytest.approx(0.02)
        finally:
            env.close()

    def test_each_reset_starts_the_averages_at_the_statues_nominal_load(self):
        env = VelociraptorMongoliensisAnatomicalEnv(**_stance_kwargs(pad_load_weight=1.0))
        try:
            # Half the 15.0 kg animal's weight under each foot, 0.30 of it on the pad.
            half = 0.5 * 15.0 * 9.81
            assert env._body_weight_n == pytest.approx(2.0 * half, rel=1e-12)
            np.testing.assert_allclose(env._pad_load_nominal, [[0.30 * half] * 2, [half] * 2], rtol=1e-12)
            for seed in (3042, 3069):
                env.reset(seed=seed)
                np.testing.assert_array_equal(env._pad_load_averages, env._pad_load_nominal)
                assert env._pad_load_record_step == -1
                for _ in range(25):
                    env.step(_ankle_hold(env, {"r": -3.0}))
                assert not np.array_equal(env._pad_load_averages, env._pad_load_nominal)
            env.reset(seed=3042)
            np.testing.assert_array_equal(env._pad_load_averages, env._pad_load_nominal)
            # The first step advances from the nominal load.
            env.step(_zero(env))
            means = env._pad_load_record.mean(axis=0)
            nominal = env._pad_load_nominal
            np.testing.assert_array_equal(env._pad_load_averages, nominal + env._pad_load_alpha * (means - nominal))
        finally:
            env.close()
        shifted = VelociraptorMongoliensisAnatomicalEnv(pad_load_weight=1.0, pad_load_nominal_share=0.4)
        try:
            assert shifted._pad_load_nominal[0].tolist() == [0.4 * shifted._pad_load_nominal[1, 0]] * 2
        finally:
            shifted.close()

    def test_a_state_scored_outside_step_reads_one_step_on_and_keeps_nothing(self):
        env = VelociraptorMongoliensisAnatomicalEnv(**_stance_kwargs(pad_load_weight=1.0))
        try:
            env.reset(seed=3042)
            first = env._get_reward_info(np.zeros(env.model.nu))[1]
            second = env._get_reward_info(np.zeros(env.model.nu))[1]
            assert {key: first[key] for key in ON_KEYS} == {key: second[key] for key in ON_KEYS}
            np.testing.assert_array_equal(env._pad_load_averages, env._pad_load_nominal)
            readings = np.array(
                [env.data.sensordata[env._pad_load_pad_sensors], env._foot_contact_forces()], dtype=np.float64
            )
            pad, foot = env._pad_load_nominal + env._pad_load_alpha * (readings - env._pad_load_nominal)
            assert [first["r_pad_load_share"], first["l_pad_load_share"]] == (pad / foot).tolist()
            # Within a step, scoring again reads the same averages: the step advanced them once.
            _, _, _, _, info = env.step(_zero(env))
            averages = env._pad_load_averages.copy()
            again = env._get_reward_info(np.zeros(env.model.nu))[1]
            assert {key: info[key] for key in ON_KEYS} == {key: again[key] for key in ON_KEYS}
            np.testing.assert_array_equal(env._pad_load_averages, averages)
        finally:
            env.close()

    def test_a_state_posed_after_a_step_reads_its_own_touch_one_step_on(self):
        """Once a step's substeps no longer belong to the state (the posed-probe contract), its touch is read.

        After 30 steps the averages are off the nominal and the feet loaded,
        so the reading one step on differs from the step's own shares, from
        the step's substep means and from the instantaneous touch alone.
        """
        env = VelociraptorMongoliensisAnatomicalEnv(**_stance_kwargs(pad_load_weight=1.0))
        try:
            env.reset(seed=3042)
            for _ in range(30):
                _, _, _, _, info = env.step(_ankle_hold(env, {"r": -3.0}))
            step_shares = [info["r_pad_load_share"], info["l_pad_load_share"]]
            step_pad, step_foot = env._pad_load_record.mean(axis=0)
            averages = env._pad_load_averages.copy()
            env._invalidate_substep_aggregates()
            assert env._pad_load_record_step == env._step_count != env._substep_contact_step
            readings = np.array(
                [env.data.sensordata[env._pad_load_pad_sensors], env._foot_contact_forces()], dtype=np.float64
            )
            assert np.all(readings[1] > env.pad_load_min_foot_force)
            pad, foot = averages + env._pad_load_alpha * (readings - averages)
            expected = (pad / foot).tolist()
            posed = [env._get_reward_info(np.zeros(env.model.nu))[1] for _ in range(2)]
            for info in posed:
                assert [info["r_pad_load_share"], info["l_pad_load_share"]] == expected
            np.testing.assert_array_equal(env._pad_load_averages, averages)
            for other in (step_shares, (step_pad / step_foot).tolist(), (readings[0] / readings[1]).tolist()):
                assert not np.allclose(expected, other, rtol=0.0, atol=1e-9)
        finally:
            env.close()

    def test_a_stand_block_that_pays_it_keeps_the_averages_on_every_step(self):
        """A walk whose stand block pays the term runs its averages on cruise steps too, and pays it at a stop (D-D62)."""
        from environments.shared.command_tracking_panel import reset_command_family
        from environments.shared.curriculum.command_tracking_gate import CRUISE_FAMILY, STAND_FAMILY

        config = load_stage_config(MODEL_ID, "locomotion")["env_kwargs"]["command_config"]
        assert "pad_load_weight" not in config.stand_weight_map()
        paying = dataclasses.replace(config, stand_weights={**config.stand_weight_map(), "pad_load_weight": 1.0})
        cruise = next(seed for seed in range(3042, 3542) if reset_command_family(paying, seed) == CRUISE_FAMILY)
        stand = next(seed for seed in range(3042, 3542) if reset_command_family(paying, seed) == STAND_FAMILY)
        env = build_env(MODEL_ID, "locomotion", command_config=paying)
        plain = build_env(MODEL_ID, "locomotion")
        try:
            assert env.pad_load_weight == 0.0 and env._pad_load_tracked()
            assert not plain._pad_load_tracked()
            env.reset(seed=cruise)
            plain.reset(seed=cruise)
            for _ in range(20):
                _, reward, _, _, info = env.step(_zero(env))
                _, plain_reward, _, _, _ = plain.step(_zero(plain))
                assert not env._live_zero_command()
                assert env._pad_load_record_step == env._step_count
                assert not set(ON_KEYS) & set(info)
                assert reward == plain_reward
            assert not np.array_equal(env._pad_load_averages, env._pad_load_nominal)
            # At a live stop the block pays it: the step's own averages, in the total, the weight restored after.
            # A toe-ward ankle hold moves the shares out of the band within the 80 steps (from step 55 on 3052).
            env.reset(seed=stand)
            plain.reset(seed=stand)
            hold = _ankle_hold(env, {"r": -3.0})
            for _ in range(80):
                _, reward, _, _, info = env.step(hold)
                _, plain_reward, _, _, _ = plain.step(hold)
                assert env._live_zero_command()
                assert env._pad_load_record_step == env._step_count == env._substep_contact_step
                assert set(ON_KEYS) <= set(info)
                pad, foot = env._pad_load_averages
                assert [info["r_pad_load_share"], info["l_pad_load_share"]] == (pad / foot).tolist()
                assert info["reward_pad_load"] == -info["pad_load_charge"]
                assert reward == pytest.approx(plain_reward + info["reward_pad_load"], rel=0.0, abs=1e-12)
                assert env.pad_load_weight == 0.0
            assert info["reward_pad_load"] < 0.0
        finally:
            env.close()
            plain.close()

    def test_an_env_that_pays_it_keeps_the_averages_through_a_stop_whose_block_does_not(self):
        """An ``[env]`` that pays the term under a stand block that names it at 0 still runs the averages at a stop."""
        from environments.shared.command_tracking_panel import reset_command_family
        from environments.shared.curriculum.command_tracking_gate import STAND_FAMILY

        config = load_stage_config(MODEL_ID, "locomotion")["env_kwargs"]["command_config"]
        zeroing = dataclasses.replace(config, stand_weights={**config.stand_weight_map(), "pad_load_weight": 0.0})
        stand = next(seed for seed in range(3042, 3542) if reset_command_family(zeroing, seed) == STAND_FAMILY)
        env = build_env(MODEL_ID, "locomotion", command_config=zeroing, pad_load_weight=1.0)
        try:
            assert env._stand_weights["pad_load_weight"] == 0.0
            env.reset(seed=stand)
            for _ in range(20):
                before = env._pad_load_averages.copy()
                _, _, _, _, info = env.step(_zero(env))
                assert env._live_zero_command()
                assert env._pad_load_record_step == env._step_count
                assert not np.array_equal(env._pad_load_averages, before)
                assert not set(ON_KEYS) & set(info)
                assert env.pad_load_weight == 1.0
        finally:
            env.close()

    def test_a_weight_a_reward_ramp_raises_starts_the_averages_for_the_envs_life(self):
        env = VelociraptorMongoliensisAnatomicalEnv(**_stance_kwargs())
        try:
            env.set_reward_weight("pad_load_weight", 0.0)
            assert not env._pad_load_tracked()
            env.set_reward_weight("pad_load_weight", 0.25)
            assert env._pad_load_tracked()
            # Held at 0 again, the averages keep running but nothing is paid.
            env.set_reward_weight("pad_load_weight", 0.0)
            env.reset(seed=3042)
            for _ in range(5):
                _, _, _, _, info = env.step(_zero(env))
                assert env._pad_load_record_step == env._step_count
                assert not set(ON_KEYS) & set(info)
        finally:
            env.close()
        # Built paying it, a ramp that starts at 0 keeps them warm.
        paying = VelociraptorMongoliensisAnatomicalEnv(**_stance_kwargs(pad_load_weight=1.0))
        try:
            paying.set_reward_weight("pad_load_weight", 0.0)
            assert paying._pad_load_tracked()
        finally:
            paying.close()


class TestCharge:
    """The arithmetic, the load guard, the band edges and the feet swapped, on set averages."""

    @pytest.fixture
    def env(self):
        env = VelociraptorMongoliensisAnatomicalEnv(**_stance_kwargs(pad_load_weight=1.2))
        env.reset(seed=3042)
        env.step(_zero(env))
        yield env
        env.close()

    @staticmethod
    def _score(env, pads, feet):
        """The term's info on the current step with the averages set to (pads, feet), each (right, left)."""
        env._pad_load_averages = np.array([pads, feet], dtype=np.float64)
        return env._get_reward_info(np.zeros(env.model.nu))[1]

    def test_the_share_is_the_averaged_pad_over_the_averaged_foot(self, env):
        info = self._score(env, (22.0, 11.0), (70.0, 80.0))
        assert (info["r_pad_load_share"], info["l_pad_load_share"]) == (22.0 / 70.0, 11.0 / 80.0)
        # Right inside the band; left below it: (0.25 - 0.1375) / 0.25 = 0.45, so the mean charge is 0.225.
        assert info["pad_load_charge"] == pytest.approx(0.225, abs=1e-15)
        assert info["reward_pad_load"] == pytest.approx(-1.2 * 0.225, abs=1e-15)

    def test_a_foot_at_or_under_the_load_guard_reads_a_share_of_0_and_pays_in_full(self, env):
        guard = env.pad_load_min_foot_force
        assert guard == 14.7
        at = self._score(env, (4.0, 22.0), (guard, 73.6))
        assert at["r_pad_load_share"] == 0.0
        assert at["pad_load_charge"] == pytest.approx(0.5)
        above = self._score(env, (4.0, 22.0), (np.nextafter(guard, np.inf), 73.6))
        assert above["r_pad_load_share"] == 4.0 / np.nextafter(guard, np.inf)
        lifted = self._score(env, (0.0, 0.0), (0.0, 0.0))
        assert (lifted["r_pad_load_share"], lifted["l_pad_load_share"]) == (0.0, 0.0)
        assert lifted["pad_load_charge"] == 1.0
        assert lifted["reward_pad_load"] == -1.2

    def test_both_band_edges_charge_nothing_and_beyond_them_the_charge_is_linear(self, env):
        for share in (0.25, 0.30, 0.45):
            info = self._score(env, (share * 64.0, share * 64.0), (64.0, 64.0))
            assert info["pad_load_charge"] == 0.0
            assert info["reward_pad_load"] == 0.0
        below = self._score(env, (0.125 * 64.0, 0.25 * 64.0), (64.0, 64.0))
        assert below["pad_load_charge"] == pytest.approx(0.25)
        above = self._score(env, (0.725 * 64.0, 0.45 * 64.0), (64.0, 64.0))
        assert above["pad_load_charge"] == pytest.approx(0.25)
        heel = self._score(env, (64.0, 64.0), (64.0, 64.0))
        assert heel["pad_load_charge"] == 1.0

    def test_its_settings_reach_the_term_away_from_their_defaults(self):
        """The window, the load guard and both band edges are read from the env's settings, not the defaults."""
        settings = {
            "pad_load_window_s": 0.25,
            "pad_load_min_foot_force": 30.0,
            "pad_load_share_lower": 0.2,
            "pad_load_share_upper": 0.6,
        }
        env = VelociraptorMongoliensisAnatomicalEnv(**_stance_kwargs(pad_load_weight=1.2, **settings))
        try:
            assert env._pad_load_alpha == env.dt / 0.25
            env.reset(seed=3042)
            env.step(_zero(env))
            means = env._pad_load_record.mean(axis=0)
            nominal = env._pad_load_nominal
            np.testing.assert_array_equal(env._pad_load_averages, nominal + env._pad_load_alpha * (means - nominal))
            at = self._score(env, (8.0, 22.0), (30.0, 73.6))
            assert at["r_pad_load_share"] == 0.0
            above = self._score(env, (8.0, 22.0), (np.nextafter(30.0, np.inf), 73.6))
            assert above["r_pad_load_share"] == 8.0 / np.nextafter(30.0, np.inf)
            # 0.2, 0.6 and the default edges' outsides 0.21 and 0.55 charge nothing; past the edges, linearly.
            for share in (0.2, 0.21, 0.55, 0.6):
                assert self._score(env, (share * 64.0, share * 64.0), (64.0, 64.0))["pad_load_charge"] == 0.0
            below = self._score(env, (0.19 * 64.0, 0.4 * 64.0), (64.0, 64.0))
            assert below["pad_load_charge"] == pytest.approx(0.5 * 0.01 / 0.2)
            beyond = self._score(env, (0.61 * 64.0, 0.4 * 64.0), (64.0, 64.0))
            assert beyond["pad_load_charge"] == pytest.approx(0.5 * 0.01 / 0.4)
        finally:
            env.close()

    def test_the_feet_swapped_pay_the_same(self, env):
        rng = np.random.default_rng(20261210)
        for _ in range(100):
            feet = rng.uniform(0.0, 120.0, 2)
            pads = feet * rng.uniform(0.0, 1.0, 2)
            info = self._score(env, pads, feet)
            swapped = self._score(env, pads[::-1], feet[::-1])
            assert swapped["reward_pad_load"] == info["reward_pad_load"]
            assert swapped["pad_load_charge"] == info["pad_load_charge"]
            assert (swapped["r_pad_load_share"], swapped["l_pad_load_share"]) == (
                info["l_pad_load_share"],
                info["r_pad_load_share"],
            )

    def test_on_it_enters_the_total_last(self):
        """On the stance's [env], the total is the summed terms in the env's order with this term last, exactly."""
        order = (
            "reward_forward",
            "reward_backward",
            "reward_drift",
            "reward_alive",
            "reward_bilateral_support",
            "reward_energy",
            "reward_tail",
            "reward_posture",
            "reward_nosedive",
            "reward_leg_home_pose",
            "reward_spin",
            "reward_gait",
            "reward_smoothness",
            "reward_action_jerk",
            "reward_action_saturation",
            "reward_heading",
            "reward_lateral",
            "reward_speed",
            "reward_idle",
            # The opt-in terms, added after that sum while on.
            "reward_tail_home_pose",
            "reward_neck_home_pose",
            "reward_floor_impact",
            "reward_airborne_substeps",
            "reward_pad_load",
        )
        env = VelociraptorMongoliensisAnatomicalEnv(**_stance_kwargs(pad_load_weight=1.2))
        try:
            env.reset(seed=3042)
            rng = np.random.default_rng(0)
            for _ in range(200):
                action = rng.uniform(-1.0, 1.0, env.action_space.shape).astype(np.float32)
                _, reward, terminated, truncated, info = env.step(action)
                assert set(ON_KEYS) <= set(info)
                expected = info[order[0]]
                for key in order[1:]:
                    expected = expected + info[key]
                if terminated and not info.get("success"):
                    expected += env.fall_penalty
                assert reward == expected
                if terminated or truncated:
                    env.reset(seed=3043)
        finally:
            env.close()

    def test_the_training_telemetry_records_it(self):
        from environments.shared.diagnostics import DiagnosticsCallback
        from environments.shared.visualization import _REWARD_KEY_TO_CONFIG_WEIGHTS

        env = VelociraptorMongoliensisAnatomicalEnv(**_stance_kwargs(pad_load_weight=1.2))
        try:
            env.reset(seed=3042)
            _, _, _, _, info = env.step(_zero(env))
        finally:
            env.close()
        emitted = {key for key in info if key.startswith("reward_")}
        assert "reward_pad_load" in emitted
        assert emitted - set(DiagnosticsCallback.REWARD_KEYS) == set()
        assert _REWARD_KEY_TO_CONFIG_WEIGHTS["reward_pad_load"] == ("pad_load_weight",)
        # After the older terms (reward_home_pose was the last), so each keeps its colour in the reward decomposition.
        keys = DiagnosticsCallback.REWARD_KEYS
        assert keys.index("reward_pad_load") > keys.index("reward_home_pose")
        # Only the reward carries the reward_ prefix: the evaluation sums every reward_ key as a reward term.
        assert [key for key in ON_KEYS if key.startswith("reward_")] == ["reward_pad_load"]


class TestCalibrationPins:
    """ARM_C_PLAN.md part 3 at w = 1 on the stance's [env]: the statue pays little and a drift-like hold a lot.

    Deterministic holds on 3042-3049.  The plan measured the statue at 20 per
    episode on 3042-3057 and arm A's 2M holds (A s44, A s43) at 331 and 442;
    an archive cannot be loaded here, so a hold of the left ankle 3 deg
    toe-ward stands for them: arm A's side (its left ankle lower, its right
    pad unloading; after step 200 the hold leaves the right pad a median 0.071
    of its foot's load against the left's 0.281, each episode's median
    averaged over the seeds), at about arm A's largest commanded split
    from 1M to 2M (3.30 and 2.94 deg, A s43 and A s44).  On these seeds the
    statue pays 17.9 per episode (largest 52.5) and the hold 334.0 (least
    290.9), each episode reaching the horizon.  Both ankles held 2 deg
    toe-ward pay 396.6 (the plan's 397) and 1 deg heel-ward 10.7 (its 11), so
    the term is the one the plan measured.
    """

    SEEDS = range(3042, 3050)

    def test_the_statue_pays_under_60_per_episode(self, pinned_env):
        charges = [_episode_charge(pinned_env, seed, _zero(pinned_env)) for seed in self.SEEDS]
        assert np.mean(charges) < 60.0

    def test_a_drift_like_hold_pays_over_250_per_episode(self, pinned_env):
        hold = _ankle_hold(pinned_env, {"l": -3.0})
        charges = [_episode_charge(pinned_env, seed, hold) for seed in self.SEEDS]
        assert np.mean(charges) > 250.0

"""The report-only heading probe (decision D-D27): spawns turned about vertical.

Both physics-r8 trex hold policies fell when spawned 90 degrees off where
the statue stands; the hold stage always spawns facing +x, so no gate input
can see it.  The probe turns the spawn after ``reset`` -- the animal alone,
or with the episode's reference heading (the whole scene) -- and these tests
pin that the turn is exactly a rotation about vertical through the root and
that it changes nothing else.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from environments.shared.config import STAGE_CONFIG_FILENAME, load_stage_config, save_stage_config
from environments.shared.curriculum import gate_schema
from environments.shared.curriculum.gate_schema import _DIAGNOSTIC_KEYS
from environments.shared.model_id import ModelId
from environments.shared.reporting.stance_report import (
    HEADING_PROBE_JSON,
    SpawnYaw,
    _apply_spawn_yaw,
    _root_yaw,
    build_stance_gate_report,
    declares_heading_probe,
    heading_probe_warnings,
    probe_stem,
    render_heading_probe,
    spawn_yaw_variants,
    stage_heading_probe_warnings,
    write_heading_probe,
)
from environments.shared.species_names import model_entry, model_ids
from environments.tyrannosaurus_rex.anatomical.env import TyrannosaurusRexAnatomicalEnv

#: Each model's gait, from the species manifest: every biped's hold stage without the six-heading certificate
#: declares the heading probe, every hold stage with it declares none (the certificate replaces it, D-D32), and no
#: other model's hold stage declares it, so a new model lands in one of the three tests below.
_GAITS = {model_id: model_entry(model_id)["gait"] for model_id in model_ids()}
_CERTIFIED = {
    model_id
    for model_id in _GAITS
    if load_stage_config(model_id, "hold")["curriculum_kwargs"].get("gate_kind") == "hold_quality_heading/v1"
}


@pytest.fixture
def env():
    e = TyrannosaurusRexAnatomicalEnv(reset_noise_scale=0.05)
    yield e
    e.close()


class TestTurn:
    @pytest.mark.parametrize("yaw_deg", [-90.0, 45.0])
    def test_the_animal_turns_about_vertical_and_nothing_else_moves(self, env, yaw_deg):
        env.reset(seed=3042)
        joints = env.data.qpos[7:].copy()
        root = env.data.qpos[0:3].copy()
        heights = env.data.xpos[:, 2].copy()
        reference = env._reference_heading_2d.copy()
        anchor = env._initial_pos_2d.copy()
        yaw_before = _root_yaw(env)
        obs_before = env._get_obs()
        obs = _apply_spawn_yaw(env, SpawnYaw(yaw_deg))
        assert math.degrees(math.remainder(_root_yaw(env) - yaw_before, 2 * math.pi)) == pytest.approx(yaw_deg)
        np.testing.assert_array_equal(env.data.qpos[7:], joints)
        np.testing.assert_array_equal(env.data.qpos[0:3], root)
        # A rotation about vertical moves no height: the spawn stays on the floor exactly as it was.
        np.testing.assert_allclose(env.data.xpos[:, 2], heights, atol=1e-12)
        # The animal alone turns: the episode's reference heading and drift anchor stay where the reset put them.
        np.testing.assert_array_equal(env._reference_heading_2d, reference)
        np.testing.assert_array_equal(env._initial_pos_2d, anchor)
        np.testing.assert_array_equal(obs, env._get_obs())
        # The observation reads the TURNED state (the derived sensors recomputed, not the reset's).  It carries no
        # world heading (bipedal-heading-free/v1) and, since the target-free revision, no target bearing either, so
        # the turn moves nothing in it.
        np.testing.assert_allclose(obs, obs_before, atol=1e-6)
        # The turned state was posed out of band, so the step-tagged substep aggregates are dropped.
        assert env._substep_contact_step == -1

    def test_the_whole_scene_turns_the_reference_heading_with_it(self, env):
        env.reset(seed=3042)
        reference = env._reference_heading_2d.copy()
        anchor = env._initial_pos_2d.copy()
        obs_before = env._get_obs()
        obs = _apply_spawn_yaw(env, SpawnYaw(90.0, whole_scene=True))
        np.testing.assert_allclose(env._reference_heading_2d, [-reference[1], reference[0]], atol=1e-12)
        # The turned reference is the turned root's own forward, as a reset facing that way would record it.
        np.testing.assert_allclose(
            env._reference_heading_2d, env._quat_to_forward_2d(env.data.qpos[3:7]), rtol=0, atol=1e-12
        )
        # The turn is about the root, so the drift anchor stays.
        np.testing.assert_array_equal(env._initial_pos_2d, anchor)
        # The observation carries no world heading: the turned scene reads the same.
        np.testing.assert_allclose(obs, obs_before, atol=1e-6)

    def test_the_statue_scores_the_same_episode_from_a_turned_scene(self):
        """Physics and reward are rotation-invariant for a constant command when the reference heading turns too."""
        stage_config = load_stage_config(ModelId("tyrannosaurus_rex", "anatomical"), "hold")

        def roll(spawn_yaw):
            report = build_stance_gate_report(
                ModelId("tyrannosaurus_rex", "anatomical"),
                1,
                stage_config=stage_config,
                zero_action=True,
                episodes=1,
                seed=3042,
                spawn_yaw=spawn_yaw,
            )
            return report

        straight = roll(SpawnYaw(0.0))
        turned = roll(SpawnYaw(90.0, whole_scene=True))
        assert turned["metrics"]["episode_length_mean"] == straight["metrics"]["episode_length_mean"] == 1000
        assert turned["metrics"]["reward_mean"] == pytest.approx(straight["metrics"]["reward_mean"], rel=1e-6)
        assert turned["episode_yaw_change_deg"][0] == pytest.approx(straight["episode_yaw_change_deg"][0], abs=1e-3)
        assert probe_stem(turned) == "stance_gate_probe_heading"
        assert turned["spawn_yaw"] == {"kind": "spawn_yaw/v1", "yaw_deg": 90.0, "whole_scene": True}


class TestYawChange:
    def test_a_turn_past_180_degrees_is_accumulated_not_folded_back(self):
        """Three 100-degree steps are a 300-degree turn; read off the wrapped yaw they would be 60."""
        from environments.shared.reporting.stance_report import _roll_episodes

        class _Spinning:
            """Turns its root 100 degrees about vertical on every step, for three steps."""

            def __init__(self) -> None:
                self.unwrapped = self
                self.data = type("Data", (), {})()
                self.yaw_deg = 0.0

            def _pose(self) -> None:
                half = math.radians(self.yaw_deg) / 2.0
                self.data.qpos = np.array([0.0, 0.0, 1.0, math.cos(half), 0.0, 0.0, math.sin(half)])

            def reset(self, seed=None):
                self.yaw_deg = 0.0
                self._pose()
                return np.zeros(1), {}

            def step(self, action):
                self.yaw_deg += 100.0
                self._pose()
                return np.zeros(1), 1.0, False, self.yaw_deg >= 300.0, {}

        yaw_changes: list[float] = []
        _roll_episodes(
            _Spinning(),
            predict=lambda obs: np.zeros(1),
            episodes=1,
            seed=0,
            settle_steps=10,
            lengths=[],
            rewards=[],
            duties=[],
            bilateral_duties=[],
            single_duties=[],
            terminations={},
            components={},
            action_stats={},
            yaw_changes=yaw_changes,
        )
        assert yaw_changes == [pytest.approx(300.0)]


class TestProbeTable:
    def test_the_rows_are_the_control_then_each_offset_both_ways(self):
        variants = spawn_yaw_variants([90.0, -90.0, 0.0, 45.0])
        assert variants[0] == SpawnYaw(0.0)
        assert [(v.yaw_deg, v.whole_scene) for v in variants[1:]] == [
            (-90.0, False),
            (-90.0, True),
            (45.0, False),
            (45.0, True),
            (90.0, False),
            (90.0, True),
        ]

    def test_render_and_write(self, tmp_path):
        def report(yaw_deg, whole_scene, length, reward):
            return {
                "spawn_yaw": SpawnYaw(yaw_deg, whole_scene).as_dict(),
                "metrics": {
                    "full_horizon_fraction": length / 1000,
                    "reward_mean": reward,
                    "episode_length_mean": length,
                },
                "episode_yaw_change_deg": [3.0, 5.0],
                "terminations": {},
                "horizon": 1000,
                "policy": "robust_best_model.zip",
                "seed": 3042,
            }

        policy = [report(0.0, False, 1000, 3770.0), report(90.0, False, 200, 400.0), report(90.0, True, 200, 410.0)]
        statue = [report(0.0, False, 1000, 3765.0), report(90.0, False, 1000, 3680.0), report(90.0, True, 1000, 3765.0)]
        text, payload = render_heading_probe(policy, statue, probe_episodes=2)
        assert "REPORT ONLY" in payload["note"] and "not a gate result" in text
        assert [row["whole_scene"] for row in payload["rows"]] == [False, False, True]
        assert payload["rows"][1]["policy"]["full_horizon_fraction"] == 0.2
        written = write_heading_probe(tmp_path, policy, statue, probe_episodes=2)
        assert written["heading_probe_txt"].name == "stance_heading_probe.txt"
        assert written["heading_probe_json"].exists()

    @pytest.mark.parametrize(
        "model_id",
        sorted(m for m, gait in _GAITS.items() if gait == "Bipedal" and m not in _CERTIFIED),
        ids=lambda m: f"{m.species}-{m.embodiment}",
    )
    def test_the_probe_key_is_a_diagnostic_declared_by_every_biped_stance_without_the_certificate(self, model_id):
        # The maintainer's decision of 2026-10-11 for the velociraptor and the compsognathus robot (D-D27 for the
        # trex until the certificate replaced it there, D-D32, and for the velociraptor until 2026-11-06).
        assert "stance_probe_spawn_yaw_deg" in _DIAGNOSTIC_KEYS
        curriculum = load_stage_config(model_id, "hold")["curriculum_kwargs"]
        assert curriculum["stance_probe_spawn_yaw_deg"] == [-90.0, -45.0, 45.0, 90.0]
        assert declares_heading_probe(curriculum)

    def test_the_heading_free_stances_declare_the_certificate_and_no_probe(self):
        """The maintainer's approval of 2026-10-11 (D-D32): T. rex and the anatomical compsognathus; the velociraptor
        with its heading-free observation since 2026-11-06; the Triceratops robot, the first quadruped on it, since
        its four-foot check passed (docs/TRICERATOPS_ROBOT_PORT_2026_11.md, D52), then Brachiosaurus and
        Dibothrosuchus (D-D74)."""
        assert _CERTIFIED == {
            ModelId("tyrannosaurus_rex", "anatomical"),
            ModelId("compsognathus_longipes", "anatomical"),
            ModelId("velociraptor_mongoliensis", "anatomical"),
            ModelId("triceratops_horridus", "robot"),
            ModelId("brachiosaurus_altithorax", "anatomical"),
            ModelId("dibothrosuchus_elaphros", "anatomical"),
        }
        for model_id in sorted(_CERTIFIED):
            curriculum = load_stage_config(model_id, "hold")["curriculum_kwargs"]
            assert "stance_probe_spawn_yaw_deg" not in curriculum
            assert not declares_heading_probe(curriculum)

    @pytest.mark.parametrize(
        "model_id",
        sorted(m for m, gait in _GAITS.items() if gait != "Bipedal" and m not in _CERTIFIED),
        ids=lambda m: f"{m.species}-{m.embodiment}",
    )
    def test_no_quadruped_stance_declares_the_probe(self, model_id):
        # Hold quality on the adult certifies the submitted yaw, without claiming invariant floor contact at
        # other headings.
        curriculum = load_stage_config(model_id, "hold")["curriculum_kwargs"]
        assert model_id == ModelId("triceratops_horridus", "anatomical")
        assert curriculum["gate_kind"] == "hold_quality/v2"
        assert "stance_probe_spawn_yaw_deg" not in curriculum
        assert not declares_heading_probe(curriculum)


#: Seed 52's probe (``20261009_155723``; docs/HEADING_INVARIANCE_DESIGN_2026_10.md, "Later runs"): the policy's
#: full-horizon fraction per (yaw, whole scene).  It passed hold_quality/v2 and falls when turned -90 or -45.
SEED_52 = {
    (0.0, False): 1.0,
    (-90.0, False): 0.0,
    (-90.0, True): 0.0,
    (-45.0, False): 0.0,
    (-45.0, True): 0.0,
    (45.0, False): 0.875,
    (45.0, True): 1.0,
    (90.0, False): 0.125,
    (90.0, True): 1.0,
}
STANDS = dict.fromkeys(SEED_52, 1.0)


def _sweeps(policy=SEED_52, statue=STANDS):
    """The policy and statue panels of a four-offset probe, each row at the given full-horizon fraction."""

    def report(variant, fraction):
        return {
            "spawn_yaw": variant.as_dict(),
            "metrics": {"full_horizon_fraction": fraction, "reward_mean": 3700.0, "episode_length_mean": 1000.0},
            "episode_yaw_change_deg": [3.0, 5.0],
            "terminations": {},
            "horizon": 1000,
            "policy": "robust_best_model.zip",
            "seed": 3042,
        }

    variants = spawn_yaw_variants([-90.0, -45.0, 45.0, 90.0])
    return (
        [report(v, policy[(v.yaw_deg, v.whole_scene)]) for v in variants],
        [report(v, statue[(v.yaw_deg, v.whole_scene)]) for v in variants],
    )


def _payload(policy=SEED_52, statue=STANDS) -> dict:
    """The probe's JSON as written (non-finite values as null)."""
    _, payload = render_heading_probe(*_sweeps(policy, statue), probe_episodes=8)
    written: dict = json.loads(json.dumps(payload))
    return written


class TestHandoffWarning:
    """The maintainer's decision of 2026-10-11: handoff tooling warns, without blocking, when a whole-scene
    row's full-horizon fraction is below 0.95, v2's per-panel rail; the probe otherwise stays report only."""

    def test_a_whole_scene_row_below_the_rail_warns_and_names_it(self):
        (message,) = heading_probe_warnings(_payload())
        assert "below 0.95, the v2 per-panel rail, on 2 of 4 whole-scene rows" in message
        assert "(-90 deg 0.00 (statue 1.00); -45 deg 0.00 (statue 1.00); 8 episodes per row)" in message
        assert "+45 deg" not in message and "+90 deg" not in message
        assert "no verdict changes and nothing is blocked" in message

    def test_rows_at_or_above_the_rail_do_not_warn(self):
        assert heading_probe_warnings(_payload(STANDS)) == []
        assert heading_probe_warnings(_payload(dict.fromkeys(SEED_52, 0.95))) == []

    def test_one_fall_in_eight_warns(self):
        (message,) = heading_probe_warnings(_payload({**STANDS, (90.0, True): 7 / 8}))
        assert "on 1 of 4 whole-scene rows (+90 deg 0.88 (statue 1.00)" in message

    def test_the_unturned_control_and_animal_only_rows_never_warn(self):
        falls_unless_scene = {key: 1.0 if key[1] else 0.0 for key in SEED_52}
        assert heading_probe_warnings(_payload(falls_unless_scene)) == []

    def test_a_statue_row_below_the_rail_is_reported_as_a_failed_control(self):
        statue = {**STANDS, (45.0, True): 0.75, (45.0, False): 0.5}
        (message,) = heading_probe_warnings(_payload(STANDS, statue))
        assert message.startswith("the zero-action statue is itself below 0.95 on whole-scene rows +45 deg 0.75:")
        assert "the control did not stand" in message
        # Both are reported, each on its own line: the policy falls where the statue stands.
        policy_warning, statue_warning = heading_probe_warnings(_payload(SEED_52, statue))
        assert "on 2 of 4 whole-scene rows" in policy_warning and "+45 deg 0.75" in statue_warning

    @pytest.mark.parametrize("fraction", [None, math.nan, "1.0", True, -0.1, 1.5, 10**400], ids=repr)
    def test_unmeasured_rows_warn_as_unmeasured(self, fraction):
        payload = _payload(STANDS)
        (row,) = [row for row in payload["rows"] if row["whole_scene"] and row["yaw_deg"] == -45.0]
        row["policy"]["full_horizon_fraction"] = fraction
        (message,) = heading_probe_warnings(payload)
        assert "whole-scene rows -45 deg; those headings are unmeasured" in message
        # The statue control of the same row, unmeasured, is reported apart.
        row["policy"]["full_horizon_fraction"] = 1.0
        row["statue"]["full_horizon_fraction"] = fraction
        (message,) = heading_probe_warnings(payload)
        assert message.startswith("the zero-action statue's full-horizon fraction is not a share in [0, 1] on")
        assert "whole-scene rows -45 deg; those controls are unmeasured" in message

    def test_a_row_whose_heading_is_not_a_finite_float_is_named_by_its_index(self):
        payload = _payload({**STANDS, (-45.0, True): 0.0})
        (index,) = [i for i, row in enumerate(payload["rows"]) if row["whole_scene"] and row["yaw_deg"] == -45.0]
        for yaw in (None, math.inf, 10**400):
            payload["rows"][index]["yaw_deg"] = yaw
            (message,) = heading_probe_warnings(payload)
            assert f"(row {index} 0.00 (statue 1.00); 8 episodes per row)" in message

    @pytest.mark.parametrize(
        "mutate",
        [
            lambda payload: payload.update(schema="mesozoic.stance-heading-probe/v0"),
            lambda payload: payload.pop("schema"),
            lambda payload: payload.update(probe_episodes=0),
            lambda payload: payload.update(probe_episodes=8.0),
            lambda payload: payload.pop("probe_episodes"),
            lambda payload: payload.update(rows="rows"),
            lambda payload: payload.update(rows=[row for row in payload["rows"] if not row["whole_scene"]]),
            lambda payload: payload.update(rows=[None, 3, *payload["rows"][:1]]),
        ],
        ids=["schema", "no-schema", "no-episodes", "float-episodes", "episodes-missing", "rows", "no-scene", "junk"],
    )
    def test_a_malformed_probe_warns_instead_of_raising(self, mutate):
        payload = _payload(STANDS)
        mutate(payload)
        (message,) = heading_probe_warnings(payload)
        assert message.endswith("heading robustness is unmeasured")

    @pytest.mark.parametrize("payload", [None, [], "probe", 3.0], ids=repr)
    def test_a_record_that_is_not_an_object_warns_instead_of_raising(self, payload):
        (message,) = heading_probe_warnings(payload)
        assert "is not a mesozoic.stance-heading-probe/v1 record" in message

    def test_the_probe_text_carries_the_warning_and_the_json_is_unchanged(self):
        text, payload = render_heading_probe(*_sweeps(), probe_episodes=8)
        assert "  HANDOFF WARNING (the maintainer's decision of 2026-10-11" in text
        # The warning is wrapped under its heading, before the closing notes, and the text is still a probe.
        block = text.split("HANDOFF WARNING", 1)[1].split("The unturned row is the harness check", 1)[0]
        assert "on 2 of 4 whole-scene rows" in " ".join(block.split())
        assert all(len(line) <= 120 for line in text.splitlines())
        assert "not a gate result" in text
        # Report only: no key, no verdict, nothing a reader could gate on is added to the record.
        assert set(payload) == {"schema", "policy", "probe_episodes", "seed", "horizon", "note", "rows"}
        assert payload["schema"] == "mesozoic.stance-heading-probe/v1"
        quiet, quiet_payload = render_heading_probe(*_sweeps(STANDS), probe_episodes=8)
        assert "HANDOFF WARNING" not in quiet and set(quiet_payload) == set(payload)

    def test_the_stage_reader_reads_what_the_writer_wrote(self, tmp_path):
        written = write_heading_probe(tmp_path, *_sweeps(), probe_episodes=8)
        assert written["heading_probe_json"] == tmp_path / HEADING_PROBE_JSON
        assert stage_heading_probe_warnings(tmp_path) == heading_probe_warnings(_payload())
        write_heading_probe(tmp_path, *_sweeps(STANDS), probe_episodes=8)
        assert stage_heading_probe_warnings(tmp_path) == []
        (tmp_path / HEADING_PROBE_JSON).write_text("{truncated", encoding="utf-8")
        (message,) = stage_heading_probe_warnings(tmp_path)
        assert "is not a readable JSON object; heading robustness is unmeasured" in message

    def test_an_absent_probe_warns_only_when_the_stage_declares_it(self, tmp_path):
        assert stage_heading_probe_warnings(tmp_path) == []
        assert stage_heading_probe_warnings(tmp_path, declared=False) == []
        (message,) = stage_heading_probe_warnings(tmp_path, declared=True)
        assert "is missing although the stage declares the heading probe; heading robustness is unmeasured" in message
        # The remedy rolls it into a scratch directory: --out-dir also writes a gate report, never into the stage.
        assert "--out-dir <a scratch directory>" in message and f"--out-dir {tmp_path}" not in message
        # The recorded config decides. The Compsognathus robot declares the probe, T. rex and Brachiosaurus
        # declare the certificate. Earlier records that declared neither stay silent under today's checkout.
        tyrannosaurus_rex, compsognathus_longipes_robot, brachiosaurus_altithorax = (
            tmp_path / "tyrannosaurus_rex",
            tmp_path / "compsognathus_longipes_robot",
            tmp_path / "brachiosaurus_altithorax",
        )
        save_stage_config(
            tyrannosaurus_rex,
            1,
            load_stage_config(ModelId("tyrannosaurus_rex", "anatomical"), "hold"),
            "PPO",
            model_id=ModelId("tyrannosaurus_rex", "anatomical"),
        )
        save_stage_config(
            compsognathus_longipes_robot,
            1,
            load_stage_config(ModelId("compsognathus_longipes", "robot"), "hold"),
            "PPO",
            model_id=ModelId("compsognathus_longipes", "robot"),
        )
        model_id = ModelId("brachiosaurus_altithorax", "anatomical")
        hold = load_stage_config(model_id, "hold")
        save_stage_config(brachiosaurus_altithorax, 1, hold, "PPO", model_id=model_id)
        legacy_hold_dir = tmp_path / "legacy_hold_dir"
        legacy = {
            "gate_schema_version": 1,
            "gate_kind": "reward_and_length/v1",
            "min_avg_reward": 1050.0,
            "min_avg_episode_length": 950,
        }
        save_stage_config(legacy_hold_dir, 1, {**hold, "curriculum_kwargs": legacy}, "PPO", model_id=model_id)
        old_compsognathus_longipes_robot, before = (
            tmp_path / "old_compsognathus_longipes_robot",
            load_stage_config(ModelId("compsognathus_longipes", "robot"), "hold"),
        )
        before["curriculum_kwargs"].pop("stance_probe_spawn_yaw_deg")
        save_stage_config(
            old_compsognathus_longipes_robot, 1, before, "PPO", model_id=ModelId("compsognathus_longipes", "robot")
        )
        for certified in (tyrannosaurus_rex, brachiosaurus_altithorax):
            (message,) = stage_heading_probe_warnings(certified)
            assert (
                "stance_heading_report.json is missing although the stage declares the six-heading certificate"
                in message
            )
            assert stage_heading_probe_warnings(certified, declared=False) == [message]
        assert len(stage_heading_probe_warnings(compsognathus_longipes_robot)) == 1
        assert stage_heading_probe_warnings(legacy_hold_dir) == []
        assert stage_heading_probe_warnings(old_compsognathus_longipes_robot) == []
        assert stage_heading_probe_warnings(compsognathus_longipes_robot, declared=False) == []

    def test_a_recorded_renamed_heading_kind_warns_naming_the_new_one(self, tmp_path):
        # Decision D-D82 (6): a stage recorded under a hold kind renamed since reads neither its certificate nor
        # its probe under the old name; one warning names the new kind.  The real entries: the six-heading kind's
        # D-D82 rename, and the recover kind's for a renamed kind that is no hold kind.  Each record was written
        # before the rename, so it names its stage by the old id.
        assert gate_schema.RENAMED_GATE_KINDS["stance_quality_heading/v1"] == ("hold_quality_heading/v1", "D-D82")
        assert gate_schema.RENAMED_GATE_KINDS["recovery_quality/v1"] == ("recover_quality/v1", "D-D82")
        heading, other = tmp_path / "heading", tmp_path / "other"
        for stage_dir, stage, kind in (
            (heading, "stance", "stance_quality_heading/v1"),
            (other, "recovery", "recovery_quality/v1"),
        ):
            stage_dir.mkdir()
            (stage_dir / STAGE_CONFIG_FILENAME).write_text(
                json.dumps({"stage": stage, "curriculum": {"gate_kind": kind}}), encoding="utf-8"
            )
        assert stage_heading_probe_warnings(heading) == [
            f"{heading / STAGE_CONFIG_FILENAME}: gate_kind 'stance_quality_heading/v1' was renamed to "
            "'hold_quality_heading/v1' (decision D-D82); use 'hold_quality_heading/v1' (no reader accepts both "
            "names, so a frozen record declaring the old one cannot be re-judged: retrain the stage); its heading "
            "certificate and probe are not read under the old name, so heading robustness is unverified"
        ]
        # Whatever the caller declares, the record's renamed kind decides.
        assert stage_heading_probe_warnings(heading, declared=False) == stage_heading_probe_warnings(heading)
        # A renamed kind that is no hold kind is not this reader's: no probe declared, none missing.
        assert stage_heading_probe_warnings(other) == []

    def test_declares_heading_probe(self):
        assert not declares_heading_probe(
            load_stage_config(ModelId("tyrannosaurus_rex", "anatomical"), "hold")["curriculum_kwargs"]
        )
        assert declares_heading_probe(
            load_stage_config(ModelId("compsognathus_longipes", "robot"), "hold")["curriculum_kwargs"]
        )
        assert not declares_heading_probe(
            load_stage_config(ModelId("velociraptor_mongoliensis", "anatomical"), "hold")["curriculum_kwargs"]
        )
        assert not declares_heading_probe(
            load_stage_config(ModelId("brachiosaurus_altithorax", "anatomical"), "hold")["curriculum_kwargs"]
        )
        assert not declares_heading_probe(
            load_stage_config(ModelId("tyrannosaurus_rex", "anatomical"), "recover")["curriculum_kwargs"]
        )
        stance = {"gate_kind": "hold_quality/v2"}
        assert declares_heading_probe({**stance, "stance_probe_spawn_yaw_deg": [0.0, "north", 90.0]})
        assert declares_heading_probe({**stance, "stance_probe_spawn_yaw_deg": -45.0})
        for raw in (None, [], [0.0], ["north"], [math.nan], [10**400]):
            assert not declares_heading_probe({**stance, "stance_probe_spawn_yaw_deg": raw})
        assert not declares_heading_probe({"gate_kind": "reward_and_length/v1", "stance_probe_spawn_yaw_deg": [90.0]})
        assert not declares_heading_probe(None)


class TestTheCertificateReplacesTheProbe:
    """The maintainer's decision of 2026-10-11 (D-D32): a stage that declares the six-heading certificate rolls no
    heading probe and raises no probe warning -- its gate judged every heading.  Its handoff warns instead unless
    the certificate re-derives to a pass, since a manual load reads no verdict."""

    def test_a_stance_with_the_heading_certificate_declares_no_probe(self):
        heading = {"gate_kind": "hold_quality_heading/v1", "stance_probe_spawn_yaw_deg": [-90.0, 90.0]}
        assert not declares_heading_probe(heading)
        assert declares_heading_probe({**heading, "gate_kind": "hold_quality/v2"})

    def test_the_probe_warning_defers_to_the_certificate(self, tmp_path):
        from environments.shared.reporting.stance_report import write_stance_heading_report

        from .stance_heading_helpers import HEADING_CURRICULUM, heading_report
        from .stance_v2_helpers import V2_CURRICULUM, stage_record

        certified, v2 = tmp_path / "certified", tmp_path / "v2"
        stage_record(certified, HEADING_CURRICULUM)
        write_stance_heading_report(certified, heading_report(certified))
        stage_record(v2, {**V2_CURRICULUM, "stance_probe_spawn_yaw_deg": [-90.0, -45.0, 45.0, 90.0]})
        # Absent: the certified stage is silent even when told the probe was declared.
        assert stage_heading_probe_warnings(certified) == []
        assert stage_heading_probe_warnings(certified, declared=True) == []
        assert len(stage_heading_probe_warnings(v2)) == 1
        # Present and falling at -90 and -45: only the stage without the certificate warns.
        for stage_dir in (certified, v2):
            write_heading_probe(stage_dir, *_sweeps(), probe_episodes=8)
        assert stage_heading_probe_warnings(certified) == []
        (message,) = stage_heading_probe_warnings(v2)
        assert "on 2 of 4 whole-scene rows" in message

    def test_a_certificate_that_does_not_pass_warns_at_the_handoff(self, tmp_path):
        """Missing, unreadable, refused or failing, the certificate warns once; the probe file is not read."""
        from environments.shared.reporting.stance_report import write_stance_heading_report

        from .stance_heading_helpers import HEADING_CURRICULUM, heading_report, seed52_like_report
        from .stance_v2_helpers import stage_record

        stage_dir = tmp_path / "hold"
        stage_record(stage_dir, HEADING_CURRICULUM)
        path = stage_dir / "stance_heading_report.json"
        uncertified = "heading robustness is uncertified (hold_quality_heading/v1, D-D32)"
        # Missing, and a standing probe beside it changes nothing.
        write_heading_probe(stage_dir, *_sweeps(STANDS), probe_episodes=8)
        assert stage_heading_probe_warnings(stage_dir) == [
            f"{path} is missing although the stage declares the six-heading certificate; {uncertified}"
        ]
        # Failing: seed 52's grid falls at -90 and -45.
        write_stance_heading_report(stage_dir, seed52_like_report(stage_dir))
        (message,) = stage_heading_probe_warnings(stage_dir)
        assert message.startswith(f"{path} does not re-derive to a passing certificate under the stage's recorded gate")
        assert "0/40 seeds clean at every heading" in message and message.endswith(uncertified)
        # Refused: the handoff was retrained after the certificate was rolled.
        write_stance_heading_report(stage_dir, heading_report(stage_dir))
        assert stage_heading_probe_warnings(stage_dir) == []
        (stage_dir / "models" / "robust_best_model.zip").write_bytes(b"retrained after judging")
        (message,) = stage_heading_probe_warnings(stage_dir)
        assert "scored checkpoint" in message and message.endswith(uncertified)
        # Unreadable.
        path.write_text("{truncated", encoding="utf-8")
        assert stage_heading_probe_warnings(stage_dir) == [f"{path} is not a readable JSON object; {uncertified}"]

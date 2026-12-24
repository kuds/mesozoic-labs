"""The recovery-profile assembler (environments/shared/scripts/assemble_recovery_profile.py).

Each committed Compsognathus profile re-assembles byte for byte from the
measurement it names (the CI form of ``--check``); assembling writes the
measurement artifact and the profile; a measurement that cannot be the model's
profile on this tree is refused; and the assembler is no recorded source of a
measurement, so adding or editing it cannot invalidate one.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import shutil
from pathlib import Path

import pytest

from environments.shared.model_id import ModelId
from environments.shared.paths import REPOSITORY_ROOT
from environments.shared.scripts import assemble_recovery_profile as tool
from environments.shared.scripts import calibrate_recovery as collector

ANATOMICAL = ModelId("compsognathus_longipes", "anatomical")
ROBOT = ModelId("compsognathus_longipes", "robot")
PROFILED = (ANATOMICAL, ROBOT)
ASSEMBLER = "environments/shared/scripts/assemble_recovery_profile.py"
#: Recorded sources of the committed measurements edited since they were taken, each pinned to the sha256 of
#: the explained edit, and why the edit leaves the measured task as it was (the assembler reports such a source
#: and does not refuse it).  Any other drift fails, and so does any later edit of a listed source: re-explain it
#: here with its new hash, or re-measure.
EDITED_SINCE_MEASUREMENT = {
    # Decision D-D60 added the live-command code (the tracking reward, metrics and dwell, set_direction and the
    # independent command stream) to BaseDinoEnv; none of it runs under the recover stage's command_mode "none",
    # whose task fingerprint, reset stream and digests are unchanged.  Decision D-D62 added the live locomote stage's
    # rules (the command's forward reference and drift anchor, the stand block, the idle gate, set_command_config),
    # each keyed on a live command: under "none" the recover stage's rollouts replay byte for byte
    # (test_none_stage_rollout_golden.py) and its task_sha256 is unchanged.  2026-11-24: a comment-only edit, no
    # behavior change (the is_success comment in _step_body now says no in-training reader collects it since
    # decision D-D59).  2026-11-26: D-D64 tracking window, live-only; the none golden replays (the window is built only
    # for a live command config with tracking_window_s > 0, never under "none", and reset() is untouched).
    # 2026-11-27: the opt-in actuation delay, per-episode physics randomisation and observation noise, with their
    # episode-start hook (BaseDinoEnv derives from episode_start.EpisodeStartHook) and the trainer's role flag
    # (design record docs/TRICERATOPS_ROBOT_PORT_2026_11.md sections 4-7); each is off unless the species lists its
    # keys and a stage sets them, which no model does, so the off path calls nothing and draws nothing: the none golden
    # replays, every task_sha256 and digest is unchanged, the --exact capture is byte-identical, and reset() is
    # untouched.  2026-12-06: the step's floor-strike scan indexes a cached boolean table over geom ids
    # (_ground_geom_table, which makes the ground-geom array it is keyed on read-only) in place of its two np.isin
    # calls a substep; the table equals np.isin on every id a contact carries, so the latch is the same: the none
    # golden replays, every digest is unchanged, the --exact capture is byte-identical, and reset() is untouched.
    # 2026-12-10: decision D-D82 (R2) reworded comments and docstrings (the hold, recover and locomote stages); the
    # executable tokens are identical (tokenize compare, comments and docstrings masked).
    # PR #737 adds opt-in progress scoring for moving commands. The T. rex review extracts its quality
    # calculation for species that use a different velocity metric. Neither Compsognathus recover stage
    # enables commands or progress. Both return before this calculation, reset and push draws are unchanged,
    # and the committed recovery profiles still reassemble byte for byte.
    # The shared validator now rejects array-valued reward settings. Both measured
    # models still receive the scalar default 0.0 for the optional progress fraction.
    # 2026-12-16, decision D-D83: two methods added (reward_step_gates, which returns no gate here, and
    # _reward_weight_in_use), read by the CI guard and the notebook's CRITIC_PHASE switch; step(), reset() and the
    # reward never call them, so every digest is unchanged and both profiles re-assemble (--check).
    # Yaw and command changes apply only to live commands. The new root gyro is diagnostic only.
    # The shared observation and home-relative control methods change policy identity.
    # Recovery nulls use fixed commands. The reset and zero-action traces and the
    # controls for identical inputs are unchanged on both Compsognathus models.
    # 2026-12-20. Extracted the same peak and airborne touch reductions. Recover keeps its substep window,
    # denominator, controller and policy inputs. Seeded reward and motion traces match before and after.
    # Reject negative and non-finite push scales in the shared validator. Valid zero and positive scales
    # use the same paths. Both measured models reproduce their seeded quiet and pushed motion.
    # 2026-12-22. Docstring only: _reset_episode_state names the one species that draws its joint jitter again (the
    # T. rex, while one foot is inside the other). The code is identical, and Compsognathus draws nothing there.
    # 2026-12-24. Docstring only: _reward_with_command_tracking no longer gives the range of the models' windows,
    # which had gone stale. The code is identical, and neither recover stage has a moving command.
    "environments/shared/base_env.py": "a8baa4534fab6b4690e5d98b113526cae0f203c0dc67ebba04502c3ac53daaee",
    # Decision D-D62: the species reward reads BaseDinoEnv's forward reference and drift anchor, which under the
    # recover stage's command_mode "none" are the spawn arrays it read before (the same golden proves it).
    # The shared gyro helper reports the same root channels without changing the simulated motion.
    # Both embodiments inherit observation and control mapping. The robot still
    # reads floor contact and the anatomical model still reads per-foot touch sensors.
    # 2026-12-20. Robot support now reads sole-floor force. The fixed-command screen still selects
    # 1.2, with identical quiet statistics and all 352 selection episode rewards and outcomes.
    # Moved push input checks to shared validation. Both models reproduce the same derived force and schedule.
    "environments/compsognathus_longipes/base_env.py": "853fefeb7fb43a53567596258f0d3f5895e155ba413b38aaf11b4fd298cb2d9c",
    "environments/compsognathus_longipes/robot/env.py": "3699d22c3f030f7c9b486fb0ad469af00172772c9f68596f908d39269abf0962",
    # main's 76c1bfd (merged 2026-11-25) made the module NumPy-only: the _array_mod dispatch and its jax.numpy
    # branches are gone, and the NumPy path that every measurement ran is the same operations in the same order.
    # lowbias32, hash_uniform01, push_schedule and external_push_force return the same bytes and dtypes as before
    # the edit, the recovery profiles still re-assemble (--check) and the digest snapshot is current.  2026-12-10:
    # decision D-D82 (R2) reworded the module docstring (the recover stage); executable tokens identical.
    # Only animal-floor contacts count. The one-ULP fallback for tangent feet is inactive on both
    # Compsognathus models. Their archived contact geometry and push manifests match exactly.
    # 2026-12-24. Comment only: home_floor_contacts says when feet round above the floor (pads without a contact margin)
    # and names the body that did, the adult Triceratops of physics r1. The code is identical.
    "environments/shared/perturbation.py": "1b947c3d5fd6e3204577a4e0adba4fdc22a27f95d82e86d4f4b27668b9b4dc1c",
    # 2026-12-10, decision D-D82 (R2): the stage ids it names are the same stages under their new ids.  It selects
    # the models whose manifest declares a "recover" stage (was "recovery": the same two Compsognathus models) and
    # builds the measured env from the "hold" stage's [env] (was "stance": the config it records and the two
    # load_stage_config calls), which is identical after the move (hold.toml below), so the measured task is
    # unchanged and both profiles re-assemble (--check).  Its refusal text ("has no recover stage") and the two
    # limitation notes it writes into a new measurement read hold and recover now; the committed measurements keep
    # their recorded text.  Comments and docstrings reworded.
    # Quiet calibration now rejects termination at the time limit. This changes screening, with no change to
    # the plant, commands, sample window or threshold calculation. New captures also hash episode_outcome.py.
    # Certified Hold now applies to all other land models. Both Compsognathus models keep the
    # fixed-command estimator, selection and floors. Geometry still uses their own root and floor contacts.
    # The robot still uses a 20 s, 50 Hz push panel. Recover supplies its environment and
    # timing directly. Independent held-out trials use the same seeds and frozen force.
    "environments/shared/scripts/calibrate_recovery.py": "2bc61ba4dccc2b5da594a52317cd99baf6495d0acc80be209ad2af5d01278c04",
    # 2026-12-10, decision D-D82 (R2): RECOVERY_GATE_KIND "recovery_quality/v1" -> "recover_quality/v1", the same gate
    # under its new name (criteria and thresholds unchanged); docstrings reworded.  The kind names the judge, not the
    # measured task; the profiles' capability_spec.gate_kind moved with the D-D82 restamp.
    # Require a delivered shove for a successful episode. All full-length episodes in both committed
    # calibration artifacts have judged shoves, so none relied on zero exposure.
    # The new paired bound affects certification. Fixed-command calibration uses only marginal bounds.
    # RecoveryGateResult.measurements exports the judged counts and bounds. It runs after the gate
    # and leaves the fixed-command observations, bound estimators and profile thresholds unchanged.
    "environments/shared/curriculum/recovery_gate.py": "78cd61668f45f0661667d7e840b2cbacd6bf5042dac7c2d25f973c5b6cc1539b",
    # 2026-12-10, decision D-D82 (R2): comments and docstrings only; executable tokens identical.
    # PR #776 routes the episode and shove CSVs through StageLayout.evaluation after the panel has been scored.
    # Only the destination changes for structured runs. The rollout, scoring, CSV fields and rows are unchanged.
    # PR #779 shares the same recovery_{panel}_{controller}.csv filename with the artifact inventory.
    # The helper runs after scoring. The destination, serialized rows and measured task are unchanged.
    # Record the schedule, terminal flags and per-step safe mask. A final-step fall now fails even when
    # truncated. Neither physics nor the safe-set and dwell rules changed. The archived rows predate
    # explicit terminal flags and remain calibration inputs only, insufficient for a new certificate.
    # Quiet and live checks now share posture samples and thresholds. The calibrated SI units are unchanged.
    "environments/shared/recovery_evaluation.py": "ca2ade7eebb69271b5480cf19d86491e97ecbe670d78866d9be5348a7b132a18",
    # The 100 Hz Hold baseline changed only the curriculum collapse reference and the
    # comments documenting the measurement and why the collapse floor remains unset.
    # Recover inherits the environment but has its own curriculum. Assembly checks both.
    "configs/compsognathus_longipes/anatomical/hold.toml": "11d6b8c113f81baa5ed7517277ab272201737b9834f37bb2a3c6da13db2236f9",
    # D-D74 changes the robot's [curriculum] to a six-heading hold certificate. Recovery calibration uses
    # only the unchanged [env] section. Both committed profiles still reassemble byte for byte.  2026-12-10,
    # decision D-D82 (R3): its min_clean_stance_lcb is min_clean_hold_lcb, value unchanged; [env], [ppo] and every
    # other [curriculum] value are identical (parsed TOML compared), so the measured task is unchanged.
    "configs/compsognathus_longipes/robot/hold.toml": "daca1e6a2f5b817df3e9ac742ffde737b418b01906ea48ba9ac4461641ec5972",
}
#: Recorded sources decision D-D82 (R2) moved, from the path the measurement hashed to the path the same file has
#: now (pinned in EDITED_SINCE_MEASUREMENT under its new path).
RENAMED_SINCE_MEASUREMENT = {
    "configs/compsognathus_longipes/robot/stance.toml": "configs/compsognathus_longipes/robot/hold.toml",
}


def _committed(model_id: ModelId) -> tuple[str, dict, bytes]:
    """The committed profile's text and JSON, and its uncompressed measurement."""
    text = tool.profile_path(model_id).read_text(encoding="utf-8")
    profile = json.loads(text)
    raw = tool.read_measurement(REPOSITORY_ROOT / profile["provenance"]["measurement_artifact"])
    return text, profile, raw


def _without_history(profile: dict) -> str:
    """The on-disk form of *profile* less its ``restamp_history``: what an assembly writes (only a restamp writes
    the history, and ``--check`` carries it over)."""
    return tool.render_profile({key: value for key, value in profile.items() if key != "restamp_history"})


def _assert_drift_is_explained(drifted: list[str]) -> None:
    """Each recorded source that differs from the tree is an explained edit at its pinned sha256 (a moved one at its
    new path, and gone from its old one)."""
    for source in drifted:
        current = RENAMED_SINCE_MEASUREMENT.get(source, source)
        if current != source:
            assert not (REPOSITORY_ROOT / source).exists(), f"{source} is listed as moved but is still there"
        assert current in EDITED_SINCE_MEASUREMENT, drifted
        assert (
            hashlib.sha256((REPOSITORY_ROOT / current).read_bytes()).hexdigest() == EDITED_SINCE_MEASUREMENT[current]
        ), f"{current} changed since its edit was explained; re-explain it in EDITED_SINCE_MEASUREMENT or re-measure"


def test_both_compsognathus_longipes_profiles_are_committed():
    assert set(PROFILED).issubset(tool._committed_models(None))


@pytest.mark.parametrize("model_id", PROFILED, ids=str)
def test_each_committed_profile_reassembles_byte_for_byte(model_id):
    text, profile, raw = _committed(model_id)
    assembled = tool.assemble_recovery_profile(
        model_id,
        raw,
        measurement_artifact=profile["provenance"]["measurement_artifact"],
        calibration_id=profile["calibration_id"],
    )
    # Reassembly derives all measured fields. Only the restamp tool writes the
    # history, verified alongside the reset traces in test_phase_c_interface.
    assert tool.render_profile(assembled) == _without_history(profile)
    if "restamp_history" in profile:
        assembled["restamp_history"] = profile["restamp_history"]
    assert tool.render_profile(assembled) == text


def test_the_check_cli_passes_on_the_committed_profiles(capsys):
    # The CI form of `python -m environments.shared.scripts.assemble_recovery_profile --check`.
    assert tool.main(["--check"]) == 0
    models = ", ".join(map(str, tool._committed_models(None)))
    assert capsys.readouterr().out == f"Recovery profiles are current ({models})\n"


def test_check_finds_a_hand_edit_and_keeps_a_restamp_history(tmp_path, capsys):
    root = tmp_path / "configs"
    for model_id in PROFILED:
        target = tool.profile_path(model_id, root)
        target.parent.mkdir(parents=True)
        shutil.copy(tool.profile_path(model_id), target)
    robot = tool.profile_path(ROBOT, root)
    profile = json.loads(robot.read_text(encoding="utf-8"))
    # Only a restamp writes the history; --check carries it over.
    profile["restamp_history"] = [{"reason": "an interface-only revision"}]
    robot.write_text(tool.render_profile(profile), encoding="utf-8")
    assert tool.main(["--check", "--configs-root", str(root)]) == 0
    capsys.readouterr()
    profile["safe_set"]["tilt_max_rad"] = 0.09
    robot.write_text(tool.render_profile(profile), encoding="utf-8")
    assert tool.main(["--check", "--configs-root", str(root)]) == 1
    assert capsys.readouterr().out == (
        "compsognathus_longipes/robot: the committed profile differs from the one its measurement assembles\n"
    )


def test_assembling_writes_the_artifact_and_the_profile(tmp_path):
    text, profile, raw = _committed(ROBOT)
    artifact = Path(profile["provenance"]["measurement_artifact"]).name
    measurement = tmp_path / "recovery_robot.json"
    measurement.write_bytes(raw)
    repository, configs = tmp_path / "repo", tmp_path / "configs"
    path, written, drifted = tool.write_recovery_profile(
        ROBOT,
        measurement,
        artifact=artifact,
        calibration_id=profile["calibration_id"],
        configs_root=configs,
        repository_root=repository,
    )
    assert path == tool.profile_path(ROBOT, configs) and path.read_text(encoding="utf-8") == _without_history(profile)
    assert written == repository / profile["provenance"]["measurement_artifact"]
    compressed = written.read_bytes()
    assert gzip.decompress(compressed) == raw and compressed[4:8] == b"\0\0\0\0"  # gzip mtime 0
    # The committed measurement's recorded sources are this tree's, but for the explained edits.
    _assert_drift_is_explained(drifted)
    # The same measurement again is a no-op on the artifact; another measurement under its name is refused.
    tool.write_recovery_profile(
        ROBOT, measurement, artifact=artifact, calibration_id="x", configs_root=configs, repository_root=repository
    )
    assert written.read_bytes() == compressed
    other = tmp_path / "other.json"
    other.write_bytes(raw.replace(b'"schema_version":2', b'"schema_version":2 '))
    with pytest.raises(tool.AssemblyError, match="already holds another measurement"):
        tool.write_recovery_profile(
            ROBOT, other, artifact=artifact, calibration_id="x", configs_root=configs, repository_root=repository
        )
    with pytest.raises(tool.AssemblyError, match="bare file name ending in .json.gz"):
        tool.write_recovery_profile(ROBOT, measurement, artifact="data/x.json.gz", calibration_id="x")


def test_the_cli_assembles_from_the_committed_artifact_in_place(tmp_path, capsys):
    """``--measurement`` may be the committed ``.json.gz`` itself: nothing is re-written there."""
    text, profile, _ = _committed(ANATOMICAL)
    artifact = REPOSITORY_ROOT / profile["provenance"]["measurement_artifact"]
    before = artifact.read_bytes()
    argv = [
        "--species",
        "compsognathus_longipes",
        "--embodiment",
        "anatomical",
        "--measurement",
        str(artifact),
        "--artifact",
        artifact.name,
        "--calibration-id",
        profile["calibration_id"],
        "--configs-root",
        str(tmp_path),
    ]
    assert tool.main(argv) == 0
    assert tool.profile_path(ANATOMICAL, tmp_path).read_text(encoding="utf-8") == _without_history(profile)
    assert artifact.read_bytes() == before
    assert capsys.readouterr().out.startswith("Wrote ")


def _tampered(raw: bytes, edit) -> bytes:
    evidence = json.loads(raw)
    edit(evidence)
    return json.dumps(evidence).encode()


def _set_selected(evidence: dict) -> None:
    evidence["selected_capture_velocity_multiple"] = 1.3


def _set_schema(evidence: dict) -> None:
    evidence["schema_version"] = 1


def _set_species(evidence: dict) -> None:
    evidence["embodiment"] = "anatomical"


def _set_mjcf_hash(evidence: dict) -> None:
    path = "environments/compsognathus_longipes/robot/assets/compsognathus_longipes_robot.xml"
    evidence["provenance"]["source_sha256"][path] = "0" * 64


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (_set_selected, "selected multiple 1.3, but its selection panels give 1.2"),
        (_set_schema, "measurement schema_version 1"),
        (_set_species, "the measurement is of compsognathus_longipes/anatomical"),
        (_set_mjcf_hash, "was not taken on the current environments/compsognathus_longipes/robot/assets"),
    ],
    ids=["selection rule", "schema", "model", "plant"],
)
def test_a_measurement_that_cannot_be_the_profile_is_refused(edit, message):
    _, profile, raw = _committed(ROBOT)
    with pytest.raises(tool.AssemblyError, match=message):
        tool.assemble_recovery_profile(
            ROBOT,
            _tampered(raw, edit),
            measurement_artifact=profile["provenance"]["measurement_artifact"],
            calibration_id=profile["calibration_id"],
        )


def test_anatomical_50_hz_measurement_cannot_be_stamped_as_100_hz():
    old = REPOSITORY_ROOT / "environments/compsognathus_longipes/data/recovery_calibration_anatomical_r4.json.gz"
    with pytest.raises(tool.AssemblyError, match="Recover environment|selected"):
        tool.assemble_recovery_profile(
            ANATOMICAL, tool.read_measurement(old), measurement_artifact=old.name, calibration_id="stale"
        )


@pytest.mark.parametrize("key", ["control_dt_s", "reentry_deadline_steps", "dwell_steps"])
def test_assembly_requires_the_measured_clock_and_judge(key):
    _, profile, raw = _committed(ANATOMICAL)
    evidence = json.loads(raw)
    for panel in evidence["heldout_diagnostic_panels"]:
        panel["discrete_timing"][key] *= 2
    with pytest.raises(tool.AssemblyError, match="recovery timing"):
        tool.assemble_recovery_profile(
            ANATOMICAL,
            json.dumps(evidence).encode(),
            measurement_artifact=profile["provenance"]["measurement_artifact"],
            calibration_id="stale",
        )


@pytest.mark.parametrize(("model", "hz"), [(ANATOMICAL, 100), (ROBOT, 50)])
def test_fixed_command_recovery_preserves_physical_windows(model, hz):
    _, profile, raw = _committed(model)
    calibration = json.loads(raw)["quiet_calibration"]
    with collector._new_env(model, profile["recovery_env_kwargs"]["perturbation_capture_velocity_multiple"]) as env:
        assert env.dt == pytest.approx(1 / hz)
        assert env.max_episode_steps * env.dt == pytest.approx(20.0)
        assert env._push_duration_steps * env.dt == pytest.approx(0.20)
        assert calibration["settle_steps"] * env.dt == pytest.approx(1.0)
        assert calibration["postsettle_steps_per_episode"] * env.dt == pytest.approx(19.0)
        spec = profile["capability_spec"]
        assert spec["recovery_t_recover_steps"] * env.dt == pytest.approx(0.8)
        assert spec["recovery_dwell_steps"] * env.dt == pytest.approx(0.4)


def test_a_selection_the_recovery_stage_does_not_run_is_refused(monkeypatch):
    from environments.shared import config

    _, profile, raw = _committed(ROBOT)
    real = config.load_stage_config

    def moved(model_id, stage):
        loaded = real(model_id, stage)
        return {**loaded, "env_kwargs": {**loaded["env_kwargs"], "perturbation_capture_velocity_multiple": 1.5}}

    monkeypatch.setattr(config, "load_stage_config", moved)
    with pytest.raises(tool.AssemblyError) as excinfo:
        tool.assemble_recovery_profile(
            ROBOT,
            raw,
            measurement_artifact=profile["provenance"]["measurement_artifact"],
            calibration_id=profile["calibration_id"],
        )
    assert str(excinfo.value) == (
        "the recover stage's perturbation_capture_velocity_multiple is 1.5; the measurement selected 1.2 "
        "(set it in recover.toml first)"
    )


@pytest.mark.parametrize("model_id", PROFILED, ids=str)
def test_each_measurements_drifted_sources_are_explained(model_id):
    """Both measurements, not only the robot's that the assembly test writes: the anatomical one also records its
    own env module, and each records its own stage config."""
    _, _, raw = _committed(model_id)
    _assert_drift_is_explained(tool.drifted_sources(json.loads(raw)))


@pytest.mark.parametrize("model_id", PROFILED, ids=str)
def test_the_assembler_is_no_recorded_source(model_id):
    """``calibrate_recovery`` records its own source list in every measurement: the assembler is not on it, so
    neither the committed measurements nor a later one depend on its bytes."""
    _, _, raw = _committed(model_id)
    assert ASSEMBLER not in collector._source_paths(model_id)
    assert ASSEMBLER not in json.loads(raw)["provenance"]["source_sha256"]


@pytest.mark.parametrize("model", [model for model in collector._recovery_models() if model not in PROFILED], ids=str)
def test_collection_requires_the_selected_models_hold_and_keeps_the_input_untouched(
    model, tmp_path, monkeypatch, capsys
):
    from environments.shared import recovery_hold

    stage = tmp_path / "hold"
    stage.mkdir()
    output = tmp_path / "quiet.json"
    args = ["--species", model.species, "--embodiment", model.embodiment]
    with pytest.raises(SystemExit):
        collector.main([*args, "--output", str(output)])
    assert "requires --hold-stage-dir" in capsys.readouterr().err
    args.extend(["--hold-stage-dir", str(stage)])
    with pytest.raises(SystemExit):
        collector.main([*args, "--output", str(stage / "quiet.json")])
    assert "protected input directory" in capsys.readouterr().err
    assert not output.exists() and not any(stage.iterdir())

    def collect(path, *, model_id):
        assert (path, model_id) == (stage, model)
        return model_id.record()

    monkeypatch.setattr(recovery_hold, "measure_hold_reference", collect)
    collector.main([*args, "--output", str(output)])
    measurement = json.loads(output.read_bytes())
    assert model.matches(measurement)
    sources = measurement["provenance"]["source_sha256"]
    asset = model.asset_path(Path("environments"))
    assert sources[asset.as_posix()] == hashlib.sha256((REPOSITORY_ROOT / asset).read_bytes()).hexdigest()
    assert "environments/shared/recovery_hold.py" in sources


def test_interface_restamp_cannot_reuse_a_learned_hold(tmp_path):
    from environments.shared.config import load_stage_config
    from environments.shared.plant_contract import current_plant_identity
    from environments.shared.recovery_calibration import PROFILE_SCHEMA
    from environments.shared.scripts import restamp_recovery_calibration as restamp

    model = ModelId("tyrannosaurus_rex", "anatomical")
    profile = {
        **model.record(),
        "schema": PROFILE_SCHEMA,
        "recovery_env_kwargs": load_stage_config(model, "recover")["env_kwargs"],
        "plant_identity": current_plant_identity(model).to_dict(),
        "task_sha256": "sha256:" + "0" * 64,
    }
    path = tmp_path / "recovery_calibration.json"
    path.write_text(tool.render_profile(profile))
    with pytest.raises(restamp.RestampError, match="new certified Hold measurement"):
        restamp.restamp_recovery_calibration(model, path=path)
    assert path.read_text() == tool.render_profile(profile)

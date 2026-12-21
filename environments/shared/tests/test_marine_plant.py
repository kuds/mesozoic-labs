"""The plant fingerprint a marine checkpoint records, and the check that guards its reuse."""

import importlib.util
import inspect
import sys

import numpy as np
import pytest

from examples.keuppia_levante import swim
from examples.nanaimoteuthis_haggarti import hold
from examples.nanaimoteuthis_haggarti.hold import FinHoldEnv
from examples.shared import hydrodynamics, marine_plant, swim_observation
from examples.shared.marine_plant import (
    PlantChangeError,
    check_plant,
    current_plant,
    plant_changes,
    plant_fingerprint,
)
from examples.shared.swimming import BEHAVIORS, FIN, SPECIES, SwimmingEnv
from examples.shared.train_marine import Task


def _gated(fingerprint):
    return {key: fingerprint[key] for key in ("schema", "sha256", "components")}


@pytest.mark.parametrize("species", SPECIES)
def test_every_environment_of_a_species_compiles_the_same_plant(species):
    first, second = (_gated(plant_fingerprint(SwimmingEnv(species, "hold").model, species)) for _ in range(2))
    assert first == second == _gated(current_plant(species))
    for behavior in BEHAVIORS:
        with Task(species, behavior).factory() as env:
            assert _gated(plant_fingerprint(env.model, species)) == first
    components = first["components"]
    for name in (
        "options.timestep",
        "options.density",
        "options.wind",
        "options.integrator",
        "dynamics_geoms.geom_fluid",
        "bodies.body_gravcomp",
        "actuators.actuator_gainprm",
        "dofs.dof_damping",
        "joints.jnt_range",
        "sites.site_pos",
        "code.added_mass",
        "code.controls",
    ):
        assert len(components[name]) == 16
    assert ("tendons.tendon_range" in components) == (species != FIN)
    assert len(first["sha256"]) == 64


@pytest.mark.parametrize("species", SPECIES)
def test_prior_control_and_physics_clocks_invalidate_the_plant(species, monkeypatch):
    current = current_plant(species)
    with Task(species).factory() as env:
        monkeypatch.setattr(swim_observation, "DECISION_S", 0.1)
        env.model.opt.timestep = 0.004
        previous = plant_fingerprint(env.model, species)
    assert plant_changes(previous, current) == ["code.controls", "options.timestep"]
    with pytest.raises(PlantChangeError, match="code.controls, options.timestep"):
        check_plant(previous, current, allow=False)


def test_provenance_is_recorded_but_never_compared():
    plant = current_plant(FIN)
    assert len(plant["physics_py_sha256"]) == 64
    assert plant["git_commit"] is None or len(plant["git_commit"]) == 40
    other = dict(plant, physics_py_sha256="0" * 64, git_commit="1" * 40)
    assert plant_changes(other, plant) == []
    check_plant(other, plant, allow=False)


def _change(species, edit):
    with SwimmingEnv(species, "hold") as env:
        before = plant_fingerprint(env.model, species)
        edit(env.model)
        return plant_changes(before, plant_fingerprint(env.model, species))


def test_each_operating_array_names_itself_when_it_changes():
    def blade_drag(model):
        model.geom_fluid[model.geom("left_blade").id, 1] *= 1.1

    def flap_gain(model):
        model.actuator("left_flap_target").gainprm[0] *= 1.1

    def jet_line(model):
        model.site("jet_forward").pos[2] += 1e-3

    assert _change(FIN, blade_drag) == ["dynamics_geoms.geom_fluid"]
    assert _change(FIN, flap_gain) == ["actuators.actuator_gainprm"]
    assert _change(SPECIES[1], jet_line) == ["sites.site_pos"]
    assert _change(FIN, lambda model: setattr(model.opt, "timestep", 0.001)) == ["options.timestep"]


def _edited(patch, module, old, new, tmp_path):
    """Load *module*'s source with one edit as a separate module, so its objects can replace the originals."""
    source = inspect.getsource(module)
    assert source.count(old) == 1, old
    name = f"edited_{module.__name__.rpartition('.')[2]}_{len(list(tmp_path.iterdir()))}"
    path = tmp_path / f"{name}.py"
    path.write_text(source.replace(old, new), encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, path)
    edited = importlib.util.module_from_spec(spec)
    patch.setitem(sys.modules, name, edited)
    spec.loader.exec_module(edited)
    return edited


def test_the_solver_and_control_code_are_part_of_the_plant(tmp_path, monkeypatch):
    """Code outside the compiled model is compared by its tokens, so only a change in behavior counts."""

    def changes(species, module, attribute, old, new):
        with SwimmingEnv(species, "hold") as env, monkeypatch.context() as patch:
            before = plant_fingerprint(env.model, species)
            patch.setattr(module, attribute, getattr(_edited(patch, module, old, new, tmp_path), attribute))
            return plant_changes(before, plant_fingerprint(env.model, species))

    bias = "            data.qfrc_applied[:] -= bias\n"
    # Comments, docstrings and formatting leave the plant unchanged.
    restyled = "            # Restyled.\n            data.qfrc_applied[ : ]  -=  bias  # as before\n"
    assert changes(FIN, hydrodynamics, "AddedMass", bias, restyled) == []
    assert changes(FIN, hydrodynamics, "AddedMass", '"""Advance one physics timestep', '"""Step') == []
    # Dropping the moving-frame bias leaves every compiled array unchanged.
    for species in SPECIES:
        dropped = "            data.qfrc_applied[:] -= 0 * bias\n"
        assert changes(species, hydrodynamics, "AddedMass", bias, dropped) == ["code.added_mass"]
    assert changes(FIN, hold, "fin_targets", "return 1.25 * values", "return 1.3 * values") == ["code.controls"]
    assert changes(FIN, hold, "fin_targets", "endpoint=False", "endpoint=True") == ["code.controls"]
    jets = "JET_N * a[:3] / max(1.0, float(np.linalg.norm(a[:3])))"
    assert changes(SPECIES[1], swim, "apply_action", jets, "JET_N * a[:3]") == ["code.controls"]
    with SwimmingEnv(SPECIES[1], "hold") as env:
        before = plant_fingerprint(env.model, SPECIES[1])
        monkeypatch.setattr(swim, "JET_N", 2 * swim.JET_N)
        assert plant_changes(before, plant_fingerprint(env.model, SPECIES[1])) == ["code.controls"]
    with pytest.raises(PlantChangeError, match="code.controls changed"):
        check_plant(before, plant_fingerprint(env.model, SPECIES[1]), allow=False)


def test_last_ulp_differences_do_not_change_the_digest():
    """Compiler roundoff between platforms, including a residue where another computes zero."""

    def roundoff(model):
        for array in (model.body_inertia, model.body_ipos, model.geom_fluid, model.actuator_gainprm):
            array[:] = np.nextafter(array, np.inf)
        for array in (model.body_pos, model.body_quat):
            array[np.abs(array) < 1e-15] = 0.0

    # The fin swimmer's replicated arms leave residues such as 6.9e-17 in their frames.
    residues = np.abs(SwimmingEnv(FIN, "hold").model.body_pos)
    assert np.count_nonzero((residues > 0) & (residues < 1e-15))
    assert _change(FIN, roundoff) == []
    assert _change(SPECIES[1], roundoff) == []


def test_small_real_fluid_parameters_are_not_residues():
    """Keuppia's arm virtual inertias, about 1e-12 m^5, share geom_fluid with coefficients of order one."""

    def arm_virtual_inertia(model):
        inertia = model.geom_fluid[:, 9:12]
        small = (inertia > 0) & (inertia < 1.5e-12)
        assert np.count_nonzero(small) >= 30
        inertia[small] = 0.0

    assert _change(SPECIES[1], arm_virtual_inertia) == ["dynamics_geoms.geom_fluid"]


def test_a_changed_plant_is_refused_by_name_unless_allowed():
    current = current_plant(FIN)
    recorded = dict(current, sha256="0" * 64, components=dict(current["components"]))
    recorded["components"]["actuators.actuator_gainprm"] = "0" * 16
    recorded["components"]["dynamics_geoms.geom_fluid"] = "0" * 16
    with pytest.raises(PlantChangeError, match=r"actuators\.actuator_gainprm, dynamics_geoms\.geom_fluid changed"):
        check_plant(recorded, current, allow=False)
    with pytest.warns(UserWarning, match="plant change is allowed"):
        check_plant(recorded, current, allow=True)


def test_many_changes_are_summarized():
    current = current_plant(FIN)
    recorded = dict(current, sha256="0" * 64, components={name: "0" * 16 for name in current["components"]})
    with pytest.raises(PlantChangeError, match=rf"and {len(current['components']) - 8} more changed"):
        check_plant(recorded, current, allow=False)


@pytest.mark.parametrize("allow", [False, True])
def test_a_plant_override_requires_a_complete_fingerprint(allow):
    current = current_plant(FIN)
    components = dict(current["components"])
    del components["options.timestep"]
    with pytest.raises(PlantChangeError, match="no plant fingerprint"):
        check_plant(None, current, allow=allow)
    for unreadable in (
        "digest",
        {"sha256": current["sha256"]},
        dict(current, schema="marine.plant/v0"),
        dict(current, sha256="g" * 64),
        dict(current, components=components),
        dict(current, components={**components, "options.timestep": "bad"}),
        {**current, ":serialized:": "opaque"},
    ):
        with pytest.raises(PlantChangeError, match="complete marine.plant/v1"):
            check_plant(unreadable, current, allow=allow)
    with pytest.raises(PlantChangeError, match="disagree"):
        check_plant(dict(current, components={**components, "options.timestep": "0" * 16}), current, allow=allow)


def test_the_current_plant_is_computed_once_per_process(monkeypatch):
    calls = []
    original = marine_plant.plant_fingerprint
    monkeypatch.setattr(
        marine_plant, "plant_fingerprint", lambda model, species: calls.append(1) or original(model, species)
    )
    marine_plant._current_plant.cache_clear()
    try:
        assert current_plant(FIN) == current_plant(FIN)
        assert len(calls) == 1
        # Callers may edit their copy without changing the cached plant.
        current_plant(FIN)["components"].clear()
        assert current_plant(FIN)["components"]
    finally:
        marine_plant._current_plant.cache_clear()


@pytest.mark.parametrize("species", SPECIES)
def test_a_spawned_screen_worker_computes_the_same_plant(species):
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as pool:
        assert _gated(pool.submit(current_plant, species).result()) == _gated(current_plant(species))


def test_fin_hold_environment_trains_on_the_shared_plant():
    with FinHoldEnv() as env:
        assert _gated(plant_fingerprint(env.model, FIN)) == _gated(current_plant(FIN))

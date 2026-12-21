"""One-at-a-time buoyancy and translation drag probes on both swimming plants."""

import mujoco
import numpy as np
import pytest

from environments.shared.swimmer_config import FIN, SPECIES
from examples.shared.swim_sensitivity import cases, perturb, probe, trials
from examples.shared.train_marine import Task


@pytest.mark.parametrize("species", SPECIES)
def test_sweep_covers_each_assumption_once(species):
    weights = [0, 0.5, 1, 2] if species == FIN else [0, 0.5, 1, 2, 10]
    groups = ["hull", "arms", "fins"] if species == FIN else ["hull", "arms"]
    expected = [("weight", factor) for factor in weights]
    expected.extend((group, factor) for group in groups for factor in (0.8, 1.2))
    assert sorted(cases(species)) == sorted(expected)


@pytest.mark.parametrize("species", SPECIES)
def test_sweep_changes_only_the_selected_links_or_shapes(species):
    task = Task(species)
    with task.factory() as reference:
        base = reference.model
        names = [base.geom(i).name for i in range(base.ngeom)]
        shapes = {
            "arms": [i for i, name in enumerate(names) if "arm" in name],
            "fins": [i for i, name in enumerate(names) if name.endswith("_blade")],
            "hull": [i for i, name in enumerate(names) if name in ("mantle", "mantle_hull", "head_hull")],
        }
        counts = {"arms": 32, "fins": 2, "hull": 2} if species == FIN else {"arms": 80, "fins": 0, "hull": 1}
        assert {name: len(ids) for name, ids in shapes.items()} == counts
        for group, factor in cases(species):
            fluid = base.geom_fluid.copy()
            compensation = base.body_gravcomp.copy()
            if group == "weight":
                compensation[1:] = 1 - factor * task.net_weight_fraction
            else:
                fluid[shapes[group], 1:3] *= factor

            with task.factory() as env:
                model = env.model
                perturb(model, species, group, factor)
                np.testing.assert_array_equal(model.geom_fluid, fluid)
                np.testing.assert_array_equal(model.body_mass, base.body_mass)
                np.testing.assert_array_equal(model.body_inertia, base.body_inertia)
                np.testing.assert_allclose(model.body_gravcomp, compensation, atol=1e-15, rtol=0)
                assert model.opt.density == base.opt.density


@pytest.mark.parametrize("species", SPECIES)
def test_trials_pair_actions_at_both_timesteps_on_the_same_start(species):
    rows = list(trials(species, "weight", 1, seed=8006, decisions=2))
    assert len(rows) == 4
    for dt in (0.002, 0.001):
        zero, scripted = [r for r in rows if r["timestep_s"] == dt]
        assert (zero["policy"], scripted["policy"]) == ("zero", "scripted")
        assert zero["reset_seed"] == scripted["reset_seed"] == 8006
        assert zero["completed_s"] == scripted["completed_s"] == 0.02
        assert zero["drift_m"] != scripted["drift_m"]
        task = Task(species)
        with task.factory(timestep_s=dt) as env:
            expected = mujoco.mj_getTotalmass(env.model) * 9.81 * task.net_weight_fraction
            assert zero["weight_N"] == pytest.approx(expected)
            env.reset(seed=8006)
            for _ in range(2):
                *_, info = env.step(np.zeros(4))
            for key in ("vertical_m", "drift_m", "tilt_deg", "first_failure", "physics_failure"):
                assert zero[key] == info[key]


@pytest.mark.parametrize("species", SPECIES)
def test_fault_does_not_count_as_completed_time(species):
    with Task(species).factory() as env:

        def fault(_obs, step):
            if step:
                env.data.warning.number[0] = 1
            return np.zeros(4)

        row = probe(env, fault, seed=9001, decisions=3)
        assert row["physics_failure"] and row["first_failure"] == "physics_warning"
        assert row["completed_s"] == 0.01

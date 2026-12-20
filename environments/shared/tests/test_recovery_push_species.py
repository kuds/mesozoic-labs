"""Exercise the physical push on every land model without a trained policy or a recovery profile."""

import math

import mujoco
import numpy as np
import pytest

from environments.shared.config import load_stage_config
from environments.shared.floor_contact.morphology import Morphology
from environments.shared.perturbation import derive_push_parameters, home_floor_contacts
from environments.shared.recovery_evaluation import posture_sample
from environments.shared.species_names import model_ids
from environments.shared.species_registry import env_class


@pytest.mark.parametrize("model_id", model_ids(backend="stable-baselines3"), ids=str)
def test_scaled_impulse_reaches_the_trunk_without_changing_quiet_stance(model_id):
    cls = env_class(model_id)
    hold = load_stage_config(model_id, "hold")["env_kwargs"]
    pushed = dict(
        hold,
        perturbation_capture_velocity_multiple=0.2,
        perturbation_interval=0.20,
        perturbation_jitter=0.04,
        perturbation_duration=0.04,
        perturbation_direction="uniform_horizontal",
    )
    with cls(**hold) as quiet, cls(**pushed) as env:
        assert quiet.perturbation_manifest() is None
        manifest = env.perturbation_manifest()
        root = int(manifest["root_body_id"])
        target = int(manifest.get("push_body_id", root))
        assert env.model.body_mass[target] > 0 and env.model.body_weldid[target] == root
        assert manifest["support_radius_m"] > 0
        speed = manifest["support_radius_m"] * math.sqrt(abs(env.model.opt.gravity[2]) / manifest["com_height_m"])
        impulse = 0.2 * speed * env.model.body_subtreemass[root]
        assert manifest["impulse_ns"] == pytest.approx(impulse)

        np.testing.assert_array_equal(quiet.reset(seed=7)[0], env.reset(seed=7)[0])
        starts = env._push_schedule_starts.copy()
        directions = env._push_schedule_directions.copy()
        action = np.zeros(env.action_space.shape)
        for _ in range(starts[0]):
            quiet.step(action)
            env.step(action)
        np.testing.assert_array_equal(env.data.qvel, quiet.data.qvel)
        assert len(env._foot_contact_forces()) == len(Morphology.from_env(env, model_id).labels)
        assert np.isfinite(posture_sample(env)).all()

        forces = []
        env._substep_probe_hook = lambda: forces.append(env.data.xfrc_applied.copy())
        for _ in range(round(0.04 / env.dt)):
            quiet.step(action)
            env.step(action)
        assert not np.array_equal(env.data.qvel, quiet.data.qvel)
        expected = np.zeros_like(env.data.xfrc_applied)
        expected[target, :2] = directions[0] * impulse
        np.testing.assert_allclose(np.sum(forces, axis=0) * env.model.opt.timestep, expected, rtol=1e-6)
        env.step(action)
        assert not env.data.xfrc_applied.any()
        env.reset(seed=7)
        np.testing.assert_array_equal(env._push_schedule_starts, starts)
        np.testing.assert_array_equal(env._push_schedule_directions, directions)


def test_airborne_animal_cannot_borrow_floor_contacts_from_another_body():
    model = mujoco.MjModel.from_xml_string("""
        <mujoco><worldbody>
            <geom type="plane" size="0 0 0.1"/>
            <body name="animal" pos="0 0 0.100001">
                <freejoint/><geom type="box" size="0.1 0.1 0.1"/>
            </body>
            <body pos="0 0 0.01">
                <freejoint/><geom type="box" size="1 1 0.02"/>
            </body>
        </worldbody></mujoco>""")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert data.ncon >= 4
    pose = data.qpos.copy()
    assert not home_floor_contacts(model, data, model.body("animal").id).size
    np.testing.assert_array_equal(data.qpos, pose)
    with pytest.raises(ValueError, match="fewer than two floor contacts"):
        derive_push_parameters(model, capture_velocity_multiple=1.0, duration_s=0.2)

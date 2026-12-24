"""The mirror maps (environments/shared/symmetry.py): derivation, the committed T. rex map, its plant binding,
simulator equivariance by paired rollouts, the state mirror's refusal of a positive gait weight, and the [ppo]
symmetry keys.  MuJoCo and numpy only; MirrorKLPPO's own tests, which need stable-baselines3, are in
test_mirror_kl_ppo.py."""

from __future__ import annotations

import json
import math
import shutil
import types
from pathlib import Path

import mujoco
import numpy as np
import pytest

from environments.dibothrosuchus_elaphros.anatomical.env import DibothrosuchusElaphrosAnatomicalEnv
from environments.shared import symmetry as SY
from environments.shared.base_env import BaseDinoEnv
from environments.shared.command_frame import COMMAND_COMPONENTS
from environments.shared.config import build_env, load_stage_config
from environments.shared.heading_observation import BIPEDAL_HEADING_FREE_SCHEMA
from environments.shared.model_id import ModelId
from environments.shared.plant_contract import current_plant_identity
from environments.shared.plant_contract.versions import load_plant_versions
from environments.shared.species_names import model_ids
from environments.tyrannosaurus_rex.anatomical.env import TyrannosaurusRexAnatomicalEnv
from environments.velociraptor_mongoliensis.anatomical.env import VelociraptorMongoliensisAnatomicalEnv

TYRANNOSAURUS_REX = ModelId("tyrannosaurus_rex", "anatomical")
TRICERATOPS_ADULT = ModelId("triceratops_horridus", "anatomical")
ROBOT = ModelId("compsognathus_longipes", "robot")
DIBOTHROSUCHUS_ELAPHROS = ModelId("dibothrosuchus_elaphros", "anatomical")
VELOCIRAPTOR_MONGOLIENSIS = ModelId("velociraptor_mongoliensis", "anatomical")


@pytest.fixture(scope="module")
def plant():
    return current_plant_identity(TYRANNOSAURUS_REX)


@pytest.fixture(scope="module")
def mirror_map(plant):
    return SY.MirrorMap.load(TYRANNOSAURUS_REX, plant)


@pytest.fixture(scope="module")
def stance_kwargs():
    return dict(load_stage_config(TYRANNOSAURUS_REX, "hold")["env_kwargs"])


# ---------------------------------------------------------------------------------------------------- signed maps
def test_a_signed_permutation_must_be_an_involution():
    with pytest.raises(SY.SymmetryError, match="involution"):
        SY.SignedPermutation(perm=np.array([1, 2, 0]), sign=np.ones(3))
    with pytest.raises(SY.SymmetryError, match="involution"):
        SY.SignedPermutation(perm=np.array([1, 0]), sign=np.array([1.0, -1.0]))
    with pytest.raises(SY.SymmetryError, match="permutation"):
        SY.SignedPermutation(perm=np.array([0, 0]), sign=np.ones(2))
    with pytest.raises(SY.SymmetryError, match=r"\+1 or -1"):
        SY.SignedPermutation(perm=np.array([0, 1]), sign=np.array([1.0, 0.5]))
    sp = SY.SignedPermutation(perm=np.array([1, 0, 2]), sign=np.array([-1.0, -1.0, 1.0]), names=("a", "b", "c"))
    x = np.arange(6, dtype=np.float32).reshape(2, 3) + 1
    assert sp.apply(x).dtype == np.float32
    np.testing.assert_array_equal(sp.apply(x), [[-2.0, -1.0, 3.0], [-5.0, -4.0, 6.0]])
    np.testing.assert_array_equal(sp.apply(sp.apply(x)), x)
    again = SY.SignedPermutation.from_entries(sp.entries(), "test")
    assert np.array_equal(again.perm, sp.perm) and np.array_equal(again.sign, sp.sign) and again.names == sp.names


@pytest.mark.parametrize(
    ("name", "partner"),
    [("r_hip_roll", "l_hip_roll"), ("l_toe_d2_joint", "r_toe_d2_joint"), ("fr_hip_roll", "fl_hip_roll"),
     ("rl_knee", "rr_knee"), ("right_ankle", "left_ankle"), ("arm_r", "arm_l"), ("neck_yaw", "neck_yaw")],
)  # fmt: skip
def test_mirror_name_swaps_the_side_token(name, partner):
    assert SY.mirror_name(name) == partner
    assert SY.mirror_name(partner) == name


# ---------------------------------------------------------------------------------------------------- derivation
def _kinematics_error(mm: SY.ModelMirror, model: mujoco.MjModel, n: int, seed: int) -> float:
    """Random configurations: the forward kinematics of the mirrored qpos equals the mirror of the kinematics."""
    rng = np.random.default_rng(seed)
    a, b = mujoco.MjData(model), mujoco.MjData(model)
    worst = 0.0
    for _ in range(n):
        q = model.qpos0.copy()
        for j in range(model.njnt):
            adr = int(model.jnt_qposadr[j])
            if int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE):
                q[adr : adr + 3] = rng.uniform(-2, 2, 3)
                quat = rng.normal(size=4)
                q[adr + 3 : adr + 7] = quat / np.linalg.norm(quat)
            else:
                lo, hi = model.jnt_range[j] if model.jnt_limited[j] else (-math.pi, math.pi)
                q[adr] = rng.uniform(lo, hi)
        a.qpos[:] = q
        b.qpos[:] = mm.qpos.apply(q)
        mujoco.mj_kinematics(model, a)
        mujoco.mj_kinematics(model, b)
        rotations_a = a.xmat.reshape(-1, 3, 3)
        rotations_b = b.xmat.reshape(-1, 3, 3)
        worst = max(
            worst,
            float(np.max(np.abs(b.xpos[mm.body_map] - a.xpos * SY.POLAR))),
            float(np.max(np.abs(rotations_b[mm.body_map] - SY.S @ rotations_a @ SY.S @ mm.body_C))),
            float(np.max(np.abs(b.site_xpos[mm.site_map] - a.site_xpos * SY.POLAR))),
            float(np.max(np.abs(b.geom_xpos[mm.geom_map] - a.geom_xpos * SY.POLAR))),
        )
    return worst


#: The plants that are not mirror-symmetric as authored, each with its reason: ``derive_model_mirror`` refuses them,
#: so they have no mirror map.
NOT_MIRRORED = {
    TRICERATOPS_ADULT: (
        "the points of the rendered face mesh mirror, but most of its triangles do not, which shifts and turns the "
        "mesh's compiled frame a little"
    ),
    ROBOT: (
        "one side's ankle chain sits 37 mm from the mirror of the other's, and both hip-roll assemblies are the same "
        "(unmirrored) part"
    ),
    ModelId("triceratops_horridus", "robot"): (
        "the IMU sits at y = +0.020 m, a 138 g parts reserve at y = -0.055 m, and the brow-horn meshes differ by about "
        "3e-5 m from each other's mirror (the build's model, plant_versions note 25)"
    ),
}


@pytest.mark.parametrize("model_id", model_ids(), ids=str)
def test_strict_scene_mirror_matches_the_authored_model(model_id):
    model = mujoco.MjModel.from_xml_path(str(model_id.asset_path(SY.REPOSITORY_ROOT / "environments")))
    if model_id in NOT_MIRRORED:
        mismatch = "geom 'face'" if model_id == TRICERATOPS_ADULT else "not mirror-symmetric"
        with pytest.raises(SY.SymmetryError, match=mismatch):
            SY.derive_model_mirror(model)
        return
    mm = SY.derive_model_mirror(model)
    for sp in (mm.qpos, mm.qvel, mm.ctrl):
        assert np.array_equal(sp.perm[sp.perm], np.arange(sp.dim))
    assert _kinematics_error(mm, model, n=20, seed=1) <= 1e-12
    # Every hinge partner's axis is the mirrored one up to the joint's sign: pitch keeps it, roll and yaw flip it.
    for j in range(model.njnt):
        if int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_HINGE):
            label = SY._axis_label(model.jnt_axis[j])
            if label in ("pitch", "roll", "yaw"):
                assert mm.joint_sign[j] == (1.0 if label == "pitch" else -1.0), mujoco.mj_id2name(model, 3, j)


def test_adult_triceratops_physical_controls_and_contact_geometry_mirror():
    spec = mujoco.MjSpec.from_file(str(TRICERATOPS_ADULT.asset_path(SY.REPOSITORY_ROOT / "environments")))
    original = spec.compile()
    for geom in list(spec.geoms):
        if not (geom.contype or geom.conaffinity or geom.mass > 0):
            spec.delete(geom)
    physical = spec.compile()
    # What touches the ground and what gives the bodies their mass is independent of the visual meshes.
    for field in ("body_mass", "body_inertia", "body_ipos", "body_iquat"):
        np.testing.assert_array_equal(getattr(original, field), getattr(physical, field))
    assert physical.nu == original.nu == 26
    touching = np.count_nonzero(original.geom_contype | original.geom_conaffinity)
    assert touching == np.count_nonzero(physical.geom_contype | physical.geom_conaffinity)
    only_mass = [geom.name for geom in spec.geoms if not (geom.contype or geom.conaffinity)]
    assert len(only_mass) == 18 and all("_mass" in name for name in only_mass)
    assert physical.ngeom == touching + len(only_mass)
    mirror = SY.derive_model_mirror(physical)
    assert _kinematics_error(mirror, physical, n=20, seed=1) <= 1e-12


def _left_knee(model: mujoco.MjModel) -> int:
    return int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "l_knee"))


def _shift_the_left_knee_range(model: mujoco.MjModel) -> None:
    model.jnt_range[_left_knee(model), 0] -= 0.01


def _limit_the_left_knee_actuator_force(model: mujoco.MjModel) -> None:
    model.jnt_actfrclimited[_left_knee(model)] = 1
    model.jnt_actfrcrange[_left_knee(model)] = (-500.0, 500.0)


def _compensate_gravity_on_the_left_shank(model: mujoco.MjModel) -> None:
    model.body_gravcomp[model.jnt_bodyid[_left_knee(model)]] = 0.5


def _give_one_left_geom_fluid_drag(model: mujoco.MjModel) -> None:
    geom = next(g for g in range(model.ngeom) if SY._name(model, mujoco.mjtObj.mjOBJ_GEOM, g).startswith("l_"))
    model.geom_fluid[geom, 0] = 1.0


def _dent_a_colliding_tail_mesh(model: mujoco.MjModel) -> None:
    mesh = model.geom_dataid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "tail_1_geom")]
    model.mesh_vert[model.mesh_vertadr[mesh], 1] += 1e-3


@pytest.mark.parametrize(
    ("model_id", "edit", "message"),
    [
        (TYRANNOSAURUS_REX, _shift_the_left_knee_range, "range"),
        (TYRANNOSAURUS_REX, _limit_the_left_knee_actuator_force, "actuator force range"),
        (TYRANNOSAURUS_REX, _compensate_gravity_on_the_left_shank, "gravity compensation"),
        (TYRANNOSAURUS_REX, _give_one_left_geom_fluid_drag, "fluid"),
        # The anatomical Compsognathus's tail segments are colliding meshes, each its own mirror image.
        (ModelId("compsognathus_longipes", "anatomical"), _dent_a_colliding_tail_mesh, "vertices"),
    ],
    ids=lambda value: getattr(value, "__name__", None),
)
def test_an_asymmetric_pair_is_refused(model_id, edit, message):
    model = mujoco.MjModel.from_xml_path(str(model_id.asset_path(SY.REPOSITORY_ROOT / "environments")))
    SY.derive_model_mirror(model)
    edit(model)
    with pytest.raises(SY.SymmetryError, match=message):
        SY.derive_model_mirror(model)


@pytest.mark.parametrize("field", ["wrap_prm", "tendon_stiffness", "tendon_lengthspring"])
def test_a_unilateral_digital_flexor_change_is_refused(field):
    model_id = ModelId("compsognathus_longipes", "anatomical")
    model = mujoco.MjModel.from_xml_path(str(model_id.asset_path(SY.REPOSITORY_ROOT / "environments")))
    getattr(model, field).flat[0] += 0.001
    with pytest.raises(SY.SymmetryError, match="tendon 'r_digital_flexor': 0 mirror-consistent partners"):
        SY.derive_model_mirror(model)


def test_spatial_tendon_paths_require_a_separate_mirror_rule():
    xml = """<mujoco><worldbody><site name="a"/><site name="b" pos="0 0 1"/></worldbody>
      <tendon><spatial name="cable"><site site="a"/><site site="b"/></spatial></tendon></mujoco>"""
    with pytest.raises(SY.SymmetryError, match="spatial tendons"):
        SY.derive_model_mirror(mujoco.MjModel.from_xml_string(xml))


def _rotation(axis, degrees: float) -> np.ndarray:
    quat = np.zeros(4)
    mujoco.mju_axisAngle2Quat(quat, np.asarray(axis, dtype=np.float64), math.radians(degrees))
    return SY._quat_to_mat(quat)


def _numbers(values) -> str:
    return " ".join(repr(float(v)) for v in np.ravel(values))


def _quat(rotation: np.ndarray) -> str:
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.asarray(rotation, dtype=np.float64).reshape(-1))
    return _numbers(quat)


#: The CAD-style frame rotations of the synthetic biped's left links (E) and of its left foot site (F).
_E_THIGH, _E_SHANK, _F_SITE = _rotation((1, 2, 3), 40.0), _rotation((0, 0, 1), 90.0), _rotation((0, 1, 0), -90.0)


def _cad_biped_xml(*, correct_the_left_knee: bool = True) -> str:
    """A free-floating biped whose left links are the mirror of the right ones in a rotated link frame.

    Each left body's world frame is ``S R S E`` (``R`` its partner's, ``E`` a proper rotation, as a CAD export that
    orients one side's link frames differently gives), so every local point, frame and hinge axis on the left is
    the mirror one re-expressed through ``E``; the left foot site carries a further quarter turn.  The sides are
    named by suffix tokens (``_r`` / ``_l``).  ``correct_the_left_knee=False`` authors the left knee axis as if the
    frames were pure mirror images.
    """
    s = SY.S
    thigh_rot, thigh_pos = _rotation((0, 1, 0), 10.0), np.array([0.05, -0.2, -0.1])
    knee_rot, knee_pos = _rotation((1, 0, 0), 15.0), np.array([0.02, -0.03, -0.4])  # shank_r in thigh_r's frame
    tilt, site_rot = _rotation((1, 1, 0), 20.0), _rotation((0, 0, 1), 30.0)
    left_thigh_rot = s @ thigh_rot @ s @ _E_THIGH
    left_knee_rot = left_thigh_rot.T @ s @ thigh_rot @ knee_rot @ s @ _E_SHANK
    left_knee_pos = left_thigh_rot.T @ s @ thigh_rot @ knee_pos

    def side(suffix: str, left: bool) -> str:
        def polar(e: np.ndarray, v) -> np.ndarray:  # a right-local point or polar axis, mirrored into the left frame
            return e.T @ s @ np.asarray(v, dtype=np.float64) if left else np.asarray(v, dtype=np.float64)

        def frame(e: np.ndarray, r: np.ndarray) -> np.ndarray:
            return e.T @ s @ r @ s if left else r

        pitch, roll = np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0])
        # A hinge axis is a pseudovector: the mirror of a is -E^T S a; the roll axes are authored the other way round.
        knee_axis = -polar(_E_SHANK, pitch) if left and correct_the_left_knee else pitch
        return f"""
      <body name="thigh_{suffix}" pos="{_numbers(s @ thigh_pos if left else thigh_pos)}"
            quat="{_quat(left_thigh_rot if left else thigh_rot)}">
        <joint name="hip_pitch_{suffix}" axis="{_numbers(-polar(_E_THIGH, pitch) if left else pitch)}" damping="0.5"/>
        <joint name="hip_roll_{suffix}" axis="{_numbers(polar(_E_THIGH, roll))}"
               range="{"-20 30" if left else "-30 20"}"/>
        <geom name="thigh_geom_{suffix}" type="capsule" size="0.05 0.18"
              pos="{_numbers(polar(_E_THIGH, [0.01, -0.02, -0.2]))}" quat="{_quat(frame(_E_THIGH, tilt))}"/>
        <geom name="thigh_box_{suffix}" type="box" size="0.03 0.05 0.07"
              pos="{_numbers(polar(_E_THIGH, [0.04, 0.0, -0.05]))}" quat="{_quat(frame(_E_THIGH, tilt))}"/>
        <body name="shank_{suffix}" pos="{_numbers(left_knee_pos if left else knee_pos)}"
              quat="{_quat(left_knee_rot if left else knee_rot)}">
          <joint name="knee_{suffix}" axis="{_numbers(knee_axis)}" range="-80 5"/>
          <geom name="shank_geom_{suffix}" type="capsule" size="0.04 0.16"
                pos="{_numbers(polar(_E_SHANK, [0.0, 0.01, -0.18]))}" quat="{_quat(frame(_E_SHANK, tilt))}"/>
          <site name="foot_{suffix}" size="0.02 0.02 0.02" pos="{_numbers(polar(_E_SHANK, [0.03, -0.01, -0.36]))}"
                quat="{_quat(frame(_E_SHANK, site_rot) @ _F_SITE if left else site_rot)}"/>
        </body>
      </body>"""

    actuators = "".join(
        f'<motor name="{joint}_motor_{side}" joint="{joint}_{side}" gear="40" ctrlrange="-1 1"/>'
        for side in ("r", "l")
        for joint in ("hip_pitch", "hip_roll", "knee")
    )
    sensors = "".join(
        f'<gyro name="foot_gyro_{side}" site="foot_{side}"/><accelerometer name="foot_acc_{side}" site="foot_{side}"/>'
        f'<framepos name="foot_pos_{side}" objtype="site" objname="foot_{side}"/>'
        f'<jointpos name="knee_pos_{side}" joint="knee_{side}"/>'
        for side in ("r", "l")
    )
    return f"""<mujoco model="cad_biped">
  <worldbody>
    <body name="torso" pos="0 0 2">
      <freejoint name="root"/>
      <geom name="torso_geom" type="box" size="0.3 0.2 0.1"/>{side("r", False)}{side("l", True)}
    </body>
  </worldbody>
  <tendon>
    <fixed name="flexor_r" stiffness="5" damping="0.1">
      <joint joint="hip_roll_r" coef="0.3"/><joint joint="knee_r" coef="0.1"/>
    </fixed>
    <fixed name="flexor_l" stiffness="5" damping="0.1">
      <joint joint="knee_l" coef="0.1"/><joint joint="hip_roll_l" coef="-0.3"/>
    </fixed>
  </tendon>
  <actuator>{actuators}</actuator>
  <sensor>{sensors}</sensor>
</mujoco>"""


def _sensor_mirror_error(mm: SY.ModelMirror, model: mujoco.MjModel, a: mujoco.MjData, b: mujoco.MjData) -> float:
    """How far *b*'s sensor readings are from the mirror of *a*'s (sensor map, component permutation and signs)."""
    worst = 0.0
    for sensor in range(model.nsensor):
        dim, partner = int(model.sensor_dim[sensor]), int(mm.sensor_map[sensor])
        mine, theirs = int(model.sensor_adr[sensor]), int(model.sensor_adr[partner])
        expected = mm.sensor_signs[sensor] * a.sensordata[theirs : theirs + dim][mm.sensor_comp_perm[sensor]]
        worst = max(worst, float(np.max(np.abs(b.sensordata[mine : mine + dim] - expected))))
    return worst


def test_rotated_link_frames_and_suffix_side_tokens_derive_on_a_synthetic_biped():
    """No committed plant needs a frame correction (``C = I`` on all five that derive) or names its sides by suffix,
    so a small biped exercises both: the correction is ``E``, the paired kinematics, dynamics and site-frame sensors
    are equivariant, and a left axis authored without the correction is refused."""
    model = mujoco.MjModel.from_xml_string(_cad_biped_xml())
    mm = SY.derive_model_mirror(model)

    def index(kind, name: str) -> int:
        return int(mujoco.mj_name2id(model, kind, name))

    body, joint = mujoco.mjtObj.mjOBJ_BODY, mujoco.mjtObj.mjOBJ_JOINT
    for link, rotation in (("thigh", _E_THIGH), ("shank", _E_SHANK)):
        right, left = index(body, f"{link}_r"), index(body, f"{link}_l")
        assert (mm.body_map[right], mm.body_map[left]) == (left, right)
        np.testing.assert_allclose(mm.body_C[right], rotation, atol=1e-12)
        np.testing.assert_allclose(mm.body_C[left], SY.S @ rotation.T @ SY.S, atol=1e-12)
    np.testing.assert_allclose(mm.site_C[index(mujoco.mjtObj.mjOBJ_SITE, "foot_r")], _F_SITE, atol=1e-12)
    signs = {name: int(mm.joint_sign[index(joint, f"{name}_{side}")]) for name in ("hip_pitch", "hip_roll", "knee")
             for side in ("r", "l")}  # fmt: skip
    assert signs == {"hip_pitch": 1, "hip_roll": -1, "knee": 1}
    assert _kinematics_error(mm, model, n=20, seed=4) <= 1e-12
    # A mirrored state stays the mirror of the original under the dynamics, sensors included.  The left thigh's
    # compiled inertia agrees with the mirror of the right's to about 3e-9 (MuJoCo diagonalises it in another
    # frame), which bounds the agreement here.
    rng = np.random.default_rng(11)
    a, b = mujoco.MjData(model), mujoco.MjData(model)
    a.qpos[:3] = rng.uniform(-1.0, 1.0, 3)
    a.qpos[3:7] = rng.normal(size=4)
    a.qpos[3:7] /= np.linalg.norm(a.qpos[3:7])
    a.qpos[7:] = rng.uniform(-0.4, 0.1, model.nq - 7)
    a.qvel[:] = rng.normal(0.0, 1.0, model.nv)
    a.ctrl[:] = rng.uniform(-1.0, 1.0, model.nu)
    SY.mirror_physics_state(mm, model, a, b)
    worst_state = worst_sensor = 0.0
    for _ in range(50):
        mujoco.mj_step(model, a)
        mujoco.mj_step(model, b)
        worst_state = max(
            worst_state,
            float(np.max(np.abs(b.qpos - mm.qpos.apply(a.qpos)))),
            float(np.max(np.abs(b.qvel - mm.qvel.apply(a.qvel)))),
        )
        worst_sensor = max(worst_sensor, _sensor_mirror_error(mm, model, a, b))
    assert worst_state <= 1e-7 and worst_sensor <= 1e-6  # measured 5e-9 and 4e-8, against readings up to 60
    with pytest.raises(SY.SymmetryError, match="joint 'knee_r': 0 mirror-consistent partners"):
        SY.derive_model_mirror(mujoco.MjModel.from_xml_string(_cad_biped_xml(correct_the_left_knee=False)))


def _floor_biped_xml() -> str:
    """The synthetic biped on a floor plane, with a midline IMU site (a gyro and an accelerometer) for the layout."""
    xml = _cad_biped_xml()
    xml = xml.replace("<worldbody>", '<worldbody>\n    <geom name="floor" type="plane" size="5 5 0.1"/>', 1)
    xml = xml.replace(
        '<geom name="torso_geom" type="box" size="0.3 0.2 0.1"/>',
        '<geom name="torso_geom" type="box" size="0.3 0.2 0.1"/><site name="imu" size="0.01"/>',
        1,
    )
    return xml.replace(
        "<sensor>", '<sensor><gyro name="imu_gyro" site="imu"/><accelerometer name="imu_acc" site="imu"/>', 1
    )


def test_the_floor_contact_foot_channels_swap_sides_on_a_synthetic_biped():
    """The heading-free layout's floor-contact branch (``_foot_observation_floor_geoms``, the Compsognathus robot's
    feet, whose plant :func:`derive_model_mirror` refuses): each foot's channel of summed floor-contact force maps
    onto its partner's with sign +1 and a midline channel onto itself, and on a mirrored rollout the mirror's
    channels read the source's swapped (measured to 1.8e-9 relative over 300 steps, both feet loaded on 185)."""
    model = mujoco.MjModel.from_xml_string(_floor_biped_xml())
    mm = SY.derive_model_mirror(model)
    geom = {name: model.geom(name).id for name in ("floor", "torso_geom")}
    for side in ("r", "l"):
        geom |= {f"shank_geom_{side}": model.geom(f"shank_geom_{side}").id}
        geom |= {f"thigh_box_{side}": model.geom(f"thigh_box_{side}").id}
    groups = (
        (geom["thigh_box_r"], geom["shank_geom_r"]),
        (geom["shank_geom_l"], geom["thigh_box_l"]),
        (geom["torso_geom"],),
    )

    def holder(data: mujoco.MjData) -> types.SimpleNamespace:
        width = (model.nq - 7) + (model.nv - 6) + 12 + len(groups) + len(COMMAND_COMPONENTS)
        return types.SimpleNamespace(
            model=model,
            data=data,
            floor_geom_id=geom["floor"],
            _sensor_gyro_start=int(model.sensor_adr[model.sensor("imu_gyro").id]),
            _sensor_accel_start=int(model.sensor_adr[model.sensor("imu_acc").id]),
            _foot_sensor_groups=(),
            _foot_observation_floor_geoms=groups,
            observation_space=types.SimpleNamespace(shape=(width,)),
        )

    a, b = mujoco.MjData(model), mujoco.MjData(model)
    keys, names = SY.heading_free_observation_keys(holder(a))
    obs = SY.derive_observation_map(mm, model, keys, names)
    right = names.index("foot_floor_contact.shank_geom_r+thigh_box_r")
    left = names.index("foot_floor_contact.shank_geom_l+thigh_box_l")
    midline = names.index("foot_floor_contact.torso_geom")
    assert [names[i] for i in range(right, right + 3)] == [names[right], names[left], names[midline]]
    assert not any(name.startswith("foot_contact.") for name in names)  # the floor channels replace the touch sums
    assert (obs.perm[right], obs.perm[left], obs.perm[midline]) == (left, right, midline)
    assert (obs.sign[right], obs.sign[left], obs.sign[midline]) == (1.0, 1.0, 1.0)
    assert "floor-contact force (swapped)" in obs.rules[right] and "floor-contact force (self)" in obs.rules[midline]
    rng = np.random.default_rng(11)
    a.qpos[:7] = [0.0, 0.0, 0.75, 1.0, 0.0, 0.0, 0.0]
    a.qpos[7:] = rng.uniform(-0.3, 0.1, model.nq - 7)
    a.qvel[:] = rng.normal(0.0, 0.3, model.nv)
    a.ctrl[:] = rng.uniform(-0.3, 0.3, model.nu)
    SY.mirror_physics_state(mm, model, a, b)
    perm = obs.perm[right : right + 3] - right
    worst, both_loaded, uneven = 0.0, 0, 0
    for _ in range(300):
        mujoco.mj_step(model, a)
        mujoco.mj_step(model, b)
        mujoco.mj_forward(model, a)
        mujoco.mj_forward(model, b)
        source = np.asarray(BaseDinoEnv._foot_floor_contact_forces(holder(a)))
        mirrored = np.asarray(BaseDinoEnv._foot_floor_contact_forces(holder(b)))
        worst = max(worst, float(np.max(np.abs(mirrored - source[perm]) / np.maximum(1.0, np.abs(source[perm])))))
        both_loaded += bool(source[0] > 0.0 and source[1] > 0.0)
        uneven += bool(abs(source[0] - source[1]) > 1.0)
    assert worst <= 1e-7
    assert both_loaded >= 100 and uneven >= 250  # the swap is visible: the feet carry different loads


@pytest.mark.parametrize(
    "model_id",
    [
        mid
        for mid, plant in load_plant_versions()[1].items()
        if plant.observation_schema == BIPEDAL_HEADING_FREE_SCHEMA and mid not in NOT_MIRRORED
    ],
    ids=str,
)
@pytest.mark.parametrize("mode", ["hold", "stand", "turn"])
def test_mirrored_residuals_and_commands_on_noisy_resets(model_id, mode):
    stage = "hold" if mode == "hold" else "locomote"
    with build_env(model_id, stage) as a, build_env(model_id, stage) as b:
        mapping = SY.build_env_mirror(a, BIPEDAL_HEADING_FREE_SCHEMA)
        a.reset(seed=41032)
        b.reset(seed=41032)
        if mode == "hold":
            SY.mirror_env_state(a, b, mapping)
        else:
            # Live controllers have separate schedules. Start equal and
            # opposite requests on empty windows, never mirror one mid-event.
            SY.mirror_physics_state(mapping.model, a.model, a.data, b.data)
            mujoco.mj_forward(b.model, b.data)
            cfg = load_stage_config(model_id, stage)["env_kwargs"]["command_config"]
            speed = cfg.cruise_speed * 0.5 if mode == "turn" else 0.0
            target = a._heading() + cfg.initial_heading_offset_max
            a.set_direction(target, speed)
            b.set_direction(-target, speed)
        rng = np.random.default_rng(120)
        for _ in range(30):
            action = rng.uniform(-0.012, 0.012, a.model.nu)
            obs, reward, *flags, info = a.step(action)
            mirrored, other_reward, *other_flags, other = b.step(mapping.action.apply(action))
            np.testing.assert_allclose(mirrored, mapping.obs.apply(obs), atol=2e-6, rtol=1e-6)
            assert other_reward == pytest.approx(reward, abs=1e-8)
            assert flags == other_flags == [False, False]
            assert info["l_foot_contact"] == pytest.approx(other["r_foot_contact"], abs=1e-5)


# ---------------------------------------------------------------------------------------------------- the T. rex map
def test_the_committed_maps_are_current():
    # The CI form of `python -m environments.shared.symmetry --check`.
    assert SY.committed_mirror_maps() == [
        VELOCIRAPTOR_MONGOLIENSIS,
        TYRANNOSAURUS_REX,
        ModelId("allosaurus_fragilis", "anatomical"),
    ]
    assert SY.stale_mirror_maps() == []
    assert SY.main(["--check"]) == 0


def test_the_tyrannosaurus_rex_map(mirror_map, plant):
    # 59 wide since policy interface r17 (the target direction and distance left; r16: 63).
    assert (mirror_map.obs.dim, mirror_map.action.dim) == (59, 15) == (plant.observation_dim, plant.action_dim)
    # Actuators: the leg pairs swap; neck yaw, tail_1 yaw and the hip-roll pair are negated.
    assert [int(mirror_map.action.perm[i]) for i in (3, 4, 5, 6)] == [7, 8, 9, 10]
    assert {i for i in range(15) if mirror_map.action.sign[i] < 0} == {1, 4, 8, 12}
    names = mirror_map.obs.names
    flipped = {names[i] for i in range(59) if mirror_map.obs.sign[i] < 0}
    assert {"projected_gravity.y", "heading_linear_velocity.left", "pelvis_gyro.x",
            "pelvis_gyro.z", "pelvis_accel.y", "command.v_y_cmd", "command.yaw_rate_cmd"} <= flipped  # fmt: skip
    assert not [name for name in names if name.startswith(("target_", "prey_"))]
    foot = [i for i, name in enumerate(names) if name.startswith("foot_contact.")]
    assert [int(mirror_map.obs.perm[i]) for i in foot] == foot[::-1]
    record = json.loads(Path(mirror_map.path).read_text())
    assert record["physics_sha256"] == plant.physics_sha256
    assert record["policy_interface_sha256"] == plant.policy_interface_sha256


@pytest.mark.parametrize("key", ["physics_sha256", "policy_interface_sha256", "observation_dim"])
def test_the_map_refuses_another_plant(plant, key):
    identity = plant.to_dict()
    identity[key] = identity[key] + 1 if isinstance(identity[key], int) else identity[key][:-4] + "0000"
    with pytest.raises(SY.SymmetryError, match="another plant|widths"):
        SY.MirrorMap.load(TYRANNOSAURUS_REX, identity)


def test_the_map_fails_closed(plant, tmp_path):
    with pytest.raises(SY.SymmetryError, match="plant identity"):
        SY.MirrorMap.load(TYRANNOSAURUS_REX, None)
    with pytest.raises(SY.SymmetryError, match="must both name"):
        SY.MirrorMap.load(TYRANNOSAURUS_REX, {**plant.to_dict(), "embodiment": "robot"})
    with pytest.raises(SY.SymmetryError, match="cannot read"):
        SY.MirrorMap.load(ModelId("velociraptor_mongoliensis", "anatomical"), plant, configs_root=tmp_path)
    # A hand edit that is still an involution (neck yaw no longer negated) is refused against the derivation.
    source = SY.mirror_map_path(TYRANNOSAURUS_REX)
    copy = SY.mirror_map_path(TYRANNOSAURUS_REX, tmp_path)
    copy.parent.mkdir(parents=True)
    shutil.copyfile(source, copy)
    assert (
        SY.MirrorMap.load(TYRANNOSAURUS_REX, plant, configs_root=tmp_path).sha256
        == SY.MirrorMap.load(TYRANNOSAURUS_REX, plant).sha256
    )
    record = json.loads(source.read_text())
    record["action"][1]["sign"] = 1
    copy.write_text(SY.render_mirror_map(record))
    with pytest.raises(SY.SymmetryError, match="fresh derivation"):
        SY.MirrorMap.load(TYRANNOSAURUS_REX, plant, configs_root=tmp_path)
    assert SY.stale_mirror_maps(tmp_path) and SY.MirrorMap.load(
        TYRANNOSAURUS_REX, plant, configs_root=tmp_path, verify=False
    )


# ---------------------------------------------------------------------------------------------------- equivariance
def _env_mirror(env) -> SY.EnvMirror:
    return SY.build_env_mirror(env, SY.BIPEDAL_HEADING_FREE_SCHEMA)


def _swap_sides(info: dict) -> dict:
    out = {}
    for key, value in info.items():
        if key.startswith("r_"):
            out["l_" + key[2:]] = value
        elif key.startswith("l_"):
            out["r_" + key[2:]] = value
        else:
            out[key] = value
    return out


#: Info keys that are not mirror-invariant scalars: the pelvis yaw rate, the lean term's lateral offset and the
#: stagger term's fore-aft foot lead flip, and the gait history appends "R" before "L" when both feet
#: touch down in one step (gait_symmetry_weight is 0 on every T. rex stage).
_SIGNED_INFO = {"root_gyro_z_rad_s": -1.0, "pelvis_yaw_vel": -1.0, "com_lateral_offset_m": -1.0, "foot_stagger_m": -1.0}
_ORDER_DEPENDENT_INFO = {"alternation_ratio"}


def _paired_rollout(kwargs, seed, actions, mirror_map):
    """Env A from a seeded reset, env B its mirror image; A takes a, B takes M_a a.  Per-step errors."""
    env_a, env_b = TyrannosaurusRexAnatomicalEnv(**kwargs), TyrannosaurusRexAnatomicalEnv(**kwargs)
    try:
        em = _env_mirror(env_a)
        np.testing.assert_array_equal(em.obs.perm, mirror_map.obs.perm)
        np.testing.assert_array_equal(em.action.sign, mirror_map.action.sign)
        obs_a, _ = env_a.reset(seed=seed)
        env_b.reset(seed=seed + 1)
        SY.mirror_env_state(env_a, env_b, em)
        rows = [{"obs": float(np.max(np.abs(env_b._get_obs() - em.obs.apply(obs_a))))}]
        for action in actions:
            obs_a, reward_a, term_a, trunc_a, info_a = env_a.step(action)
            obs_b, reward_b, term_b, trunc_b, info_b = env_b.step(em.action.apply(action))
            swapped = _swap_sides(info_a)
            info_error = max(
                abs(float(value) - _SIGNED_INFO.get(key, 1.0) * float(swapped[key])) / max(1.0, abs(float(value)))
                for key, value in info_b.items()
                if key in swapped and key not in _ORDER_DEPENDENT_INFO and isinstance(value, (int, float, np.floating))
            )
            rows.append(
                {
                    "obs": float(np.max(np.abs(obs_b.astype(np.float64) - em.obs.apply(obs_a).astype(np.float64)))),
                    "reward": abs(float(reward_a) - float(reward_b)),
                    "info": info_error,
                    "lean_paid": info_a.get("reward_lateral_lean", 0.0) > 0.0,
                    "stagger_paid": info_a.get("reward_stance_stagger", 0.0) < 0.0,
                    "band_paid": info_a.get("reward_stance_cop_band", 0.0) < 0.0,
                    "band_ramped": any(0.0 < info_a.get(f"{s}_cop_band_guard", 0.0) < 1.0 for s in "rl"),
                    "ended": (bool(term_a), bool(trunc_a), info_a.get("termination_reason")),
                    "ended_b": (bool(term_b), bool(trunc_b), info_b.get("termination_reason")),
                }
            )
            if term_a or trunc_a or term_b or trunc_b:
                break
        return rows
    finally:
        env_a.close()
        env_b.close()


def _smooth_actions(n: int, seed: int, amplitude: float) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    x = np.zeros(15)
    out = []
    for _ in range(n):
        x += -0.1 * x + 0.12 * rng.normal(size=15)
        out.append(np.clip(amplitude * x / 0.27, -1.0, 1.0))
    return out


#: The T. rex hold options the 2026-10 screen trained (lean term and settled leg target on), here and below at the
#: widths the committed stage gives them on physics r13 (the screens': lean 0.015 m, stagger 0.045 m, CoP band
#: [-0.6, 0.4]).
_SCREENED_OPTIONS = {
    "lateral_lean_weight": 0.25,
    "lateral_lean_tolerance_m": 0.011,
    "leg_home_pose_reference": "settled",
}
#: The screened options plus the standing foot stagger penalty (stance4's arm LTS, decision D-D39).
_STAGGER_OPTIONS = {**_SCREENED_OPTIONS, "stance_stagger_weight": 0.30, "stance_stagger_tolerance_m": 0.034}
#: The screened options plus the per-foot CoP band (the stance5 band screen, decision D-D40).
_BAND = {"stance_cop_band_weight": 0.30, "stance_cop_band_lower": -0.2, "stance_cop_band_upper": 0.8}
_BAND_OPTIONS = {**_SCREENED_OPTIONS, **_BAND}
#: All eight opt-in hold options as the committed T. rex hold stage sets them (the r10 LTSB recipe, the stance-landing
#: decision of 2026-11-06).
_LTSB_OPTIONS = {**_STAGGER_OPTIONS, **_BAND}
#: The opt-in hold options; "options off" is the committed hold stage without any of them.
_OPTION_KEYS = frozenset(_LTSB_OPTIONS)
#: The band with its load guard's ramp widened to 0.40 -> 0.49, so a foot sits on the ramp on most steps of every
#: rollout here (measured on physics r13: 182-255 of 260 per seed and action set; the default 0.25 -> 0.35 ramp, 0-22).
_BAND_RAMP_OPTIONS = {
    **_BAND_OPTIONS,
    "stance_cop_band_full_price_load_share": 0.40,
    "stance_cop_band_min_load_share": 0.49,
}


@pytest.mark.parametrize(
    ("options", "steps"),
    # On, the rollout runs past stance_width_settle_steps (200) so the lean and stagger terms' gates open.
    [
        ({}, 40),
        (_SCREENED_OPTIONS, 260),
        (_STAGGER_OPTIONS, 260),
        (_BAND_OPTIONS, 260),
        (_BAND_RAMP_OPTIONS, 260),
        (_LTSB_OPTIONS, 260),
    ],
    ids=[
        "options off",
        "screened options on",
        "screened options and stagger on",
        "screened options and CoP band on",
        "screened options and CoP band on its load ramp",
        "the committed LTSB stance",
    ],
)
@pytest.mark.parametrize("seed", [3047, 3059])
def test_the_simulator_is_mirror_equivariant_on_the_stance(stance_kwargs, mirror_map, seed, options, steps):
    """Zero action (the statue) and small smooth actions from a mirrored reset: the mirrored episode is the
    mirror image of the source, its observation to float32 rounding, its reward and info to 1e-9, with the hold
    options off (the committed hold stage without its eight opt-in options, as every other stage has them), with the
    lean term and the settled leg target on, and with the stagger penalty on as well; with the CoP band on instead,
    its load guard's ramp at its defaults and widened; and with all eight on, as the committed hold stage has them."""
    off = {key: value for key, value in stance_kwargs.items() if key not in _OPTION_KEYS}
    kwargs = {**off, **options}
    stagger_live = steps > kwargs.get("stance_width_settle_steps", 200) and kwargs.get("stance_stagger_weight", 0) > 0
    band_on = steps > kwargs.get("stance_width_settle_steps", 200) and kwargs.get("stance_cop_band_weight", 0) > 0
    # 0.02 stands both seeds past the settle on physics r13; at r12's 0.03 seed 3047 falls at step 245.
    for actions in ([np.zeros(15)] * steps, _smooth_actions(steps, seed, 0.02)):
        rows = _paired_rollout(kwargs, seed, actions, mirror_map)
        assert rows[0]["obs"] == 0.0
        assert rows[1]["obs"] <= 1e-9, "step 1"
        assert len(rows) == steps + 1
        assert max(row["obs"] for row in rows) <= 1e-6
        assert max(row["reward"] for row in rows[1:]) <= 1e-9
        assert max(row["info"] for row in rows[1:]) <= 1e-9
        assert any(row["lean_paid"] for row in rows[1:]) == bool(options)
        assert any(row["stagger_paid"] for row in rows[1:]) == stagger_live
        if not band_on:  # the band pays only steps a foot leaves it; on, the reward and info checks above cover it
            assert not any(row["band_paid"] for row in rows[1:])
        if options is _BAND_RAMP_OPTIONS:  # the guard factor read strictly between 0 and 1, mirrored to 1e-9
            assert any(row["band_ramped"] for row in rows[1:])


def test_the_ltsb_case_is_the_committed_stance(stance_kwargs):
    """The "committed LTSB stance" case above sets exactly the committed hold stage's opt-in options (the
    stance-landing decision of 2026-11-06), and the "options off" case strips exactly those."""
    assert {key: stance_kwargs[key] for key in _OPTION_KEYS if key in stance_kwargs} == _LTSB_OPTIONS


def test_termination_is_mirror_invariant(stance_kwargs, mirror_map):
    rows = _paired_rollout(stance_kwargs, 3042, _smooth_actions(400, 5, 0.6), mirror_map)
    assert rows[-1]["ended"][0], "the source episode must end inside the horizon"
    assert all(row["ended"] == row["ended_b"] for row in rows[1:])
    assert max(row["reward"] for row in rows[1:]) <= 1e-9


def test_the_state_mirror_is_an_involution(stance_kwargs):
    env = TyrannosaurusRexAnatomicalEnv(**stance_kwargs)
    try:
        em = _env_mirror(env)
        env.reset(seed=3050)
        for action in _smooth_actions(20, 1, 0.1):
            env.step(action)
        # No scene carries a mocap body since the target-free revision: the state is qpos, qvel and ctrl, and the
        # episode's reference heading, which the mirror reflects (y flips).
        assert env.model.nmocap == 0
        env._reference_heading_2d = np.array([np.cos(0.3), np.sin(0.3)])
        before = {name: np.copy(getattr(env.data, name)) for name in ("qpos", "qvel", "ctrl")}
        reference = env._reference_heading_2d.copy()
        filter_state = env._action_filter_state.copy()
        SY.mirror_env_state(env, env, em)
        assert not np.array_equal(env.data.qpos, before["qpos"])
        np.testing.assert_array_equal(env._reference_heading_2d, reference * [1.0, -1.0])
        SY.mirror_env_state(env, env, em)
        for name, value in before.items():
            np.testing.assert_array_equal(getattr(env.data, name), value)
        np.testing.assert_array_equal(env._reference_heading_2d, reference)
        np.testing.assert_array_equal(env._action_filter_state, filter_state)
    finally:
        env.close()


#: A test-only Velociraptor that opts into the actuation delay (2 ms physics, frame_skip 5): 6-12 physics steps in a
#: trainer's rollout env, 8 in an evaluation env, so the FIFO always holds targets of more than one control step.
_DELAYED_VELOCIRAPTOR_MONGOLIENSIS = {"actuation_delay_range_s": (0.012, 0.024), "actuation_delay_eval_s": 0.016}


def _velociraptor_mongoliensis_actions(n: int, seed: int, amplitude: float) -> list[np.ndarray]:
    """:func:`_smooth_actions` for the Velociraptor's 17 actuators."""
    rng = np.random.default_rng(seed)
    x = np.zeros(17)
    out = []
    for _ in range(n):
        x += -0.1 * x + 0.12 * rng.normal(size=17)
        out.append(np.clip(amplitude * x / 0.27, -1.0, 1.0))
    return out


@pytest.mark.parametrize("seed", [3047, 3059])
def test_a_delayed_env_mirrored_mid_episode_stays_the_mirror_image(seed):
    """The state mirror carries the delay's in-flight targets (through the ctrl map) and the episode's delay, not
    the env's role: a delayed Velociraptor mirrored mid-episode into an evaluation env of the same delay
    configuration, which holds another k, steps as the mirror image of its source to the last bit, and keeps its
    role.  Dropping the in-flight targets diverges."""
    from environments.shared.episode_start import mark_training_rollouts

    from .actuation_delay_helpers import DelayedVelociraptorMongoliensisAnatomicalEnv

    kwargs = {**load_stage_config(ModelId("velociraptor_mongoliensis", "anatomical"), "hold")["env_kwargs"]}
    errors = {}
    for drop in (False, True):
        source, mirror = (
            DelayedVelociraptorMongoliensisAnatomicalEnv(**kwargs, **_DELAYED_VELOCIRAPTOR_MONGOLIENSIS),
            DelayedVelociraptorMongoliensisAnatomicalEnv(**kwargs, **_DELAYED_VELOCIRAPTOR_MONGOLIENSIS),
        )
        try:
            em = _env_mirror(source)
            mark_training_rollouts(source, True)
            source.reset(seed=seed)
            mirror.reset(seed=seed + 1)
            assert mirror.actuation_delay_steps == 8 and source.actuation_delay_steps != 8
            actions = _velociraptor_mongoliensis_actions(100, 1, 0.3)
            for action in actions[:20]:
                source.step(action)
            mujoco.mj_forward(source.model, source.data)
            SY.mirror_env_state(source, mirror, em)
            assert (source.training_rollouts, mirror.training_rollouts) == (True, False)
            assert mirror.actuation_delay_steps == source.actuation_delay_steps
            if drop:
                mirror._actuation_delay_fifo = None
            worst = float(np.max(np.abs(mirror._get_obs() - em.obs.apply(source._get_obs()))))
            for action in actions[20:]:
                obs_source, _, terminated_source, truncated_source, _ = source.step(action)
                obs_mirror, _, terminated_mirror, truncated_mirror, _ = mirror.step(em.action.apply(action))
                worst = max(worst, float(np.max(np.abs(obs_mirror.astype(np.float64) - em.obs.apply(obs_source)))))
                if terminated_source or truncated_source or terminated_mirror or truncated_mirror:
                    break
            errors[drop] = worst
        finally:
            source.close()
            mirror.close()
    assert errors[False] == 0.0
    assert errors[True] > 1.0


def test_the_state_mirror_of_the_delay_fifo_is_an_involution():
    from .actuation_delay_helpers import DelayedVelociraptorMongoliensisAnatomicalEnv

    env = DelayedVelociraptorMongoliensisAnatomicalEnv(**_DELAYED_VELOCIRAPTOR_MONGOLIENSIS)
    try:
        em = _env_mirror(env)
        env.reset(seed=3050)
        for action in _velociraptor_mongoliensis_actions(4, 2, 0.2):
            env.step(action)
        fifo = [entry.copy() for entry in env._actuation_delay_fifo]
        SY.mirror_env_state(env, env, em)
        assert env._actuation_delay_fifo.maxlen == len(fifo) and not np.array_equal(
            env._actuation_delay_fifo[-1], fifo[-1]
        )
        SY.mirror_env_state(env, env, em)
        assert len(env._actuation_delay_fifo) == len(fifo)
        assert all(np.array_equal(a, b) for a, b in zip(env._actuation_delay_fifo, fifo))
    finally:
        env.close()


def test_the_state_mirror_refuses_envs_whose_delays_differ():
    """A delay-off source would leave a delay-on destination with no delay chosen, a delay-off destination would drop
    the source's in-flight targets, and a destination of another delay configuration would step with a k its own
    configuration does not give: each is refused before anything is written.  Two delay-off envs mirror as before."""
    from environments.velociraptor_mongoliensis.anatomical.env import VelociraptorMongoliensisAnatomicalEnv

    from .actuation_delay_helpers import DelayedVelociraptorMongoliensisAnatomicalEnv

    envs = {
        "off": VelociraptorMongoliensisAnatomicalEnv(),
        "also off": VelociraptorMongoliensisAnatomicalEnv(),
        "on": DelayedVelociraptorMongoliensisAnatomicalEnv(**_DELAYED_VELOCIRAPTOR_MONGOLIENSIS),
        "other": DelayedVelociraptorMongoliensisAnatomicalEnv(actuation_delay_range_s=(0.0, 0.010)),
    }
    try:
        em = _env_mirror(envs["off"])
        for index, env in enumerate(envs.values()):
            env.reset(seed=3061 + index)
            for action in _velociraptor_mongoliensis_actions(5, index, 0.2):
                env.step(action)
        for source, destination in (("off", "on"), ("on", "off"), ("on", "other"), ("other", "on")):
            dst = envs[destination]
            before = (dst.data.qpos.copy(), dst._step_count, dst._actuation_delay_k, dst._actuation_delay_fifo)
            with pytest.raises(SY.SymmetryError, match="must share the actuation delay configuration"):
                SY.mirror_env_state(envs[source], dst, em)
            assert np.array_equal(dst.data.qpos, before[0])
            assert (dst._step_count, dst._actuation_delay_k) == before[1:3] and dst._actuation_delay_fifo is before[3]
        SY.mirror_env_state(envs["off"], envs["also off"], em)
        assert envs["also off"]._actuation_delay_k is None and envs["also off"]._actuation_delay_fifo is None
    finally:
        for env in envs.values():
            env.close()


def test_the_state_mirror_refuses_a_randomised_plant():
    """The state is mirrored, not the plant: the opt-in per-episode physics randomisation draws per body and per
    servo, so a randomised plant is not mirror-symmetric and each env keeps its own.  A source or destination holding
    a randomised plant (in place included) is refused before anything is written; an env whose randomiser holds no
    episode values (the training-only keys in an evaluation env) mirrors as before."""
    from environments.shared.episode_start import mark_training_rollouts
    from environments.velociraptor_mongoliensis.anatomical.env import VelociraptorMongoliensisAnatomicalEnv

    from .episode_physics_helpers import with_episode_physics

    randomized = with_episode_physics(VelociraptorMongoliensisAnatomicalEnv)
    envs = {
        "off": VelociraptorMongoliensisAnatomicalEnv(),
        "randomised": randomized(randomize_body_mass_scale=(0.9, 1.1), randomize_actuator_kp_scale=(0.9, 1.1)),
        "also randomised": randomized(randomize_body_mass_scale=(0.9, 1.1)),
        "nominal": randomized(randomize_total_mass_scale=(0.9, 1.1), randomize_payload_kg=(0.0, 0.1)),
    }
    try:
        em = _env_mirror(envs["off"])
        for index, env in enumerate(envs.values()):
            env.reset(seed=3047 + index)
            for action in _velociraptor_mongoliensis_actions(5, index, 0.2):
                env.step(action)
        for source, destination in (
            ("randomised", "off"),
            ("off", "randomised"),
            ("randomised", "also randomised"),
            ("randomised", "randomised"),
            ("nominal", "randomised"),
        ):
            dst = envs[destination]
            before = (dst.data.qpos.copy(), dst.data.qvel.copy(), dst._step_count)
            role = "source" if "randomised" in source else "destination"
            with pytest.raises(SY.SymmetryError, match=f"the {role} env holds a randomised plant"):
                SY.mirror_env_state(envs[source], dst, em)
            assert np.array_equal(dst.data.qpos, before[0]) and np.array_equal(dst.data.qvel, before[1])
            assert dst._step_count == before[2]
        assert not envs["nominal"]._episode_physics.holds_episode_values(envs["nominal"].model)
        SY.mirror_env_state(envs["off"], envs["nominal"], em)
        SY.mirror_env_state(envs["nominal"], envs["off"], em)
        mark_training_rollouts(envs["nominal"], True)
        envs["nominal"].reset(seed=3051)
        with pytest.raises(SY.SymmetryError, match="the destination env holds a randomised plant"):
            SY.mirror_env_state(envs["off"], envs["nominal"], em)
    finally:
        for env in envs.values():
            env.close()


def test_the_state_mirror_refuses_an_episode_the_observation_noise_noises():
    """The opt-in observation noise draws per env, from each env's own stream and in observation order, so a mirrored
    noised pair would step as the physical mirror image while its step observations are not mirror images.  A source
    or destination whose episode is noised (in place included) is refused before anything is written; an env whose
    noise is configured but whose episode is not noised (an evaluation env without the eval flag) mirrors as before
    and steps as the mirror image to the last bit, until a trainer marks it and its next episode is noised."""
    from environments.shared.episode_start import mark_training_rollouts
    from environments.velociraptor_mongoliensis.anatomical.env import VelociraptorMongoliensisAnatomicalEnv

    from .observation_noise_helpers import with_observation_noise

    noisy = with_observation_noise(VelociraptorMongoliensisAnatomicalEnv)
    table = {"joint_position": 0.01, "joint_velocity": 0.05}
    envs = {
        "off": VelociraptorMongoliensisAnatomicalEnv(),
        "noised": noisy(observation_noise_std=table, observation_noise_eval=True),
        "also noised": noisy(observation_noise_std=table),
        "quiet": noisy(observation_noise_std=table),
    }
    try:
        em = _env_mirror(envs["off"])
        mark_training_rollouts(envs["also noised"], True)
        for index, env in enumerate(envs.values()):
            env.reset(seed=3071 + index)
            for action in _velociraptor_mongoliensis_actions(5, index, 0.2):
                env.step(action)
        assert [env.observation_noise_active for env in envs.values()] == [False, True, True, False]
        for source, destination in (
            ("noised", "off"),
            ("off", "noised"),
            ("noised", "also noised"),
            ("noised", "noised"),
            ("quiet", "also noised"),
        ):
            dst = envs[destination]
            before = (dst.data.qpos.copy(), dst.data.qvel.copy(), dst._step_count)
            role = "source" if "noised" in source else "destination"
            with pytest.raises(SY.SymmetryError, match=f"the {role} env's episode is noised"):
                SY.mirror_env_state(envs[source], dst, em)
            assert np.array_equal(dst.data.qpos, before[0]) and np.array_equal(dst.data.qvel, before[1])
            assert dst._step_count == before[2]
        source, mirror = envs["off"], envs["quiet"]
        mujoco.mj_forward(source.model, source.data)
        SY.mirror_env_state(source, mirror, em)
        worst = float(np.max(np.abs(mirror._get_obs() - em.obs.apply(source._get_obs()))))
        for action in _velociraptor_mongoliensis_actions(20, 9, 0.2):
            obs_source, _, terminated_source, truncated_source, _ = source.step(action)
            obs_mirror, _, terminated_mirror, truncated_mirror, _ = mirror.step(em.action.apply(action))
            worst = max(worst, float(np.max(np.abs(obs_mirror.astype(np.float64) - em.obs.apply(obs_source)))))
            if terminated_source or truncated_source or terminated_mirror or truncated_mirror:
                break
        assert worst == 0.0
        mark_training_rollouts(mirror, True)
        mirror.reset(seed=3079)
        with pytest.raises(SY.SymmetryError, match="the destination env's episode is noised"):
            SY.mirror_env_state(source, mirror, em)
    finally:
        for env in envs.values():
            env.close()


# ---------------------------------------------------------------------------------------------------- gait history
def _locomotion_kwargs(model_id: ModelId, **overrides) -> dict:
    """The locomote stage's [env] kwargs under command_mode "none": the mirror refuses the locomote stage's live
    command (decision D-D62), and these tests exercise its reward terms (the quadrupeds' gait symmetry)."""
    env_kwargs = load_stage_config(model_id, "locomote")["env_kwargs"]
    return {**{k: v for k, v in env_kwargs.items() if k not in ("command_mode", "command_config")}, **overrides}


def _smooth_steps(env, n: int, seed: int, amplitude: float = 0.3) -> np.random.Generator:
    """Step *env* n times with small smooth actions; the generator, to keep drawing the same stream."""
    rng = np.random.default_rng(seed)
    x = np.zeros(env.action_space.shape)
    for _ in range(n):
        x += -0.1 * x + 0.12 * rng.normal(size=x.shape)
        env.step(np.clip(amplitude * x / 0.27, -1.0, 1.0))
    return rng


@pytest.mark.parametrize(
    ("env_class", "model_id", "schema"),
    [
        (DibothrosuchusElaphrosAnatomicalEnv, DIBOTHROSUCHUS_ELAPHROS, SY.QUADRUPEDAL_HEADING_FREE_SCHEMA),
        (VelociraptorMongoliensisAnatomicalEnv, VELOCIRAPTOR_MONGOLIENSIS, SY.BIPEDAL_HEADING_FREE_SCHEMA),
    ],
    ids=["quadruped", "biped"],
)
def test_a_positive_gait_weight_is_refused(env_class, model_id, schema):
    """The gait reward appends simultaneous touchdowns in a fixed order in an episode and in its mirror alike, so it
    is not mirror-equivariant: mid-episode, with a touchdown history, and at reset, with an empty one."""
    # A custom positive weight still activates the legacy reward.
    env = env_class(**_locomotion_kwargs(model_id, gait_symmetry_weight=1.0))
    try:
        assert env.gait_symmetry_weight > 0.0
        em = SY.build_env_mirror(env, schema)
        env.reset(seed=3042)
        with pytest.raises(SY.SymmetryError, match=r"gait_symmetry_weight is .*not mirror-equivariant"):
            SY.mirror_env_state(env, env, em)
        _smooth_steps(env, 20, 3042)
        history = (
            env._quad_touchdown_sequence if schema == SY.QUADRUPEDAL_HEADING_FREE_SCHEMA else env._touchdown_sequence
        )
        assert history
        before = np.copy(env.data.qpos)
        with pytest.raises(SY.SymmetryError, match=r"gait_symmetry_weight is .*not mirror-equivariant"):
            SY.mirror_env_state(env, env, em)
        np.testing.assert_array_equal(env.data.qpos, before)  # refused before anything is written
    finally:
        env.close()


def test_with_the_gait_weight_0_a_quadruped_mirrors_mid_episode():
    """With the gait term off the diagonal history relabels A <-> B (and the diagonal contact flags swap), and the
    mirrored episode is the source's mirror image: its observation exactly at the mirror and over the next steps,
    its reward to 1e-9 (measured 0.0 and 1.6e-15)."""
    kwargs = _locomotion_kwargs(DIBOTHROSUCHUS_ELAPHROS)
    env_a, env_b = DibothrosuchusElaphrosAnatomicalEnv(**kwargs), DibothrosuchusElaphrosAnatomicalEnv(**kwargs)
    try:
        em = SY.build_env_mirror(env_a, SY.QUADRUPEDAL_HEADING_FREE_SCHEMA)
        env_a.reset(seed=3042)
        env_b.reset(seed=3043)
        rng = _smooth_steps(env_a, 20, 3042)
        history = list(env_a._quad_touchdown_sequence)
        assert set(history) == {"A", "B"}
        mujoco.mj_forward(env_a.model, env_a.data)
        SY.mirror_env_state(env_a, env_b, em)
        assert env_b._quad_touchdown_sequence == [{"A": "B", "B": "A"}[label] for label in history]
        assert (env_b._prev_diag_a_in_contact, env_b._prev_diag_b_in_contact) == (
            env_a._prev_diag_b_in_contact,
            env_a._prev_diag_a_in_contact,
        )
        np.testing.assert_array_equal(env_b._get_obs(), em.obs.apply(env_a._get_obs()))
        x = np.zeros(env_a.action_space.shape)
        steps = 0
        for _ in range(30):
            x += -0.1 * x + 0.12 * rng.normal(size=x.shape)
            action = np.clip(0.3 * x / 0.27, -1.0, 1.0)
            obs_a, reward_a, term_a, trunc_a, _ = env_a.step(action)
            obs_b, reward_b, term_b, trunc_b, _ = env_b.step(em.action.apply(action))
            steps += 1
            assert float(np.max(np.abs(obs_b.astype(np.float64) - em.obs.apply(obs_a).astype(np.float64)))) <= 1e-6
            assert abs(float(reward_a) - float(reward_b)) <= 1e-9
            assert (term_a, trunc_a) == (term_b, trunc_b)
            if term_a or trunc_a:
                break
        assert steps >= 10
    finally:
        env_a.close()
        env_b.close()


def test_the_gait_reward_is_not_mirror_equivariant():
    """Why a positive gait weight is refused (pinned so that a fix of the append order shows up here): mirrored at
    a seeded reset with the weight 0 and then switched to 1.0 on both, the dibothrosuchus histories [A] and [B] both
    gain A, B on one step and the rewards part by 0.5 while the observations stay mirror images."""
    kwargs = _locomotion_kwargs(DIBOTHROSUCHUS_ELAPHROS)
    env_a, env_b = DibothrosuchusElaphrosAnatomicalEnv(**kwargs), DibothrosuchusElaphrosAnatomicalEnv(**kwargs)
    try:
        em = SY.build_env_mirror(env_a, SY.QUADRUPEDAL_HEADING_FREE_SCHEMA)
        env_a.reset(seed=3044)
        env_b.reset(seed=3144)
        SY.mirror_env_state(env_a, env_b, em)
        env_a.gait_symmetry_weight = env_b.gait_symmetry_weight = 1.0
        rng = np.random.default_rng(3044)
        x = np.zeros(env_a.action_space.shape)
        for step in range(30):  # noqa: B007
            x += -0.1 * x + 0.12 * rng.normal(size=x.shape)
            action = np.clip(0.3 * x / 0.27, -1.0, 1.0)
            obs_a, reward_a, _, _, info_a = env_a.step(action)
            obs_b, reward_b, _, _, info_b = env_b.step(em.action.apply(action))
            assert float(np.max(np.abs(obs_b.astype(np.float64) - em.obs.apply(obs_a).astype(np.float64)))) <= 1e-6
            if abs(float(reward_a) - float(reward_b)) > 1e-9:
                break
        else:
            pytest.fail("the gait reward stayed mirror-equivariant for 30 steps")
        assert step == 5
        assert (env_a._quad_touchdown_sequence, env_b._quad_touchdown_sequence) == (["A", "A", "B"], ["B", "A", "B"])
        assert (info_a["reward_gait_symmetry"], info_b["reward_gait_symmetry"]) == (0.5, 1.0)
    finally:
        env_a.close()
        env_b.close()


# ---------------------------------------------------------------------------------------------------- [ppo] keys
def test_absent_or_none_symmetry_keys_are_stock_ppo():
    kwargs = {"n_steps": 2048}
    assert SY.pop_symmetry_config(kwargs) is None and kwargs == {"n_steps": 2048}
    kwargs = {"symmetry": "none", "symmetry_kappa": 0.5, "batch_size": 128}
    assert SY.pop_symmetry_config(kwargs) is None and kwargs == {"batch_size": 128}


def test_the_symmetry_keys_select_mirror_kl_with_the_screened_defaults():
    kwargs = {"symmetry": "mirror_kl", "batch_size": 128}
    config = SY.pop_symmetry_config(kwargs)
    assert kwargs == {"batch_size": 128}
    # The values the T. rex hold screen trained: changing a default is a recipe change.
    assert config == SY.SymmetryConfig(kappa=0.3, sigma_floor=0.01, mirror_critic=True)
    explicit = SY.pop_symmetry_config(
        {"symmetry": "mirror_kl", "symmetry_kappa": 0, "symmetry_sigma_floor": 0.02, "symmetry_mirror_critic": False}
    )
    assert explicit == SY.SymmetryConfig(kappa=0.0, sigma_floor=0.02, mirror_critic=False)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"symmetry_kappa": 0.3}, "without it"),
        ({"symmetry": "augment"}, "one of"),
        ({"symmetry": "mirror_kl", "symmetry_kappa": -0.1}, "kappa >= 0"),
        ({"symmetry": "mirror_kl", "symmetry_sigma_floor": 0.0}, "sigma_floor > 0"),
        ({"symmetry": "mirror_kl", "symmetry_kappa": True}, "finite number"),
        ({"symmetry": "mirror_kl", "symmetry_mirror_critic": "yes"}, "true or false"),
        # Off, the settings a table writes are still checked.
        ({"symmetry": "none", "symmetry_kappa": -0.1}, "kappa >= 0"),
        ({"symmetry": "none", "symmetry_mirror_critic": 1}, "true or false"),
    ],
)
def test_bad_symmetry_keys_are_refused(kwargs, message):
    with pytest.raises(SY.SymmetryError, match=message):
        SY.pop_symmetry_config(dict(kwargs))


def test_the_checkpoint_record_and_its_mismatch(mirror_map):
    record = SY.SymmetryConfig().checkpoint_record(mirror_map)
    assert record == {
        "schema": "mesozoic.mirror-kl/v1",
        "method": "mirror_kl",
        "species": "tyrannosaurus_rex",
        "embodiment": "anatomical",
        "mirror_map_sha256": f"sha256:{mirror_map.sha256}",
        "kappa": 0.3,
        "sigma_floor": 0.01,
        "mirror_critic": True,
    }
    assert SY.symmetry_mismatch(None, None) is None
    assert SY.symmetry_mismatch(record, dict(record)) is None
    assert "declares no symmetry" in SY.symmetry_mismatch(record, None)
    assert "records none" in SY.symmetry_mismatch(None, record)
    assert "the stage" in SY.symmetry_mismatch({**record, "kappa": 0.5}, record)

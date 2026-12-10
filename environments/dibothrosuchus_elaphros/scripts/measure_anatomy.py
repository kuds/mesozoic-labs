"""Measure the visible animal and joint landmarks in the compiled MJCF home pose."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from environments.shared.surface_bounds import skin_bounds

MODEL = Path(__file__).resolve().parents[1] / "anatomical/assets/dibothrosuchus_elaphros_anatomical.xml"


def section(model, skin_id, vertices, x):
    """Intersect the hide triangles with the vertical plane at x."""
    start = model.skin_faceadr[skin_id]
    triangles = vertices[model.skin_face[start : start + model.skin_facenum[skin_id]]]
    first = triangles.reshape(-1, 3)
    last = np.roll(triangles, -1, axis=1).reshape(-1, 3)
    crosses = ((first[:, 0] <= x) & (x < last[:, 0])) | ((last[:, 0] <= x) & (x < first[:, 0]))
    a, b = first[crosses], last[crosses]
    fraction = (x - a[:, 0]) / (b[:, 0] - a[:, 0])
    return a + fraction[:, None] * (b - a)


def visible_measurements(model, data):
    """Use deformed skins and animal geoms enabled in the default viewer."""
    scene = mujoco.MjvScene(model, maxgeom=model.ngeom + model.nskin + 100)
    mujoco.mjv_updateScene(
        model, data, mujoco.MjvOption(), None, mujoco.MjvCamera(), mujoco.mjtCatBit.mjCAT_DYNAMIC, scene
    )
    surfaces = []
    head = []
    sections = {}
    snout_width = None
    skull_id = model.body("skull").id
    planes = {
        "shoulder": data.joint("fr_hip_pitch").xanchor[0],
        "mid_trunk": (data.joint("rr_hip_pitch").xanchor[0] + data.joint("fr_hip_pitch").xanchor[0]) / 2,
        "hip": data.joint("rr_hip_pitch").xanchor[0],
    }
    for geom in scene.geoms[: scene.ngeom]:
        if geom.rgba[3] <= 0:
            continue
        if geom.objtype == mujoco.mjtObj.mjOBJ_SKIN:
            start = scene.skinvertadr[geom.objid]
            count = scene.skinvertnum[geom.objid]
            vertices = scene.skinvert.reshape(-1, 3)[start : start + count]
            bounds = np.array([vertices.min(axis=0), vertices.max(axis=0)])
            name = model.skin(geom.objid).name
            first_bone = model.skin_boneadr[geom.objid]
            bone_count = model.skin_bonenum[geom.objid]
            on_head = np.all(model.skin_bonebodyid[first_bone : first_bone + bone_count] == skull_id)
            if name in {"trunk_skin", "axial_hide"}:
                for landmark, x in planes.items():
                    z = section(model, geom.objid, vertices, x)[:, 2]
                    sections[landmark] = {"ventral": float(z.min()), "dorsal": float(z.max())}
            if name == "cranial_skin":
                # Table 1 gives an 86 mm snout in IVPP V 7907.
                snout_base = data.site("snout_tip").xpos[0] - 0.086
                snout_width = float(np.ptp(section(model, geom.objid, vertices, snout_base)[:, 1]))
        elif geom.objtype == mujoco.mjtObj.mjOBJ_GEOM:
            bounds = skin_bounds(model, data, geom.objid)
            on_head = model.geom_bodyid[geom.objid] == skull_id
        else:
            continue
        surfaces.append(bounds)
        if on_head:
            head.append(bounds)
    return np.stack(surfaces), np.stack(head), sections, snout_width


def measure(model_path=MODEL):
    """Distances in meters above the MJCF floor, mass in kilograms."""
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    body, head, sections, snout_width = visible_measurements(model, data)
    size = body[:, 1].max(axis=0) - body[:, 0].min(axis=0)
    skull_size = head[:, 1].max(axis=0) - head[:, 0].min(axis=0)
    snout = data.site("snout_tip").xpos
    tail = data.site("tail_tip").xpos
    tail_axis = [data.body(f"tail_{i}").xpos for i in range(1, 5)] + [tail]
    # The distal joint of each right-side segment defines its other endpoint.
    spans = {}
    for leg, segment_names in (
        ("fr", ("humerus", "forearm", "carpus_and_metacarpus")),
        ("rr", ("femur", "crus", "distal_hindlimb_to_toe_hinge")),
    ):
        points = [data.joint(f"{leg}_{joint}").xanchor for joint in ("hip_pitch", "knee", "ankle", "toe")]
        spans.update(zip(segment_names, np.linalg.norm(np.diff(points, axis=0), axis=1), strict=True))
    return {
        "visible_xyz_spans_m": size.tolist(),
        "snout_to_tail_site_horizontal_span_m": snout[0] - tail[0],
        "snout_site_height_m": snout[2],
        "tail_tip_site_height_m": tail[2],
        "neck_base_to_skull_pivot_m": np.linalg.norm(data.body("skull").xpos - data.body("neck").xpos),
        "tail_base_to_tip_centerline_m": np.linalg.norm(np.diff(tail_axis, axis=0), axis=1).sum(),
        "shoulder_pivot_height_m": data.joint("fr_hip_pitch").xanchor[2],
        "hip_pivot_height_m": data.joint("rr_hip_pitch").xanchor[2],
        "trunk_hide_cross_sections_above_floor_m": sections,
        "visible_head_xyz_spans_m": skull_size.tolist(),
        "upper_snout_width_86_mm_behind_tip_m": snout_width,
        "joint_to_joint_m": spans,
        "proportions": {
            "head_length_over_visible_length": skull_size[0] / size[0],
            "forearm_over_humerus": spans["forearm"] / spans["humerus"],
            "crus_over_femur": spans["crus"] / spans["femur"],
            "upper_and_lower_fore_over_hind": (spans["humerus"] + spans["forearm"]) / (spans["femur"] + spans["crus"]),
        },
        "torso_subtree_mass_kg": model.body("torso").subtreemass.item(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODEL, help="MJCF for the model revision to measure")
    print(json.dumps(measure(parser.parse_args().model), indent=2))

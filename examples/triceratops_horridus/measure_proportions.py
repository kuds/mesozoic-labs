"""Measure the adult MJCF at neutral joint angles in metres (+X cranial, +Y left)."""

import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np

# A direct invocation puts only this example directory on sys.path.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from environments.shared.surface_bounds import edge_crossings, mesh_points, skin_bounds, transverse_section


def deformed_skins(model, data):
    """Yield name, world vertices and local triangle indices of each visible skin."""
    if not model.nskin:
        return
    scene = mujoco.MjvScene(model, maxgeom=model.ngeom + model.nskin + 100)
    mujoco.mjv_updateScene(
        model, data, mujoco.MjvOption(), None, mujoco.MjvCamera(), mujoco.mjtCatBit.mjCAT_DYNAMIC, scene
    )
    for geom in scene.geoms[: scene.ngeom]:
        if geom.objtype == mujoco.mjtObj.mjOBJ_SKIN and geom.rgba[3] > 0:
            i = geom.objid
            start = scene.skinvertadr[i]
            vertices = scene.skinvert.reshape(-1, 3)[start : start + scene.skinvertnum[i]]
            first = model.skin_faceadr[i]
            yield model.skin(i).name, vertices, model.skin_face[first : first + model.skin_facenum[i]]


def measurements(path):
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    skin = {model.geom(i).name: skin_bounds(model, data, i) for i in np.flatnonzero(model.geom_group == 2)}
    beak = skin["rostral_beak"][1, 0]
    shoulder = data.body("left_fore_upper").xpos
    hip = data.body("left_hind_upper").xpos
    tail_base = data.body("caudals_1").xpos[0]
    axial_points = None
    for name, points, faces in deformed_skins(model, data):
        skin[name] = np.array([points.min(axis=0), points.max(axis=0)])
        if name == "axial_hide":
            axial_points = points
            trunk_triangles = points[faces]
    if axial_points is None:
        ribcage = model.geom("ribcage_skin").id
        mesh = model.geom_dataid[ribcage]
        start = model.mesh_faceadr[mesh]
        faces = model.mesh_face[start : start + model.mesh_facenum[mesh]]
        trunk_triangles = mesh_points(model, data, ribcage)[faces]
        tail_tip = skin["tail_skin_3"][0, 0]
        tail_low = min(v[0, 2] for k, v in skin.items() if k.startswith("tail_skin"))
        rib_width = skin["ribcage_skin"][1, 1] - skin["ribcage_skin"][0, 1]
    else:
        tail = axial_points[axial_points[:, 0] <= tail_base]
        # Closer to the hips and to the shoulders the thighs and the upper arms are part of the hide's outline.
        rear, front = hip[0] + (shoulder[0] - hip[0]) * np.array([1, 2]) / 3
        trunk = axial_points[(rear <= axial_points[:, 0]) & (axial_points[:, 0] <= front)]
        tail_tip = tail[:, 0].min()
        tail_low = tail[:, 2].min()
        rib_width = np.ptp(trunk[:, 1])
    frill = skin["parietosquamosal_frill"]

    horn_tips = []
    for side in ("left", "right"):
        points = mesh_points(model, data, model.geom(f"{side}_brow_horn").id)
        horn_tips.append(points[points[:, 0].argmax()])
    # The skull is measured along its own x axis, so that its length does not depend on how far the head hangs.
    forward = data.body("skull").xmat.reshape(3, 3)[:, 0]
    beak_points = mesh_points(model, data, model.geom("rostral_beak").id)
    beak_point = beak_points[(beak_points @ forward).argmax()]
    plate_points = mesh_points(model, data, model.geom("parietosquamosal_frill").id)
    frill_chord = np.linalg.norm(plate_points - beak_point, axis=1).max()
    frill_width = frill[1, 1] - frill[0, 1]
    skull_span = ((beak_point - plate_points) @ forward).max()

    shoulder_section = transverse_section(trunk_triangles, shoulder[0])
    hip_section = transverse_section(trunk_triangles, hip[0])
    mid_section = transverse_section(trunk_triangles, (shoulder[0] + hip[0]) / 2)

    def directly_above(section, socket):
        return edge_crossings(section[:, 0], section[:, 1], 1, socket[1])[:, 2].max()

    def joint_span(first, last):
        return np.linalg.norm(data.body(first).xpos - data.body(last).xpos)

    surface_bounds = np.stack(list(skin.values()))
    fore = np.stack([skin_bounds(model, data, model.geom(f"left_fore_pad_{i}").id) for i in (1, 2, 3)])
    hind = np.stack([skin_bounds(model, data, model.geom(f"left_hind_pad_{i}").id) for i in (1, 2, 3)])
    return {
        "Full visible span (including horn sheaths)": surface_bounds[:, 1, 0].max() - surface_bounds[:, 0, 0].min(),
        "Body, beak to tail tip (horizontal)": beak - tail_tip,
        "Skull, beak to rear of frill (along the head)": skull_span,
        "Beak tip to farthest frill plate vertex (3-D)": frill_chord,
        "Maximum frill plate width": frill_width,
        "Frill width / beak to frill chord (ratio)": frill_width / frill_chord,
        "Frill width / skull length (ratio)": frill_width / skull_span,
        "Brow sheath tip separation (transverse)": abs(horn_tips[0][1] - horn_tips[1][1]),
        "Brow sheath foremost point beyond beak": horn_tips[0][0] - beak,
        "Nasal sheath vertical extent": np.ptp(skin["nasal_horn"][:, 2]),
        "Brow bony core axis (capsule centre line)": 2 * model.geom("left_supraorbital_core").size[1],
        "Nasal bony core axis (capsule centre line)": 2 * model.geom("nasal_core").size[1],
        "Shoulder socket height above floor": shoulder[2],
        "Hip socket height above floor": hip[2],
        "Dorsal hide height above left shoulder socket": directly_above(shoulder_section, shoulder),
        "Dorsal hide height above left hip socket": directly_above(hip_section, hip),
        "Dorsal crest height at shoulder station": shoulder_section[:, :, 2].max(),
        "Dorsal crest height at hip station": hip_section[:, :, 2].max(),
        "Mid-girdle trunk depth": np.ptp(mid_section[:, :, 2]),
        "Tail, first caudal pivot to tip (horizontal)": data.body("caudals_1").xpos[0] - tail_tip,
        "Shoulder to hip (3-D socket centres)": joint_span("left_fore_upper", "left_hind_upper"),
        "Maximum ribcage width": rib_width,
        "Frill top above floor": frill[1, 2],
        "Humerus (pivot span)": joint_span("left_fore_upper", "left_fore_lower"),
        "Forearm (pivot span)": joint_span("left_fore_lower", "left_fore_manus"),
        "Femur (pivot span)": joint_span("left_hind_upper", "left_hind_lower"),
        "Lower hindlimb (pivot span)": joint_span("left_hind_lower", "left_hind_pes"),
        "Fore sole track (centre to centre)": abs(
            data.site("left_fore_sole").xpos[1] - data.site("right_fore_sole").xpos[1]
        ),
        "Hind sole track (centre to centre)": abs(
            data.site("left_hind_sole").xpos[1] - data.site("right_hind_sole").xpos[1]
        ),
        "Fore contact pad envelope, length": fore[:, 1, 0].max() - fore[:, 0, 0].min(),
        "Fore contact pad envelope, width": fore[:, 1, 1].max() - fore[:, 0, 1].min(),
        "Hind contact pad envelope, length": hind[:, 1, 0].max() - hind[:, 0, 0].min(),
        "Hind contact pad envelope, width": hind[:, 1, 1].max() - hind[:, 0, 1].min(),
        "Lowest tail surface above ground": tail_low,
        "Animal mass (kg)": model.body("trunk").subtreemass.item(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, nargs="?", default=Path(__file__).with_name("anatomical.xml"))
    for label, value in measurements(parser.parse_args().model).items():
        unit = "" if label.endswith(("(kg)", "(ratio)")) else " m"
        print(f"{label:46} {value:7.3f}{unit}")

"""Quick clay renders: python clay.py mesh.npz out.png view [view ...]  [--size WxH] [--samples N]"""

import argparse
import os

import bpy
import numpy as np
from mathutils import Vector

# Target in mm, distance in mm, azimuth (0 = from the front, 90 = from the animal's left), elevation, lens.
VIEWS = {
    "side": ((-200, 0, 760), 6200, 90, 2, 70),
    "front": ((300, 0, 760), 5200, 0, 3, 85),
    "back": ((-200, 0, 760), 6200, 180, 8, 85),
    "top": ((-200, 0, 760), 6200, 90, 89, 70),
    "hero": ((-60, 0, 760), 4600, 48, 4, 70),
    "rear34": ((-250, 0, 760), 5200, 135, 10, 70),
    "head_side": ((960, 0, 1270), 1500, 90, 0, 90),
    "head_34": ((960, 0, 1270), 1500, 40, 8, 90),
    "head_front": ((960, 0, 1270), 1700, 2, 3, 100),
    "head_top": ((960, 0, 1270), 1600, 90, 80, 90),
    "neck": ((620, 0, 1130), 2200, 70, 5, 85),
    "thigh": ((-30, 140, 780), 2400, 85, 0, 85),
    "hip34": ((-60, 100, 860), 2400, 125, 10, 85),
    "leg": ((-20, 140, 330), 1900, 80, 2, 85),
    "leg_front": ((0, 140, 330), 1900, 10, 2, 85),
    "leg_back": ((-20, 140, 330), 1900, 170, 5, 85),
    "foot": ((70, 140, 60), 900, 55, 22, 85),
    "foot_side": ((60, 140, 70), 900, 90, 3, 85),
    "foot_top": ((90, 140, 30), 900, 60, 75, 85),
    "arm": ((495, 170, 890), 700, 70, 0, 85),
    "belly": ((150, 0, 800), 2600, 60, -20, 85),
    "eye": ((915, 60, 1335), 800, 62, 6, 100),
    "snout": ((1130, 20, 1260), 800, 40, 5, 100),
    "cheek": ((880, 90, 1270), 1000, 95, 0, 100),
    "throat": ((900, 0, 1180), 1500, 55, -35, 90),
    "flank": ((180, 0, 980), 2500, 88, 4, 85),
    "chest": ((460, 0, 1000), 1900, 25, 2, 85),
    "chest34": ((420, 0, 1020), 1900, 55, 6, 85),
    "back34": ((150, 0, 1130), 2600, 115, 38, 85),
    "nape": ((520, 0, 1200), 2000, 130, 35, 85),
    "tail": ((-650, 0, 940), 2900, 98, 6, 85),
    "tail34": ((-450, 0, 930), 2600, 145, 14, 85),
    "vent": ((-160, 0, 840), 2000, 140, -22, 85),
    "arm_front": ((495, 170, 890), 700, 20, 5, 85),
    "arm_back": ((495, 170, 890), 700, 130, 10, 85),
    "arm_34": ((495, 170, 890), 900, 48, 4, 85),
    "hand": ((525, 170, 820), 380, 75, 5, 85),
    "hand_front": ((525, 170, 820), 380, 15, 10, 85),
    "hip": ((-60, 0, 850), 3000, 90, 2, 85),
    "hip_front": ((-60, 60, 850), 3000, 35, 2, 85),
    "leg_34": ((-10, 140, 330), 1900, 45, 5, 85),
    "leg_inner": ((-20, 140, 330), 1900, 275, 3, 85),
    "knee": ((-20, 140, 530), 1000, 60, 3, 85),
    "knee_back": ((-20, 140, 530), 1000, 150, 3, 85),
    "ankle": ((-50, 140, 230), 800, 50, 6, 85),
    "ankle_back": ((-50, 140, 230), 800, 135, 6, 85),
    "foot_front": ((90, 140, 60), 900, 8, 14, 85),
    "foot_back": ((20, 140, 60), 900, 215, 14, 85),
    "toes": ((175, 140, 25), 520, 50, 18, 85),
}


def scene(size, samples):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.engine, s.cycles.samples, s.cycles.device = "CYCLES", samples, "CPU"
    s.cycles.use_denoising = True
    if threads := int(os.environ.get("NUMBA_NUM_THREADS", 0)):
        s.render.threads_mode, s.render.threads = "FIXED", threads
    s.render.resolution_x, s.render.resolution_y = size
    s.view_settings.view_transform = "AgX"
    world = bpy.data.worlds.new("w")
    s.world = world
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.62, 0.68, 0.75, 1)
    world.node_tree.nodes["Background"].inputs[1].default_value = 0.55
    for name, angle, power in (("key", (0.75, 0.25, 0.5), 3.2), ("rim", (1.1, 0, 3.6), 1.2)):
        sun = bpy.data.objects.new(name, bpy.data.lights.new(name, "SUN"))
        sun.data.energy, sun.rotation_euler, sun.data.angle = power, angle, 0.05
        s.collection.objects.link(sun)
    return s


def add_mesh(name, v, f, color=(0.42, 0.38, 0.34), rough=0.6):
    m = bpy.data.meshes.new(name)
    m.vertices.add(len(v))
    m.vertices.foreach_set("co", (v / 1000).astype(np.float32).ravel())
    m.loops.add(3 * len(f))
    m.loops.foreach_set("vertex_index", f.astype(np.int32).ravel())
    m.polygons.add(len(f))
    m.polygons.foreach_set("loop_start", np.arange(0, 3 * len(f), 3, dtype=np.int32))
    m.update(calc_edges=True)
    m.shade_smooth()
    o = bpy.data.objects.new(name, m)
    bpy.context.scene.collection.objects.link(o)
    mat = bpy.data.materials.new(name)
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1)
    bsdf.inputs["Roughness"].default_value = rough
    m.materials.append(mat)
    return o


def shoot(view, path):
    s = bpy.context.scene
    target, distance, azimuth, elevation, lens = VIEWS[view] if isinstance(view, str) else view
    a, e = np.deg2rad(azimuth), np.deg2rad(elevation)
    camera = bpy.data.objects.get("camera") or bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    if camera.name not in s.collection.objects:
        s.collection.objects.link(camera)
    s.camera, camera.data.lens = camera, lens
    t = Vector(target) / 1000
    camera.location = t + Vector((np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e))) * distance / 1000
    camera.rotation_euler = (t - camera.location).to_track_quat("-Z", "Y").to_euler()
    s.render.filepath = path
    bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mesh")
    p.add_argument("out")
    p.add_argument("views", nargs="+")
    p.add_argument("--size", default="900x560")
    p.add_argument("--samples", type=int, default=24)
    p.add_argument("--columns", type=int, default=2)
    a = p.parse_args()
    from PIL import Image

    size = tuple(int(n) for n in a.size.split("x"))
    scene(size, a.samples)
    data = np.load(a.mesh)
    add_mesh("skin", data["v"], data["f"])
    for extra, color in (("eye", (0.05, 0.04, 0.02)), ("claw", (0.09, 0.08, 0.07)), ("tooth", (0.6, 0.52, 0.4))):
        if f"{extra}_v" in data:
            add_mesh(extra, data[f"{extra}_v"], data[f"{extra}_f"], color, 0.2)
    shots = []
    for view in a.views:
        shoot(view, a.out + ".tmp.png")
        shots.append(Image.open(a.out + ".tmp.png").convert("RGB"))
    os.remove(a.out + ".tmp.png")
    columns = min(a.columns, len(shots))
    rows = -(-len(shots) // columns)
    sheet = Image.new("RGB", (size[0] * columns, size[1] * rows))
    for i, shot in enumerate(shots):
        sheet.paste(shot, (size[0] * (i % columns), size[1] * (i // columns)))
    sheet.save(a.out)

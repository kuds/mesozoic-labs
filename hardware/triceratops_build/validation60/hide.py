"""Visual retargeting of the project's adult reference for the 60 cm replay.

Only call this after the dynamics trial. The skin follows the simulated links
and never supplies mass, inertia, joint torques or ground contact.
"""

import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np

if __package__:
    from .expression import MOVES, NOMINAL, expressive_xml
else:
    from expression import MOVES, NOMINAL, expressive_xml


REFERENCE = "40eb88fe869a47b7d39301950f62a261711564f3"
ASSETS = Path("environments/triceratops_horridus/anatomical/assets")
XML = "triceratops_horridus_anatomical.xml"
ROOT = Path(__file__).resolve().parents[3]
HEAD = np.full(3, 0.17)


def source(name):
    path = ASSETS / name
    if (ROOT / path).is_file():
        return (ROOT / path).read_bytes()
    return subprocess.check_output(["git", "show", f"{REFERENCE}:{path.as_posix()}"], cwd=ROOT)


def numbers(values):
    return " ".join(f"{x:.8g}" for x in np.ravel(values))


def foot_scale(fore):
    return np.array([0.16, 0.16, 0.036 / (0.33 if fore else 0.38)])


def axial(skin, v):
    # Retain the terminal taper and back contour, with one articulated tail base.
    x, y, z = v.T
    x[:] = np.interp(
        x, [-4.084, -3.22, -2.356, -1.42, -1.12, 0, 1.10, 1.86], [-0.648, -0.55, -0.429, -0.318, -0.26, 0, 0.235, 0.36]
    )
    y *= 0.206
    z[:] = 0.32 + (z - 1.83) * 0.176 + np.interp(x, [-0.648, -0.33, 0, 0.235, 0.36], [-0.052, 0, 0, 0.015, 0.043])
    tail = np.clip((-0.33 - x) / 0.13, 0, 1)
    neck = np.clip((x - 0.235) / 0.125, 0, 1)
    for b in list(skin):
        skin.remove(b)
    for body, w in (("chassis", 1 - tail - neck), ("tail", tail), ("head_yaw", neck)):
        idx = np.flatnonzero(w > 0)
        ET.SubElement(skin, "bone", body=body, vertid=numbers(idx), vertweight=numbers(w[idx]))


def limb(skin, v, d):
    name = skin.get("name").removesuffix("_hide")
    fore = name.endswith("fore")
    side = 1 if name.startswith("left") else -1
    for b in skin:
        body = b.get("body")
        if body == "trunk":
            body = "chassis"
        elif body.endswith(("manus", "pes")):
            body = name + "_foot"
        else:
            body += "_link"
        b.set("body", body)
    # The adult hide consists of transverse rings. Move their centres onto
    # the robot's neutral shoulder, elbow and ankle, preserving digit offsets.
    ankle = np.array([1.045, side * 0.585, 0.33] if fore else [-1.105, side * 0.545, 0.38])
    old_z = [0.33, 0.945, 1.61, 2.065] if fore else [0.38, 1.03, 2.026, 2.481]
    p, q, r = [d.body(name + s).xpos for s in ("_foot", "_lower_link", "_upper_link")]
    centres = np.array([p, q, r, [r[0] * 0.9, side * 0.085, 0.415 if fore else 0.445]])
    rings = v.reshape(-1, 28, 3)
    for ring in rings:
        centre = ring.mean(axis=0)
        if centre[2] < ankle[2]:
            ring[:] = p + (ring - ankle) * foot_scale(fore)
        else:
            target = np.array([np.interp(centre[2], old_z, c) for c in centres.T])
            radius = np.interp(centre[2], old_z, [0.17, 0.25, 0.25, 0.21])
            ring[:] = target + (ring - centre) * radius
    # Round off the muscle contour at each change of direction.
    mid = rings.mean(axis=1)
    k = np.exp(-0.5 * (np.arange(-8, 9) / 2.8) ** 2)
    for j in range(2):
        smoothed = np.convolve(np.pad(mid[:, j], 8, mode="edge"), k / k.sum(), "valid")
        delta = (smoothed - mid[:, j]) * np.clip((mid[:, 2] - 0.03) / 0.065, 0, 1)
        rings[:, :, j] += delta[:, None]


def surface(parent, original, scale):
    for geom in original.findall('geom[@class="integument"]'):
        attrs = dict(geom.attrib)
        del attrs["class"]
        for k in ("mesh", "material", "name"):
            if k in attrs:
                attrs[k] = "art_" + attrs[k]
        for k in ("size", "pos"):
            if k in attrs:
                attrs[k] = numbers(np.fromstring(attrs[k], sep=" ") * scale)
        name = geom.get("name")
        if name.endswith("_eye"):
            attrs["size"] = ".0108 .005 .0084"
        elif name.endswith("_pupil"):
            side = 1 if name.startswith("left") else -1
            attrs["size"] = ".0057 .0025 .0057"
            attrs["pos"] = numbers([0.068, 0.0737 * side, 0.0275])
            ET.SubElement(
                parent,
                "geom",
                type="sphere",
                pos=numbers([0.070, side * 0.0759, 0.0299]),
                size=".00146",
                rgba="1 .97 .9 1",
                mass="0",
                group="2",
            )
        ET.SubElement(parent, "geom", mass="0", group="2", **attrs)


def studio(root):
    for geom in root.find("worldbody").iter("geom"):
        if geom.get("name") != "floor":
            geom.set("group", "5")
    v = root.find("visual")
    v.find("global").attrib.update(offwidth="1440", offheight="810", fovy="35")
    v.find("headlight").attrib.update(ambient=".465 .465 .485", diffuse=".32 .30 .29", specular=".08 .08 .08")
    v.find("map").attrib.update(fogstart="2.28", fogend="5.1", shadowscale="1.1", shadowclip="2.3")
    v.find("rgba").attrib.update(fog=".72 .79 .78 1", haze=".72 .79 .78 1")
    ET.SubElement(v, "quality", shadowsize="3072", offsamples="4")
    root.find('.//texture[@name="sky"]').attrib.update(rgb1=".56 .67 .68", rgb2=".72 .79 .78")
    floor = root.find('.//texture[@name="floor_tex"]')
    floor.attrib = dict(name="floor_tex", type="2d", file="sand.png")
    root.find('.//material[@name="floor_mat"]').attrib.update(texrepeat=".65 .65", reflectance="0", specular="0")
    key, rim = root.findall("worldbody/light")
    key.attrib.update(dir="-.74 .63 -1", diffuse=".55 .50 .415", specular=".38 .32 .28")
    rim.attrib.update(dir=".32 -.7 -.55", diffuse=".60 .59 .51", specular=".4 .44 .45")


def sand():
    """Tileable grains and patches for a floor with visual cues for travel speed."""
    from io import BytesIO

    from PIL import Image

    rng = np.random.default_rng(125)
    size = 768
    field = np.zeros((size, size))
    a = np.arange(size) / size
    for n, amplitude in ((6, 2.8), (24, 2.0), (93, 1.8), (212, 2.0), (768, 6.0)):
        base = rng.normal(0, amplitude, (n, n))
        index = np.floor(a * n).astype(int)
        nxt = (index + 1) % n
        u = a * n - index
        x = base[:, index] * (1 - u) + base[:, nxt] * u
        field += x[index, :] * (1 - u[:, None]) + x[nxt, :] * u[:, None]
    field -= rng.exponential(9, field.shape) * (rng.random(field.shape) < 0.09)
    pixels = np.clip(np.array([154, 155, 146]) + field[:, :, None], 0, 255).astype(np.uint8)
    png = BytesIO()
    Image.fromarray(pixels).save(png, format="PNG")
    return png.getvalue()


def costume():
    root = ET.fromstring(expressive_xml(NOMINAL, MOVES["notice"][0]))
    base = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    d = mj.MjData(base)
    mj.mj_forward(base, d)
    studio(root)
    adult = ET.fromstring(source(XML))
    asset = root.find("asset")
    for n in adult.find("asset"):
        name = n.get("name")
        if name is None:
            continue
        if n.tag == "skin":
            verts = np.fromstring(n.get("vertex"), sep=" ").reshape(-1, 3)
            if name == "axial_hide":
                axial(n, verts)
            else:
                limb(n, verts, d)
            for bone in n:
                body = d.body(bone.get("body"))
                bone.attrib.update(bindpos=numbers(body.xpos), bindquat=numbers(body.xquat))
            n.attrib.update(material="art_skin_hide", vertex=numbers(verts))
        elif n.tag == "mesh":
            scale = foot_scale(name.startswith("fore")) if name.endswith("ungual") else HEAD
            if name == "solid_frill":
                scale = np.array([0.185, 0.198, 0.222])
            n.set("scale", numbers(scale))
        elif n.tag == "material":
            if n.get("texture"):
                n.set("texture", "art_" + n.get("texture"))
            palette = {
                "horn": ".86 .74 .54 1",
                "iris": ".77 .39 .10 1",
                "pupil": ".035 .022 .012 1",
                "skin_hide": ".77 .965 .96 1",
                "frill": "1 .65 .46 1",
                "shoulder_skin": ".39 .366 .26 1",
            }
            if name in palette:
                n.set("rgba", palette[name])
        n.set("name", "art_" + name)
        asset.append(n)

    def body(name):
        return root.find(f'.//body[@name="{name}"]')

    for original, target in [("skull", "head_yaw"), ("dentary", "jaw")]:
        frame = ET.SubElement(body(target), "frame", euler="0 6 0")
        surface(frame, adult.find(f'.//body[@name="{original}"]'), HEAD)
    for side, sign in [("left", 1), ("right", -1)]:
        # The moving lid sweeps across the iris about its own simulated hinge.
        ET.SubElement(
            body(side + "_lid"),
            "geom",
            name="art_" + side + "_lid",
            type="ellipsoid",
            pos=numbers([0.0021, sign * 0.012, 0.0133]),
            size=".013 .004 .0101",
            euler=f"{sign * 42} 0 0",
            group="2",
            mass="0",
            material="art_shoulder_skin",
        )
        for end, foot in [("fore", "manus"), ("hind", "pes")]:
            name = side + "_" + end
            original = adult.find(f'.//body[@name="{name}_{foot}"]/frame')
            frame = ET.SubElement(body(name + "_foot"), "frame", euler=original.get("euler"))
            surface(frame, original, foot_scale(end == "fore"))
    m = mj.MjModel.from_xml_string(
        ET.tostring(root, encoding="unicode"), assets={"adult_hide.png": source("adult_hide.png"), "sand.png": sand()}
    )
    if m.nq != base.nq or not np.allclose(m.body_mass, base.body_mass):
        raise ValueError("The outer surface should be passive")
    return m

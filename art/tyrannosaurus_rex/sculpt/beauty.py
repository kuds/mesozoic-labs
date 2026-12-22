"""Photographic renders of the life-size animal: a skin material, daylight, ground and a camera."""

import bpy
import numpy as np
from mathutils import Vector

#: The sun's height and direction in degrees: 0 is ahead of the animal, 90 to its left.
SUN = (34, 22)
#: The ground and plants are laid out at about a quarter of life size and enlarged when they are placed.
LIFE = 4.2


def stage_collection():
    """Everything in the picture besides the animal."""
    made = bpy.data.collections.get("Stage")
    if made is None:
        made = bpy.data.collections.new("Stage")
        bpy.context.scene.collection.children.link(made)
    return made


def daylight(size=(1920, 1080), samples=128):
    """Light the open scene with a physical sky and set Cycles up for photographs."""
    s = bpy.context.scene
    s.render.engine, s.cycles.device = "CYCLES", "CPU"
    s.cycles.samples, s.cycles.use_denoising = samples, True
    s.cycles.max_bounces, s.cycles.diffuse_bounces, s.cycles.glossy_bounces = 6, 3, 2
    s.render.resolution_x, s.render.resolution_y = size
    s.view_settings.view_transform = "AgX"
    s.view_settings.look = "AgX - Medium High Contrast"
    height, direction = np.deg2rad(SUN)
    world = bpy.data.worlds.new("sky")
    s.world = world
    nodes, links = world.node_tree.nodes, world.node_tree.links
    sky = nodes.new("ShaderNodeTexSky")
    sky.sun_disc = False
    sky.sun_elevation, sky.sun_rotation = height, direction
    pale = nodes.new("ShaderNodeHueSaturation")  # Haze takes the blue out of the shadows.
    pale.inputs["Saturation"].default_value = 0.5
    links.new(sky.outputs[0], pale.inputs["Color"])
    links.new(pale.outputs[0], nodes["Background"].inputs[0])
    nodes["Background"].inputs[1].default_value = 0.14
    lamp = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    lamp.data.energy, lamp.data.angle, lamp.data.color = 4.2, np.deg2rad(5.0), (1.0, 0.89, 0.74)
    toward = Vector((np.cos(direction) * np.cos(height), np.sin(direction) * np.cos(height), np.sin(height)))
    lamp.rotation_euler = toward.to_track_quat("Z", "Y").to_euler()
    stage_collection().objects.link(lamp)


def picture(path, space="sRGB"):
    """Load an image file and keep it inside the .blend."""
    image = bpy.data.images.load(str(path), check_existing=True)
    image.colorspace_settings.name = space
    data = path.read_bytes()
    image.filepath_raw = f"//textures/{path.name}"  # Where Blender puts it if someone unpacks it.
    image.pack(data=data, data_len=len(data))
    image.filepath_raw = ""  # The .blend holds the pixels, so forget where they came from.
    return image


def texture_node(material, image, spot, name=None):
    node = material.node_tree.nodes.new("ShaderNodeTexImage")
    node.image, node.location = image, spot
    if name:
        node.name = node.label = name
    return node


def skin_material(name, color, relief, depth):
    """Scaly skin. relief is a gray image where black to white spans depth in meters."""
    m = bpy.data.materials.new(name)
    nodes, links = m.node_tree.nodes, m.node_tree.links
    shader = nodes["Principled BSDF"]
    base, height = texture_node(m, color, (-700, 300)), texture_node(m, relief, (-700, -100))
    height.interpolation = "Cubic"
    links.new(base.outputs[0], shader.inputs["Base Color"])
    bump = nodes.new("ShaderNodeBump")
    bump.location = (-300, -250)
    bump.inputs["Strength"].default_value = 1.0
    bump.inputs["Distance"].default_value = depth
    links.new(height.outputs[0], bump.inputs["Height"])
    links.new(bump.outputs[0], shader.inputs["Normal"])
    # Worn, raised skin is a little shinier than the grooves.
    rough = nodes.new("ShaderNodeMapRange")
    rough.location = (-300, 50)
    rough.inputs["To Min"].default_value, rough.inputs["To Max"].default_value = 0.92, 0.55
    links.new(height.outputs[0], rough.inputs["Value"])
    links.new(rough.outputs[0], shader.inputs["Roughness"])
    shader.inputs["Specular IOR Level"].default_value = 0.40
    shader.inputs["Subsurface Weight"].default_value = 0.08
    shader.inputs["Subsurface Radius"].default_value = (0.004, 0.0018, 0.001)
    shader.inputs["Subsurface Scale"].default_value = 1.0
    return m


def pictured_material(name, image, rough, coat=0.0):
    """A plain textured surface. coat adds a clear, wet layer."""
    m = bpy.data.materials.new(name)
    shader = m.node_tree.nodes["Principled BSDF"]
    m.node_tree.links.new(texture_node(m, image, (-400, 300)).outputs[0], shader.inputs["Base Color"])
    shader.inputs["Roughness"].default_value = rough
    shader.inputs["Coat Weight"].default_value = coat
    if coat:
        shader.inputs["Specular IOR Level"].default_value = 0.0  # Only the wet layer mirrors the sky.
    shader.inputs["Coat Roughness"].default_value = 0.01
    return m


HAZE = (0.56, 0.62, 0.66)


def hazy(material, thickness=176.0, clear_to=25.0):
    """Fade a surface into the air with distance in meters. The animal stands closer than clear_to."""
    nodes, links = material.node_tree.nodes, material.node_tree.links
    out = nodes["Material Output"]
    surface = out.inputs["Surface"].links[0].from_socket
    camera, fade = nodes.new("ShaderNodeCameraData"), nodes.new("ShaderNodeMath")
    air, both = nodes.new("ShaderNodeEmission"), nodes.new("ShaderNodeMixShader")
    curve = nodes.new("ShaderNodeMath")
    fade.operation = "MULTIPLY_ADD"
    fade.inputs[1].default_value, fade.inputs[2].default_value, fade.use_clamp = (
        -1 / thickness,
        clear_to / thickness,
        False,
    )
    clear = nodes.new("ShaderNodeMath")
    clear.operation, clear.inputs[1].default_value = "MINIMUM", 0.0
    curve.operation = "EXPONENT"
    air.inputs[0].default_value, air.inputs[1].default_value = (*HAZE, 1), 0.62
    links.new(camera.outputs["View Distance"], fade.inputs[0])
    links.new(fade.outputs[0], clear.inputs[0])
    links.new(clear.outputs[0], curve.inputs[0])
    links.new(curve.outputs[0], both.inputs[0])
    links.new(air.outputs[0], both.inputs[1])
    links.new(surface, both.inputs[2])
    links.new(both.outputs[0], out.inputs["Surface"])
    return material


def noisy_material(name, dark, light, scale, rough=0.95, bump=0.01, stretch=(1, 1, 1), detail=8):
    """Two colors mixed by noise in object space, with matching bumps."""
    m = bpy.data.materials.new(name)
    nodes, links = m.node_tree.nodes, m.node_tree.links
    shader = nodes["Principled BSDF"]
    where, place = nodes.new("ShaderNodeTexCoord"), nodes.new("ShaderNodeMapping")
    place.inputs["Scale"].default_value = stretch
    links.new(where.outputs["Object"], place.inputs[0])
    total = None
    for size in (scale, scale * 5.3, scale * 0.13):
        n = nodes.new("ShaderNodeTexNoise")
        n.inputs["Scale"].default_value, n.inputs["Detail"].default_value = size, detail
        n.inputs["Roughness"].default_value = 0.65
        links.new(place.outputs[0], n.inputs["Vector"])
        if total is None:
            total = n.outputs[0]
            continue
        mixed = nodes.new("ShaderNodeMath")
        mixed.operation = "MULTIPLY_ADD"
        mixed.inputs[1].default_value, mixed.inputs[2].default_value = 0.6, 0
        links.new(n.outputs[0], mixed.inputs[0])
        links.new(total, mixed.inputs[2])
        total = mixed.outputs[0]
    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color, ramp.color_ramp.elements[1].color = (*dark, 1), (*light, 1)
    span = nodes.new("ShaderNodeMath")  # The ramp reads 0 to 1.
    span.operation, span.inputs[1].default_value = "MULTIPLY", 0.5
    ramp.color_ramp.elements[0].position, ramp.color_ramp.elements[1].position = 0.44, 0.66
    links.new(total, span.inputs[0])
    links.new(span.outputs[0], ramp.inputs[0])
    links.new(ramp.outputs[0], shader.inputs["Base Color"])
    shader.inputs["Roughness"].default_value = rough
    shader.inputs["Specular IOR Level"].default_value = 0.25
    raised = nodes.new("ShaderNodeBump")
    raised.inputs["Distance"].default_value = bump * LIFE
    links.new(total, raised.inputs["Height"])
    links.new(raised.outputs[0], shader.inputs["Normal"])
    return m


def _mesh(name, vertices, faces, material, smooth=True):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(np.asarray(vertices, float).tolist(), [], [list(map(int, f)) for f in faces])
    if smooth:
        mesh.shade_smooth()
    mesh.materials.append(material)
    return mesh


def _put(mesh, place, size, turn=0.0, lean=(0, 0)):
    obj = bpy.data.objects.new(mesh.name, mesh)
    obj.location, obj.scale, obj.rotation_euler = np.multiply(place, LIFE), (size * LIFE,) * 3, (*lean, turn)
    stage_collection().objects.link(obj)


def lie_of_land(x, y):
    """Ground height: flat where the animal walks, rolling farther out."""
    far = np.clip((np.abs(y) - 1.6) / 12, 0, 1) ** 1.5
    return far * (0.5 * np.sin(x * 0.21 + 1) * np.cos(y * 0.17) + 0.22 * np.sin(x * 0.53 + y * 0.41) + 0.35)


def _fern(rng, material):
    """Fronds arching out from the middle, each a tapering row of leaflets. About 1 m across before scaling."""
    v, f = [], []
    for frond in range(rng.integers(9, 14)):
        turn, rise, length = 2.4 * frond + rng.normal(0, 0.2), rng.uniform(0.35, 0.8), rng.uniform(0.38, 0.55)
        out, side = np.array([np.cos(turn), np.sin(turn), 0]), np.array([-np.sin(turn), np.cos(turn), 0])
        t = np.linspace(0.08, 1, 26)
        spine = (
            out * (length * t)[:, None]
            + np.array([0, 0, 1]) * (length * (1.5 * rise * t - 1.35 * rise * t**2.3))[:, None]
        )
        for k in range(25):
            reach = 0.30 * length * np.sin(np.pi * t[k] ** 0.7) ** 0.8 + 0.006
            wide = 0.42 * length / 25
            along = (spine[k + 1] - spine[k]) / np.linalg.norm(spine[k + 1] - spine[k])
            for sign in (1, -1):
                tip = spine[k] + sign * side * reach + along * 0.35 * reach - np.array([0, 0, 0.16 * reach])
                middle = (spine[k] + tip) / 2 + np.array([0, 0, 0.04 * reach])
                n = len(v)
                v += [
                    spine[k] - along * wide * 0.6,
                    middle - along * wide,
                    tip,
                    middle + along * wide,
                    spine[k] + along * wide * 0.6,
                ]
                f.append((n, n + 1, n + 2, n + 3, n + 4))
    return _mesh("fern", v, f, material, smooth=False)


def _trunk(rng, material):
    """A conifer trunk flaring into its roots, 1 m wide and taller than any picture."""
    around, z = 40, np.concatenate([np.linspace(-0.4, 3, 14), np.linspace(4, 40, 10)])
    turn = np.linspace(0, 2 * np.pi, around, endpoint=False)
    lobes = sum(rng.uniform(0.02, 0.07) * np.cos(k * turn + rng.uniform(0, 6)) for k in (3, 5, 7, 11))
    v = []
    for h in z:
        flare = 0.5 * (1 - 0.012 * max(h, 0)) + 0.42 * np.exp(-max(h + 0.4, 0) / 0.8)
        r = flare * (1 + lobes * (1 + 2.0 * np.exp(-max(h, 0) / 1.2)))
        v += np.column_stack([r * np.cos(turn), r * np.sin(turn), np.full(around, h)]).tolist()
    f = [
        (i * around + j, i * around + (j + 1) % around, (i + 1) * around + (j + 1) % around, (i + 1) * around + j)
        for i in range(len(z) - 1) for j in range(around)
    ]  # fmt: skip
    return _mesh("trunk", v, f, material)


def _stone(rng, material):
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3, radius=1)
    ball = bpy.context.object
    c = np.array([v.co for v in ball.data.vertices])
    f = [tuple(p.vertices) for p in ball.data.polygons]
    bpy.data.objects.remove(ball)
    c = c * (1 + 0.11 * np.sin(c @ rng.normal(size=(3, 3)) * 2.2).sum(1, keepdims=True))
    return _mesh("stone", c * rng.uniform([0.8, 0.6, 0.35], [1.2, 1.0, 0.6]), f, material)


def ground(seed=3):
    """Bare earth at the edge of a conifer wood, with the ground at height 0 where the animal walks."""
    rng = np.random.default_rng(seed)
    earth = hazy(noisy_material("earth", (0.115, 0.075, 0.045), (0.36, 0.265, 0.175), 9, bump=0.010, detail=12))
    n = 420
    g = np.sign(np.linspace(-1, 1, n)) * np.abs(np.linspace(-1, 1, n)) ** 2.6 * 90
    x, y = (a.ravel() for a in np.meshgrid(g, g, indexing="ij"))
    rough = (
        0.004
        * np.sin(17 * x + 3 * np.sin(5 * y))
        * np.sin(13 * y + 2 * np.sin(7 * x))
        * np.clip(np.hypot(x, y) / 1.5, 0, 1)
    )
    i = np.arange((n - 1) * n).reshape(n - 1, n)[:, :-1].ravel()
    _put(
        _mesh(
            "ground",
            np.column_stack([x, y, lie_of_land(x, y) - 0.001 + rough]),
            np.column_stack([i, i + n, i + n + 1, i + 1]),
            earth,
        ),
        (0, 0, 0),
        1,
    )

    stones = [
        _stone(rng, hazy(noisy_material(f"stone{k}", (0.10, 0.085, 0.07), (0.33, 0.29, 0.24), 3, 0.85)))
        for k in range(5)
    ]
    greens = [
        ((0.022, 0.045, 0.010), (0.10, 0.17, 0.035)),
        ((0.03, 0.05, 0.012), (0.16, 0.19, 0.05)),
        ((0.09, 0.055, 0.02), (0.26, 0.17, 0.07)),
    ]
    ferns = []
    for dark, light in greens:
        leaf = hazy(noisy_material("leaf", dark, light, 4, 0.55, 0.0))
        ferns += [_fern(rng, leaf) for _ in range(3)]
    bark = hazy(noisy_material("bark", (0.045, 0.028, 0.018), (0.23, 0.145, 0.095), 5, bump=0.05, stretch=(1, 1, 0.13)))
    trunks = [_trunk(rng, bark) for _ in range(4)]

    # Lines of misty woodland close off the view.
    leaves = hazy(noisy_material("canopy", (0.012, 0.022, 0.010), (0.05, 0.075, 0.03), 0.6, 0.9, 0.3), 252.0)
    turn = np.linspace(0, 2 * np.pi, 3000, endpoint=False)
    for distance, height in ((62, 22), (84, 40), (112, 70)):
        crown = sum(
            np.abs(np.sin(turn * k + rng.uniform(0, 6))) * a
            for k, a in ((9, 0.25), (31, 0.18), (97, 0.2), (263, 0.17), (611, 0.1))
        )
        top = height * (0.55 + 0.6 * crown)
        ring = np.column_stack([np.cos(turn), np.sin(turn)]) * distance
        v = np.vstack([np.column_stack([ring, np.full(3000, -3.0)]), np.column_stack([ring, top])])
        k = np.arange(3000)
        _put(
            _mesh(
                "woodland",
                v,
                np.column_stack([k, (k + 1) % 3000, (k + 1) % 3000 + 3000, k + 3000]),
                leaves,
                smooth=False,
            ),
            (0, 0, 0),
            1,
        )

    def spots(count, near, far, power=1.0):
        r, a = near + (far - near) * rng.random(count) ** power, rng.uniform(0, 2 * np.pi, count)
        return r * np.cos(a), r * np.sin(a)

    # Fallen needles and twigs.
    litter = hazy(noisy_material("litter", (0.05, 0.028, 0.014), (0.24, 0.15, 0.075), 40, 0.9, 0.0))
    sprays = []
    for _ in range(4):
        v, f = [], []
        for _ in range(150):
            at, a, size = rng.normal(0, 0.45, 2), rng.uniform(0, np.pi), rng.uniform(0.08, 0.30)
            along, side = size * np.array([np.cos(a), np.sin(a)]), 0.0035 * np.array([-np.sin(a), np.cos(a)])
            low, high = rng.uniform(0.0, 0.03, 2)
            n = len(v)
            v += [
                (*(at - along - side), low),
                (*(at + along - side), high),
                (*(at + along + side), high),
                (*(at - along + side), low),
            ]
            f.append((n, n + 1, n + 2, n + 3))
        sprays.append(_mesh("litter", v, f, litter, smooth=False))
    for x, y in zip(*spots(5000, 0.0, 18, 0.9)):
        _put(sprays[rng.integers(4)], (x, y, lie_of_land(x, y) + 0.001), rng.uniform(0.05, 0.10), rng.uniform(0, 6.3))
    for x, y in zip(*spots(2600, 0.35, 16, 1.7)):
        size = float(np.clip(rng.lognormal(-5.2, 0.8), 0.0015, 0.06))
        _put(stones[rng.integers(5)], (x, y, lie_of_land(x, y)), size, rng.uniform(0, 6.3))
    for x, y in zip(*spots(3600, 1.4, 40, 1.05)):
        # Ferns keep off the open strip the animal walks along.
        if abs(y) < 1.0 + 0.3 * np.sin(1.3 * x) or rng.random() > 0.3 + 0.7 * (
            np.sin(0.7 * x) * np.sin(0.9 * y + 1) > -0.1
        ):
            continue
        kind = rng.choice(9, p=[0.18] * 3 + [0.12] * 3 + [0.0333] * 2 + [0.0334])
        _put(
            ferns[kind],
            (x, y, lie_of_land(x, y) - 0.005),
            rng.uniform(0.18, 0.42),
            rng.uniform(0, 6.3),
            rng.normal(0, 0.1, 2),
        )
    toward_sun = np.array([np.cos(np.deg2rad(SUN[1])), np.sin(np.deg2rad(SUN[1]))])
    for x, y in zip(*spots(520, 9, 95, 0.8)):
        # No trunk stands between the sun and the animal.
        shades = toward_sun @ (x, y) > 0 and abs(toward_sun @ (-y, x)) < 4.5
        if abs(y) > 5 and not shades:
            _put(
                trunks[rng.integers(4)],
                (x, y, lie_of_land(x, y) - 0.05),
                rng.uniform(0.28, 0.7),
                rng.uniform(0, 6.3),
                rng.normal(0, 0.015, 2),
            )


def follow(armature, body):
    """A point that travels with a bone over the ground. Cameras on it keep the walking animal in view."""
    anchor = bpy.data.objects.new("camera_anchor", None)
    anchor.empty_display_size = 0.4
    track = anchor.constraints.new("COPY_LOCATION")
    track.target, track.subtarget, track.use_z = armature, body, False
    stage_collection().objects.link(anchor)
    return anchor


def add_camera(name, anchor):
    """A camera that travels with the anchor. It becomes the one that renders."""
    camera = bpy.data.objects.new(name, bpy.data.cameras.new(name))
    camera.parent = anchor
    stage_collection().objects.link(camera)
    bpy.context.scene.camera = camera
    return camera


def aim(target, distance, azimuth, elevation, lens, blur=None):
    """Place the scene's camera around a point given in meters. Azimuth 0 looks at the animal's face, 90 at its left side.

    blur is the f-stop, focused on the point. None keeps everything sharp.
    """
    camera = bpy.context.scene.camera
    camera.data.lens, camera.data.sensor_width = lens, 36
    a, e = np.deg2rad(azimuth), np.deg2rad(elevation)
    away = Vector((np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e))) * distance
    camera.location = Vector(target) + away
    camera.rotation_euler = (-away).to_track_quat("-Z", "Y").to_euler()
    camera.data.dof.use_dof = blur is not None
    if blur:
        camera.data.dof.aperture_fstop, camera.data.dof.focus_distance = blur, distance

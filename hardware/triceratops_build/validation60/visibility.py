"""Line-of-sight screen for a chassis-fixed OAK-D Lite on the repacked 60 cm build."""

import itertools
import xml.etree.ElementTree as ET
from collections import Counter

import mujoco as mj
import numpy as np

if __package__:
    from .expression import MOVES, NOMINAL, Performance, measure
    from .layout import MODEL, repack
else:
    from expression import MOVES, NOMINAL, Performance, measure
    from layout import MODEL, repack


def optical_model(move):
    root = ET.parse(MODEL).getroot()
    repack(root)
    if move:
        # A candidate mounting envelope only. Positive X forward and Z up.
        root.find('.//geom[@name="oak_d_lite"]').set("pos", ".366 0 -.095")
        root.find('.//camera[@name="oak_d_lite_rgb"]').set("pos", ".382 0 -.095")
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    # Remove the floor, self, unrouted USB cable and translucent or hidden proxies from the optical test.
    for i in range(m.ngeom):
        g = m.geom(i)
        m.geom_group[i] = int(
            g.rgba[3] == 1
            and g.name not in {"floor", "oak_d_lite", "oak_d_usb_c_lock_cable"}
            and not g.name.endswith(("_collision", "_contact"))
        )
    return m


def trajectory(name):
    """Retain the actual free-base motion and joint angles at 20 Hz, including start and stop."""
    frames = []
    result, _ = measure(NOMINAL, name, frames=frames)
    if result["fell"]:
        raise RuntimeError(f"Cannot assess a full motion after a fall in {name}")
    gait, _ = MOVES[name]
    source = Performance(name).model(NOMINAL, gait)
    step = round(0.05 / NOMINAL.dt)
    print(f"{name}: requested yaw {gait.yaw:.3f} rad/s, sway {gait.sway * 1000:.0f} mm")
    return source, np.asarray(frames[::step])


def poses(m, motion):
    if motion is None:
        for pitch, yaw in itertools.product(range(-10, 15, 2), np.linspace(-23, 23, 9)):
            q = m.qpos0.copy()
            q[m.joint("neck_pitch").qposadr[0]] = np.deg2rad(pitch)
            q[m.joint("neck_yaw").qposadr[0]] = np.deg2rad(yaw)
            yield q, pitch == yaw == 0
        return

    # The extra jaw and eyelid inertia proxies shift leg indices. Match all optical joints by name.
    source, frames = motion
    indices = np.empty(m.nq, dtype=int)
    for j, start in enumerate(m.jnt_qposadr):
        stop = m.jnt_qposadr[j + 1] if j + 1 < m.njnt else m.nq
        src = source.joint(m.joint(j).name)
        if src.type[0] != m.jnt_type[j]:
            raise ValueError(f"Joint type changed for {src.name}")
        indices[start:stop] = src.qposadr[0] + np.arange(stop - start)
    for frame in frames:
        yield frame[indices], False


def screen(move, motion=None):
    m = optical_model(move)
    d = mj.MjData(m)
    box = m.geom("oak_d_lite").id
    camera = m.camera("oak_d_lite_rgb").id
    groups = np.array([0, 1, 0, 0, 0, 0], dtype=np.uint8)
    half = np.tan(np.deg2rad(m.cam_fovy[camera] / 2))
    x, y = np.meshgrid(np.linspace(-4 / 3, 4 / 3, 60), np.linspace(-1, 1, 45))
    # Last ray is the exact optical axis, separate from the 60 x 45 image sample.
    rays = np.vstack([np.column_stack([half * x.ravel(), half * y.ravel(), -np.ones(x.size)]), [0.0, 0.0, -1.0]])
    rays /= np.linalg.norm(rays, axis=1)[:, None]
    ids = np.empty(len(rays), dtype=np.int32)
    dist = np.empty(len(rays))
    samples = []
    nearest = (np.inf, "")
    axes = Counter()
    moving_leg = np.zeros(m.ngeom, dtype=bool)
    for i in range(m.ngeom):
        body = m.body(m.geom_bodyid[i]).name
        moving_leg[i] = body.startswith(("left_fore_", "right_fore_", "left_hind_", "right_hind_"))
    # Aligned boxes on a common body have an exact distance in that frame. The
    # generic world-space query can return zero for parallel faces after a turn.
    same_axes = (m.geom_bodyid == m.geom_bodyid[box]) & (m.geom_type == mj.mjtGeom.mjGEOM_BOX)
    same_axes &= np.all(m.geom_quat == [1.0, 0.0, 0.0, 0.0], axis=1)
    if not same_axes[box]:
        raise ValueError("Expected an axis-aligned camera case")
    separation = np.abs(m.geom_pos - m.geom_pos[box]) - m.geom_size - m.geom_size[box]
    fixed_gaps = np.linalg.norm(np.maximum(0, separation), axis=1)
    leg_hits = []
    contacts = set()
    for q, neutral in poses(m, motion):
        d.qpos[:] = q
        mj.mj_forward(m, d)
        rot = d.cam_xmat[camera].reshape(3, 3)
        # The baseline camera is 0.6 mm inside the opaque box. Start rays 1 mm further forward.
        origin = d.cam_xpos[camera] - rot[:, 2] * (0 if move else 0.001)
        mj.mj_multiRay(m, d, origin, (rays @ rot.T).ravel(), groups, 1, -1, ids, dist, None, len(ids), 1.2)
        blocked = int(np.sum(ids[:-1] >= 0))
        samples.append(blocked)
        centre = m.geom(ids[-1]).name if ids[-1] >= 0 else "clear"
        axes[centre] += 1
        visible_ids = ids[:-1][ids[:-1] >= 0]
        leg_hits.append(int(moving_leg[visible_ids].sum()))
        if neutral:
            hits = Counter(m.geom(i).name for i in ids[:-1] if i >= 0)
            print(f"Neutral: {blocked}/{x.size} blocked ({blocked / x.size:.1%}), {dict(hits)}")
            print("Centre:", centre, f"at {dist[-1] * 1000:.1f} mm" if ids[-1] >= 0 else "")
            print(
                "ToF ranges in mm",
                [round(1000 * d.sensor(f"{side}_tof_distance").data[0].item(), 1) for side in ("left", "right")],
            )
        # Proximity query only. A 40 mm search includes both nearest neighbours.
        for i in np.flatnonzero(m.geom_group):
            gap = fixed_gaps[i] if same_axes[i] else mj.mj_geomDistance(m, d, box, i, 0.04, None)
            if gap >= 0.04:
                continue
            nearest = min(nearest, (gap, m.geom(i).name))
            if gap <= 0:
                contacts.add(m.geom(i).name)
    print(
        f"{len(samples)} poses: {min(samples) / x.size:.1%} to {max(samples) / x.size:.1%} blocked. Centre: {dict(axes)}"
    )
    print(f"Closest opaque part to camera box: {nearest[1]} at {nearest[0] * 1000:.2f} mm")
    print(f"Maximum rays blocked by moving legs: {max(leg_hits)}. Housing contacts: {sorted(contacts)}")


if __name__ == "__main__":
    print("Repacked, existing optics")
    screen(False)
    print("Repacked, proposed optics")
    screen(True)

    for name in ("notice", "amble", "follow", "purposeful"):
        motion = trajectory(name)
        for move in (False, True):
            print("Proposed optics" if move else "Existing optics")
            screen(move, motion)

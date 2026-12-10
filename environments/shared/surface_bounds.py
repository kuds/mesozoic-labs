"""World-space bounds of rigid MuJoCo surfaces for model measurements."""

import mujoco
import numpy as np


def mesh_points(model, data, geom_id):
    """World-space vertices of one rigid mesh instance."""
    mesh = model.geom_dataid[geom_id]
    start = model.mesh_vertadr[mesh]
    vertices = model.mesh_vert[start : start + model.mesh_vertnum[mesh]]
    return vertices @ data.geom_xmat[geom_id].reshape(3, 3).T + data.geom_xpos[geom_id]


def skin_bounds(model, data, geom_id):
    """World-aligned bounds from actual mesh vertices or analytical primitive extents."""
    rotation = data.geom_xmat[geom_id].reshape(3, 3)
    center = data.geom_xpos[geom_id]
    kind = model.geom_type[geom_id]
    size = model.geom_size[geom_id]
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
        points = mesh_points(model, data, geom_id)
        return np.array([points.min(axis=0), points.max(axis=0)])
    if kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
        extent = np.linalg.norm(rotation * size, axis=1)
    elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
        extent = size[0] + np.abs(rotation[:, 2]) * size[1]
    elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        extent = np.full(3, size[0])
    else:
        raise ValueError(f"Unsupported surface for {model.geom(geom_id).name}: {kind}")
    return np.array([center - extent, center + extent])

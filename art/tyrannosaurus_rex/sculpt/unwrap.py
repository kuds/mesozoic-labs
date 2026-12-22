"""Lay the charts out flat with Blender and pack them into one image."""

import bpy
import numpy as np


def make_mesh(name, v, f, collection=None):
    """A Blender mesh from vertices in metres."""
    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(v))
    mesh.vertices.foreach_set("co", v.astype(np.float32).ravel())
    mesh.loops.add(3 * len(f))
    mesh.loops.foreach_set("vertex_index", f.astype(np.int32).ravel())
    mesh.polygons.add(len(f))
    mesh.polygons.foreach_set("loop_start", np.arange(0, 3 * len(f), 3, dtype=np.int32))
    mesh.update(calc_edges=True)
    mesh.shade_smooth()
    obj = bpy.data.objects.new(name, mesh)
    (collection or bpy.context.scene.collection).objects.link(obj)
    return obj


def unwrap(v, f, label, density=None, margin=0.002):
    """Return per-corner UVs, shape (faces, 3, 2), for a surface in metres. density gives some triangles more texture than others."""
    obj = make_mesh("unwrap", v, f)
    mesh = obj.data
    edges = np.empty(2 * len(mesh.edges), np.int32)
    mesh.edges.foreach_get("vertices", edges)
    loop_edge = np.empty(len(mesh.loops), np.int32)
    mesh.loops.foreach_get("edge_index", loop_edge)
    low, high = np.full(len(mesh.edges), 10**9), np.full(len(mesh.edges), -1)
    np.minimum.at(low, loop_edge, np.repeat(label, 3))
    np.maximum.at(high, loop_edge, np.repeat(label, 3))
    mesh.edges.foreach_set("use_seam", low != high)
    mesh.uv_layers.new(name="UVMap")
    bpy.ops.object.select_all(action="DESELECT")  # Edit Mode would unwrap any other selected mesh too.
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.unwrap(method="MINIMUM_STRETCH", iterations=12, margin=margin)
    bpy.ops.uv.select_all(action="SELECT")
    bpy.ops.uv.average_islands_scale()
    if density is not None:
        bpy.ops.object.mode_set(mode="OBJECT")
        layer = mesh.uv_layers["UVMap"].uv
        uv = np.empty(2 * len(mesh.loops), np.float32)
        layer.foreach_get("vector", uv)
        layer.foreach_set("vector", uv * np.repeat(density, 6).astype(np.float32))
        bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.uv.pack_islands(margin=margin, rotate=True, scale=True)
    bpy.ops.object.mode_set(mode="OBJECT")
    uv = np.empty(2 * len(mesh.loops), np.float32)
    mesh.uv_layers["UVMap"].uv.foreach_get("vector", uv)
    bpy.data.objects.remove(obj)
    uv = uv.reshape(-1, 3, 2)
    e = uv[:, 1:] - uv[:, :1]
    covered = np.abs(e[:, 0, 0] * e[:, 1, 1] - e[:, 0, 1] * e[:, 1, 0]).sum() / 2
    if covered < 0.4:
        raise RuntimeError(f"The charts fill only {covered:.0%} of the image")
    return uv

"""Continuous closest points on the native collision hulls, in metres."""

from itertools import product

import mujoco as mj
import numpy as np
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation
from trimesh.triangles import closest_point


def triangles(model, geom):
    """Get the compiled convex collision triangles, in the geom frame."""
    kind = model.geom_type[geom]
    if kind == mj.mjtGeom.mjGEOM_BOX:
        vertices = np.array(list(product((-1, 1), repeat=3))) * model.geom_size[geom]
        return vertices[ConvexHull(vertices).simplices]
    if kind != mj.mjtGeom.mjGEOM_MESH:
        raise ValueError("Expected a box or mesh collider")
    mid = model.geom_dataid[geom]
    start = model.mesh_vertadr[mid]
    vertices = model.mesh_vert[start:start + model.mesh_vertnum[mid]].astype(float)
    i = model.mesh_graphadr[mid]
    if i < 0:
        return vertices[ConvexHull(vertices).simplices]
    # MuJoCo 3.3 mesh_graph holds two counts, vertex offsets, vertex ids,
    # adjacency with one sentinel per vertex, then original vertex ids per face.
    nv, nf = model.mesh_graph[i:i + 2]
    offset = i + 2 + 3 * nv + 3 * nf
    faces = model.mesh_graph[offset:offset + 3 * nf].reshape(-1, 3)
    if len(faces) != nf or np.min(faces) < 0 or np.max(faces) >= len(vertices):
        raise ValueError("Unexpected compiled mesh hull")
    return vertices[faces]


class Surface:
    """An exact point-to-triangle query with a bounding sphere per triangle."""

    def __init__(self, faces, normals=None):
        self.faces = faces
        self.normals = normals
        centers = faces.mean(axis=1)
        self.tree = cKDTree(centers)
        self.radii = np.linalg.norm(faces - centers[:, None], axis=2).max(axis=1)
        self.radius = self.radii.max()

    def closest(self, point):
        # A centroid on the surface gives an upper bound. For a convex pad,
        # its support plane cuts this search sphere down to a much smaller cap.
        upper, i = self.tree.query(point)
        center, radius = point, upper
        if self.normals is not None:
            normal = self.normals[i]
            h = max(0.0, (point - self.tree.data[i]) @ normal - 1e-8)
            center = point - h * normal
            radius = np.sqrt(max(0.0, upper**2 - h**2))
        ids = np.asarray(self.tree.query_ball_point(center, radius + self.radius + 1e-9), dtype=int)
        lb = np.linalg.norm(self.tree.data[ids] - center, axis=1) - self.radii[ids]
        ids = ids[lb <= radius + 1e-9]
        # Use millimetres so the geometric epsilons in trimesh also work on small facets.
        points = closest_point(self.faces[ids] * 1000, np.broadcast_to(point * 1000, (len(ids), 3))) / 1000
        dist = np.linalg.norm(points - point, axis=1)
        j = dist.argmin()
        return points[j], dist[j], ids[j]


def front_surfaces(geo):
    """Keep forward-facing facets of each pad in the distal link's frame."""
    faces = [[] for _ in range(geo.n)]
    normals = [[] for _ in range(geo.n)]
    for g, slot in geo.pads.items():
        m = geo.m
        rotation = Rotation.from_quat(m.geom_quat[g][[1, 2, 3, 0]]).as_matrix()
        tri = triangles(m, g) @ rotation.T + m.geom_pos[g]
        normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        inside = tri.mean(axis=(0, 1))
        flip = (normal * (tri[:, 0] - inside)).sum(axis=1) < 0
        normal[flip] *= -1
        normal /= np.maximum(1e-18, np.linalg.norm(normal, axis=1))[:, None]
        mask = normal @ geo.binding.normals_body[slot] >= 0.5
        if not mask.any():
            raise ValueError("No forward-facing pad triangles")
        faces[slot].append(tri[mask])
        normals[slot].append(normal[mask])
    # Both Robotiq boxes have the same front plane.
    return [Surface(np.vstack(f), np.vstack(n)) for f, n in zip(faces, normals)]


def object_surface(geo):
    """Preserve all original object pieces and the frozen object pose."""
    return Surface(np.vstack([
        triangles(geo.m, g) @ geo.d.geom_xmat[g].reshape(3, 3).T + geo.d.geom_xpos[g]
        for g in geo.parts
    ]))


def project(geo, surfaces, anchors):
    """Project each assigned target onto its own pad, all at the same wrist pose."""
    points = np.empty_like(anchors)
    normals = np.empty_like(anchors)
    for i, (surface, body) in enumerate(zip(surfaces, geo.bodies)):
        rotation = geo.d.xmat[body].reshape(3, 3)
        origin = geo.d.xpos[body]
        local = (anchors[i] - origin) @ rotation
        foot, _, face = surface.closest(local)
        points[i] = origin + rotation @ foot
        normals[i] = rotation @ surface.normals[face]
    return points, normals

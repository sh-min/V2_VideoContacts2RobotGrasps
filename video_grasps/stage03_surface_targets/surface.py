"""Project measured robot samples onto original object triangles."""
import numpy as np
import trimesh

from grasp_retargeting.mesh_geometry import hull_plane_distance


def surface_samples(mesh, count, seed):
    """Fixed, area-weighted samples plus every unique mesh vertex.

    Vertices catch small features missed by random surface sampling. Counts
    therefore describe samples, not contact area or independent contacts.
    """
    rng = np.random.default_rng(seed)
    triangles = mesh.triangles[rng.choice(len(mesh.faces), count,
                                        p=mesh.area_faces / mesh.area)]
    uv = rng.random((count, 2))
    reflected = uv.sum(axis=1) > 1
    uv[reflected] = 1 - uv[reflected]
    sampled = (triangles[:, 0] + uv[:, :1] * (triangles[:, 1] - triangles[:, 0])
               + uv[:, 1:] * (triangles[:, 2] - triangles[:, 0]))
    return np.concatenate([np.unique(mesh.vertices, axis=0), sampled])


class ObjectSurface:
    def __init__(self, vertices, faces, equations):
        self.mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        # Preserve original triangle IDs even if degenerate faces are excluded.
        self.face_ids = np.flatnonzero(self.mesh.area_faces > 1e-15)
        if not len(self.face_ids):
            raise ValueError('Object has no nondegenerate triangles')
        self.query_mesh = trimesh.Trimesh(vertices=vertices,
                                         faces=faces[self.face_ids], process=False)
        self.equations = np.asarray(equations, dtype=float)
        if not np.allclose(np.linalg.norm(self.equations[:, :3], axis=1), 1, atol=1e-5):
            raise ValueError('Hull plane normals must be unit length')

    def project(self, points):
        nearest, distance, face = trimesh.proximity.closest_point(self.query_mesh, points)
        face = self.face_ids[face]
        barycentric = trimesh.triangles.points_to_barycentric(self.mesh.triangles[face], nearest)
        if not np.isfinite(nearest).all() or not np.isfinite(barycentric).all():
            raise ValueError('Invalid nearest surface correspondence')
        return dict(point_object=nearest, gap_m=distance, triangle_id=face,
                    barycentric=barycentric, normal_object=self.mesh.face_normals[face])

    def candidates(self, points, distance_m, penetration_tolerance_m):
        """Return only near-surface candidates and convex-proxy penetrations.

        Status 1: raw surface gap <= distance AND proxy penetration <= tolerance.
        Status 2: proxy penetration > tolerance, irrespective of raw surface gap.
        Penetrating samples remain diagnostic entries and are NOT valid targets.
        """
        bounds = self.mesh.bounds
        index = np.flatnonzero(((points >= bounds[0] - distance_m)
                                & (points <= bounds[1] + distance_m)).all(axis=1))
        if not len(index):
            return None
        local = points[index]
        result = self.project(local)
        depth = np.maximum(-hull_plane_distance(local, self.equations), 0)
        penetration = depth > penetration_tolerance_m
        candidate = (result['gap_m'] <= distance_m) & ~penetration
        keep = candidate | penetration
        if not keep.any():
            return None
        result = {key: value[keep] for key, value in result.items()}
        result.update(sample_index=index[keep], robot_point_object=local[keep],
                      proxy_penetration_m=depth[keep],
                      status=np.where(penetration[keep], 2, 1).astype(np.uint8))
        return result

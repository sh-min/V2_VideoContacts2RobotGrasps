"""Stage A. Observe and score material points without a world or tabletop pose."""

from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, cKDTree

from ..compare import decomposition, recovery, surface_sites
from ..compare.inputs import Demo, MissingSite, contact_evidence
from ..files import digest


class MaterialDemo(Demo):
    """The world transform is unavailable until the physical registration succeeds."""

    def __init__(self, source, count, collider):
        self.folder = Path(source['recording'])
        self.episode = source['episode']
        self.contact_source = 'haco'
        self.hashes = {name: digest(self.folder / name) for name in ('geometry.npz', 'haco_reference.npz')}
        if self.hashes != source['files']:
            raise ValueError('Recording does not match the frozen contact inputs')
        with np.load(self.folder / 'geometry.npz') as g:
            self.vertices, self.faces = g['object_vertices'], g['object_faces']
            self.frame_ids = g['source_frame_ids']
            # Check the geometry hash and frame numbering before any projection.
            contact_evidence(g, self.vertices, 'haco', self.folder, self.hashes['geometry.npz'])
        if collider == 'coacd':
            decomposition.material_observations(self)
        else:
            self.variant_weights, self.variant_info = recovery.observations(self, 'D')

        hull = ConvexHull(self.vertices)
        self.hull_ids, self.hull_planes = hull.vertices, hull.equations
        summed = np.zeros_like(self.vertices, dtype=float)
        for j in range(3):
            np.add.at(summed, hull.simplices[:, j], hull.equations[:, :3])
        normals = summed[self.hull_ids]
        self.normals = normals / np.linalg.norm(normals, axis=1, keepdims=True)
        tri, bary = self.hull_witnesses(np.arange(len(self.hull_ids)))
        samples = surface_sites.face_samples(self.vertices, self.faces, self.hull_planes, count)
        self.samples = {
            'point': np.vstack([self.vertices[self.hull_ids], samples['point']]),
            'normal': np.vstack([self.normals, samples['normal']]),
            'tri': np.r_[tri, samples['tri']],
            'bary': np.vstack([bary, samples['bary']]),
            'is_face': np.arange(len(tri) + count) >= len(tri),
        }
        self._score()

    def _score(self):
        # Split the existing D score into its object-frame and table-dependent terms.
        points = self.samples['point']
        self.index = cKDTree(points)
        self.costs = np.full((5, len(points)), np.inf)
        self.frames = np.full((5, len(points)), -1, dtype=np.int64)
        queries = np.column_stack((points, np.zeros(len(points))))
        for role, (cloud, ids) in enumerate(self.clouds):
            if not len(cloud):
                continue
            weights = np.asarray(self.variant_weights[role])
            if (
                not np.isfinite(cloud).all()
                or not np.isfinite(weights).all()
                or (weights <= 0).any()
                or (weights > 1).any()
            ):
                raise ValueError('Invalid finger observations')
            tree = cKDTree(np.column_stack((cloud, -0.008 * np.log(weights))))
            distance, idx = tree.query(queries)
            central = np.linalg.norm(points - np.median(cloud, axis=0), axis=1)
            self.costs[role] = distance + 0.45 * central
            self.frames[role] = ids[idx]
        self.available = np.isfinite(self.costs).any(axis=1)

    def archive(self):
        return dict(
            **self.samples,
            cost_object_m=self.costs,
            source_frame_ids=self.frames,
            role_available=self.available,
            human_roles=np.arange(5),
        )

    def register(self, pose, path):
        self.pose_path, self.pose = path, pose
        self.rotation, self.origin = pose[:3, :3], pose[:3, 3]
        self.center = self.world(self.vertices[self.hull_ids]).mean(axis=0)
        self.hashes[path.name] = digest(path)

    def site_costs(self, role, points, normals, weights):
        if not self.available[role]:
            raise MissingSite(f'Missing contact evidence for digit {role}')
        distance, idx = self.index.query(points)
        if (distance > 1.0e-10).any():
            raise ValueError('Surface point absent from the pre-registration candidate pool')
        vertical = np.abs((normals @ self.rotation.T)[:, 2])
        return self.costs[role, idx] + 0.012 * vertical, self.frames[role, idx]

    def prior(self, roles):
        return self.samples['point'][self.costs[list(roles)].argmin(axis=1)]

"""Check aligned DOT spheres at the exact V2 settled pose, before any simulation."""
import mujoco
import numpy as np

from ..stage03_surface_targets.dot_sets import Support
from ..stage04_approach.surface_fit import MESH_REGISTRATION_M
from ..stage05_lift import DotScene, LiftCriteria
from ..stage05_lift.contacts import collision_ids
from ..stage05_lift.normal_lift import Settings


class DotPlacement:
    radius_m = Settings().radius_m
    alignment_m = MESH_REGISTRATION_M
    tolerance_m = 1.e-5

    def __init__(self, xml, demo, *, check_surface_gap=False):
        settings = Settings()
        scene = DotScene(xml, radius_m=self.radius_m, mass_kg=settings.probe_mass_kg,
                         force_limit_n=settings.force_limit_n, friction=[settings.sliding_friction]*2)
        scene.reset(demo.pose, np.array([[0., 0., 2.], [0., 0., 3.]]))
        model, pose = scene.model, demo.pose
        self._model, self._data, self._pose = model, scene.data, pose
        self._object = model.geom('object_collision').id
        self._parts = collision_ids(model, self._object)
        self._check_surface_gap = check_surface_gap or len(self._parts) > 1
        self._table = model.geom('support_surface').id
        self._probe = model.geom('tip_0').id
        body = model.body('object')
        com = body.ipos.copy()
        mass = float(model.body_mass[body.id])
        up = -mass * (pose[:3, :3].T @ model.opt.gravity)
        radius = float(np.linalg.norm(demo.vertices-com, axis=1).max())
        self.support = Support(com, up, radius, settings.sliding_friction,
                               LiftCriteria().contact_threshold_n, settings.force_limit_n)

    def _distances(self, centers, geom):
        world = centers @ self._pose[:3, :3].T + self._pose[:3, 3]
        position = self._data.geom_xpos[self._probe]
        parts = self._parts if geom == self._object else (geom,)
        gaps = np.ones(len(world))
        for part in parts:
            ids = range(len(world))
            if len(parts) > 1:
                # Broad phase in the local axis-aligned box of this collision part.
                center, extent = self._model.geom_aabb[part].reshape(2, 3)
                local = (world-self._data.geom_xpos[part]) @ self._data.geom_xmat[part].reshape(3, 3)
                ids = np.flatnonzero((np.abs(local-center) <= extent+self.radius_m+self.alignment_m).all(1))
            for i in ids:
                position[:] = world[i]
                value = mujoco.mj_geomDistance(self._model, self._data, part, self._probe, 1., None)
                gaps[i] = np.minimum(gaps[i], value)
        if not np.isfinite(gaps).all():
            raise ValueError('Invalid sphere clearance from MuJoCo')
        return gaps

    def check(self, points, normals):
        """Return per-point reset feasibility and signed gaps in metres.

        Alignment retracts only the sphere along its outward normal. It never
        moves the observed mesh point. Rejected sites have no usable offset
        or center. A NaN table gap indicates object clearance already failed.
        """
        points, normals = (np.asarray(v, dtype=float) for v in (points, normals))
        if (points.ndim != 2 or points.shape[1] != 3 or normals.shape != points.shape
                or not np.isfinite(points).all()
                or not np.allclose(np.linalg.norm(normals, axis=1), 1., atol=1.e-5, rtol=0)):
            raise ValueError('Expected finite Nx3 object points and unit outward normals')
        centers = points + self.radius_m * normals
        initial = self._distances(centers, self._object)
        limit = self._distances(centers + self.alignment_m*normals, self._object)
        # Match the same trigger and twelve upper-bound bisections as run_prepared.
        penetrating = initial < -self.tolerance_m
        clear = ~penetrating | (limit >= 0.)
        move = penetrating & clear
        offsets = np.zeros(len(centers))
        if move.any():
            moving, axes = centers[move], normals[move]
            lo, hi = np.zeros(len(moving)), np.full(len(moving), self.alignment_m)
            for _ in range(12):
                mid = (lo + hi)/2.
                inside = self._distances(moving + mid[:, None]*axes, self._object) < 0.
                lo[inside], hi[~inside] = mid[inside], mid[~inside]
            offsets[move] = hi
            centers[move] = moving + hi[:, None]*axes
        table = np.full(len(centers), np.nan)
        table[clear] = self._distances(centers[clear], self._table)
        valid = clear & (table >= -self.tolerance_m)
        if self._check_surface_gap:
            # CoACD may shrink away from the material surface even with one part.
            valid &= initial <= self.alignment_m
        offsets[~valid] = np.nan
        centers[~valid] = np.nan
        return dict(valid=valid, gap_m=initial, gap_limit_m=limit, offset_m=offsets,
                    centers_object_m=centers, table_gap_m=table)

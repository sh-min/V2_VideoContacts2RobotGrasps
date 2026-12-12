"""Fit the inward native fingertip surface to a demonstrated contact region."""
from dataclasses import dataclass

import mujoco
import numpy as np

from ..stage02_fingertips.pads import bind_pads, in_pad_neighborhood
from ..stage03_surface_targets.surface import ObjectSurface


PAD_RADIUS_M = .020
TANGENT_TOLERANCE_M = .003
NORMAL_SCALE_M = .003
TANGENT_SCALE_M = .005
N_PATCH_SAMPLES = 64
PATCH_FRACTION = .05
PAD_WEIGHT = .3
CONTACT_SIDE_SLACK_M = .0005
CONTACT_SIDE_SCALE_M = .002


@dataclass(frozen=True)
class ContactRegion:
    points: np.ndarray
    # A zero row marks a reference with no supported outward normal.
    normals: np.ndarray

    @classmethod
    def from_reference(cls, targets, planes, surface):
        points = np.asarray(targets, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
            raise ValueError('Expected nonempty finite object-frame contact references')
        normals = np.zeros_like(points)
        if len(planes):
            distances = points @ planes[:, :3].T + planes[:, 3]
            nearest = distances.argmax(axis=1)
            # A far interior point does not determine a surface orientation.
            supported = np.abs(distances[np.arange(len(points)), nearest]) <= TANGENT_TOLERANCE_M
            normals[supported] = planes[nearest[supported], :3]
        if surface is not None:
            found = surface.project(points)
            # Some proxy faces bridge holes or deep concavities. Only snap to
            # measured triangles inside the original reference neighborhood.
            near = found['gap_m'] <= TANGENT_TOLERANCE_M
            points = np.where(near[:, None], found['point_object'], points)
            raw = found['normal_object']
            facing = np.einsum('ij,ij->i', raw, normals)
            orientable = near & (np.abs(facing) > .35)
            normals[near] = 0.
            normals[orientable] = np.sign(facing[orientable])[:, None] * raw[orientable]
        return cls(points, normals)


def classify_sensor_surface(binding, slot, geom, points, normals, radius):
    """Map native sensor samples to the distal body and identify its inward face."""
    model = binding.hand.model
    mat = np.empty(9)
    mujoco.mju_quat2Mat(mat, model.geom_quat[geom])
    rotation = mat.reshape(3, 3)
    body_points = points @ rotation.T + model.geom_pos[geom]
    axis = binding.normals_body[slot]
    inward = in_pad_neighborhood(body_points, binding.points_body[slot], axis, binding.interiors_body[slot], radius)
    inward &= normals @ (rotation.T @ axis) > .35
    return body_points, inward


def _sample_patch(hand, binding, slot):
    """Area-spanning samples of actual rendered pad triangles in the distal body frame."""
    name = f'{binding.finger_names[slot]}/distal_sensor_geom'
    geom = hand.model.geom(name).id
    body = binding.body_ids[slot]
    if (geom not in hand.geom_ids or hand.model.geom_bodyid[geom] != body
            or hand.model.geom_group[geom] != 0):
        raise ValueError(f'Missing native fingertip sensor exterior {name}')
    mesh = hand.geom_mesh(geom)
    centers, inward = classify_sensor_surface(binding, slot, geom, mesh.triangles_center, mesh.face_normals, PAD_RADIUS_M)
    candidates = centers[inward & (mesh.area_faces > 1e-15)]
    if len(candidates) < 3:
        raise ValueError(f'No finite flexion-facing triangle patch on {name}')
    # Cover the pad evenly despite nonuniform mesh tessellation. Triangle centers
    # lie on the authored surface and the selection is fixed across all frames.
    selected = []
    closest_sq = np.full(len(candidates), np.inf)
    idx = int(np.argmin(np.sum((candidates - binding.points_body[slot]) ** 2, axis=1)))
    for _ in range(min(N_PATCH_SAMPLES, len(candidates))):
        selected.append(idx)
        closest_sq = np.minimum(closest_sq, np.sum((candidates - candidates[idx]) ** 2, axis=1))
        idx = int(closest_sq.argmax())
        if closest_sq[idx] < 1e-16:
            break
    return candidates[selected]


def _region_loss(patch, axis, region, *, surface_side=False):
    """Charge separation along the surface normal even inside the tangential deadband."""
    delta = patch[:, None, :] - region.points
    squared_dist = np.einsum('ijk,ijk->ij', delta, delta)
    axial = np.einsum('ijk,jk->ij', delta, region.normals)
    lateral = np.sqrt(np.maximum(squared_dist - axial ** 2, 0))
    tangent_error = np.maximum(lateral - TANGENT_TOLERANCE_M, 0)
    # Opposing outward normals are aligned in the physical contact configuration.
    angle_error = 1 + np.clip(region.normals @ axis, -1., 1.)
    cost = (axial / NORMAL_SCALE_M) ** 2 + (tangent_error / TANGENT_SCALE_M) ** 2 + angle_error ** 2
    if surface_side:
        # Retreat onto the exterior of the assigned face. A patch on the
        # opposite side of this tangent plane now pays a larger cost.
        wrong_side = np.maximum(-axial - CONTACT_SIDE_SLACK_M, 0.) / CONTACT_SIDE_SCALE_M
        misaligned = np.maximum(angle_error - .7, 0.)
        cost += wrong_side**2 + 4 * misaligned**2
    unknown = ~np.any(region.normals, axis=1)
    if unknown.any():
        # Without a supported object normal there is no defensible tangent plane.
        cost[:, unknown] = squared_dist[:, unknown] / TANGENT_SCALE_M ** 2
    # Let the pad bear on any part of the demonstrated region. Average the best
    # few pad samples so a single protruding triangle cannot earn full credit.
    best = cost.min(axis=1)
    n = max(1, int(np.ceil(PATCH_FRACTION * len(best))))
    return float(PAD_WEIGHT * np.partition(best, n - 1)[:n].mean())


class PadContactFit:
    """Stage 1 contact term using the same distal body, center and axis as Stage 2."""

    def __init__(self, hand, geometry):
        self.hand = hand
        self.binding = bind_pads(hand)
        if hand.name == 'shadow_dexee':
            self.patches = tuple(_sample_patch(hand, self.binding, f) for f in range(len(self.binding.body_ids)))
            patch_source = dict(visual_patch_geoms=[f'{f}/distal_sensor_geom' for f in self.binding.finger_names],
                                pad_radius_mm=1000 * PAD_RADIUS_M)
        else:
            from ..stage02_fingertips.patches import fingerprint_samples

            self.patches = tuple(points for points, _ in fingerprint_samples(self.binding))
            patch_source = dict(patch_bodies=list(self.binding.body_names), patch_source='native_fingerprint_surface')
        self.planes = np.asarray(geometry.get('hull_equations', np.empty((0, 4))), dtype=float)
        if (self.planes.ndim != 2 or self.planes.shape[1] != 4 or not np.isfinite(self.planes).all()
                or not np.allclose(np.linalg.norm(self.planes[:, :3], axis=1), 1., atol=1e-5)):
            raise ValueError('Expected finite unit-normal object hull planes')
        if ('object_vertices' in geometry) != ('object_faces' in geometry):
            raise ValueError('Measured contact geometry requires both vertices and faces')
        self.surface = None
        if 'object_vertices' in geometry:
            self.surface = ObjectSurface(geometry['object_vertices'], geometry['object_faces'], self.planes)
        self.settings = dict(
            tangential_tolerance_mm=1000 * TANGENT_TOLERANCE_M,
            normal_scale_mm=1000 * NORMAL_SCALE_M, tangential_scale_mm=1000 * TANGENT_SCALE_M,
            near_patch_fraction=PATCH_FRACTION, contact_weight=PAD_WEIGHT,
            **patch_source,
            samples_per_finger=[len(patch) for patch in self.patches],
            object_surface='measured_mesh_with_hull_fallback' if self.surface is not None else 'proxy_only',
        )

    def regions(self, finger_targets):
        """Prepare references once per frame. Source contacts are on the convex proxy."""
        return {f: ContactRegion.from_reference(points, self.planes, self.surface)
                for f, points in finger_targets.items()}

    def loss(self, object_from_hand, regions, *, surface_side=False):
        cost = 0.
        for finger, region in regions.items():
            body = self.binding.body_ids[finger]
            rotation = object_from_hand[:3, :3] @ self.hand.data.xmat[body].reshape(3, 3)
            origin = object_from_hand[:3, :3] @ self.hand.data.xpos[body] + object_from_hand[:3, 3]
            patch = self.patches[finger] @ rotation.T + origin
            axis = rotation @ self.binding.normals_body[finger]
            cost += _region_loss(patch, axis, region, surface_side=surface_side)
        return cost

"""Anchor HaCO's MANO vertex predictions to measured object triangles."""

from dataclasses import dataclass

import numpy as np
from grasp_retargeting.mesh_geometry import hull_plane_distance

from ..stage03_surface_targets.surface import ObjectSurface


UNKNOWN_LAYER = 0
FRONT_LAYER = 1
REAR_LAYER = 2
LAYER_TOLERANCE_M = .002
MANO_VERTEX_COUNT = 778


@dataclass(frozen=True)
class MeshRegion:
    """A digit's sampled contact region in the object's fixed coordinate frame."""

    points: np.ndarray
    normals: np.ndarray
    triangle_ids: np.ndarray
    barycentric: np.ndarray
    layer: np.ndarray
    probabilities: np.ndarray
    confidence: np.ndarray
    human_vertex_ids: np.ndarray
    source_gaps_m: np.ndarray
    dominant_layer: int


def camera_layers(surface, points_object, object_pose_cv, *, tolerance_m=LAYER_TOLERANCE_M, normals=None):
    """Label observed first-hit and occluded on-mesh points using calibrated rays.

    A point needs a ray intersection at its own depth. A distinct nearer hit
    establishes occlusion. Front-facing evidence is required for visible points
    when normals are supplied, which avoids treating holes in open meshes as
    observed front faces. Returned labels describe the reference view only.
    """
    points = np.asarray(points_object, dtype=float)
    pose = np.asarray(object_pose_cv, dtype=float)
    if (points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all()
            or pose.shape != (4, 4) or not np.isfinite(pose).all()
            or not np.isfinite(tolerance_m) or tolerance_m <= 0):
        raise ValueError('Invalid points, object pose or tolerance for camera-ray classification')
    if normals is not None:
        normals = np.asarray(normals, dtype=float)
        if normals.shape != points.shape or not np.isfinite(normals).all():
            raise ValueError('Expected one finite surface normal per ray target')
    rotation, translation = pose[:3, :3], pose[:3, 3]
    origin = -rotation.T @ translation
    vectors = points - origin
    distances = np.linalg.norm(vectors, axis=1)
    active = np.flatnonzero((vectors @ rotation[2] > tolerance_m) & (distances > tolerance_m))
    labels = np.full(len(points), UNKNOWN_LAYER, dtype=np.uint8)
    if not active.size:
        return labels
    directions = vectors[active] / distances[active, None]
    origins = np.broadcast_to(origin, directions.shape).copy()
    locations, ray_ids, _ = surface.query_mesh.ray.intersects_location(origins, directions, multiple_hits=True)
    if not len(ray_ids):
        return labels
    hits = np.einsum('ij,ij->i', locations - origin, directions[ray_ids])
    forward = hits > 1e-8
    ray_ids, hits = ray_ids[forward], hits[forward]
    first_hit = np.full(len(active), np.inf)
    target_hit_error = np.full(len(active), np.inf)
    np.minimum.at(first_hit, ray_ids, hits)
    np.minimum.at(target_hit_error, ray_ids, abs(hits - distances[active[ray_ids]]))
    supported = target_hit_error <= tolerance_m
    rear = supported & (distances[active] - first_hit > tolerance_m)
    front = supported & (abs(distances[active] - first_hit) <= tolerance_m)
    if normals is not None:
        front &= np.einsum('ij,ij->i', -directions, normals[active]) > .1
    labels[active[rear]] = REAR_LAYER
    labels[active[front]] = FRONT_LAYER
    return labels


def _outward_normals(projected, normals, planes, hull_band_m):
    # Use the same convex collision proxy as Stage 1 to orient measured faces.
    # Deeply recessed surfaces and inconsistent normals have no reliable sign.
    oriented = np.zeros_like(normals)
    for start in range(0, len(projected), 128):
        stop = start + 128
        signed = projected[start:stop] @ planes[:, :3].T + planes[:, 3]
        strongest = signed.argmax(axis=1)
        support = abs(signed[np.arange(len(strongest)), strongest]) <= hull_band_m
        alignment = np.einsum('ij,ij->i', planes[strongest, :3], normals[start:stop])
        agreement = support & (abs(alignment) > .25)
        oriented[start:stop] = normals[start:stop] * (np.sign(alignment) * agreement)[:, None]
    return oriented


def _local_patch(projected, layer, confidence, patch_radius_m, max_targets):
    # Refuse to force a side from one vertex or a weak majority. Keep both
    # plausible patches in ambiguous cases so the caller can flag uncertainty.
    mass = np.bincount(layer, weights=confidence, minlength=3)
    dominant = int(np.argmax(mass[1:]) + 1)
    if np.count_nonzero(layer == dominant) < 2 or mass[dominant] < (2. / 3.) * mass.sum():
        dominant = UNKNOWN_LAYER

    if dominant:
        sides = (dominant,)
    else:
        sides = tuple(int(side) for side in np.unique(layer))
    selected = []
    quota = max_targets // len(sides)
    distances = np.linalg.norm(projected[:, None, :] - projected[None, :, :], axis=2)
    for side in sides:
        candidates = np.flatnonzero(layer == side)
        neighbors = (distances[np.ix_(candidates, candidates)] <= patch_radius_m)
        center = candidates[int(np.argmax(neighbors @ confidence[candidates]))]
        nearby = candidates[distances[center, candidates] <= patch_radius_m]
        order = np.lexsort((distances[center, nearby], -confidence[nearby]))
        selected.extend(nearby[order[:quota]])
    return np.asarray(selected, dtype=np.intp), dominant


def haco_regions(geometry, probabilities, *, surface=None, contact_mask=None, human_fingers=(0, 1, 2),
                 min_probability=.5, max_gap_m=.012, max_penetration_m=.010, patch_radius_m=.020,
                 max_targets=16):
    """Build a list of per-frame regions keyed by robot digit slot.

    HaCO confidence comes from aligned MANO vertices. Each surviving vertex
    needs a nearby measured triangle and must be within the tolerated source
    penetration from the collision proxy. Mesh layers are inferred from the
    archived camera/object transform rather than from anatomical digit labels.
    """
    raw = np.asarray(geometry['raw_mano_cv'], dtype=float)
    labels = np.asarray(geometry['finger_labels'])
    poses = np.asarray(geometry['object_pose_cv'], dtype=float)
    probabilities = np.asarray(probabilities, dtype=float)
    if (raw.ndim != 3 or raw.shape[1:] != (MANO_VERTEX_COUNT, 3) or not len(raw)
            or labels.shape != (MANO_VERTEX_COUNT,) or labels.dtype.kind not in 'iu'
            or poses.shape != (len(raw), 4, 4) or probabilities.shape != raw.shape[:2]
            or not (np.isfinite(raw).all() and np.isfinite(poses).all() and np.isfinite(probabilities).all())
            or np.any((probabilities < 0.) | (probabilities > 1.))):
        raise ValueError('Expected finite HaCO probabilities aligned to archived 778-vertex MANO frames')
    rotations = poses[:, :3, :3]
    if (not np.allclose(poses[:, 3], [0, 0, 0, 1])
            or not np.allclose(rotations @ rotations.transpose(0, 2, 1), np.eye(3), atol=1e-4)
            or not np.allclose(np.linalg.det(rotations), 1, atol=1e-4)):
        raise ValueError('Expected proper rigid camera-from-object transforms for all frames')
    fingers = tuple(human_fingers)
    if not fingers or len(set(fingers)) != len(fingers) or any(f not in range(5) for f in fingers):
        raise ValueError('Expected distinct MANO digits in robot assignment order')
    settings = [min_probability, max_gap_m, max_penetration_m, patch_radius_m]
    if (not np.isfinite(settings).all() or not 0 < min_probability <= 1 or max_penetration_m < 0
            or min(max_gap_m, patch_radius_m) <= 0 or not isinstance(max_targets, int) or max_targets < 3):
        raise ValueError('Invalid HaCO confidence, contact distances or target count')
    active = (probabilities >= min_probability) & np.isin(labels, fingers)
    if contact_mask is not None:
        contact_mask = np.asarray(contact_mask)
        if contact_mask.shape != active.shape or contact_mask.dtype.kind != 'b':
            raise ValueError('Expected a Boolean HaCO mask aligned to MANO vertices')
        active &= contact_mask
    if surface is None:
        surface = ObjectSurface(geometry['object_vertices'], geometry['object_faces'], geometry['hull_equations'])
    planes = surface.equations
    if planes.ndim != 2 or planes.shape[1] != 4 or not len(planes) or not np.isfinite(planes).all():
        raise ValueError('HaCO anchoring requires a finite convex collision proxy')
    low, high = surface.mesh.bounds

    result = []
    for t, pose in enumerate(poses):
        frame = {}
        result.append(frame)
        ids = np.flatnonzero(active[t])
        source = (raw[t, ids] - pose[:3, 3]) @ rotations[t]
        in_bounds = ((source >= low - max_gap_m) & (source <= high + max_gap_m)).all(axis=1)
        ids, source = ids[in_bounds], source[in_bounds]
        if not len(ids):
            continue
        near = surface.project(source)
        keep = ((near['gap_m'] <= max_gap_m)
                & (hull_plane_distance(source, planes) >= -max_penetration_m))
        ids = ids[keep]
        if not len(ids):
            continue
        points = near['point_object'][keep]
        gaps = near['gap_m'][keep]
        normals = _outward_normals(points, near['normal_object'][keep], planes, max_gap_m)
        confidence = probabilities[t, ids] / (1 + (gaps / max_gap_m) ** 2)
        layer = camera_layers(surface, points, pose, normals=normals)
        triangles, barycentric = near['triangle_id'][keep], near['barycentric'][keep]
        for digit, human_digit in enumerate(fingers):
            rows = np.flatnonzero(labels[ids] == human_digit)
            if not len(rows):
                continue
            selected, dominant = _local_patch(points[rows], layer[rows], confidence[rows], patch_radius_m, max_targets)
            rows = rows[selected]
            frame[digit] = MeshRegion(points[rows], normals[rows], triangles[rows], barycentric[rows],
                                      layer[rows], probabilities[t, ids[rows]], confidence[rows], ids[rows],
                                      gaps[rows], dominant)
    return result

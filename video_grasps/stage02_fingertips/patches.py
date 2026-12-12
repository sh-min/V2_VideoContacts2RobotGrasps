"""Sample the visible native fingertip material around its bound fingerprint center."""
import mujoco
import numpy as np

from .pads import _geom_rotation


FINGERPRINT_RADIUS_M = .014


def fingerprint_samples(binding):
    """Return paired body-local points and outward face normals for each named pad.

    Cast parallel rays from outside the native distal visual mesh toward its
    palmar face. This samples a central disk uniformly, including both halves
    of a gripper jaw, without admitting internal or dorsal triangles.
    """
    hand = binding.hand
    model = hand.model
    radius = FINGERPRINT_RADIUS_M
    xy = np.linspace(-radius, radius, 17)
    offsets = np.array([(x, y) for x in xy for y in xy if x*x + y*y <= radius**2])
    patches = []
    for slot, body in enumerate(binding.body_ids):
        center, axis = binding.points_body[slot], binding.normals_body[slot]
        tangent = np.cross(axis, np.eye(3)[np.argmin(np.abs(axis))])
        tangent /= np.linalg.norm(tangent)
        disk = center + offsets @ np.stack([tangent, np.cross(axis, tangent)])
        types = mujoco.mjtGeom
        geoms = [g for g in hand.geom_ids if model.geom_bodyid[g] == body
                 and model.geom_group[g] <= 2 and model.geom_type[g] == types.mjGEOM_MESH]
        if hand.name == 'shadow_dexee':
            sensor = model.geom(f'{binding.finger_names[slot]}/distal_sensor_geom').id
            geoms = [g for g in geoms if g == sensor]

        heights = np.full(len(disk), -np.inf)
        points = np.full((len(disk), 3), np.nan)
        normals = np.full_like(points, np.nan)
        for geom in geoms:
            mesh = hand.geom_mesh(geom)
            rotation, translation = _geom_rotation(model, geom), model.geom_pos[geom]
            axis_local = rotation.T @ axis
            start_height = (mesh.vertices @ axis_local).max() + (translation - center) @ axis + .001
            origins = (disk + start_height * axis - translation) @ rotation
            hits, rays, faces = mesh.ray.intersects_location(
                origins, np.broadcast_to(-axis_local, origins.shape).copy(), multiple_hits=True)
            if not len(rays):
                continue
            body_points = hits @ rotation.T + translation
            body_normals = mesh.face_normals[faces] @ rotation.T
            hit_heights = (body_points - center) @ axis
            # Scene geometry is frozen in body coordinates. Keep the first
            # visible surface per ray even if its grazing angle later rejects it.
            for i, ray in enumerate(rays):
                if hit_heights[i] > heights[ray]:
                    heights[ray] = hit_heights[i]
                    points[ray], normals[ray] = body_points[i], body_normals[i]
        orientation = normals @ axis
        keep = (np.linalg.norm(points - center, axis=1) <= radius + 1e-9) & (np.abs(orientation) >= .35)
        if keep.sum() < 3:
            raise ValueError(f'No resolved visual fingertip patch for {hand.name}/{binding.finger_names[slot]}')
        visible = np.flatnonzero(keep)
        if len(visible) > 64:
            candidates = points[visible]
            nearest_sq = np.full(len(visible), np.inf)
            index = np.argmin(np.linalg.norm(candidates - center, axis=1))
            selected = []
            for _ in range(64):
                selected.append(index)
                nearest_sq = np.minimum(nearest_sq, ((candidates - candidates[index]) ** 2).sum(axis=1))
                index = nearest_sq.argmax()
            visible = visible[selected]
        patches.append((points[visible], normals[visible] * np.sign(orientation[visible])[:, None]))
    return tuple(patches)

"""Stages B and C. Register one gravity-loaded body on all its collision parts."""

from collections import Counter
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from ..stage05_lift import LiftCriteria
from ..stage05_lift.contacts import collision_ids
from ..stage05_lift.episode import object_fingerprint
from ..stage06_robot_hand.dot_recording import set_free
from ..stage06_robot_hand.measurements import _pose

DEFAULTS = {
    'duration_s': 24.0,
    'window_s': 0.60,
    'linear_m_s': 0.005,
    'angular_rad_s': 0.10,
    'translation_m': 0.0005,
    'rotation_deg': 0.8,
    'bottom_m': 0.001,
    'support_n': LiftCriteria().support_threshold_n,
    'max_tilt_deg': 15.0,
    'max_faces': 6,
}


def fingerprint(model):
    return object_fingerprint(model, model.geom('object_collision').id, model.geom('support_surface').id)


def object_scene(xml, original):
    """Remove the robot entirely while keeping the compiled collision and table pairs."""
    src = ET.parse(xml).getroot()
    obj = src.find("./worldbody/body[@name='object']")
    table = src.find("./worldbody/geom[@name='support_surface']")
    root = ET.Element('mujoco')
    for name in ('compiler', 'option'):
        if src.find(name) is not None:
            root.append(src.find(name))
    names = {g.get('mesh') for g in obj.findall('geom')}
    assets = ET.SubElement(root, 'asset')
    for mesh in src.findall('./asset/mesh'):
        if mesh.get('name') in names:
            assets.append(mesh)
    ET.SubElement(root, 'worldbody').extend([obj, table])
    contacts = ET.SubElement(root, 'contact')
    for pair in src.findall('./contact/pair'):
        if 'support_surface' in (pair.get('geom1'), pair.get('geom2')):
            contacts.append(pair)
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    if model.nv != 6 or fingerprint(model) != fingerprint(original):
        raise ValueError('Isolated support simulation changed the physical object')
    return model


def collision_vertices(model):
    """MuJoCo recenters and rotates mesh assets. Restore body-local coordinates."""
    points = []
    for geom in collision_ids(model, model.geom('object_collision').id):
        mesh = model.geom_dataid[geom]
        if mesh < 0:
            raise ValueError('Expected mesh colliders')
        start = model.mesh_vertadr[mesh]
        vertices = model.mesh_vert[start : start + model.mesh_vertnum[mesh]]
        matrix = np.empty(9)
        mj.mju_quat2Mat(matrix, model.geom_quat[geom])
        points.append(vertices @ matrix.reshape(3, 3).T + model.geom_pos[geom])
    return np.vstack(points)


def bottom(vertices, pose):
    return float((vertices @ pose[2, :3]).min() + pose[2, 3])


def angle(a, b):
    return float(np.rad2deg(Rotation.from_matrix(a[:3, :3] @ b[:3, :3].T).magnitude()))


def seeds(vertices, com, initial, settings):
    """Height-only start, then distinct supporting planes in increasing tilt order."""
    start = _pose(initial).copy()
    start[2, 3] -= bottom(vertices, start)
    yield 'height', start
    if not settings['max_faces']:
        return
    # A plane can support a union of parts when the projected COM lies within
    # the convex polygon of its extreme points, including points on different parts.
    hull = ConvexHull(vertices)
    normals = hull.equations[:, :3]
    cosine = normals @ -initial[2, :3]
    ids = np.flatnonzero(cosine >= np.cos(np.deg2rad(settings['max_tilt_deg'])))
    triangles = vertices[hull.simplices[ids]]
    edges = np.roll(triangles, -1, axis=1) - triangles
    sides = np.einsum('ijk,ik->ij', np.cross(edges, com - triangles), normals[ids])
    # Qhull does not guarantee consistent vertex winding in 3-D.
    tol = 1.0e-9 * np.linalg.norm(edges, axis=2)
    ids = ids[(sides >= -tol).all(1) | (sides <= tol).all(1)]
    used = [-initial[2, :3]]
    for i in ids[np.argsort(-cosine[ids], kind='stable')]:
        if np.max(np.asarray(used) @ normals[i]) > 1.0 - 1.0e-12:
            continue
        axis = np.cross(initial[:3, :3] @ normals[i], [0.0, 0.0, -1.0])
        length = np.linalg.norm(axis)
        if length < 1.0e-12:
            continue
        tilt = Rotation.from_rotvec(axis * (np.arctan2(length, cosine[i]) / length)).as_matrix()
        pose = initial.copy()
        pose[:3, :3] = tilt @ initial[:3, :3]
        pose[:3, 3] += (initial[:3, :3] - pose[:3, :3]) @ com
        pose[2, 3] -= bottom(vertices, pose)
        yield 'support_face', pose
        used.append(normals[i])
        if len(used) - 1 >= settings['max_faces']:
            break


def _load(model, data, parts, table):
    force, wrench = 0.0, np.empty(6)
    for j, c in enumerate(data.contact):
        if (c.geom1 in parts and c.geom2 == table) or (c.geom2 in parts and c.geom1 == table):
            mj.mj_contactForce(model, data, j, wrench)
            force += max(0.0, float(wrench[0]))
    return force


def attempt(model, vertices, start, settings):
    """Use the D_surface stability window and record why consecutive steps reset."""
    data = mj.MjData(model)
    set_free(model, data, 'object_free', start)
    table = model.geom('support_surface').id
    parts = collision_ids(model, model.geom('object_collision').id)
    dt = float(model.opt.timestep)
    required = int(np.ceil(settings['window_s'] / dt))
    orientation = np.cos(np.deg2rad(settings['rotation_deg']) / 2.0)
    radius = float(np.linalg.norm(vertices - model.body('object').ipos, axis=1).max())
    ticks = longest = 0
    resets = Counter()
    ref = best = None
    for _ in range(round(settings['duration_s'] / dt)):
        mj.mj_step(model, data)
        load = _load(model, data, parts, table)
        linear = float(np.linalg.norm(data.qvel[:3]))
        angular = float(np.linalg.norm(data.qvel[3:]))
        if not np.isfinite([load, linear, angular]).all() or not np.isfinite(data.qpos).all():
            raise FloatingPointError('Nonfinite tabletop state')
        failed = []
        if load < settings['support_n']:
            failed.append('low_support')
        if linear > settings['linear_m_s']:
            failed.append('linear_speed')
        if angular > settings['angular_rad_s']:
            failed.append('angular_speed')
        if failed:
            resets.update(failed)
            ticks, ref = 0, None
            continue
        q = data.qpos
        if ref is not None:
            if np.linalg.norm(q[:3] - ref[:3]) > settings['translation_m']:
                resets['translation_drift'] += 1
                ref = None
            elif abs(q[3:] @ ref[3:]) < orientation:
                resets['rotation_drift'] += 1
                ref = None
        if ref is None:
            ref, ticks, score = q.copy(), 0, np.inf
        ticks += 1
        longest = max(ticks, longest)
        speed = linear + radius * angular
        if speed < score:
            best, score = q.copy(), speed
        if ticks >= required:
            break
    metrics = {
        'elapsed_s': float(data.time),
        'longest_stable_s': longest * dt,
        'violations': dict(resets),
        'final_linear_m_s': linear,
        'final_angular_rad_s': angular,
        'final_support_n': load,
    }
    if ticks < required:
        return None, dict(metrics, status='unsettled')
    pose = np.eye(4)
    pose[:3, 3] = best[:3]
    pose[:3, :3] = Rotation.from_quat(np.roll(best[3:], -1)).as_matrix()
    gap = bottom(vertices, pose)
    if abs(gap) > settings['bottom_m']:
        return None, dict(metrics, status='collider_height', bottom_m=gap)
    return pose, dict(metrics, status='accepted', bottom_m=gap)


def register(model, initial, material, settings):
    """Choose the stable final pose closest to the recorded orientation, before IK."""
    vertices = collision_vertices(model)
    com = model.body('object').ipos
    attempts, accepted = [], []
    for index, (kind, start) in enumerate(seeds(vertices, com, initial, settings)):
        pose, metrics = attempt(model, vertices, start, settings)
        metrics.update(kind=kind, start=start.tolist(), tilt_deg=angle(start, initial))
        if pose is not None:
            turn = angle(pose, initial)
            shift = float(
                np.linalg.norm(pose[:3, :3] @ com + pose[:3, 3] - (initial[:3, :3] @ com + initial[:3, 3]))
            )
            metrics.update(
                final_pose=pose.tolist(),
                rotation_deg=turn,
                translation_m=shift,
                material_bottom_m=bottom(material, pose),
            )
            accepted.append((turn, shift, index, pose))
        attempts.append(metrics)
    selected = min(accepted, default=None)
    report = {
        'attempts': attempts,
        'initial': initial.tolist(),
        'initial_bottom_m': bottom(vertices, initial),
        'physical_object_sha256': fingerprint(model),
        'height_only_ok': attempts[0]['status'] == 'accepted',
        'selected': selected[2] if selected else None,
        'initialized': bool(selected),
    }
    return (selected[3] if selected else None), report

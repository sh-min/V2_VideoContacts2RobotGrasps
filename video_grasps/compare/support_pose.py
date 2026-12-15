"""Retry blocked tabletop poses in an isolated run, once per recording."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from trimesh.triangles import points_to_barycentric

from ..files import digest
from ..stage04_approach.open_closure import register_on_support
from ..stage06_robot_hand.measurements import _pose
from .fit import make_scene
from .full import checkpoint, read
from .inputs import Demo
from .torque import get_hand


class Unsettled(RuntimeError):
    """A valid input exhausted its physical initialization attempts."""


def at_table(vertices, pose):
    corrected = pose.copy()
    corrected[2, 3] = -float(np.min(vertices @ corrected[2, :3]))
    return corrected


def nearby_support(vertices, com, pose, max_angle_deg):
    """Minimal tilt to a nearby hull face supporting the projected COM, if one exists."""
    hull = ConvexHull(vertices)
    normals = hull.equations[:, :3]
    # Work in object coordinates. Gravity points along the negative world Z axis.
    cosine = normals @ -pose[2, :3]
    ids = np.flatnonzero(cosine >= np.cos(np.deg2rad(max_angle_deg)))
    if not len(ids):
        return None
    depth = normals[ids] @ com + hull.equations[ids, 3]
    projection = com - depth[:, None]*normals[ids]
    bary = points_to_barycentric(vertices[hull.simplices[ids]], projection)
    ids = ids[(bary >= -1.e-8).all(axis=1)]
    if not len(ids):
        return None
    i = ids[cosine[ids].argmax()]
    axis = np.cross(pose[:3, :3] @ normals[i], [0., 0., -1.])
    length = np.linalg.norm(axis)
    if length < 1.e-9:
        return None
    angle = np.arctan2(length, cosine[i])
    tilt = Rotation.from_rotvec(axis * (angle/length)).as_matrix()
    out = pose.copy()
    out[:3, :3] = tilt @ pose[:3, :3]
    out[:3, 3] += (pose[:3, :3]-out[:3, :3]) @ com
    return at_table(vertices, out)


def settle(mesh, model, binding, initial, settings, attempts):
    start = at_table(mesh.vertices, initial)
    support = model.geom('object_collision').id, model.geom('support_surface').id
    wrist = np.eye(4)
    wrist[2, 3] = .5
    for kind in ('height', 'support_face'):
        pose = start if kind == 'height' else nearby_support(
            mesh.vertices, model.body('object').ipos, start, settings['max_tilt_deg'])
        if pose is None:
            break
        rotation = Rotation.from_matrix(pose[:3, :3] @ initial[:3, :3].T)
        info = dict(kind=kind, start=pose.tolist(), tilt_deg=float(np.rad2deg(rotation.magnitude())))
        attempts.append(info)
        try:
            rested, _, metrics = register_on_support(
                model, binding.hand, pose, wrist, np.zeros(len(binding.hand.control_bounds)),
                support_geoms=support, duration=settings['duration_s'], settled_for_s=settings['window_s'],
                speed_limits=(settings['linear_m_s'], settings['angular_rad_s']))
        except RuntimeError as exc:
            if str(exc) != 'Failed to settle the free object on the table':
                raise
            info.update(status='unsettled')
            continue
        bottom = float(np.min(mesh.vertices @ rested[2, :3] + rested[2, 3]))
        info.update(metrics, bottom_m=bottom)
        if abs(bottom) <= .001:
            info.update(status='accepted')
            return rested
        info.update(status='bottom_out_of_range')
    return None


def inputs(batch, item):
    attempt = Path(batch)/item['source']
    source = attempt/attempt.parent.name
    pose = attempt/'05_dot_lift/settled_pose.npy'
    if not pose.is_file():
        pose = source/'initial_object_pose_world.npy'
    return source, pose


def input_hashes(batch, item):
    source, pose = inputs(batch, item)
    return {p.name: digest(p) for p in (source/'geometry.npz', source/'haco_reference.npz', pose)}


def recover(root, item, config):
    """Never edit source poses, bypass support checks, or retry on the basis of lift results."""
    folder = root/item['case']
    source, initial = inputs(config['batch'], item)
    hashes = input_hashes(config['batch'], item)
    if hashes != config['blocked_inputs'][item['case']]:
        raise ValueError('Changed inputs for tabletop recovery')
    log = folder/'support.json'
    pose = folder/'settled_pose.npy'
    if log.is_file():
        report = read(log)
        if report['files'] != hashes or report['case'] != item['case']:
            raise ValueError('Changed tabletop recovery record')
    else:
        before = _pose(np.load(initial, allow_pickle=False))
        with np.load(source/'geometry.npz', allow_pickle=False) as data:
            mesh = SimpleNamespace(vertices=data['object_vertices'], faces=data['object_faces'])
        report = dict(case=item['case'], initial=str(initial), files=hashes, attempts=[],
                      original_pose=before.tolist(), pose_sha256=None)
        binding = get_hand(3, root)
        with TemporaryDirectory(dir=folder) as tmp:
            _, model = make_scene(mesh, binding, Path(tmp))
            rested = settle(mesh, model, binding, before, config['settling'], report['attempts'])
        if rested is not None:
            tmp_pose = folder/'settled_pose.tmp.npy'
            np.save(tmp_pose, rested, allow_pickle=False)
            tmp_pose.replace(pose)
            report['pose_sha256'] = digest(pose)
        checkpoint(log, report)
    if report['pose_sha256'] is None:
        raise Unsettled('No stable free-object pose passed the support and height checks')
    if digest(pose) != report['pose_sha256']:
        raise ValueError('Changed recovered pose')
    demo = Demo.from_recording(source, pose, item['episode'])
    return demo, report['attempts'][-1]['kind']

"""Collision-only body decomposition, preserving the original surface and inertia."""
import fcntl
import hashlib
import json
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
import trimesh

from ..stage05_lift.tabletop import _numbers
from .recovery import evidence


def decompose(vertices, faces, cache, options):
    """Compute one deterministic decomposition per mesh and configuration across workers."""
    import coacd
    vertices = np.ascontiguousarray(vertices, np.float64)
    faces = np.ascontiguousarray(faces, np.int32)
    key = hashlib.sha256(json.dumps(options, sort_keys=True).encode())
    key.update(vertices.tobytes())
    key.update(faces.tobytes())
    cache.mkdir(exist_ok=True, parents=True)
    path = cache/(key.hexdigest()+'.npz')
    with path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not path.is_file():
            coacd.set_log_level('error')
            parts = coacd.run_coacd(coacd.Mesh(vertices, faces), **options)
            if not parts:
                raise ValueError('CoACD returned no convex parts')
            hulls = [trimesh.convex.convex_hull(np.asarray(v)) for v, _ in parts]
            if any(not h.is_volume or not np.isfinite(h.vertices).all() for h in hulls):
                raise ValueError('CoACD returned invalid geometry')
            tmp = path.with_suffix('.tmp.npz')
            np.savez_compressed(tmp, count=len(hulls), **{f'v{i}': h.vertices for i,h in enumerate(hulls)},
                                **{f'f{i}': h.faces for i,h in enumerate(hulls)})
            tmp.replace(path)
        with np.load(path, allow_pickle=False) as z:
            return [(z[f'v{i}'], z[f'f{i}']) for i in range(int(z['count']))], path


def compound_scene(xml, model, parts):
    """Replace the single collider and its table pair while keeping one free rigid body."""
    tree = ET.parse(xml)
    assets = tree.find('asset')
    assets.remove(assets.find("mesh[@name='object_hull']"))
    obj = tree.find("./worldbody/body[@name='object']")
    original = obj.find("geom[@name='object_collision']")
    obj.remove(original)
    contact = tree.find('contact')
    pair = contact.find("pair[@geom1='object_collision'][@geom2='support_surface']")
    contact.remove(pair)
    body = model.body('object')
    ET.SubElement(obj, 'inertial', mass=str(float(body.mass[0])), pos=_numbers(body.ipos),
                  quat=_numbers(body.iquat), diaginertia=_numbers(body.inertia))
    for i, (vertices, faces) in enumerate(parts):
        name = 'object_collision' if not i else f'object_collision_{i}'
        mesh = f'coacd_{i}'
        ET.SubElement(assets, 'mesh', name=mesh, vertex=_numbers(vertices), face=_numbers(faces))
        ET.SubElement(obj, 'geom', dict(original.attrib, name=name, mesh=mesh, mass='0'))
        ET.SubElement(contact, 'pair', dict(pair.attrib, geom1=name))
    tree.write(xml, encoding='unicode')
    compiled = mujoco.MjModel.from_xml_path(str(xml))
    new = compiled.body('object')
    for field in ('mass','ipos','inertia','iquat'):
        if not np.allclose(getattr(body, field), getattr(new, field), rtol=1.e-8, atol=1.e-12):
            raise ValueError(f'Changed rigid body {field} during decomposition')
    return compiled


def closest(points, vertices, faces, *, signed=False):
    """Return original face witnesses with bounded roundoff at edges."""
    import point_cloud_utils as pcu
    query = pcu.signed_distance_to_mesh if signed else pcu.closest_points_on_mesh
    points = np.ascontiguousarray(points, np.float64)
    vertices = np.ascontiguousarray(vertices, np.float64)
    faces = np.ascontiguousarray(faces, np.int32)

    def project(samples, triangles):
        distances, ids, bary = query(samples, vertices, triangles)
        distances = np.asarray(distances).reshape(-1)
        ids, bary = np.asarray(ids).reshape(-1), np.asarray(bary).reshape(-1, 3)
        if (not len(samples) == len(ids) == len(distances) == len(bary)
                or np.any(ids < 0) or np.any(ids >= len(triangles))):
            raise ValueError('Invalid closest mesh face indices')
        valid = (np.isfinite(distances) & np.isfinite(bary).all(1)
                 & (bary >= -1.e-5).all(1) & np.isclose(bary.sum(1), 1., atol=1.e-5))
        return distances, ids, bary, valid

    distances, ids, bary, valid = project(points, faces)
    if not valid.all():
        # A repeated vertex can yield a finite signed distance but undefined
        # barycentric coordinates. Keep every previously valid query unchanged.
        a, b, c = vertices[faces].transpose(1, 0, 2)
        area2 = np.linalg.norm(np.cross(b-a, c-a), axis=1)
        usable = np.flatnonzero(np.isfinite(area2) & (area2 > 0.))
        if not len(usable):
            raise ValueError('No nondegenerate triangle for mesh projection')
        if len(usable) == len(faces):
            raise ValueError('Invalid closest mesh witnesses on nondegenerate faces')
        d, idx, weights, ok = project(points[~valid], faces[usable])
        if not ok.all():
            raise ValueError('Invalid closest mesh witnesses after removing degenerate faces')
        distances[~valid], ids[~valid], bary[~valid] = d, usable[idx], weights
    bary = np.clip(bary, 0., 1.)
    bary /= bary.sum(axis=1, keepdims=True)
    sites = np.einsum('ij,ijk->ik', bary, vertices[faces[ids]])
    return sites, ids, bary, distances


def part_normals(parts, points):
    """Use outward normals of individual convex components, including concavities."""
    vertices = np.concatenate([v for v, _ in parts])
    offsets = np.cumsum([0] + [len(v) for v, _ in parts[:-1]])
    faces = np.concatenate([f+offset for (_, f), offset in zip(parts, offsets)])
    _, ids, _, _ = closest(points, vertices, faces)
    a, b, c = vertices[faces[ids]].transpose(1, 0, 2)
    normals = np.cross(b-a, c-a)
    return normals/np.linalg.norm(normals, axis=1, keepdims=True)


def material_observations(demo):
    """Reproject raw MANO vertices onto the original mesh, avoiding old hull-filled gaps."""
    with np.load(demo.folder/'geometry.npz') as g, np.load(demo.folder/'haco_reference.npz') as h:
        pose = g['object_pose_cv']
        labels = g['finger_labels']
        ids = np.flatnonzero(np.isin(labels, np.arange(5)))
        local = (g['raw_mano_cv'][:, ids] - pose[:, None, :3, 3]) @ pose[:, :3, :3]
        prob = h['probabilities'][:, ids]
    points, _, _, distances = closest(local.reshape(-1,3), demo.vertices, demo.faces, signed=True)
    if not np.isfinite(prob).all() or np.any((prob < 0.) | (prob > 1.)):
        raise ValueError('Invalid HaCO scores')
    points = points.reshape(local.shape)
    distances = distances.reshape(prob.shape)
    mask, scores = evidence('D', None, None, prob, np.abs(distances), distances < 0.)
    demo.clouds, demo.variant_weights = [], []
    for role in range(5):
        t, j = np.nonzero(mask & (labels[ids] == role))
        demo.clouds.append((points[t,j], demo.frame_ids[t]))
        demo.variant_weights.append(scores[t,j])
    demo.variant_info = dict(contact_source='soft_fusion', projection='original_mesh',
                             active_frames=[len(np.unique(t)) for _,t in demo.clouds],
                             active_vertex_samples=[len(x) for x,_ in demo.clouds])

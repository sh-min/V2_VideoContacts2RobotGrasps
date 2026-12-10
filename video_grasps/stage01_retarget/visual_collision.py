"""Check the cached DexEE finger surfaces for triangle intersections at every saved pose."""
import argparse
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


def _digest(path):
    with path.open('rb') as stream:
        result = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def _finger_visuals(entry, geom_ids):
    """Pair cached slots with the authored opaque finger geometry in the pinned XML."""
    if entry['id'] != 'shadow_dexee':
        raise ValueError('Expected the DexEE native hand')
    path = Path(entry['mjcf_path'])
    if not path.is_file() and os.environ.get('CGR_MODEL_DIR'):
        path = Path(os.environ['CGR_MODEL_DIR']) / entry['source']['model_file']
    if _digest(path) != entry['source']['model_sha256']:
        raise ValueError('Native model XML differs from the cached model')
    tree = ET.parse(path)
    if any(tree.find('.//' + tag) is not None for tag in ('include', 'frame', 'replicate', 'attach')):
        raise ValueError('Unsupported MJCF expansion in the DexEE geometry index')
    groups = entry['finger_groups']
    if [g['id'] for g in groups] != ['F0', 'F1', 'F2']:
        raise ValueError('Expected the three native DexEE finger groups')
    owner = {body: g['id'] for g in groups for body in g['body_names']}

    def geoms(body):
        for geom in body.findall('geom'):
            yield body.get('name'), geom
        for child in body.findall('body'):
            yield from geoms(child)

    world = tree.find('worldbody')
    if world is None or geom_ids.ndim != 1 or geom_ids.dtype.kind not in 'iu' or len(np.unique(geom_ids)) != len(geom_ids):
        raise ValueError('Missing worldbody or invalid render geometry IDs')
    elements = list(geoms(world))
    if np.any(geom_ids < 0) or np.any(geom_ids >= len(elements)):
        raise ValueError('Render cache geometry ID outside the native XML')
    slots = {gid: i for i, gid in enumerate(geom_ids)}
    visuals = []
    for gid, (body, geom) in enumerate(elements):
        if body in owner and geom.get('class') == 'finger/visual':
            if gid not in slots:
                raise ValueError(f'Authored finger mesh missing from render cache: {geom.get("name")}')
            visuals.append((slots[gid], owner[body], geom.attrib['name']))
    if {finger for _, finger, _ in visuals} != set(owner.values()):
        raise ValueError('Missing authored exterior geometry for a finger')
    return visuals


def _load_bvh(path, coal):
    import trimesh
    mesh = trimesh.load(path, force='mesh', process=False)
    vertices = np.asarray(mesh.vertices, dtype=float)
    faces = np.asarray(mesh.faces)
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all()
            or faces.ndim != 2 or faces.shape[1] != 3 or not len(faces)
            or np.any(faces < 0) or np.any(faces >= len(vertices))):
        raise ValueError(f'Invalid cached triangle mesh: {path}')
    vv, ff = coal.StdVec_Vec3s(), coal.StdVec_Triangle()
    for v in vertices:
        vv.append(v)
    for a, b, c in faces:
        ff.append(coal.Triangle(int(a), int(b), int(c)))
    tree = coal.BVHModelOBBRSS()
    if tree.beginModel(len(faces), len(vertices)) or tree.addSubModel(vv, ff) or tree.endModel():
        raise ValueError(f'Failed to construct a triangle hierarchy for {path}')
    tree.computeLocalAABB()
    lo, hi = vertices.min(axis=0), vertices.max(axis=0)
    return tree, (lo + hi) / 2, (hi - lo) / 2


def _intersections(coal, trees, centers, half, poses, ids, fingers, names):
    """Check distinct finger pairs after an inclusive axis-aligned box test."""
    pair_indices = [(i, j) for i, j in combinations(range(len(names)), 2) if fingers[i] != fingers[j]]
    a, b = np.array(pair_indices, dtype=int).T
    groups = sorted(set(fingers))
    results = {f'{u}-{v}': dict(source_frames=[], max_geometry_pairs_in_frame=0,
                                peak_source_frame=None, peak_geometry_pairs=[])
               for u, v in combinations(groups, 2)}
    request = coal.CollisionRequest()
    request.security_margin = 0.
    hit_frames = 0
    for frame, positions in zip(ids, poses):
        rotation = positions[:, :3, :3]
        translation = positions[:, :3, 3]
        world_center = (rotation @ centers[..., None])[..., 0] + translation
        extent = (abs(rotation) @ half[..., None])[..., 0]
        overlap = (abs(world_center[a] - world_center[b]) <= extent[a] + extent[b] + 1e-10).all(axis=1)
        transforms = [coal.Transform3s(r, t) for r, t in zip(rotation, translation)]
        hits = {}
        for i, j in zip(a[overlap], b[overlap]):
            if coal.collide(trees[i], transforms[i], trees[j], transforms[j], request, coal.CollisionResult()):
                label = '-'.join(sorted((fingers[i], fingers[j])))
                hits.setdefault(label, []).append([names[i], names[j]])
        hit_frames += bool(hits)
        for label, pairs in hits.items():
            record = results[label]
            record['source_frames'].append(int(frame))
            if len(pairs) > record['max_geometry_pairs_in_frame']:
                record.update(max_geometry_pairs_in_frame=len(pairs), peak_source_frame=int(frame), peak_geometry_pairs=pairs)
    return hit_frames, results


def audit(run):
    try:
        import coal
    except ImportError as exc:
        raise RuntimeError('Visual triangle validation requires the Coal Python bindings in the image environment') from exc
    run = Path(run)
    entry = json.loads((run / 'native_model.json').read_text())
    cache_path, trajectory_path = run / 'native_render.npz', run / 'trajectory.npz'
    with np.load(cache_path, allow_pickle=False) as cache, np.load(trajectory_path, allow_pickle=False) as trajectory:
        if (str(trajectory['embodiment']) != entry['id']
                or str(trajectory['source_revision']) != entry['source']['revision']
                or not np.array_equal(trajectory['joint_names'], cache['joint_names'])
                or not np.array_equal(trajectory['qpos'], cache['qpos'].astype(trajectory['qpos'].dtype))
                or str(cache['material_model_sha256']) != entry['source']['model_sha256']):
            raise ValueError('Render cache, native model and fitted trajectory disagree')
        ids, valid = trajectory['source_frame_ids'], trajectory['valid']
        if (ids.ndim != 1 or ids.dtype.kind not in 'ui' or not ids.size or (ids < 0).any()
                or np.any(ids[1:] <= ids[:-1]) or valid.shape != ids.shape or valid.dtype.kind != 'b' or not valid.all()):
            raise ValueError('Expected ordered, valid fitted source frames')
        geoms, paths = cache['geom_ids'], cache['mesh_files']
        visuals = _finger_visuals(entry, geoms)
        slots, fingers, names = zip(*visuals)
        poses = cache['geom_poses_native']
        if paths.shape != geoms.shape or poses.shape != (len(ids), len(geoms), 4, 4) or not np.isfinite(poses).all():
            raise ValueError('Invalid per-frame visual geometry transforms')
        poses = poses[:, list(slots)]
        rotations = poses[:, :, :3, :3]
        if (not np.allclose(poses[:, :, 3, :], [0., 0., 0., 1.])
                or not np.allclose(rotations.swapaxes(-2, -1) @ rotations, np.eye(3), atol=1e-5)
                or not np.allclose(np.linalg.det(rotations), 1., atol=1e-5)):
            raise ValueError('Visual mesh poses must be rigid transforms')
        paths = paths[list(slots)].tolist()

    models = {}
    for name in dict.fromkeys(paths):
        if Path(name).name != name or Path(name).suffix != '.ply':
            raise ValueError('Expected a mesh filename within render_assets')
        models[name] = _load_bvh(run / 'render_assets' / name, coal)
    trees, centers, half = zip(*(models[name] for name in paths))
    count, pairs = _intersections(coal, trees, np.asarray(centers), np.asarray(half), poses, ids, fingers, names)
    return dict(status='triangle_intersection' if count else 'clear', checked_frames=len(ids),
                intersecting_frames=count, geometry_count=len(visuals), pairs=pairs,
                model_sha256=entry['source']['model_sha256'], trajectory_sha256=_digest(trajectory_path),
                render_cache_sha256=_digest(cache_path))


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--run', type=Path, required=True)
    cli.add_argument('--output', type=Path, help='Optional fresh JSON report path')
    args = cli.parse_args(argv)
    if args.output is not None and (args.output.suffix.lower() != '.json' or args.output.exists() or args.output.is_symlink()):
        cli.error('Choose a fresh .json report path')
    report = audit(args.run)
    if args.output is not None:
        with args.output.open('x', encoding='utf-8') as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write('\n')
        print(f"Cross-finger mesh intersections: {report['intersecting_frames']}/{report['checked_frames']} frames")
        print(args.output.resolve())
    else:
        print(json.dumps(report, indent=2, allow_nan=False))
    return 3 if report['intersecting_frames'] else 0


if __name__ == '__main__':
    raise SystemExit(main())

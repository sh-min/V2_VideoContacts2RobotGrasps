"""Compare HaCO and network contact proposals with one native DexEE pose solver."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh
from grasp_retargeting.kinematics import camera_extrinsics
from grasp_retargeting.mesh_geometry import transform_points
from grasp_retargeting.native_hands import NativeHand

from ..files import digest, save_npz
from .audit import _rigid, world_up_in_camera
from .haco_audit import inspect_pad, load_haco_reference, prepare_regions, save_audit
from .haco_targets import UNKNOWN_LAYER, camera_layers
from .static_grasp_ik import StaticGraspIK, StaticIKSettings


NATIVE_DIGITS = ('F0', 'F1', 'F2')
MAX_PROPOSAL_OFFSET_M = .012
MIN_PROPOSAL_NORMAL_DOT = .3


def _one_anchor(region, index):
    return replace(region, **{name: getattr(region, name)[[index]] for name in
                             ('points', 'normals', 'triangle_ids', 'barycentric', 'layer', 'probabilities',
                              'confidence', 'human_vertex_ids', 'source_gaps_m')})


def summarize_regions(regions):
    """Choose a high-support measured point without interpolating through the object."""
    goals = []
    for slot in range(len(NATIVE_DIGITS)):
        region = regions[slot]
        valid = np.flatnonzero(np.linalg.norm(region.normals, axis=1) > .99)
        if not len(valid):
            raise ValueError(f'{NATIVE_DIGITS[slot]} has no supported object normal')
        distances = np.linalg.norm(region.points[valid, None] - region.points[None, valid], axis=2)
        idx = int(valid[np.argmin(distances @ region.confidence[valid])])
        goals.append(replace(_one_anchor(region, idx), dominant_layer=int(region.layer[idx])))
    return tuple(goals)


def candidate_goals(path, surface, regions, *, frame, object_pose, geometry_sha, reference_sha):
    """Verify network results against measured triangles and the source digit patches."""
    with np.load(path, allow_pickle=False) as archive:
        if (int(archive['source_frame_id']) != frame or str(archive['geometry_sha256']) != geometry_sha
                or str(archive['reference_sha256']) != reference_sha
                or tuple(archive['native_finger_names']) != NATIVE_DIGITS):
            raise ValueError('Network proposals refer to a different frame, clip, HaCO input or finger order')
        points, normals, ids = (archive[name] for name in ('points_object', 'normals_object', 'triangle_ids'))
        scores = archive['network_log_scores'] if 'network_log_scores' in archive else None
    if (points.ndim != 3 or points.shape[1:] != (3, 3) or normals.shape != points.shape
            or ids.shape != points.shape[:-1] or ids.dtype.kind not in 'iu'
            or np.any(ids < 0) or np.any(ids >= len(surface.mesh.faces))
            or not np.isfinite(points).all() or not np.allclose(np.linalg.norm(normals, axis=2), 1, atol=1e-4)
            or (scores is not None and (scores.shape != (len(points),) or not np.isfinite(scores).all()))):
        raise ValueError('Expected ordered mesh positions, unit outward normals, and triangle IDs')
    if not len(points):
        return []
    triangles = surface.mesh.triangles[ids.ravel()]
    flat = points.reshape(-1, 3)
    bary = trimesh.triangles.points_to_barycentric(triangles, flat)
    reconstructed = np.einsum('ij,ijk->ik', bary, triangles)
    if (not np.isfinite(bary).all() or np.any(bary < -1e-4)
            or np.any(np.linalg.norm(reconstructed - flat, axis=1) > .00005)):
        raise ValueError('A network position is outside its recorded mesh triangle')
    face_axes = surface.mesh.face_normals[ids]
    if np.any(abs(np.einsum('mfi,mfi->mf', normals, face_axes)) < .95):
        raise ValueError('A network normal disagrees with its mesh triangle')
    layers = camera_layers(surface, flat, object_pose, normals=normals.reshape(-1, 3)).reshape(ids.shape)
    proposals = []
    for row in range(len(points)):
        goals = []
        for slot, region in enumerate(regions):
            point, normal, face, layer = points[row, slot], normals[row, slot], ids[row, slot], layers[row, slot]
            distance = np.linalg.norm(region.points - point, axis=1)
            same_side = (region.layer == layer) | (region.layer == UNKNOWN_LAYER)
            compatible = ((distance <= MAX_PROPOSAL_OFFSET_M + 1e-7)
                          & ((region.normals @ normal) >= MIN_PROPOSAL_NORMAL_DOT - 1e-7) & same_side)
            if (region.dominant_layer and layer != region.dominant_layer) or not compatible.any():
                break
            idx = int(np.argmin(np.where(compatible, distance, np.inf)))
            goal = replace(_one_anchor(region, idx), points=point[None], normals=normal[None],
                           triangle_ids=np.array([face]), barycentric=bary[3*row + slot][None],
                           layer=np.array([layer]), dominant_layer=int(layer))
            goals.append(goal)
        if len(goals) == len(NATIVE_DIGITS):
            score = float(scores[row]) if scores is not None else None
            proposals.append((row, score, tuple(goals)))
    return proposals


def table_plane_in_camera(run, geometry, row):
    """Infer the table height from the resting object in the first second."""
    camera, _ = camera_extrinsics(run, geometry['source_frame_ids'])
    poses = geometry['object_pose_cv']
    up = world_up_in_camera(run / 'initial_object_pose_world.npy', camera, poses)
    up_dataset = camera[0, :3, :3].T @ up[0]
    vertices = geometry['object_vertices']
    rest = geometry['source_frame_ids'] - geometry['source_frame_ids'][0] < float(geometry['fps'])
    bottom = [float((transform_points(vertices, np.linalg.solve(camera[i], poses[i])) @ up_dataset).min())
              for i in np.flatnonzero(rest)]
    table_offset = -np.median(bottom) - up[row] @ camera[row, :3, 3]
    return np.r_[up[row], table_offset]


def audit_pose(solver, result, goals):
    samples, axes = solver.pad_patches(result.wrist, result.qpos)
    return {name: inspect_pad(solver.pad_fit.surface, points, axis, goal, solver.object_pose)
            for name, points, axis, goal in zip(NATIVE_DIGITS, samples, axes, goals)}


def _load_source(run, frame, hand):
    geometry_path = run / 'geometry.npz'
    with np.load(geometry_path, allow_pickle=False) as g:
        geometry = {name: g[name] for name in ('source_frame_ids', 'raw_mano_cv', 'finger_labels', 'object_pose_cv',
                                               'object_vertices', 'object_faces', 'hull_equations', 'fps')}
    ids = geometry['source_frame_ids']
    rows = np.flatnonzero(ids == frame)
    model = json.loads((run / 'native_model.json').read_text())
    if len(rows) != 1 or model['id'] != hand.name or model['source'] != hand.entry['source']:
        raise ValueError('Expected a measured frame from the pinned DexEE model')
    row = int(rows[0])
    with np.load(run / 'trajectory.npz', allow_pickle=False) as t:
        if (not np.array_equal(ids, t['source_frame_ids']) or not t['valid'][row]
                or str(t['embodiment']) != hand.name or str(t['source_revision']) != hand.entry['source']['revision']
                or list(t['control_names']) != hand.control_names or list(t['joint_names']) != hand.joint_names):
            raise ValueError('Expected a valid pose and control order from the same trajectory')
        wrist, controls = t['root_pose_cv'][row], t['controls'][row]
        reference_sha = str(t['haco_reference_sha256'])
    _rigid(wrist, 'seed wrist')
    source = run / 'haco_reference.npz'
    if digest(source) != reference_sha:
        raise ValueError('The HaCO input differs from the archived retargeting reference')
    reference = load_haco_reference(source, geometry_path, ids)
    return geometry, row, wrist, controls, reference, digest(geometry_path), reference_sha


def compare(run, frame, candidates, output):
    hand = NativeHand('shadow_dexee')
    geometry, row, wrist, controls, source, g_hash, ref_hash = _load_source(run, frame, hand)
    object_pose = geometry['object_pose_cv'][row]
    table = table_plane_in_camera(run, geometry, row)
    settings = StaticIKSettings()
    solver = StaticGraspIK(hand, geometry, object_pose, table_plane=table, settings=settings)
    reference_geometry = dict(geometry, raw_mano_cv=geometry['raw_mano_cv'][row:row+1],
                              object_pose_cv=geometry['object_pose_cv'][row:row+1])
    probabilities, mask, threshold = source
    reference_row = probabilities[row:row+1], None if mask is None else mask[row:row+1], threshold
    frame_regions, = prepare_regions(reference_geometry, reference_row, solver.pad_fit.surface)
    if set(frame_regions) != set(range(3)):
        raise ValueError(f'Frame {frame} does not have three HaCO regions')
    regions = tuple(frame_regions[f] for f in range(3))
    network_goals = candidate_goals(candidates, solver.pad_fit.surface, regions, frame=frame, object_pose=object_pose,
                                    geometry_sha=g_hash, reference_sha=ref_hash)
    # Common wrist seeds add opposing orientations without privileging either proposal set.
    new_wrist_guesses = []
    for degrees in (-20., 20.):
        guess = wrist.copy()
        guess[:3, :3] = wrist[:3, :3] @ Rotation.from_euler('z', degrees, degrees=True).as_matrix()
        new_wrist_guesses.append((guess, controls))

    print(f'Frame {frame}: solving HaCO medoids and {len(network_goals)} eligible Net1/Net2 triples.', flush=True)
    groups = {'haco': [(None, None, summarize_regions(frame_regions))], 'condex': network_goals}
    report = dict(source_frame_id=frame, geometry_sha256=g_hash, reference_sha256=ref_hash,
                  candidates_sha256=digest(candidates), table_plane_cv=table.tolist(), settings=asdict(settings),
                  max_network_anchor_offset_mm=1000 * MAX_PROPOSAL_OFFSET_M,
                  min_network_normal_dot=MIN_PROPOSAL_NORMAL_DOT, assignments=list(NATIVE_DIGITS), groups={})
    poses = {}
    for name, group in groups.items():
        attempts = []
        for proposal, score, goals in group:
            result = solver.solve(goals, wrist, controls, initializations=new_wrist_guesses)
            pad_audit = audit_pose(solver, result, goals)
            witness_count = sum(int(record['witness']) for record in pad_audit.values())
            passed = bool(result.report['collision_feasible'] and witness_count == len(NATIVE_DIGITS))
            record = dict(proposal_index=proposal, network_log_score=score, pass_alignment=passed,
                          pad_witness_count=witness_count, pad_audit=pad_audit, solver=result.report,
                          target_points_object=[goal.points[0].tolist() for goal in goals],
                          target_normals_object=[goal.normals[0].tolist() for goal in goals])
            attempts.append((record, result))
            print(f'{name} candidate {proposal}: {witness_count}/3 pads, '
                  f'worst error {result.report["worst_pad_error_mm"]:.1f} mm', flush=True)
        if not attempts:
            report['groups'][name] = dict(status='no_eligible_proposals', best=None, attempts=[])
            continue
        def rank(item):
            record, _ = item
            return (not record['pass_alignment'], not record['solver']['collision_feasible'],
                    -record['pad_witness_count'], record['solver']['worst_pad_error_mm'])

        best, result = min(attempts, key=rank)
        poses[name] = result
        report['groups'][name] = dict(status='passed' if best['pass_alignment'] else 'no_passing_pose',
                                      best=best, attempts=[item[0] for item in attempts])
    output.mkdir(parents=True, exist_ok=True)
    rows_out = list(poses)
    save_npz(output / 'alignment_poses.npz', dict(source_frame_id=frame, labels=rows_out,
             qpos=np.stack([poses[n].qpos for n in rows_out]), controls=np.stack([poses[n].controls for n in rows_out]),
             root_pose_cv=np.stack([poses[n].wrist for n in rows_out]), geometry_sha256=g_hash))
    cache = output / 'alignment_render'
    cache.mkdir()
    hand.save_render_cache(cache, [poses[n].qpos for n in rows_out])
    save_audit(output / 'alignment_report.json', report)
    print(output / 'alignment_report.json')
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True, help='Completed HaCO source run')
    parser.add_argument('--frame', type=int, default=78)
    parser.add_argument('--candidates', type=Path, required=True, help='Ordered Net1/Net2 mesh contact proposals')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists() and not (args.output.is_dir() and
            {path.name for path in args.output.iterdir()} <= {args.candidates.name}):
        parser.error('Choose a fresh output directory containing only the network proposals, if any')
    compare(args.run, args.frame, args.candidates, args.output)


if __name__ == '__main__':
    main()

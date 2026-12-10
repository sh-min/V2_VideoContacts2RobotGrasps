"""Validate and audit object-surface targets transferred from HaCO contact vertices."""
import argparse
import json
from pathlib import Path

import numpy as np
from grasp_retargeting.mesh_geometry import hull_plane_distance, transform_points
from grasp_retargeting.native_hands import NativeHand
from scipy.spatial.distance import cdist

from ..files import digest
from ..stage03_surface_targets.surface import ObjectSurface
from .haco_targets import UNKNOWN_LAYER, camera_layers, haco_regions
from .pad_contact import PadContactFit


HACO_REFERENCE = 'haco_reference.npz'
AUDIT_GAP_M = .002
AUDIT_REGION_M = .005
AUDIT_PENETRATION_M = .001
AUDIT_NORMAL_COSINE = -.3
LAYER_NAMES = {0: 'unclassified', 1: 'camera-facing', 2: 'occluded'}


def load_haco_reference(path, geometry_path, frame_ids):
    """Load 778 right-MANO scores with the original geometry hash and source IDs."""
    with np.load(path, allow_pickle=False) as archive:
        ids = archive['source_frame_ids']
        probabilities = np.asarray(archive['probabilities'], dtype=float)
        mask = archive['contact_mask'] if 'contact_mask' in archive else None
        threshold = float(archive['min_probability']) if 'min_probability' in archive else .5
        if (str(archive['geometry_sha256']) != digest(geometry_path)
                or ids.dtype.kind not in 'iu' or not np.array_equal(ids, frame_ids)):
            raise ValueError('HaCO reference does not match the measured source clip')
    shape = (len(frame_ids), 778)
    if (probabilities.shape != shape or not np.isfinite(probabilities).all()
            or np.any((probabilities < 0) | (probabilities > 1))
            or (mask is not None and (mask.shape != shape or mask.dtype.kind != 'b'))
            or not np.isfinite(threshold) or not 0 < threshold < 1):
        raise ValueError('Expected finite right-hand MANO HaCO scores, an aligned boolean mask and a valid threshold')
    return probabilities, mask, threshold


def prepare_regions(geometry, reference, surface):
    probabilities, mask, threshold = reference
    return haco_regions(geometry, probabilities, contact_mask=mask, surface=surface, min_probability=threshold)


def inspect_pad(surface, points, axis, region, object_pose):
    """Find a pad sample on the correct measured face with supporting orientation."""
    same_region = cdist(points, region.points)
    closest = float(same_region.min())
    facing = (region.normals @ axis) <= AUDIT_NORMAL_COSINE
    candidates = np.flatnonzero((same_region <= AUDIT_REGION_M + AUDIT_GAP_M).any(axis=1))
    result = dict(witness=False, nearest_anchor_mm=closest * 1000, layer=LAYER_NAMES[region.dominant_layer],
                  anchors=len(region.points), target_triangle_ids=region.triangle_ids.tolist(),
                  target_barycentric=region.barycentric.tolist(), target_vertex_ids=region.human_vertex_ids.tolist(),
                  target_layers=[LAYER_NAMES[layer] for layer in region.layer])
    if not len(candidates):
        return result
    nearby = points[candidates]
    projection = surface.project(nearby)
    depth = np.maximum(-hull_plane_distance(nearby, surface.equations), 0.)
    neighbors = cdist(projection['point_object'], region.points) <= AUDIT_REGION_M
    outside = (np.einsum('pci,ci->pc', nearby[:, None] - region.points,
                         region.normals) >= -AUDIT_PENETRATION_M)
    compatible = neighbors & facing & outside
    close = (projection['gap_m'] <= AUDIT_GAP_M) & (depth <= AUDIT_PENETRATION_M) & compatible.any(axis=1)
    rows = np.flatnonzero(close)
    if len(rows):
        layers = camera_layers(surface, projection['point_object'][rows], object_pose)
        same_layer = (region.layer == UNKNOWN_LAYER) | (layers[:, None] == region.layer)
        rows = rows[(compatible[rows] & same_layer).any(axis=1)]
    if len(rows):
        best = rows[np.argmin(projection['gap_m'][rows])]
        result.update(witness=True, witness_gap_mm=float(1000 * projection['gap_m'][best]),
                      witness_triangle_id=int(projection['triangle_id'][best]))
    return result


def audit_trajectory(geometry, qpos, roots, valid, pad_fit, frame_regions, surface):
    ids = geometry['source_frame_ids']
    counts = {name: dict(target_frames=0, occluded_target_frames=0, witnesses=0, occluded_witnesses=0)
              for name in pad_fit.binding.finger_names}
    records, all_witness_frames, fully_annotated_frames = {}, [], []
    for i, regions in enumerate(frame_regions):
        if not regions or not valid[i]:
            continue
        pad_fit.hand.set_qpos(qpos[i])
        object_pose = geometry['object_pose_cv'][i]
        transform = np.linalg.solve(object_pose, roots[i])
        digits = {}
        for slot, region in regions.items():
            body = pad_fit.binding.body_ids[slot]
            rotation = pad_fit.hand.data.xmat[body].reshape(3, 3)
            points = transform_points(pad_fit.patches[slot] @ rotation.T + pad_fit.hand.data.xpos[body], transform)
            axis = transform[:3, :3] @ rotation @ pad_fit.binding.normals_body[slot]
            name = pad_fit.binding.finger_names[slot]
            record = inspect_pad(surface, points, axis, region, object_pose)
            digits[name] = record
            counts[name]['target_frames'] += 1
            counts[name]['witnesses'] += int(record['witness'])
            if record['layer'] == 'occluded':
                counts[name]['occluded_target_frames'] += 1
                counts[name]['occluded_witnesses'] += int(record['witness'])
        frame = int(ids[i])
        records[str(frame)] = digits
        if len(digits) == len(counts):
            fully_annotated_frames.append(frame)
            if all(record['witness'] for record in digits.values()):
                all_witness_frames.append(frame)
    return dict(source_frame_count=len(ids), digit_summary=counts, source_frames_with_all_digit_targets=fully_annotated_frames,
                simultaneous_witness_frames=all_witness_frames, frames=records,
                limits=dict(max_surface_gap_mm=AUDIT_GAP_M*1000, max_target_region_gap_mm=AUDIT_REGION_M*1000,
                            max_proxy_penetration_mm=AUDIT_PENETRATION_M*1000, normal_dot_at_most=AUDIT_NORMAL_COSINE),
                interpretation='Measured geometry at the saved pose, with verified layer when classified.')


def save_audit(path, report):
    data = json.dumps(report, indent=2, allow_nan=False) + '\n'
    with Path(path).open('x', encoding='utf-8') as stream:
        stream.write(data)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    geometry_path = args.run / 'geometry.npz'
    with np.load(geometry_path, allow_pickle=False) as archive:
        geometry = {key: archive[key] for key in ('source_frame_ids', 'raw_mano_cv', 'finger_labels',
                                                  'object_pose_cv', 'object_vertices', 'object_faces', 'hull_equations')}
    trajectory = args.run / 'trajectory.npz'
    with np.load(trajectory, allow_pickle=False) as fit:
        hand = NativeHand(str(fit['embodiment']))
        if (hand.name != 'shadow_dexee' or list(fit['joint_names']) != hand.joint_names
                or str(fit['source_revision']) != hand.entry['source']['revision']
                or not np.array_equal(fit['source_frame_ids'], geometry['source_frame_ids'])):
            raise ValueError('Expected the measured clip and pinned DexEE trajectory')
        qpos, roots, valid = (fit[key] for key in ('qpos', 'root_pose_cv', 'valid'))
    reference = load_haco_reference(args.reference, geometry_path, geometry['source_frame_ids'])
    pad_fit = PadContactFit(hand, geometry)
    regions = prepare_regions(geometry, reference, pad_fit.surface)
    report = audit_trajectory(geometry, qpos, roots, valid, pad_fit, regions, pad_fit.surface)
    report.update(geometry_sha256=digest(geometry_path), reference_sha256=digest(args.reference), trajectory_sha256=digest(trajectory))
    save_audit(args.output, report)
    print(f'{len(report["simultaneous_witness_frames"])} frames with aligned contacts for all three pads. {args.output}')


if __name__ == '__main__':
    main()

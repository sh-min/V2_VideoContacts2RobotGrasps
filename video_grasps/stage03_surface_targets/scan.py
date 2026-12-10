"""Find one source frame with a measured palmar surface witness for every chosen finger."""
import json
from pathlib import Path

import numpy as np
from grasp_retargeting.native_hands import source_entries

from ..files import digest, save_npz
from .surface import ObjectSurface
from .targets import MissingSurfaceWitness, surface_targets


def scan_surface_targets(run, dots, preferred_frame, *, pad_neighborhood_m, max_gap_m=.002,
                         penetration_m=.001, fingers=None):
    run = Path(run)
    if not isinstance(preferred_frame, (int, np.integer)) or isinstance(preferred_frame, (bool, np.bool_)) or preferred_frame < 0:
        raise ValueError("Expected a nonnegative integer preferred source frame ID")
    if (not np.isfinite([pad_neighborhood_m, max_gap_m, penetration_m]).all()
            or min(pad_neighborhood_m, max_gap_m) <= 0 or penetration_m < 0):
        raise ValueError("Expected positive pad radius and gap and nonnegative penetration tolerance")
    gh, th = (digest(run / name) for name in ('geometry.npz', 'trajectory.npz'))
    dots_hash = digest(dots)
    with np.load(run / 'geometry.npz', allow_pickle=False) as geom, \
            np.load(run / 'trajectory.npz', allow_pickle=False) as traj, np.load(dots, allow_pickle=False) as pad:
        if str(pad['geometry_sha256']) != gh or str(pad['trajectory_sha256']) != th:
            raise ValueError("Fingertip dots and object geometry must come from the same conversion")
        hand = str(traj['embodiment'])
        entry = source_entries()[hand]
        model = json.loads((run / 'native_model.json').read_text())
        model_hash = entry['source']['model_sha256']
        all_names = [g['id'] for g in entry['finger_groups']]
        if (str(pad['hand']) != hand or model['id'] != hand or str(pad['model_sha256']) != model_hash
                or model['source']['model_sha256'] != model_hash or pad['finger_names'].tolist() != all_names
                or str(traj['source_revision']) != entry['source']['revision']):
            raise ValueError("Native model or finger order differs from the fingertip archive")
        names = all_names if fingers is None else list(fingers)
        if not 2 <= len(names) <= 5 or len(set(names)) != len(names) or not set(names) <= set(all_names):
            raise ValueError("Expected two to five distinct native finger names")
        slots = [all_names.index(name) for name in names]
        ids, valid = traj['source_frame_ids'], traj['valid']
        dot_ids, geometry_ids, dot_valid = pad['source_frame_ids'], geom['source_frame_ids'], pad['valid']
        if (ids.ndim != 1 or ids.dtype.kind not in 'iu' or not len(ids) or (ids < 0).any()
                or (ids[1:] <= ids[:-1]).any() or valid.shape != ids.shape or valid.dtype.kind != 'b'
                or dot_ids.dtype.kind not in 'iu' or geometry_ids.dtype.kind not in 'iu' or dot_valid.dtype.kind != 'b'
                or not np.array_equal(ids, geometry_ids) or not np.array_equal(ids, dot_ids)
                or not np.array_equal(valid, dot_valid)):
            raise ValueError("Frame IDs or validity masks disagree")
        centers = pad['pad_centers_object_m']
        for key, track in (('pad_centers_object_m', centers), ('pad_normals_object', pad['pad_normals_object']),
                           ('pad_interiors_object_m', pad['pad_interiors_object_m'])):
            if track.shape != (len(ids), len(all_names), 3) or not np.isfinite(track[valid]).all():
                raise ValueError(f"Invalid fingertip track: {key}")
            if key == 'pad_normals_object' and not np.allclose(np.linalg.norm(track[valid], axis=-1), 1., atol=1e-5):
                raise ValueError("Expected unit pad normals")
        centers = centers[:, slots]
        if str(geom['collision_proxy']) != 'convex_hull':
            raise ValueError("Expected the Stage 1 convex penetration proxy")
        surface = ObjectSurface(geom['object_vertices'], geom['object_faces'], geom['hull_equations'])

    # Distance to a surface is 1-Lipschitz. Within radius r of a pad center,
    # a sample cannot reach the object within gap g if the center is farther than r+g.
    # Positive coarse results still need the exact mesh, facing and penetration checks.
    gaps = np.full((len(ids), len(names)), np.nan)
    rows = np.flatnonzero(valid)
    for start in range(0, len(rows), 128):
        chunk = rows[start:start+128]
        gaps[chunk] = surface.project(centers[chunk].reshape(-1, 3))['gap_m'].reshape(len(chunk), len(names))
    possible = rows[(gaps[rows] <= pad_neighborhood_m + max_gap_m + 1e-10).all(axis=1)]
    preferred = int(preferred_frame)
    candidates = sorted((int(ids[i]) for i in possible), key=lambda frame: (abs(frame - preferred), frame))
    where = np.flatnonzero((ids == preferred) & valid)
    preferred_gaps = dict(zip(names, (gaps[where[0]] * 1000).tolist())) if len(where) else None
    report = dict(status='no_eligible_frame', selected_frame=None, preferred_frame=preferred,
                  source_frame_range=[int(ids[0]), int(ids[-1])], source_frame_count=len(ids),
                  valid_frame_count=len(rows), preferred_pad_center_gap_mm=preferred_gaps,
                  coarse_candidate_frames=candidates, tested_frames=[], missing_witnesses={},
                  hand=hand, finger_names=names, geometry_sha256=gh, trajectory_sha256=th, dots_sha256=dots_hash,
                  model_sha256=model_hash,
                  pad_neighborhood_mm=1000 * pad_neighborhood_m, max_gap_mm=1000 * max_gap_m,
                  max_penetration_mm=1000 * penetration_m)
    for frame in candidates:
        report['tested_frames'].append(frame)
        try:
            targets = surface_targets(run, dots, frame, pad_neighborhood_m=pad_neighborhood_m, max_gap_m=max_gap_m,
                                      penetration_m=penetration_m, fingers=names)
        except MissingSurfaceWitness as exc:
            report['missing_witnesses'][str(frame)] = list(exc.fingers)
            continue
        report.update(status='selected', selected_frame=frame, reason='surface_witness_for_every_finger')
        return report, targets
    if not len(rows):
        report['reason'] = 'no_valid_source_frames'
    elif not candidates:
        report['reason'] = 'center_distance_excludes_every_frame'
    else:
        report['reason'] = 'no_frame_has_all_palmar_witnesses'
    return report, None


def write_scan(run, dots, preferred_frame, report_path, output_path=None, **options):
    report_path = Path(report_path)
    output = None if output_path is None else Path(output_path)
    if report_path.suffix != '.json' or output is not None and output.suffix != '.npz':
        raise ValueError("Choose a .json report and a .npz target output")
    for path in (report_path, output):
        if path is not None and (path.exists() or path.is_symlink()):
            raise FileExistsError(f"Choose a fresh output path: {path}")
    report, targets = scan_surface_targets(run, dots, preferred_frame, **options)
    content = json.dumps(report, indent=2, allow_nan=False) + '\n'
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open('x', encoding='utf-8') as stream:
        wrote_targets = False
        try:
            if output is not None:
                if targets is not None:
                    save_npz(output, targets)
                    wrote_targets = True
                elif output.exists() or output.is_symlink():
                    raise FileExistsError(f"Unexpected target file for an empty scan: {output}")
            stream.write(content)
            stream.flush()
        except BaseException:
            report_path.unlink(missing_ok=True)
            if wrote_targets:
                output.unlink(missing_ok=True)
            raise
    return report
